"""usim float64 oracle.

The same equations and the same integrators as the C++ core, in NumPy. It has
two jobs:

  1. Prove the physics before the C++ is trusted. These tests run in CI and on
     any machine with Python, with no compiler.
  2. Act as the reference the C++ fast path is compared against, ray for ray
     and orbit for orbit. When the CUDA kernel lands in Phase 3, this is the
     thing it has to agree with.

Units throughout: AU, year, solar mass, so G = 4*pi^2 exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PI = math.pi
G = 4.0 * PI * PI          # AU^3 / (Msun yr^2)
C_LIGHT = 63241.07708426628  # AU / yr


def orbital_period(a: float, mass: float) -> float:
    return 2.0 * PI * math.sqrt(a ** 3 / (G * mass))


def circular_speed(r: float, mass: float) -> float:
    return math.sqrt(G * mass / r)


def circular_two_body(m1: float, m2: float, a: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Barycentric circular orbit with separation a. Total momentum is zero."""
    total = m1 + m2
    v_rel = circular_speed(a, total)
    x = np.array([[-a * m2 / total, 0.0, 0.0], [a * m1 / total, 0.0, 0.0]])
    v = np.array([[0.0, -v_rel * m2 / total, 0.0], [0.0, v_rel * m1 / total, 0.0]])
    m = np.array([m1, m2])
    return x, v, m


def accelerations(x: np.ndarray, m: np.ndarray, softening: float = 0.0) -> np.ndarray:
    """Direct O(N^2) point-mass gravity. Reference implementation, clarity first."""
    n = len(m)
    acc = np.zeros_like(x)
    eps2 = softening * softening
    for i in range(n):
        d = x - x[i]
        r2 = (d * d).sum(axis=1) + eps2
        r2[i] = np.inf
        inv_r3 = r2 ** -1.5
        acc[i] = G * (m[:, None] * d * inv_r3[:, None]).sum(axis=0)
    return acc


def total_energy(x: np.ndarray, v: np.ndarray, m: np.ndarray, softening: float = 0.0) -> float:
    kinetic = 0.5 * float((m * (v * v).sum(axis=1)).sum())
    eps2 = softening * softening
    potential = 0.0
    for i in range(len(m) - 1):
        d = x[i + 1:] - x[i]
        r = np.sqrt((d * d).sum(axis=1) + eps2)
        potential -= float((G * m[i] * m[i + 1:] / r).sum())
    return kinetic + potential


def total_momentum(v: np.ndarray, m: np.ndarray) -> np.ndarray:
    return (m[:, None] * v).sum(axis=0)


def relative_energy_error(e0: float, e1: float) -> float:
    return abs(e1 - e0) / abs(e0) if e0 else abs(e1 - e0)


def leapfrog_kdk(x, v, m, dt, softening=0.0):
    """Kick-drift-kick. Symplectic: the energy error oscillates, it does not grow."""
    v = v + 0.5 * dt * accelerations(x, m, softening)
    x = x + dt * v
    v = v + 0.5 * dt * accelerations(x, m, softening)
    return x, v


# Dormand-Prince 5(4) tableau.
_A = [
    [],
    [1 / 5],
    [3 / 40, 9 / 40],
    [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
]
_B5 = [35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0]
_B4 = [5179 / 57600, 0.0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40]


def dopri5_step(x, v, m, dt, rtol=1e-13, atol=1e-15, adaptive=True, softening=0.0):
    """One Dormand-Prince attempt.

    Returns (x, v, dt_next, error_estimate, accepted). On rejection the state is
    returned unchanged and dt_next is the smaller step to retry with -- the
    caller must not advance time in that case.
    """
    kx = [None] * 7
    kv = [None] * 7

    kx[0] = v
    kv[0] = accelerations(x, m, softening)

    for s in range(1, 7):
        xs = x.copy()
        vs = v.copy()
        for j in range(s):
            a = _A[s][j]
            if a == 0.0:
                continue
            xs = xs + dt * a * kx[j]
            vs = vs + dt * a * kv[j]
        kx[s] = vs
        kv[s] = accelerations(xs, m, softening)

    x5 = x.copy()
    v5 = v.copy()
    x4 = x.copy()
    v4 = v.copy()
    for s in range(7):
        x5 = x5 + dt * _B5[s] * kx[s]
        v5 = v5 + dt * _B5[s] * kv[s]
        x4 = x4 + dt * _B4[s] * kx[s]
        v4 = v4 + dt * _B4[s] * kv[s]

    scale = atol + rtol * np.maximum(np.abs(x), np.abs(x5))
    err = max(float((np.abs(x5 - x4) / scale).max()), float((np.abs(v5 - v4) / scale).max()))

    if not adaptive or err <= 1.0:
        factor = 0.9 * err ** -0.2 if err > 0 else 5.0
        return x5, v5, dt * min(5.0, max(0.2, factor)), err, True
    factor = max(0.1, 0.9 * err ** -0.2)
    return x, v, dt * factor, err, False


def integrate_dopri5(x, v, m, tmax, dt0=0.01, rtol=1e-13, atol=1e-15, softening=0.0):
    """Adaptive integration from 0 to tmax.

    Time advances only on an accepted step. Advancing by the requested h while
    the state moved by less silently skips time: the trajectory is wrong but
    energy is conserved, so no conservation test catches it. That bug lived
    here until the IAS15-versus-Dopri5 cross-check found it.
    """
    t = 0.0
    dt = dt0
    while t < tmax:
        h = min(dt, tmax - t)
        x, v, dt, _, accepted = dopri5_step(x, v, m, h, rtol, atol, True, softening)
        if accepted:
            t += h
        dt = max(dt, 1e-12)
    return x, v


# Total mass exactly one: the period is then exactly one year, which the order
# test relies on.
M1 = 1.0 - 1e-6
M2 = 1e-6


def eccentric_two_body(m1: float, m2: float, a: float, e: float):
    """Barycentric orbit with semi-major axis a and eccentricity e, from perihelion."""
    total = m1 + m2
    rp = a * (1.0 - e)
    vp = math.sqrt(G * total * (1.0 + e) / rp)
    x = np.array([[-rp * m2 / total, 0.0, 0.0], [rp * m1 / total, 0.0, 0.0]])
    v = np.array([[0.0, -vp * m2 / total, 0.0], [0.0, vp * m1 / total, 0.0]])
    return x, v, np.array([m1, m2])


def kepler_elements(x, v, m, i=0, j=1):
    """Semi-major axis and eccentricity of the relative orbit of j about i."""
    mu = G * (m[i] + m[j])
    r_vec = x[j] - x[i]
    v_vec = v[j] - v[i]
    r = float(np.linalg.norm(r_vec))
    v2 = float(v_vec @ v_vec)
    a = 1.0 / (2.0 / r - v2 / mu)
    e_vec = ((v2 - mu / r) * r_vec - float(r_vec @ v_vec) * v_vec) / mu
    return a, float(np.linalg.norm(e_vec))


def period_error(integrator: str, dt: float, e: float = 0.5) -> float:
    """Position error after exactly one orbital period, for the order test.

    Total mass is exactly 1, so the reference period is exactly 1 yr. With
    M = 1.000001 the reference is off by 5e-7, which floors every error below
    3e-6 and flattens the measured slope. An eccentric orbit is used because a
    circular one cancels the fifth-order term by symmetry.
    """
    x0, v0, m = eccentric_two_body(M1, M2, 1.0, e)
    x, v = x0.copy(), v0.copy()
    steps = int(round(1.0 / dt))
    h = 1.0 / steps

    if integrator == "leapfrog":
        for _ in range(steps):
            x, v = leapfrog_kdk(x, v, m, h)
    elif integrator == "dopri5":
        for _ in range(steps):
            x, v, _, _, _ = dopri5_step(x, v, m, h, adaptive=False)
    else:
        raise ValueError(integrator)
    return float(np.abs(x - x0).max())


def measured_order(integrator: str, dt: float) -> float:
    e1 = period_error(integrator, dt)
    e2 = period_error(integrator, dt / 2.0)
    return math.log2(e1 / e2)


@dataclass
class Snapshot:
    """Mirror of the C++ snapshot header, so the two can be compared."""

    time: float
    mass: np.ndarray
    radius: np.ndarray
    cls: np.ndarray
    x: np.ndarray
    v: np.ndarray
    names: list[str]


MAGIC = b"USIMSNP1"


def read_snapshot(path: str) -> Snapshot:
    """Read the binary snapshot written by the C++ writer."""
    with open(path, "rb") as fh:
        raw = fh.read()

    if raw[:8] != MAGIC:
        raise ValueError(f"not a usim snapshot: {path}")

    import struct

    off = 8
    version, n = struct.unpack_from("<ii", raw, off)
    off += 8
    if version != 1:
        raise ValueError(f"unsupported snapshot version {version}")

    time, g, softening, len_u, mass_u, time_u = struct.unpack_from("<6d", raw, off)
    off += 48

    mass = np.zeros(n)
    radius = np.zeros(n)
    cls = np.zeros(n, dtype=np.int32)
    for i in range(n):
        mass[i], radius[i], cls[i] = struct.unpack_from("<ddi", raw, off)
        off += 20

    x = np.frombuffer(raw, dtype="<f8", count=3 * n, offset=off).reshape(n, 3).copy()
    off += 24 * n
    v = np.frombuffer(raw, dtype="<f8", count=3 * n, offset=off).reshape(n, 3).copy()
    off += 24 * n

    names = []
    for _ in range(n):
        (length,) = struct.unpack_from("<I", raw, off)
        off += 4
        names.append(raw[off:off + length].decode())
        off += length

    return Snapshot(time=time, mass=mass, radius=radius, cls=cls, x=x, v=v, names=names)
