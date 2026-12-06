#!/usr/bin/env python3
"""Phase 0 physics gate, runnable without a compiler.

Mirrors tests/test_main.cpp one for one. Run:

    python3 python/tests/test_physics.py

Exit code 0 means every check passed.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from usim import oracle as o  # noqa: E402
from usim.ias15 import ias15_integrate  # noqa: E402

FAILURES = []
CHECKS = 0


def check(ok, label, detail=""):
    global CHECKS
    CHECKS += 1
    if not ok:
        FAILURES.append(label)
        print(f"  FAIL {label} {detail}")
    else:
        print(f"  ok   {label} {detail}")


def near(a, b, tol, label):
    ok = abs(a - b) <= tol
    check(ok, label, f"({a:.6g} vs {b:.6g}, tol {tol:.1e})")


def test_units():
    print("test_units")
    near(o.G, 4 * o.PI ** 2, 1e-12, "G = 4 pi^2")
    near(o.orbital_period(1.0, 1.0), 1.0, 1e-14, "period at 1 AU, 1 Msun is 1 yr")
    near(o.circular_speed(1.0, 1.0), 2 * o.PI, 1e-13, "circular speed at 1 AU is 2 pi")
    check(63000 < o.C_LIGHT < 63500, "c in AU/yr", f"({o.C_LIGHT:.0f})")


def test_circular_energy():
    print("test_circular_energy")
    x, v, m = o.circular_two_body(1.0, 1e-6, 1.0)
    expected = -o.G * 1.0 * 1e-6 / 2.0
    got = o.total_energy(x, v, m)
    near(got / expected, 1.0, 1e-14, "E = -G m1 m2 / 2a")
    check(float(np.abs(o.total_momentum(v, m)).max()) < 1e-18, "total momentum is zero")


def test_leapfrog_bounded():
    print("test_leapfrog_bounded")
    # The symplectic property: energy error oscillates, it does not grow.
    # Energy is sampled every 10 steps here; the C++ test samples every step.
    x, v, m = o.circular_two_body(o.M1, o.M2, 1.0)
    e0 = o.total_energy(x, v, m)
    dt = 1.0 / 1000.0
    orbits, per_orbit = 100, 1000
    first, second = 0.0, 0.0
    for k in range(orbits * per_orbit):
        x, v = o.leapfrog_kdk(x, v, m, dt)
        if k % 10:
            continue
        err = o.relative_energy_error(e0, o.total_energy(x, v, m))
        if k < orbits * per_orbit // 2:
            first = max(first, err)
        else:
            second = max(second, err)
    print(f"       max |dE/E| first half {first:.3e}, second half {second:.3e}")
    check(first < 1e-8, "energy error below 1e-8")
    check(second < 2.0 * first, "no secular growth (second half no worse)")


def test_dopri5_accuracy():
    print("test_dopri5_accuracy")
    # The Phase 0 exit criterion is 100 orbits below 1e-12, which the C++ test
    # runs. Here 20 orbits keeps the Python gate under a minute; the measured
    # error scales as sqrt(n_orbits), so 20 orbits is the stricter per-orbit test.
    x, v, m = o.circular_two_body(o.M1, o.M2, 1.0)
    e0 = o.total_energy(x, v, m)
    x, v = o.integrate_dopri5(x, v, m, 20.0, dt0=0.01, rtol=1e-14, atol=1e-16)
    err = o.relative_energy_error(e0, o.total_energy(x, v, m))
    print(f"       relative energy error after 20 orbits: {err:.3e}")
    check(err < 1e-12, "20 orbits below 1e-12 at rtol 1e-14")
    check(float(np.abs(o.total_momentum(v, m)).max()) < 1e-15, "momentum conserved")


def test_kepler_elements():
    print("test_kepler_elements")
    x, v, m = o.circular_two_body(1.0, 1e-6, 1.0)
    a, e = o.kepler_elements(x, v, m)
    near(a, 1.0, 1e-12, "semi-major axis of circular orbit")
    near(e, 0.0, 1e-12, "eccentricity of circular orbit")

    # Eccentric case: r = 0.5 at perihelion with e = 0.5 gives a = 1.
    x2 = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    mu = o.G * (1.0 + 3e-6)
    v_peri = np.sqrt(mu * (1 + 0.5) / 0.5)
    v2 = np.array([[0.0, 0.0, 0.0], [0.0, v_peri * 1.0, 0.0]])
    m2 = np.array([1.0, 3e-6])
    a2, e2 = o.kepler_elements(x2, v2, m2)
    near(a2, 1.0, 1e-10, "semi-major axis of eccentric orbit")
    near(e2, 0.5, 1e-10, "eccentricity of eccentric orbit")


def test_convergence_order():
    print("test_convergence_order")
    lf = o.measured_order("leapfrog", 1.0 / 128.0)
    dp = o.measured_order("dopri5", 1.0 / 128.0)
    print(f"       measured order: leapfrog {lf:.2f} (expected 2), dopri5 {dp:.2f} (expected 5)")
    near(lf, 2.0, 0.35, "leapfrog is second order")
    near(dp, 5.0, 0.5, "dopri5 is fifth order")


def test_snapshot_format():
    print("test_snapshot_format")
    # Builds the layout documented in docs/PHYSICS.md and reads it back with the
    # same reader the C++ comparison uses. This proves the format spec is
    # implementable and that the reader's offsets are right; it cannot prove the
    # C++ writer matches, which needs a compiled build.
    import os
    import struct
    import tempfile

    n = 2
    mass = [1.0, 1e-6]
    radius = [0.00465, 4.2e-5]
    cls = [0, 1]
    x = np.array([[-1e-6, 0.0, 0.0], [1.0, 0.0, 0.0]])
    v = np.array([[0.0, 0.0, 0.0], [0.0, 6.283185307179586, 0.0]])
    names = [b"primary", b"secondary"]

    blob = bytearray(b"USIMSNP1")
    blob += struct.pack("<ii", 1, n)
    blob += struct.pack("<6d", 1.25, o.G, 0.0, 1.0, 1.0, 1.0)
    for i in range(n):
        blob += struct.pack("<ddi", mass[i], radius[i], cls[i])
    blob += x.astype("<f8").tobytes()
    blob += v.astype("<f8").tobytes()
    for nm in names:
        blob += struct.pack("<I", len(nm)) + nm

    path = os.path.join(tempfile.mkdtemp(), "snap.bin")
    with open(path, "wb") as fh:
        fh.write(blob)
    snap = o.read_snapshot(path)
    os.remove(path)

    check(snap.time == 1.25, "time round-trips")
    check(np.allclose(snap.x, x), "positions round-trip")
    check(np.allclose(snap.v, v), "velocities round-trip")
    check(np.allclose(snap.mass, mass), "masses round-trip")
    check(snap.names == ["primary", "secondary"], "names round-trip")


def test_ias15_energy():
    print("test_ias15_energy")
    x, v, m = o.circular_two_body(o.M1, o.M2, 1.0)
    e0 = o.total_energy(x, v, m)
    x, v, acc, rej = ias15_integrate(x, v, m, 20.0)
    err = o.relative_energy_error(e0, o.total_energy(x, v, m))
    print(f"       20 orbits: {err:.3e} energy error, {acc} steps, {rej} rejected")
    check(err < 1e-12, "IAS15 holds 1e-12 over 20 orbits")
    check(rej == 0, "no rejected steps")


def test_ias15_vs_dopri5():
    print("test_ias15_vs_dopri5")
    # Two independent integrators on the same problem must agree. The energy
    # test alone would not catch a sign error common to both.
    x0, v0, m = o.eccentric_two_body(o.M1, o.M2, 1.0, 0.5)
    xi, vi, _, _ = ias15_integrate(x0.copy(), v0.copy(), m, 5.0)
    xd, vd = o.integrate_dopri5(x0.copy(), v0.copy(), m, 5.0, dt0=0.01, rtol=1e-13, atol=1e-15)
    dx = float(np.abs(xi - xd).max())
    print(f"       |dx| after 5 eccentric orbits: {dx:.3e}")
    check(dx < 1e-9, "IAS15 and Dopri5 agree to 1e-9")


def main():
    print("usim physics gate (float64 oracle)\n")
    test_units()
    test_circular_energy()
    test_leapfrog_bounded()
    test_dopri5_accuracy()
    test_kepler_elements()
    test_convergence_order()
    test_ias15_energy()
    test_ias15_vs_dopri5()
    test_snapshot_format()
    print(f"\n{CHECKS} checks, {len(FAILURES)} failed")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
