#!/usr/bin/env python3
"""Cross-check usim against REBOUND, an independent implementation.

This is the strongest check available: a different code, written by different
people, solving the same equations. Agreement to 1e-12 means the physics is
right; agreement to 1e-3 would mean both of us are making the same mistake.

    pip install rebound
    python3 python/tests/test_rebound.py

Skips with exit 0 if REBOUND is not installed.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from usim import oracle as o
from usim.ias15 import ias15_integrate

try:
    import rebound
except ImportError:
    print("rebound is not installed; skipping the cross-check")
    print("install it with:  pip install rebound")
    sys.exit(0)

FAILURES = []
CHECKS = 0


def check(ok, label, detail=""):
    global CHECKS
    CHECKS += 1
    if ok:
        print(f"  ok   {label} {detail}")
    else:
        FAILURES.append(label)
        print(f"  FAIL {label} {detail}")


def rebound_state(x0, v0, m, tmax):
    """Integrate the same initial conditions with REBOUND's IAS15."""
    sim = rebound.Simulation()
    sim.G = o.G  # match the usim unit system exactly
    for i in range(len(m)):
        sim.add(m=m[i], x=x0[i, 0], y=x0[i, 1], z=x0[i, 2],
                vx=v0[i, 0], vy=v0[i, 1], vz=v0[i, 2])
    sim.integrator = "ias15"
    sim.integrate(tmax, exact_finish_time=1)
    return np.array([[p.x, p.y, p.z] for p in sim.particles])


def compare(label, x0, v0, m, tmax, tol):
    x, v, steps, rej = ias15_integrate(x0.copy(), v0.copy(), m, tmax)
    xr = rebound_state(x0, v0, m, tmax)
    dx = float(np.abs(x - xr).max())
    print(f"       {label}: {steps} steps, |dx| = {dx:.3e}")
    check(dx < tol, f"{label} agrees with REBOUND", f"({dx:.2e} < {tol:.0e})")


def main():
    print(f"usim vs REBOUND {rebound.__version__}\n")

    x0, v0, m = o.circular_two_body(o.M1, o.M2, 1.0)
    compare("circular, 10 orbits", x0, v0, m, 10.0, 1e-11)

    x0, v0, m = o.eccentric_two_body(o.M1, o.M2, 1.0, 0.5)
    compare("eccentric 0.5, 10 orbits", x0, v0, m, 10.0, 1e-10)

    # Five bodies: star plus four planets, well separated.
    m5 = np.array([1.0, 3e-6, 1e-6, 5e-7, 2e-7])
    x5 = np.zeros((5, 3))
    v5 = np.zeros((5, 3))
    for i, a in enumerate([1.0, 2.0, 4.0, 8.0], start=1):
        x5[i] = [a, 0.0, 0.0]
        v5[i] = [0.0, o.circular_speed(a, m5[0]), 0.0]
    v5 -= (m5[:, None] * v5).sum(0) / m5.sum()
    compare("five-body, 20 yr", x5, v5, m5, 20.0, 1e-10)

    print(f"\n{CHECKS} checks, {len(FAILURES)} failed")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
