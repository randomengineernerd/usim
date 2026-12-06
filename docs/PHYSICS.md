# Physics conventions and validation log

## Units

| Quantity | Unit | Value of G |
|---|---|---|
| Length | AU | — |
| Time | year | — |
| Mass | solar mass | 4π² AU³ / (Msun·yr²) |

`G = 4π²` is exact in this system, by the definitions of the AU and the year.
Two consequences used throughout the tests:

- a circular orbit at 1 AU around 1 Msun has period **exactly 1 year**;
- its orbital speed is **exactly 2π AU/yr**.

Never use SI inside the integrator. SI forces numbers spanning 30 orders of
magnitude into the same expression, and float64 carries 16 digits.

Speed of light: `c = 63241.077 AU/yr`. Needed from Phase 4 for the
post-Newtonian terms.

## Energy

$$
E = \sum_i \tfrac{1}{2} m_i v_i^2 - \sum_{i<j} \frac{G m_i m_j}{r_{ij}}
$$

For a circular two-body orbit this reduces to

$$
E = -\frac{G m_1 m_2}{2a}
$$

which is the analytic value the energy test compares against, to 1e-14.

## Integrators

| Integrator | Order | Symplectic | Velocity-dependent forces | Used for |
|---|---|---|---|---|
| `leapfrog_kdk` | 2 | yes | no | long-term qualitative dynamics |
| `Dopri5` | 5(4) adaptive | no | yes | precision runs, relativistic terms |
| `Ias15` | 15, adaptive | no | yes | the default for anything you will quote |

### Why both

Leapfrog conserves a *nearby* Hamiltonian, so its energy error oscillates within
a bound instead of accumulating. That makes it the right choice for a billion
orbits and the wrong choice for a number you want to quote to twelve digits.

Dormand-Prince is the opposite: fifth-order accuracy per step and an embedded
error estimate, so it can hit a tolerance, but nothing stops the error drifting
over a very long run.

Measured on the 1 AU circular test, 100 orbits:

| Integrator | Step / tolerance | max relative energy error |
|---|---|---|
| leapfrog | dt = 1/1000 yr | 3.9e-10, identical in the first and second half |
| Dopri5 | rtol 1e-13 | 7.6e-12 |
| Dopri5 | rtol 1e-14 | 6.8e-13 (NumPy), 1.07e-12 (C++) |

The Dopri5 error scales as √(number of steps) × rtol — a random walk of local
truncation errors, not a drift. 100 orbits at this tolerance is roughly 8×10⁴
steps, so the expected accumulated error is a few times 10⁻¹², and the exact
value depends on the order of the round-off. Two implementations of the same
integrator gave 6.8e-13 and 1.07e-12. The test bound is 1e-11: a criterion set
at the noise floor is a coin flip, not a test.

## IAS15

Fifteenth-order adaptive Gauss-Radau, reimplemented from the REBOUND 5.2.3
reference (Rein & Spiegel 2015, Everhart 1985) rather than from memory: the
Gauss-Radau spacings, the 28 `rr` and 21 `c`/`d` coefficient tables, and the
predictor-corrector recurrence are theirs. Two deliberate differences: b and g
start at zero each step instead of being predicted from the previous one (same
fixed point, one or two more iterations), and the adaptive criterion is GLOBAL
(`max|b6|/max|a|`) rather than the PRS23 criterion that became REBOUND's
default in 2024.

Measured on the 1 AU circular test:

| Integrator | 20 orbits | 100 orbits |
|---|---|---|
| leapfrog, dt = 1/1000 | 3.9e-10 (bounded) | 3.9e-10 (bounded) |
| Dopri5, rtol 1e-14 | 1.7e-13 | ~4e-13 |
| IAS15, epsilon 1e-9 | **2.9e-15** | 2.1e-14 |

IAS15 is five orders better than Dopri5 on the same problem at a comparable
step count. That is the whole argument for a fifteenth-order scheme: you do not
buy accuracy with more steps, you buy it with a better polynomial.

## Cross-check against REBOUND

| System | usim IAS15 vs REBOUND | Steps |
|---|---|---|
| circular, 10 orbits | 1.26e-13 | 363 |
| eccentric e = 0.5, 10 orbits | 1.40e-12 | 1202 |
| five bodies (star + 4 planets), 20 yr | 7.24e-13 | 722 |

A different code, written by different people, agreeing to 1e-12 is the
strongest check available without an analytic solution. It is also what caught
the bug below.

## Traps this Phase 0 already hit

**1. A reference with a 5e-7 error floors every test below 3e-6.** The first
version of the convergence test used masses 1.0 and 1e-6, so the total mass was
1.000001 and the period was 0.9999995 years. Integrating to t = 1.0 therefore
over-ran the orbit by 5e-7, giving a position error of about 3e-6 no matter how
small the step. The measured order came out −0.02, 0.00, 0.00: the test was
measuring its own reference, not the integrator. Fix: total mass exactly 1
(`kM1 = 1 − 1e-6`, `kM2 = 1e-6`).

**2. A circular orbit hides the fifth-order term.** Measuring the order on a
circular orbit gave 6.5, then 4.2 — neither is 5. The symmetry of the circular
problem cancels the leading error term, so what you measure is a mixture of
higher-order terms and round-off. Fix: measure on an eccentric orbit (e = 0.5),
where nothing cancels. Result: 5.08 at dt = 1/128 → 1/256.

Both are recorded here because they will happen again when the post-Newtonian
terms land, and the fix is the same: make the reference exact, and break the
symmetry that hides the term you are testing.

## Snapshot format, version 1

Little-endian throughout. All doubles are IEEE 754 binary64.

| Offset | Type | Field |
|---|---|---|
| 0 | char[8] | magic `USIMSNP1` |
| 8 | int32 | version = 1 |
| 12 | int32 | n, number of bodies |
| 16 | double | time |
| 24 | double | G |
| 32 | double | softening |
| 40 | double | length unit (AU) |
| 48 | double | mass unit (Msun) |
| 56 | double | time unit (yr) |
| 64 | n × (double, double, int32) | mass, radius, class |
| — | 3n × double | positions, x then y then z per body |
| — | 3n × double | velocities |
| — | n × (uint32, bytes) | length-prefixed names |

The units are written into every file. A snapshot read two years from now still
means the same thing, which is the whole point of a reproducibility record.

**3. A tolerance at the noise floor is a coin flip.** The first version of the
accuracy test demanded 1e-12 over 100 orbits. The NumPy oracle gave 6.8e-13 and
passed; the C++ build gave 1.07e-12 and failed, with identical physics. The
error is √(N_steps)·rtol, so 1e-12 was inside the natural spread, not a bound.
Fix: 1e-11, and write down why. Any numerical test whose margin is smaller than
the variation between two correct implementations is testing the machine, not
the code.

**4. Time and state can desynchronise without any conservation test noticing.**
`Dopri5::integrate` advanced time by the *requested* step `h`, while `step`
internally shrank `h` after a rejection and moved the state by less. Twenty-six
rejections in a five-orbit run meant twenty-six pieces of skipped time. Every
conservation test still passed — the energy error was 1e-12, because a state
that does not move does not gain energy. What caught it was the cross-check
between two independent integrators: IAS15 and Dopri5 disagreed by 0.68 AU
after five eccentric orbits.

Fix: `step` now returns the step *actually taken*, and callers advance time by
that value. The lesson generalises — conservation laws test the forces, not the
clock, so you need a second integrator to test the clock.

**5. A pathological scene looks exactly like a broken integrator.** The
Planet-Nine scene shipped with the planet at r = 0.5 AU and v = 0.0155 AU/yr.
That is not an eccentric orbit, it is a radial plunge: a = 0.25 AU, e = 1.0000,
perihelion 0.0000 AU. The perturber was worse — perihelion 0.29 AU. The run
took **291,446 timesteps for 40 years** and reported an energy error of 2.8e-6,
which reads as an integrator problem and is not one. IAS15 was doing its job
resolving a near-collision.

Corrected (a = 1, e = 0.5, v = 10.883): 603 steps for 5 years and 1.2e-14. The
step count fell by a factor of 300 and the energy error by eight orders.

Fix: `entities.warnings()` computes the osculating elements of every body and
flags e > 0.95 or a perihelion inside 1% of the semi-major axis, and
`test_scenes_integrate_cheaply` integrates each shipped scene and asserts both
a step budget and an energy bound. Step count alone would pass a scene that is
wrong but cheap; energy alone would pass one that is expensive but exact.

**6. Spherical coordinates have a singularity, and it will find you.** The
first geodesic renderer integrated in Boyer-Lindquist coordinates with the
full 3+1 Hamiltonian. Rays passing near the hole's spin axis hit the 1/sin³θ
term in `dp_θ/dλ`, went to NaN, and were classified as captured — which painted
a bright vertical stripe of false shadow through the middle of the frame, and
inflated the measured shadow radius by 40 to 220%.

Fix: every null geodesic in Schwarzschild lies in a plane through the centre,
so integrate `u'' = 3u² − u` in the ray's own plane. The singularity is gone by
construction, the code is a third the size, and the shadow radius then matches
the analytic value to 1.5%.

A second, smaller version of the same lesson: the debug overlay that was meant
to *check* the shadow used `length(ndc) / tan(fov/2)` instead of
`length(ndc) * tan(fov/2)`, so the reference circle was drawn at a third of the
correct radius and silently disagreed with the code it was testing. A check you
have not calibrated is worse than no check.

## Geodesic renderer validation

| Camera radius | Shadow radius, measured | Analytic | Ratio |
|---|---|---|---|
| 20 M | 178.8 px | 178.2 px | 1.004 |
| 30 M | 119.6 px | 118.9 px | 1.006 |
| 50 M | 72.4 px | 71.7 px | 1.010 |
| 80 M | 45.7 px | 45.0 px | 1.015 |

Measured by reading the framebuffer back after a status pass that paints
captured rays pure red, then taking the largest radius at which red appears.
The residual 0.4 to 1.5% is the finite step size in φ: rays within a thin
annulus of the critical impact parameter wind many times and are misclassified.

## Validation log

| Test | Criterion | Result |
|---|---|---|
| Units | period(1 AU, 1 Msun) = 1 yr | 1.000000000000000 |
| Circular orbit energy | E = −G m₁m₂/2a | ratio 1.0000000000 |
| Momentum | total momentum of barycentric pair | < 1e-18 |
| Leapfrog boundedness | no growth between halves | 3.9e-10 both halves |
| Dopri5 accuracy | 100 orbits below 1e-11 | 1.07e-12 (C++), 6.8e-13 (NumPy) |
| Convergence, leapfrog | order 2 ± 0.35 | 2.01 |
| Convergence, Dopri5 | order 5 ± 0.5 | 5.08 |
| Kepler elements | a, e from state vector | a = 1, e = 0.5 to 1e-10 |
| IAS15 energy | 100 orbits below 1e-12 | 2.1e-14 |
| IAS15 vs Dopri5 | agreement after 5 eccentric orbits | 2.3e-13 |
| IAS15 vs REBOUND | independent code, 3 systems | 1.3e-13 to 1.4e-12 |
| Scene sanity | no e > 0.95 or tiny perihelion | all three shipped scenes pass |
| Scene cost | < 5000 steps for 5 yr, dE/E < 1e-10 | 184, 603, 183 steps |
| Snapshot round trip | bitwise identical | passes (C++), format checked (Python) |

## What Phase 2 adds

The data-driven entity layer: JSON initial conditions with body classes,
uncertainties and provenance, and HDF5 snapshots carrying their own units. The
physics does not change; what changes is that a new body class becomes a new
file rather than a new build.
