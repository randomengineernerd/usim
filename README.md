# usim — universe simulator

A research-grade N-body and relativistic engine, built in phases. This is
**Phase 0**: the foundations everything else sits on.

## What exists now

| Piece | State |
|---|---|
| Unit system (AU, yr, Msun, G = 4π²) | done |
| Entity store (structure-of-arrays, 7 body classes) | done |
| Newtonian gravity with Plummer softening | done |
| Compensated (Neumaier) force summation | done |
| Leapfrog (kick-drift-kick, symplectic) | done |
| Dormand-Prince 5(4) (adaptive) | done |
| Binary snapshot I/O with units in the header | done |
| CLI driver with config parsing | done |
| IAS15 (15th order, adaptive) | done |
| Entity layer: JSON scenes, body classes, uncertainties, provenance | done |
| HDF5 snapshots with units in the file | done |
| Test suite: 24 physics checks + 51 entity checks in Python | done |
| REBOUND cross-check (independent code) | done |
| GPU force kernel | Phase 3 |
| Post-Newtonian terms | Phase 4 |
| Rendering engine | Phase 5 |

## Build

Requires a C++20 compiler and CMake 3.16 or newer. No external libraries.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Or without CMake:

```sh
g++ -std=c++20 -O2 -Iinclude apps/usim_sim.cpp  -o usim_sim
g++ -std=c++20 -O2 -Iinclude tests/test_main.cpp -o usim_tests
./usim_tests
```

## Run

```sh
./build/usim_sim --config configs/two_body.cfg --out out/two_body
./build/usim_sim --config configs/two_body.cfg --integrator ias15 --out out/ias
./build/usim_sim --config configs/two_body.cfg --integrator leapfrog --dt 0.001
./build/usim_sim --version
```

Integrators: `ias15` (15th order, adaptive, machine precision), `dopri5`
(5th order, adaptive), `leapfrog` (symplectic, fixed step).

Snapshots land as `out/two_body_00000.bin`, `..._00001.bin`. Read one back in
Python:

```python
from usim.oracle import read_snapshot
snap = read_snapshot("out/two_body_00001.bin")
print(snap.time, snap.x, snap.mass)
```

## Quick start

One script does the whole setup: checks python, builds the venv, installs the
packages, and exports the demo scene.

```sh
bash tools/setup.sh            # or ./tools/setup.sh if it is executable
bash tools/setup.sh --serve    # same, then serves the viewer on :8000
bash tools/setup.sh --no-venv  # use system packages instead
```

If it stops at "python3 -m venv failed", install the venv package and rerun:

```sh
sudo apt install python3-venv python3-full
```

## Python side: use a virtual environment

Debian and Ubuntu from 24.04 refuse a system-wide `pip install` (PEP 668,
"externally-managed-environment"). Create a venv once:

```sh
sudo apt install python3-venv python3-full
cd universe-sim
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install rebound        # optional, for the cross-check
```

Every new terminal needs `source .venv/bin/activate` before running the Python
tests. If you prefer system packages, `sudo apt install python3-numpy
python3-h5py` also works — but `rebound` is not packaged, so the venv is the
simpler path.

## Physics gate without a compiler

The float64 oracle in `python/usim/oracle.py` implements the same equations and
the same integrators in NumPy. It is the reference the C++ is checked against,
and it runs anywhere Python does:

```sh
python3 python/tests/test_physics.py
```

Measured on this machine:

```
test_leapfrog_bounded    max |dE/E| 3.9e-10 in both halves (bounded, not growing)
test_dopri5_accuracy     1.7e-13 after 20 orbits at rtol 1e-14
test_ias15_energy        2.9e-15 after 20 orbits, 722 steps, none rejected
test_ias15_vs_dopri5     the two integrators agree to 2.3e-13
test_convergence_order   leapfrog 2.01 (expected 2), dopri5 5.08 (expected 5)
24 checks, 0 failed
```

IAS15 holds 2.9e-15 where Dopri5 reaches 1.7e-13 — five orders better on the
same problem, at a comparable step count. That is what fifteenth order buys.

## Cross-check against REBOUND

The physics is verified against an independent implementation, not just against
itself:

```sh
source .venv/bin/activate && pip install rebound
python3 python/tests/test_rebound.py
```

```
circular, 10 orbits       363 steps, |dx| = 1.26e-13
eccentric 0.5, 10 orbits 1202 steps, |dx| = 1.40e-12
five-body, 20 yr          722 steps, |dx| = 7.24e-13
3 checks, 0 failed
```

REBOUND is written by different people from a different paper's starting point.
Agreement at 1e-12 means the physics is right. This check is also what found
the time-desync bug described in `docs/PHYSICS.md`.

## Making your own bodies

See [docs/ENTITIES.md](docs/ENTITIES.md) for the field-by-field reference, or
start from `configs/template.json`. Build bodies from orbital elements rather
than hand-typed state vectors — `entities.body_from_elements()` computes the
state for you, and `entities.warnings()` tells you if you have accidentally
built a plunge orbit.

## Scenes

Two formats, one struct (`include/usim/scene.hpp`).

**JSON** is the entity format and what you should use:

```json
{
  "usim_version": 1,
  "name": "planet_nine_style",
  "run": {"tmax": 40, "snapshot_every": 1, "dt": 0.005, "integrator": "ias15"},
  "bodies": [
    {"name": "star", "class": "star", "mass": 1.0,
     "position": [0, 0, 0], "velocity": [0, 0, 0]},
    {"name": "perturber", "class": "dark_mass", "mass": 2e-5,
     "position": [40, 0, 0], "velocity": [0, 0.12, 0],
     "uncertainty": {"mass": 1e-5, "semi_major_axis": 15},
     "provenance": "hypothesised"}
  ]
}
```

The `provenance` tag is what makes an undiscovered body meaningful:
`observed`, `fitted`, or `hypothesised`. A body is undiscovered because its
parameters are unknown and carry uncertainties — not because it has a special
class. `dark_mass` and `black_hole` exist so a mass can have no light.

`entities.warnings()` computes every body's osculating elements and flags a
near-radial orbit or a perihelion close to zero — legal physics, but it turns
a 600-step run into a 290,000-step one, and the energy error then looks like an
integrator fault rather than a scene fault.

JSON needs nlohmann/json: `sudo apt install nlohmann-json3-dev`. Without it the
build still works and `.cfg` scenes still load.

```sh
./build/usim_sim --config configs/planet_nine_style.json --out out/p9
```

## Legacy config format

INI-like, one body per `[body]` section. Lengths in AU, times in years, masses
in solar masses.

```ini
[run]
tmax = 5
snapshot_every = 0.25
softening = 0
dt = 0.01
integrator = dopri5

[body]
name = planet
class = planet
mass = 3.0e-06
radius = 4.2e-05
pos = 1.0,0,0
vel = 0,6.283185,0
```

Body classes: `star`, `planet`, `moon`, `black_hole`, `dark_mass`,
`test_particle`, `custom`.

## Layout

```
include/usim/     header-only core (units, vec3, sum, entity_store, forces,
                  integrators, snapshot)
apps/usim_sim.cpp command-line driver
tests/            the Phase 0 gate
python/usim/      float64 oracle and snapshot reader
python/tests/     the same gate, runnable without a compiler
configs/          initial conditions
docs/PHYSICS.md   conventions, equations, validation log
```

## Viewer (engine slice 1)

`engine/index.html` is a single-file WebGL2 viewer: no dependencies, no build
step, no server. It reads `engine/data/scene.js`, which the exporter writes from
a real IAS15 run:

```sh
python3 python/usim/export_viewer.py --scene configs/solar_system_demo.json --frames 200
```

Then open `engine/index.html` in a browser. Drag to orbit, wheel to zoom,
right-drag to pan, space to play or pause, or drag the slider. Append `#still`
to the URL to freeze on the last frame.

![viewer](engine/preview.png)

What exists: perspective camera with orbit/pan/zoom, instanced body sprites
sized on a log scale, orbit trails that fade with age, a reference grid, a star
field, playback with scrubbing, and a legend showing each body's class and
provenance — hypothesised bodies are visibly marked, which is the point.

What does not exist yet: a scene graph, materials, lighting, culling, and the
editor. Those are the next slices, not this one.

**WSL note.** WSLg provides OpenGL through a D3D12 translation layer, and Intel
integrated graphics have no CUDA path at all. The viewer needs only WebGL2, so
it runs in a browser inside WSL or in your Windows browser pointed at the
`\\wsl$` path. GPU compute stays off the table until there is an NVIDIA card.

## Black hole renderer (engine slice 2)

`engine/blackhole.html` — Schwarzschild geodesic ray tracer. Every pixel
integrates a null geodesic backwards from the camera; the shadow, the photon
ring and the lensed disc are consequences of the integration, not effects drawn
on top.

![black hole](engine/preview_blackhole.png)

Drag to change inclination and distance. The checkbox overlays the analytic
shadow contour at 3√3 M.

**Method.** Every null geodesic in Schwarzschild lies in a plane through the
centre, so each ray gets its own plane and integrates the orbit equation
`u'' = 3u² − u` (u = 1/r, M = 1) with RK4 in φ. No polar singularity, no
coordinate blow-up near the axis.

**Verified.** The measured shadow radius, read back from the framebuffer and
compared with `sin α = b_crit √f/r`, agrees to within 1.5% at r = 20, 30, 50 and
80 M. Table in `docs/PHYSICS.md`.

**Not there yet.** The disc has gravitational redshift only — no Doppler, so
there is no approaching-side brightening. That asymmetry is the signature of
rotation and arrives with the Kerr implementation. Spin is fixed at a = 0.

## Next

Phase 3: the CUDA force kernel, with the Python oracle as its acceptance test.
Phase 4: the post-Newtonian terms, which need IAS15 and a Mercury precession
check.
