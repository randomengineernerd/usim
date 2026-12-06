# Making your own entities

A body is a JSON record. A scene is a list of them plus a run configuration.
That is the whole format, and it is deliberately boring so you can generate it
from a script, a catalogue, or a fit.

## The short version

```json
{
  "usim_version": 1,
  "name": "my_system",
  "run": {"tmax": 20, "snapshot_every": 0.25, "dt": 0.002, "integrator": "ias15"},
  "bodies": [
    {"name": "star", "class": "star", "mass": 1.0, "radius": 0.00465,
     "position": [0, 0, 0], "velocity": [0, 0, 0]},
    {"name": "planet", "class": "planet", "mass": 3e-6, "radius": 4.2e-5,
     "position": [1, 0, 0], "velocity": [0, 6.2832, 0]}
  ]
}
```

Save it as `configs/my_system.json`, then:

```sh
source .venv/bin/activate
python3 python/usim/export_viewer.py --scene configs/my_system.json --frames 300
explorer.exe "$(wslpath -w engine/index.html)"
```

## Every field

| Field | Required | Units | Meaning |
|---|---|---|---|
| `name` | yes | — | Unique within the scene. Labels the body in the viewer |
| `class` | yes | — | `star`, `planet`, `moon`, `black_hole`, `dark_mass`, `test_particle`, `custom` |
| `mass` | yes | Msun | Zero is allowed: a test particle feels gravity but does not pull |
| `radius` | no | AU | Physical radius. Used for display and collisions later, not for gravity |
| `position` | yes | AU | `[x, y, z]` |
| `velocity` | yes | AU/yr | `[vx, vy, vz]` |
| `spin` | no | — | Angular momentum vector. Read by the post-Newtonian terms in Phase 4 |
| `uncertainty` | no | same as the parameter | One sigma per parameter, `{"mass": 1e-6}` |
| `provenance` | no | — | `observed` (default), `fitted`, `hypothesised` |
| `notes` | no | — | Free text, for you |

Units are fixed: **AU, year, solar mass**, and therefore $$G = 4\pi^2$$.
Never type SI numbers into a scene.

## Classes, and what they actually mean

`class` is a label for display and for future physics, not a switch that
changes gravity. A `black_hole` and a `star` of the same mass move identically
today. What distinguishes them is `radius` (zero for a black hole) and what the
renderer does with them.

`dark_mass` exists so a body can have mass and no light — a subhalo, a
primordial black hole, a perturber you cannot see.

`test_particle` has zero mass: it is dragged around by everything else and
drags nothing. Useful for mapping a potential without back-reacting.

## Provenance is the important one

This is how "simulate a body we have not discovered" becomes a real feature
rather than a drawing:

- `observed` — measured. An ephemeris value.
- `fitted` — constrained by data through a model. You have a number and an error bar.
- `hypothesised` — a free parameter you are exploring.

A hypothesised body should always carry an `uncertainty` for the parameters you
are actually fitting, and it should predict something measurable. If it does
not, it is decoration.

## Do not hand-type state vectors

The single easiest way to build a scene that looks right and behaves absurdly is
to guess a velocity. The first Planet-Nine scene in this repository had the
planet at 0.5 AU with `v = 0.0155` AU/yr, which is not an eccentric orbit — it
is a radial plunge with e = 1.0000 and perihelion at zero. It cost 291,446
timesteps and produced an energy error that looked like an integrator fault.

Use orbital elements instead:

```python
import sys; sys.path.insert(0, "python")
from usim import entities as E

star = E.Body("star", "star", 1.0, (0, 0, 0), (0, 0, 0), radius=0.00465)

bodies = [star]
bodies.append(E.body_from_elements("inner", "planet", 3e-6,
                                   a=0.7, e=0.05, primary_mass=1.0, radius=4.2e-5))
bodies.append(E.body_from_elements("eccentric", "planet", 1e-5,
                                   a=2.2, e=0.45, primary_mass=1.0,
                                   provenance="fitted", uncertainty={"mass": 2e-6}))
bodies.append(E.body_from_elements("perturber", "dark_mass", 2e-5,
                                   a=30.0, e=0.3, primary_mass=1.0,
                                   inclination_deg=18.0,
                                   provenance="hypothesised",
                                   uncertainty={"mass": 1e-5}))

E.primary_recoil(star, bodies[1:])          # zero total momentum

scene = E.scene_from_bodies("mine", bodies, run={"tmax": 40})
E.write_scene(scene, "configs/mine.json")
```

`body_from_elements` takes `a`, `e`, `primary_mass`, and optionally
`true_anomaly_deg` (0 = perihelion) and `inclination_deg`. It returns a
barycentric state, so the star recoils and the centre of mass stays at the
origin — which is what keeps the viewer from drifting.

`write_scene` validates before it writes, so a scene that would fail at
simulation time fails at save time instead.

## Check before you simulate

```python
scene = E.load_scene("configs/mine.json")
print(E.warnings(scene))            # pathological orbits, unbound bodies
print(E.osculating_elements(scene, 2))   # (a, e) of body 2 about the heaviest
```

`warnings()` flags anything with e > 0.95 or a perihelion inside 1% of its
semi-major axis. Those are legal orbits, but they cost thousands of timesteps
per orbit and make the energy diagnostic look broken.

## The mistakes that actually happen

| Symptom | Cause |
|---|---|
| Hundreds of thousands of timesteps | A near-radial orbit. Run `warnings()` |
| Everything flies apart | Velocity too high: the orbit is unbound |
| Nothing moves | Every mass is zero |
| Energy error 1e-3 | Close encounters with `softening = 0`. Set a softening length |
| Viewer shows nothing | Export ran on a different scene than you opened |

## A note on scale

A scene with bodies at 0.1 AU and 3000 AU in the same run will be integrated at
the timestep the inner body needs, so the outer body is wasted work. If you want
both, run them as separate scenes or accept the cost — this is why real codes
have individual timesteps, which is Phase 5.
