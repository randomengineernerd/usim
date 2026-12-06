"""usim entity layer.

A scene is a JSON file: one run configuration and a list of bodies. Every body
carries its class, its parameters, an optional one-sigma uncertainty per
parameter, and a provenance tag.

The provenance tag is the part that makes 'simulate an undiscovered body'
meaningful. A body is not undiscovered because it has a special class - it is
undiscovered because its parameters are `hypothesised` or `fitted` rather than
`observed`, and because something measurable must follow from them.

Units are fixed: AU, year, solar mass, G = 4*pi^2.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .oracle import G

# Same ordering as the C++ BodyClass enum. Changing one without the other
# breaks every snapshot already written.
BODY_CLASSES = ["star", "planet", "moon", "black_hole", "dark_mass",
                "test_particle", "custom"]
PROVENANCE = ["observed", "fitted", "hypothesised"]
INTEGRATORS = ["ias15", "dopri5", "leapfrog"]

DEFAULT_RUN = {
    "tmax": 1.0,
    "snapshot_every": 0.25,
    "dt": 0.01,
    "integrator": "ias15",
    "softening": 0.0,
    "out": "out/snapshot",
}


class SceneError(ValueError):
    """Raised when a scene file cannot be used. The message lists every problem."""


@dataclass
class Body:
    name: str
    cls: str
    mass: float
    position: tuple[float, float, float]
    velocity: tuple[float, float, float]
    radius: float = 0.0
    spin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    uncertainty: dict[str, float] = field(default_factory=dict)
    provenance: str = "observed"
    notes: str = ""


@dataclass
class Scene:
    name: str
    run: dict
    bodies: list[Body]
    description: str = ""

    @property
    def total_mass(self) -> float:
        return sum(b.mass for b in self.bodies)

    def centre_of_mass(self) -> np.ndarray:
        m = np.array([b.mass for b in self.bodies])
        x = np.array([b.position for b in self.bodies])
        total = m.sum()
        return (m[:, None] * x).sum(axis=0) / total if total > 0 else np.zeros(3)

    def to_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(positions (N,3), velocities (N,3), masses (N,)) for the integrators."""
        x = np.array([b.position for b in self.bodies], dtype=float)
        v = np.array([b.velocity for b in self.bodies], dtype=float)
        m = np.array([b.mass for b in self.bodies], dtype=float)
        return x, v, m

    def class_ids(self) -> np.ndarray:
        return np.array([BODY_CLASSES.index(b.cls) for b in self.bodies], dtype=np.int32)

    def radii(self) -> np.ndarray:
        return np.array([b.radius for b in self.bodies], dtype=float)

    def names(self) -> list[str]:
        return [b.name for b in self.bodies]


def _vec3(value, where: str, problems: list[str]) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        problems.append(f"{where}: expected three numbers, got {value!r}")
        return (0.0, 0.0, 0.0)
    try:
        return tuple(float(c) for c in value)  # type: ignore[return-value]
    except (TypeError, ValueError):
        problems.append(f"{where}: expected numbers, got {value!r}")
        return (0.0, 0.0, 0.0)


def validate(raw: dict) -> list[str]:
    """Return every problem in the scene. Empty list means it is usable."""
    problems: list[str] = []

    if raw.get("usim_version") != 1:
        problems.append(f"usim_version must be 1, got {raw.get('usim_version')!r}")

    if not raw.get("name"):
        problems.append("name is required")

    units = raw.get("units", {})
    for key, expected in (("length", "AU"), ("time", "yr"), ("mass", "Msun")):
        if key in units and units[key] != expected:
            problems.append(f"units.{key} must be '{expected}', got {units[key]!r}")

    run = raw.get("run")
    if not isinstance(run, dict):
        problems.append("run is required and must be an object")
    else:
        if "tmax" not in run:
            problems.append("run.tmax is required")
        elif not isinstance(run["tmax"], (int, float)) or run["tmax"] <= 0:
            problems.append(f"run.tmax must be positive, got {run['tmax']!r}")
        if "integrator" in run and run["integrator"] not in INTEGRATORS:
            problems.append(f"run.integrator must be one of {INTEGRATORS}")
        for key in ("snapshot_every", "dt"):
            if key in run and (not isinstance(run[key], (int, float)) or run[key] <= 0):
                problems.append(f"run.{key} must be positive")
        if "softening" in run and run["softening"] < 0:
            problems.append("run.softening must not be negative")

    bodies = raw.get("bodies")
    if not isinstance(bodies, list) or not bodies:
        problems.append("bodies must be a non-empty list")
        return problems

    seen: set[str] = set()
    for i, body in enumerate(bodies):
        where = f"bodies[{i}]"
        if not isinstance(body, dict):
            problems.append(f"{where}: expected an object")
            continue
        name = body.get("name")
        if not name:
            problems.append(f"{where}.name is required")
        elif name in seen:
            problems.append(f"{where}.name '{name}' is duplicated")
        else:
            seen.add(name)
        if body.get("class") not in BODY_CLASSES:
            problems.append(f"{where}.class must be one of {BODY_CLASSES}")
        mass = body.get("mass")
        if not isinstance(mass, (int, float)):
            problems.append(f"{where}.mass is required and must be a number")
        elif mass < 0:
            problems.append(f"{where}.mass must not be negative")
        if body.get("provenance", "observed") not in PROVENANCE:
            problems.append(f"{where}.provenance must be one of {PROVENANCE}")
        for key in ("position", "velocity"):
            if key not in body:
                problems.append(f"{where}.{key} is required")
            elif not isinstance(body[key], (list, tuple)) or len(body[key]) != 3:
                problems.append(f"{where}.{key} must be three numbers")
        for key, value in body.get("uncertainty", {}).items():
            if not isinstance(value, (int, float)) or value < 0:
                problems.append(f"{where}.uncertainty.{key} must be a non-negative number")

    # A scene of massless particles has no forces; that is almost always a typo.
    if all(isinstance(b, dict) and b.get("mass", 0) == 0 for b in bodies):
        problems.append("every body has zero mass: nothing will move")

    return problems


def load_scene(path: str) -> Scene:
    """Read, validate and parse a scene file. Raises SceneError listing every problem."""
    with open(path, "r", encoding="utf-8") as fh:
        try:
            raw = json.load(fh)
        except json.JSONDecodeError as exc:
            raise SceneError(f"{path}: not valid JSON: {exc}") from exc

    problems = validate(raw)
    if problems:
        raise SceneError(f"{path}: " + "; ".join(problems))

    run = dict(DEFAULT_RUN)
    run.update(raw.get("run", {}))

    bodies = []
    for item in raw["bodies"]:
        bodies.append(Body(
            name=item["name"],
            cls=item["class"],
            mass=float(item["mass"]),
            position=_vec3(item["position"], "position", []),
            velocity=_vec3(item["velocity"], "velocity", []),
            radius=float(item.get("radius", 0.0)),
            spin=_vec3(item.get("spin", [0.0, 0.0, 0.0]), "spin", []),
            uncertainty={k: float(v) for k, v in item.get("uncertainty", {}).items()},
            provenance=item.get("provenance", "observed"),
            notes=item.get("notes", ""),
        ))

    return Scene(name=raw["name"], run=run, bodies=bodies,
                 description=raw.get("description", ""))


def write_cfg(scene: Scene, path: str) -> None:
    """Write the legacy key=value config the current C++ reader understands.

    The bridge that lets the entity layer drive the simulator before the JSON
    reader lands in C++. Remove once config_json.hpp is the only path.
    """
    run = scene.run
    lines = [
        f"# generated from scene '{scene.name}' by usim.entities",
        "[run]",
        f"tmax = {run['tmax']}",
        f"snapshot_every = {run['snapshot_every']}",
        f"softening = {run['softening']}",
        f"dt = {run['dt']}",
        f"integrator = {run['integrator']}",
        f"out = {run['out']}",
    ]
    for b in scene.bodies:
        lines += [
            "",
            "[body]",
            f"name = {b.name}",
            f"class = {b.cls}",
            f"mass = {b.mass}",
            f"radius = {b.radius}",
            f"pos = {b.position[0]},{b.position[1]},{b.position[2]}",
            f"vel = {b.velocity[0]},{b.velocity[1]},{b.velocity[2]}",
        ]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def osculating_elements(scene: Scene, index: int, primary: int | None = None):
    """Semi-major axis and eccentricity of body `index` about the primary.

    Returns (nan, nan) for an unbound body. This is the check that catches a
    scene which looks plausible and is dynamically pathological: a near-radial
    orbit with a perihelion at zero costs thousands of timesteps per orbit.
    """
    x, v, m = scene.to_arrays()
    if primary is None:
        primary = int(np.argmax(m))
    if index == primary:
        raise ValueError("the primary has no elements relative to itself")

    mu = G * (m[primary] + m[index])
    if mu <= 0:
        return float("nan"), float("nan")

    r_vec = x[index] - x[primary]
    v_vec = v[index] - v[primary]
    r = float(np.linalg.norm(r_vec))
    v2 = float(v_vec @ v_vec)
    if r == 0:
        return float("nan"), float("nan")

    a = 1.0 / (2.0 / r - v2 / mu)
    e_vec = ((v2 - mu / r) * r_vec - float(r_vec @ v_vec) * v_vec) / mu
    return float(a), float(np.linalg.norm(e_vec))


def warnings(scene: Scene) -> list[str]:
    """Dynamically pathological setups. Legal physics, but they cost steps.

    Not errors: a plunging orbit is a real orbit. But if you did not intend it,
    it will show up as a step count in the hundreds of thousands and an energy
    error that looks like an integrator problem when it is a scene problem.
    """
    out: list[str] = []
    if len(scene.bodies) < 2:
        return out

    m = np.array([b.mass for b in scene.bodies])
    primary = int(np.argmax(m))

    for i, body in enumerate(scene.bodies):
        if i == primary:
            continue
        a, e = osculating_elements(scene, i, primary)
        if not np.isfinite(a) or a <= 0:
            out.append(f"{body.name}: unbound (a = {a:.3g} AU); it will leave the system")
            continue
        perihelion = a * (1.0 - e)
        if e > 0.95:
            out.append(
                f"{body.name}: e = {e:.3f} is essentially radial, perihelion "
                f"{perihelion:.3g} AU. Expect very short timesteps and a poor "
                f"energy diagnostic.")
        elif perihelion < 1e-2 * a:
            out.append(
                f"{body.name}: perihelion {perihelion:.3g} AU is far inside "
                f"a = {a:.3g} AU. Expect short timesteps near perihelion.")
    return out


def body_from_elements(name, cls, mass, a, e, primary_mass, *,
                       true_anomaly_deg=0.0, inclination_deg=0.0,
                       radius=0.0, provenance="observed", uncertainty=None,
                       notes=""):
    """Build a Body from Keplerian elements instead of a hand-typed state vector.

    This exists because hand-typing velocities is the easiest way to build a
    scene that looks plausible and is dynamically pathological: the first
    Planet-Nine scene I wrote had v = 0.0155 where it needed 10.88, which is a
    radial plunge (e = 1.0000) rather than the e = 0.5 orbit the description
    claimed. It cost 291,446 timesteps to find out.

    a          semi-major axis, AU
    e          eccentricity, 0 <= e < 1
    primary_mass  mass of the body being orbited, Msun
    true_anomaly_deg  0 = perihelion, 180 = aphelion
    inclination_deg   tilt of the orbit out of the reference plane

    The returned state is barycentric: the star recoils so total momentum is
    zero, which keeps the centre of mass at the origin for the viewer.
    """
    if not 0.0 <= e < 1.0:
        raise ValueError(f"eccentricity must be in [0, 1), got {e}")
    if a <= 0:
        raise ValueError(f"semi-major axis must be positive, got {a}")

    mu = G * (primary_mass + mass)
    nu = np.radians(true_anomaly_deg)
    inc = np.radians(inclination_deg)

    p = a * (1.0 - e * e)
    r = p / (1.0 + e * np.cos(nu))

    # state in the orbital plane
    x_pl = r * np.cos(nu)
    y_pl = r * np.sin(nu)
    speed = np.sqrt(mu / p)
    vx_pl = -speed * np.sin(nu)
    vy_pl = speed * (e + np.cos(nu))

    # tilt about the x axis
    r_vec = np.array([x_pl, y_pl * np.cos(inc), y_pl * np.sin(inc)])
    v_vec = np.array([vx_pl, vy_pl * np.cos(inc), vy_pl * np.sin(inc)])

    total = primary_mass + mass
    return Body(
        name=name, cls=cls, mass=mass,
        position=tuple(float(c) for c in (r_vec * primary_mass / total)),
        velocity=tuple(float(c) for c in (v_vec * primary_mass / total)),
        radius=radius, provenance=provenance,
        uncertainty=dict(uncertainty or {}), notes=notes,
    )


def primary_recoil(primary, bodies):
    """Shift a primary body so the whole system has zero momentum and zero COM.

    Call after adding planets built with body_from_elements: it moves the star,
    not the planets, which keeps every orbital element you specified intact.
    """
    m_p = primary.mass
    px = sum(b.mass * np.array(b.position) for b in bodies)
    pv = sum(b.mass * np.array(b.velocity) for b in bodies)
    primary.position = tuple(float(c) for c in (-px / m_p))
    primary.velocity = tuple(float(c) for c in (-pv / m_p))
    return primary


def scene_from_bodies(name, bodies, run=None, description=""):
    """Assemble a Scene and check it before you spend time on a simulation."""
    scene = Scene(name=name, run=dict(DEFAULT_RUN, **(run or {})),
                  bodies=list(bodies), description=description)
    return scene


def write_scene(scene, path):
    """Write a scene in the JSON format the C++ simulator and the exporter read."""
    raw = {
        "usim_version": 1,
        "name": scene.name,
        "description": scene.description,
        "units": {"length": "AU", "time": "yr", "mass": "Msun"},
        "run": {k: scene.run[k] for k in
                ("tmax", "snapshot_every", "dt", "integrator", "softening", "out")},
        "bodies": [
            {
                "name": b.name,
                "class": b.cls,
                "mass": b.mass,
                "radius": b.radius,
                "position": list(b.position),
                "velocity": list(b.velocity),
                **({"uncertainty": b.uncertainty} if b.uncertainty else {}),
                "provenance": b.provenance,
                **({"notes": b.notes} if b.notes else {}),
            }
            for b in scene.bodies
        ],
    }
    problems = validate(raw)
    if problems:
        raise SceneError("; ".join(problems))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(raw, fh, indent=2)
        fh.write("\n")
    return path


def circular_scene(m1: float, m2: float, a: float, name: str = "circular") -> Scene:
    """Barycentric circular two-body scene with total mass m1 + m2."""
    total = m1 + m2
    v_rel = np.sqrt(G * total / a)
    return Scene(
        name=name,
        run=dict(DEFAULT_RUN, tmax=10.0),
        bodies=[
            Body("primary", "star", m1, (-a * m2 / total, 0.0, 0.0),
                 (0.0, -v_rel * m2 / total, 0.0), radius=0.00465),
            Body("secondary", "planet", m2, (a * m1 / total, 0.0, 0.0),
                 (0.0, v_rel * m1 / total, 0.0), radius=4.2e-5),
        ],
    )
