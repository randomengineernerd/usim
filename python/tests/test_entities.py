#!/usr/bin/env python3
"""Entity layer and HDF5 tests.

    python3 python/tests/test_entities.py
"""

import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from usim import entities as E  # noqa: E402
from usim import hdf5io as H  # noqa: E402
from usim import oracle as o  # noqa: E402
from usim.ias15 import ias15_integrate  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CONFIGS = os.path.join(ROOT, "configs")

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


def test_shipped_scenes():
    print("test_shipped_scenes")
    for name in ("two_body.json", "planet_nine_style.json", "black_hole_binary.json"):
        path = os.path.join(CONFIGS, name)
        scene = E.load_scene(path)
        problems = E.validate(json.load(open(path)))
        check(not problems, f"{name} validates", str(problems) if problems else "")
        check(len(scene.bodies) >= 2, f"{name} has bodies", f"({len(scene.bodies)})")
        x, v, m = scene.to_arrays()
        check(x.shape == (len(scene.bodies), 3), f"{name} positions are (N,3)")
        check(v.shape == (len(scene.bodies), 3), f"{name} velocities are (N,3)")
        check(m.shape == (len(scene.bodies),), f"{name} masses are (N,)")


def test_undiscovered_body():
    print("test_undiscovered_body")
    scene = E.load_scene(os.path.join(CONFIGS, "planet_nine_style.json"))
    perturbers = [b for b in scene.bodies if b.provenance == "hypothesised"]
    check(len(perturbers) == 1, "exactly one hypothesised body")
    p = perturbers[0]
    check(p.cls == "dark_mass", "the perturber is a dark mass", f"({p.cls})")
    check("mass" in p.uncertainty, "its mass carries an uncertainty",
          f"({p.uncertainty.get('mass')})")
    check(p.uncertainty["mass"] > 0, "the uncertainty is non-zero, so it is fittable")


def test_validation_catches_errors():
    print("test_validation_catches_errors")
    base = {
        "usim_version": 1,
        "name": "bad",
        "run": {"tmax": 1.0},
        "bodies": [
            {"name": "a", "class": "star", "mass": 1.0,
             "position": [0, 0, 0], "velocity": [0, 0, 0]},
        ],
    }

    def problems_with(mutate):
        scene = json.loads(json.dumps(base))
        mutate(scene)
        return E.validate(scene)

    check(problems_with(lambda s: s["bodies"][0].update({"class": "banana"})),
          "unknown body class is rejected")
    check(problems_with(lambda s: s["bodies"][0].update({"mass": -1})),
          "negative mass is rejected")
    check(problems_with(lambda s: s["bodies"].append(dict(s["bodies"][0]))),
          "duplicate name is rejected")
    check(problems_with(lambda s: s["bodies"][0].update({"position": [0, 0]})),
          "a two-component position is rejected")
    check(problems_with(lambda s: s["bodies"][0].update({"provenance": "guessed"})),
          "unknown provenance is rejected")
    check(problems_with(lambda s: s.update({"usim_version": 2})),
          "wrong schema version is rejected")
    check(problems_with(lambda s: s["bodies"][0].update({"mass": 0.0}))
          and True, "an all-zero-mass scene is rejected")

    # A bad file must raise with every problem listed, not the first one.
    bad = dict(base)
    bad["bodies"] = [{"name": "a", "class": "nope", "mass": -1,
                      "position": [0, 0], "velocity": [0, 0, 0]}]
    path = os.path.join(tempfile.mkdtemp(), "bad.json")
    json.dump(bad, open(path, "w"))
    try:
        E.load_scene(path)
        check(False, "load_scene raises on a bad file")
    except E.SceneError as exc:
        check(str(exc).count(";") >= 2, "every problem is reported at once",
              f"({str(exc).count(';') + 1} problems)")


def test_cfg_bridge():
    print("test_cfg_bridge")
    # The entity layer must be able to drive the current C++ reader.
    scene = E.circular_scene(1.0 - 1e-6, 1e-6, 1.0, name="bridge")
    path = os.path.join(tempfile.mkdtemp(), "bridge.cfg")
    E.write_cfg(scene, path)
    text = open(path).read()
    check(text.count("[body]") == 2, "two body sections written")
    check("integrator = ias15" in text, "integrator carried over")
    check("pos = " in text and "vel = " in text, "state vectors written")


def test_hdf5_roundtrip():
    print("test_hdf5_roundtrip")
    scene = E.load_scene(os.path.join(CONFIGS, "planet_nine_style.json"))
    x, v, m = scene.to_arrays()
    path = os.path.join(tempfile.mkdtemp(), "snap.h5")

    H.write_snapshot(path, time=12.5, positions=x, velocities=v, masses=m,
                     radii=scene.radii(), class_ids=scene.class_ids(),
                     names=scene.names(), scene=scene.name, softening=0.0)
    back = H.read_hdf5_snapshot(path)

    check(back["time"] == 12.5, "time round-trips")
    check(np.array_equal(back["positions"], x), "positions round-trip exactly")
    check(np.array_equal(back["velocities"], v), "velocities round-trip exactly")
    check(np.array_equal(back["masses"], m), "masses round-trip exactly")
    check(back["names"] == scene.names(), "names round-trip")
    check(np.array_equal(back["class_ids"], scene.class_ids()), "class ids round-trip")
    check(abs(back["G"] - E.G) < 1e-12, "G is recorded in the file")
    check(back["scene"] == scene.name, "the scene name is recorded")

    # The binary format the C++ writes must convert losslessly.
    binpath = os.path.join(tempfile.mkdtemp(), "snap.bin")
    H.write_snapshot(binpath, time=3.0, positions=x, velocities=v, masses=m,
                     radii=scene.radii(), class_ids=scene.class_ids(),
                     names=scene.names(), hdf5=False)
    h5path = os.path.join(tempfile.mkdtemp(), "converted.h5")
    H.convert_binary_to_hdf5(binpath, h5path, scene=scene.name)
    conv = H.read_hdf5_snapshot(h5path)
    check(np.array_equal(conv["positions"], x), "binary to HDF5 keeps positions")
    check(conv["names"] == scene.names(), "binary to HDF5 keeps names")


def test_scene_sanity():
    print("test_scene_sanity")
    # The check that would have caught the e = 1.0000 plunge orbit: a scene can
    # look plausible and be dynamically pathological, and the symptom shows up
    # as 291,446 timesteps rather than as a wrong answer.
    for name in ("two_body.json", "planet_nine_style.json", "black_hole_binary.json"):
        scene = E.load_scene(os.path.join(CONFIGS, name))
        problems = E.warnings(scene)
        check(not problems, f"{name} has no pathological orbits", str(problems) if problems else "")

    # And it must fire on the broken version.
    bad = E.circular_scene(1.0, 1e-6, 1.0, name="plunge")
    bad.bodies[1].velocity = (0.0, 0.0155, 0.0)   # a = 0.25, e = 1.0000
    a, e = E.osculating_elements(bad, 1)
    check(e > 0.95, "a radial plunge is detected", f"(e = {e:.4f})")
    check(bool(E.warnings(bad)), "and reported as a warning")


def test_scenes_integrate_cheaply():
    print("test_scenes_integrate_cheaply")
    # Step count and energy together: either one alone can hide a bad scene.
    for name in ("two_body.json", "planet_nine_style.json", "black_hole_binary.json"):
        scene = E.load_scene(os.path.join(CONFIGS, name))
        x, v, m = scene.to_arrays()
        e0 = o.total_energy(x, v, m)
        x2, v2, steps, rej = ias15_integrate(x, v, m, 5.0)
        err = o.relative_energy_error(e0, o.total_energy(x2, v2, m))
        print(f"       {name:26s} {steps:5d} steps, dE/E = {err:.2e}")
        check(steps < 5000, f"{name} is cheap to integrate", f"({steps} steps)")
        check(err < 1e-10, f"{name} conserves energy", f"({err:.2e})")


def test_body_from_elements():
    print("test_body_from_elements")
    # The helper that stops you hand-typing a velocity. Round-trip through the
    # osculating elements: what goes in must come out.
    star = E.Body("star", "star", 1.0, (0, 0, 0), (0, 0, 0), radius=0.00465)
    p = E.body_from_elements("p", "planet", 3e-6, a=2.2, e=0.45, primary_mass=1.0)
    E.primary_recoil(star, [p])
    sc = E.scene_from_bodies("t", [star, p])

    a, e = E.osculating_elements(sc, 1)
    check(abs(a - 2.2) < 1e-9, "semi-major axis round-trips", f"(a = {a:.6f})")
    check(abs(e - 0.45) < 1e-9, "eccentricity round-trips", f"(e = {e:.6f})")

    x, v, m = sc.to_arrays()
    check(float(np.abs((m[:, None] * v).sum(0)).max()) < 1e-18, "total momentum is zero")
    check(not E.warnings(sc), "the helper never builds a plunge orbit")

    # inclination must tilt the orbit out of the reference plane
    q = E.body_from_elements("q", "planet", 3e-6, a=1.0, e=0.0,
                             primary_mass=1.0, inclination_deg=30.0)
    check(abs(q.position[2]) < 1e-12 and abs(q.velocity[2]) > 1.0,
          "inclination tilts the velocity out of plane", f"(vz = {q.velocity[2]:.3f})")

    for bad in (-0.1, 1.0, 1.5):
        try:
            E.body_from_elements("x", "planet", 1e-6, a=1.0, e=bad, primary_mass=1.0)
            check(False, f"e = {bad} is rejected")
        except ValueError:
            check(True, f"e = {bad} is rejected")


def test_write_scene_roundtrip():
    print("test_write_scene_roundtrip")
    star = E.Body("star", "star", 1.0, (0, 0, 0), (0, 0, 0), radius=0.00465)
    p = E.body_from_elements("p", "planet", 3e-6, a=1.0, e=0.2, primary_mass=1.0,
                             provenance="hypothesised", uncertainty={"mass": 1e-6})
    E.primary_recoil(star, [p])
    sc = E.scene_from_bodies("roundtrip", [star, p], run={"tmax": 5})
    path = os.path.join(tempfile.mkdtemp(), "s.json")
    E.write_scene(sc, path)
    back = E.load_scene(path)
    check(back.name == "roundtrip", "name round-trips")
    check(len(back.bodies) == 2, "body count round-trips")
    check(back.bodies[1].provenance == "hypothesised", "provenance round-trips")
    check(back.bodies[1].uncertainty == {"mass": 1e-6}, "uncertainty round-trips")
    check(abs(back.bodies[1].position[0] - p.position[0]) < 1e-12, "position round-trips")


def test_template_scene():
    print("test_template_scene")
    scene = E.load_scene(os.path.join(CONFIGS, "template.json"))
    check(len(scene.bodies) == 4, "template has four bodies", f"({len(scene.bodies)})")
    check(not E.warnings(scene), "template has no pathological orbits")
    x, v, m = scene.to_arrays()
    check(float(np.abs((m[:, None] * v).sum(0)).max()) < 1e-15, "template momentum is zero")
    for i, b in enumerate(scene.bodies[1:], start=1):
        a, e = E.osculating_elements(scene, i)
        check(0 < a < 100 and 0 <= e < 0.95, f"{b.name} is a sane orbit",
              f"(a = {a:.2f}, e = {e:.2f})")


def main():
    print("usim entity and HDF5 tests\n")
    test_shipped_scenes()
    test_undiscovered_body()
    test_validation_catches_errors()
    test_cfg_bridge()
    test_hdf5_roundtrip()
    test_scene_sanity()
    test_scenes_integrate_cheaply()
    test_body_from_elements()
    test_write_scene_roundtrip()
    test_template_scene()
    print(f"\n{CHECKS} checks, {len(FAILURES)} failed")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
