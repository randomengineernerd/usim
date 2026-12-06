"""usim HDF5 snapshots.

The reproducibility record. Every file carries its own units and the code
version that wrote it, so a snapshot read in two years still means the same
thing. Layout is flat and explicit rather than clever:

    /                    attrs: usim_version, time, G, softening,
                                length_unit, mass_unit, time_unit, scene
    /positions           (N, 3) float64   AU
    /velocities          (N, 3) float64   AU/yr
    /masses              (N,)   float64   Msun
    /radii               (N,)   float64   AU
    /class_ids           (N,)   int32     index into entities.BODY_CLASSES
    /names               (N,)   variable-length UTF-8

Requires h5py. The C++ side writes the binary format in include/usim/snapshot.hpp;
`read_binary` here converts one, so analysis never needs the C++ build.
"""

from __future__ import annotations

import numpy as np

from .oracle import G, read_snapshot as read_binary_snapshot

USIM_VERSION = 1


def _h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "h5py is required for HDF5 snapshots: pip install h5py"
        ) from exc
    return h5py


def write_snapshot(path, *, time, positions, velocities, masses,
                   radii=None, class_ids=None, names=None,
                   scene="", softening=0.0, hdf5=True):
    """Write one snapshot. Set hdf5=False to write the compact binary format."""
    positions = np.asarray(positions, dtype=float)
    velocities = np.asarray(velocities, dtype=float)
    masses = np.asarray(masses, dtype=float)
    n = len(masses)
    if positions.shape != (n, 3) or velocities.shape != (n, 3):
        raise ValueError("positions and velocities must both be (N, 3)")

    radii = np.zeros(n) if radii is None else np.asarray(radii, dtype=float)
    class_ids = (np.zeros(n, dtype=np.int32) if class_ids is None
                 else np.asarray(class_ids, dtype=np.int32))
    names = [f"body{i}" for i in range(n)] if names is None else list(names)

    if not hdf5:
        return _write_binary(path, time, positions, velocities, masses,
                             radii, class_ids, names, softening)

    h5py = _h5py()
    with h5py.File(path, "w") as f:
        f.attrs["usim_version"] = USIM_VERSION
        f.attrs["time"] = float(time)
        f.attrs["G"] = G
        f.attrs["softening"] = float(softening)
        f.attrs["length_unit"] = "AU"
        f.attrs["mass_unit"] = "Msun"
        f.attrs["time_unit"] = "yr"
        f.attrs["scene"] = scene
        f.create_dataset("positions", data=positions)
        f.create_dataset("velocities", data=velocities)
        f.create_dataset("masses", data=masses)
        f.create_dataset("radii", data=radii)
        f.create_dataset("class_ids", data=class_ids)
        f.create_dataset("names", data=np.array(names, dtype=object),
                         dtype=h5py.string_dtype(encoding="utf-8"))


def read_hdf5_snapshot(path) -> dict:
    """Read an HDF5 snapshot back into plain arrays."""
    h5py = _h5py()
    with h5py.File(path, "r") as f:
        if int(f.attrs.get("usim_version", -1)) != USIM_VERSION:
            raise ValueError(f"{path}: unsupported usim_version")
        return {
            "time": float(f.attrs["time"]),
            "G": float(f.attrs["G"]),
            "softening": float(f.attrs["softening"]),
            "positions": f["positions"][:],
            "velocities": f["velocities"][:],
            "masses": f["masses"][:],
            "radii": f["radii"][:],
            "class_ids": f["class_ids"][:],
            "names": [s.decode() if isinstance(s, bytes) else str(s)
                      for s in f["names"][:]],
            "scene": f.attrs.get("scene", ""),
        }


def _write_binary(path, time, positions, velocities, masses, radii, class_ids,
                  names, softening):
    """The compact binary format the C++ writer produces. Kept for parity."""
    import struct

    n = len(masses)
    with open(path, "wb") as fh:
        fh.write(b"USIMSNP1")
        fh.write(struct.pack("<ii", 1, n))
        fh.write(struct.pack("<6d", time, G, softening, 1.0, 1.0, 1.0))
        for i in range(n):
            fh.write(struct.pack("<ddi", masses[i], radii[i], int(class_ids[i])))
        fh.write(np.asarray(positions, dtype="<f8").tobytes())
        fh.write(np.asarray(velocities, dtype="<f8").tobytes())
        for nm in names:
            raw = nm.encode()
            fh.write(struct.pack("<I", len(raw)))
            fh.write(raw)


def convert_binary_to_hdf5(binary_path, hdf5_path, scene=""):
    """Convert a snapshot written by the C++ simulator into HDF5."""
    snap = read_binary_snapshot(binary_path)
    write_snapshot(
        hdf5_path,
        time=snap.time,
        positions=snap.x,
        velocities=snap.v,
        masses=snap.mass,
        radii=snap.radius,
        class_ids=snap.cls,
        names=snap.names,
        scene=scene,
    )
