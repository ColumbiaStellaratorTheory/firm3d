"""Write ASCOT5's input and read its output, run with a5py's own Python.

ASCOT5's Python front end, a5py, lives in an environment of its own outside
the repository's (the study's README gives it), which has none of the
repository's packages. So this script uses numpy, json and a5py only, and
the repository's side (tooling/outside/run.py) talks to it through plain
files: a JSON spec and .npz arrays. a5py is imported at run time, so the
repository's type checker and CI never need it.

Usage, with a5py's Python
-------------------------
python ascot_driver.py inputs SPEC.json ASCOT.h5
python ascot_driver.py evaluate ASCOT.h5 MARKERS.npz OUT.npz
python ascot_driver.py results ASCOT.h5 OUT.npz

``inputs`` builds the field (a5py's ``vmec_sts`` from the spec's wout
file), the guiding-centre markers, the options and dummy inputs where
ASCOT5 needs one but the run uses none, in a new file. ``evaluate``
evaluates |B| and rho at the markers' starts with libascot, as a
simulation would. ``results`` exports each marker's end state.
"""

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# inputs ASCOT5 requires although this run uses none of them (dummies)
DUMMY_INPUTS = (
    "E_TC",
    "plasma_1D",
    "N0_1D",
    "wall_2D",
    "Boozer",
    "MHD_STAT",
    "asigma_loc",
)
END_QUANTITIES = (
    "ids",
    "endcond",
    "mileage",
    "time",
    "rho",
    "r",
    "phi",
    "z",
    "pitch",
    "ekin",
)


def main(argv: list[str]) -> None:
    """Dispatch the command line (see the module docstring)."""
    if argv[:1] == ["inputs"] and len(argv) == 3:
        write_inputs(json.loads(Path(argv[1]).read_text()), Path(argv[2]))
    elif argv[:1] == ["evaluate"] and len(argv) == 4:
        evaluate(Path(argv[1]), Path(argv[2]), Path(argv[3]))
    elif argv[:1] == ["results"] and len(argv) == 3:
        export_results(Path(argv[1]), Path(argv[2]))
    else:
        sys.exit(__doc__)


def write_inputs(spec: dict[str, Any], h5: Path) -> None:
    """Create ASCOT5's input file from a spec written by tooling.outside.run.

    spec keys: ``wout`` (path), ``field`` (vmec_sts keyword arguments),
    ``markers`` (an .npz of the gc marker arrays, in a5py's units),
    ``options`` (option name to value, over a5py's defaults).
    """
    a5py = importlib.import_module("a5py")
    options_module = importlib.import_module("a5py.ascot5io.options")
    a5 = a5py.Ascot(str(h5), create=True)
    a5.data.create_input("vmec_sts", ncfile=spec["wout"], desc="FIELD", **spec["field"])
    with np.load(spec["markers"]) as f:
        markers = {k: f[k] for k in f.files}
    a5.data.create_input("gc", n=len(markers["ids"]), desc="MARKERS", **markers)
    options = options_module.Opt.get_default()
    unknown = set(spec["options"]) - set(options)
    if unknown:
        raise KeyError(f"unknown ASCOT5 options {sorted(unknown)}")
    options.update(spec["options"])
    a5.data.create_input("opt", desc="OPTIONS", **options)
    for name in DUMMY_INPUTS:
        a5.data.create_input(name, desc="DUMMY")
    print(f"wrote {h5}: field, {len(markers['ids'])} markers, options, dummies")


def evaluate(h5: Path, markers_npz: Path, out: Path) -> None:
    """|B| [T] and rho of the active field at the markers' starts."""
    a5py = importlib.import_module("a5py")
    unyt = importlib.import_module("unyt")
    a5 = a5py.Ascot(str(h5))
    with np.load(markers_npz) as f:
        r, phi, z = f["r"], f["phi"], f["z"]
    a5.input_init(bfield=True)
    bnorm, rho = a5.input_eval(
        r * unyt.m, phi * unyt.deg, z * unyt.m, 0 * unyt.s, "bnorm", "rho"
    )
    a5.input_free()
    np.savez_compressed(out, bnorm=np.asarray(bnorm), rho=np.asarray(rho))
    print(f"evaluated |B| and rho at {len(r)} starts into {out}")


def export_results(h5: Path, out: Path) -> None:
    """Each marker's end state, by marker id, with its error message if any."""
    a5py = importlib.import_module("a5py")
    a5 = a5py.Ascot(str(h5))
    run = a5.data.active
    # a5py returns unyt arrays: their values are in s, m, deg and eV
    ids, endcond, mileage, t, rho, r, phi, z, pitch, ekin = (
        np.asarray(v) for v in run.getstate(*END_QUANTITIES, state="end")
    )
    np.savez_compressed(
        out,
        ids=ids,
        endcond=endcond,
        mileage=mileage,
        time=t,
        rho=rho,
        r=r,
        phi=phi,
        z=z,
        pitch=pitch,
        ekin=ekin,
        errormsg=np.asarray(run.getstate("errormsg", state="end")),
    )
    print(f"exported {len(ids)} end states into {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
