"""Smoke-test an installed firm3d wheel, for .github/workflows/wheels.yml.

Run from outside the source tree, so that the installed wheel is what gets
imported: checks it is the Metal build, prints the Metal sources hash, checks
the extension and the libraries the wheel bundles load nothing from outside
the wheel and the system, and, where the machine has a Metal device, traces a
few particles in an analytic field on it.

Usage
-----
python .github/scripts/wheel_smoke.py
"""

import subprocess
import sys
from pathlib import Path

import firm3dpp
import numpy as np
from firm3d.catapult.field import CatapultBoozerField
from firm3d.catapult.tracing import trace_particles_boozer_gpu
from firm3d.field.boozermagneticfield import BoozerAnalytic
from firm3d.util.constants import (
    ALPHA_PARTICLE_CHARGE,
    ALPHA_PARTICLE_MASS,
    FUSION_ALPHA_PARTICLE_ENERGY,
)
from probe_metal import default_device

# where a wheel's libraries may load from: itself and macOS
ALLOWED_PREFIXES = ("@loader_path/", "@rpath/", "/System/", "/usr/lib/")
NPARTICLES = 32
TMAX_S = 1e-6  # tracing time [s]
TOL = 1e-8  # ODE tolerance, dimensionless
SEED = 0


def main() -> None:
    """Run the checks; exit non-zero on the first that fails."""
    backend = getattr(firm3dpp, "gpu_backend", None)
    if backend != "metal":
        sys.exit(f"built without Metal (gpu_backend = {backend!r})")
    print("firm3dpp:", firm3dpp.__file__)
    print("metal_sources_sha256:", firm3dpp.metal_sources_sha256)
    if outside := outside_references(Path(firm3dpp.__file__)):
        sys.exit("libraries loaded from outside the wheel:\n  " + "\n  ".join(outside))
    print("every library loads from the wheel or the system")
    device = default_device()
    if device is None:
        print("no Metal device here, so no trace")
        return
    final = trace_analytic()
    if not np.all(np.isfinite(final)) or np.any(final[:, 0] <= 0):
        sys.exit(f"the trace on {device['name']} gave bad final states:\n{final}")
    print(f"traced {NPARTICLES} particles on {device['name']}")


def outside_references(extension: Path) -> list[str]:
    """The libraries the extension or a bundled library loads from elsewhere.

    Parameters
    ----------
    extension : Path
        The installed firm3dpp extension; the wheel's bundled libraries are
        in the firm3d.dylibs directory beside it, where delocate puts them.

    Returns
    -------
    list[str]
        "binary: library" for each load command outside ALLOWED_PREFIXES.
    """
    binaries = [extension, *sorted((extension.parent / "firm3d.dylibs").glob("*"))]
    found = []
    for binary in binaries:
        listing = subprocess.run(
            ["otool", "-L", str(binary)], capture_output=True, text=True, check=True
        ).stdout.splitlines()[1:]
        names = [line.split()[0] for line in listing]
        if binary.suffix == ".dylib":
            names = names[1:]  # a library's first entry is its own install name
        found += [
            f"{binary.name}: {n}" for n in names if not n.startswith(ALLOWED_PREFIXES)
        ]
    return found


def trace_analytic() -> np.ndarray:
    """(NPARTICLES, 5) final (t, s, theta, zeta, vpar) of a short Metal trace.

    The field has uniform |B| (etabar = 0), which the table can hold at s = 0.
    """
    field = BoozerAnalytic(etabar=0.0, B0=1.0, N=0, G0=1.0, psi0=1.0, iota0=0.4)
    cfield = CatapultBoozerField(field, 8, 8, 8, precision="single")
    rng = np.random.default_rng(SEED)
    stz = np.column_stack(
        (
            rng.uniform(0.2, 0.6, NPARTICLES),
            rng.uniform(0, 2 * np.pi, NPARTICLES),
            rng.uniform(0, 2 * np.pi, NPARTICLES),
        )
    )
    speed = np.sqrt(2 * FUSION_ALPHA_PARTICLE_ENERGY / ALPHA_PARTICLE_MASS)
    res_tys, _ = trace_particles_boozer_gpu(
        cfield,
        stz,
        rng.uniform(-speed, speed, NPARTICLES),
        tmax=TMAX_S,
        mass=ALPHA_PARTICLE_MASS,
        charge=ALPHA_PARTICLE_CHARGE,
        Ekin=FUSION_ALPHA_PARTICLE_ENERGY,
        tol=TOL,
        forget_exact_path=True,
    )
    return np.array([ty[-1, :5] for ty in res_tys])


if __name__ == "__main__":
    main()
