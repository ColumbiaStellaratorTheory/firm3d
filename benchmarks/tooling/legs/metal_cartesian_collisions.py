"""Metal GPU collisional benchmark in Cartesian coordinates.

The Metal leg of the workload of upstream firm3d's
examples/gpu_cartesian_collisional_tracing: fusion-birth alphas sampled in
Boozer coordinates of the ATEN equilibrium (as the Boozer collisional
benchmark samples them: the same alphas), mapped to Cartesian coordinates,
and traced with collisions in the ATEN coil field, the background profiles
read at the flux label tabulated beside it (tooling.cartesian.flux_label).
The final states are filed in the collisional layout (t, s, -, -, v_par, v),
s the flux label at the end point and the angle columns NaN, so that they
compare with the CPU leg's (tooling/legs/cpu_cartesian_collisions.py, the same
alphas in the same field) and with upstream's CUDA run. Normally launched by
run_benchmark.py; by hand:

Usage
-----
python -m tooling.legs.metal_cartesian_collisions \
    suite/upstream-cartesian-collisional/config.yaml metal.json
"""

import sys
import time
from pathlib import Path

import numpy as np

from tooling import cartesian as cart
from tooling import collisions as bcc
from tooling import common as bc
from tooling import config
from firm3d.catapult.field import CatapultCartesianField
from firm3d.catapult.tracing import trace_particles_cartesian_with_collisions_gpu
from firm3d.field.coordinates import boozer_to_cylindrical


def main(config_path: Path, out_path: Path) -> None:
    """Run the GPU benchmark and write results.

    Parameters
    ----------
    config_path : Path
        Benchmark YAML config.
    out_path : Path
        JSON results file to write.
    """
    typed = config.load(config_path)  # a misspelt key fails here
    cfg = typed.raw
    species = bc.particle(cfg)
    tol = bc.tracing_tol(cfg, "metal")
    rng_seed = int(cfg["tracing"]["rng_seed"])
    backgrounds = bc.Backgrounds.from_config(cfg).thermal_backgrounds()

    results: dict = {
        "backend": "metal",
        "resolution": int(cfg["interpolation"]["resolution"]),
        "tol": tol,
    }
    t0 = time.time()
    bri, bfield = bc.build_field(typed)  # the equilibrium: births and flux label
    coils, classifier, _ = cart.build_field(typed)
    results["field_build_s"] = time.time() - t0
    print(f"equilibrium and coil field build: {results['field_build_s']:.1f} s")

    t0 = time.time()
    label = cart.flux_label(bfield, bri.nfp)
    cfield = CatapultCartesianField(
        coils, classifier, precision="single", flux_label=label
    )
    results["table_build_s"] = time.time() - t0
    print(f"CATAPULT table build: {results['table_build_s']:.1f} s", flush=True)

    def sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        stz, vpar = bc.sample_ensemble(bfield, n, typed, species.velocity)
        xyz = cart.cylindrical_to_cartesian(boozer_to_cylindrical(bfield, stz.copy()))
        return np.ascontiguousarray(xyz), vpar

    def trace(points: np.ndarray, vpar: np.ndarray, tmax: float) -> np.ndarray:
        out = trace_particles_cartesian_with_collisions_gpu(
            cfield,
            points,
            vpar,
            backgrounds,
            tmax=tmax,
            mass=species.mass,
            charge=species.charge,
            Ekin=species.energy,
            tol=tol,
            rng_seed=rng_seed,
        )
        # (t, x, y, z, vpar, v, dt) -> (t, s, -, -, vpar, v)
        final = np.full((len(out), 6), np.nan)
        final[:, 0] = out[:, 0]
        final[:, 1] = label(cart.cartesian_to_cylindrical(out[:, 1:4]))
        final[:, 4:6] = out[:, 4:6]
        return final

    pts, vp = sample(bc.WARMUP_PARTICLES)
    trace(pts, vp, bc.WARMUP_TMAX_S)

    final = bcc.run_workloads(
        typed, trace, sample, results["backend"], results, verbose=True
    )
    bc.write_results(out_path, results, final)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
