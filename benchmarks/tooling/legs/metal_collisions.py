"""Metal GPU collisional benchmark for FIRM3D tracing.

Traces fusion-birth ensembles with Monte Carlo Coulomb collisions on the
Metal CATAPULT backend, in single precision, and writes timings and
final-state moments to JSON, final states to a sibling .npz. Normally
launched by run_benchmark.py; by hand:

Usage
-----
python -m tooling.legs.metal_collisions \
    suite/upstream-boozer-collisional/config.yaml metal.json
"""

import sys
import time
from pathlib import Path

import numpy as np

from tooling import collisions as bcc
from tooling import common as bc
from tooling import config
from firm3d.catapult.field import CatapultBoozerField
from firm3d.catapult.tracing import trace_particles_boozer_with_collisions_gpu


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
    res = int(cfg["interpolation"]["resolution"])
    tol = bc.tracing_tol(cfg, "metal")
    rng_seed = int(cfg["tracing"]["rng_seed"])
    backgrounds = bc.Backgrounds.from_config(cfg).thermal_backgrounds()

    results: dict = {"backend": "metal", "resolution": res, "tol": tol}
    t0 = time.time()
    bri, field = bc.build_field(typed)
    results["field_build_s"] = time.time() - t0
    print(f"equilibrium build: {results['field_build_s']:.1f} s", flush=True)

    t0 = time.time()
    source = bc.gpu_table_source(typed, bri, field)
    cfield = CatapultBoozerField(source, res, res, res, precision="single")
    results["table_build_s"] = time.time() - t0
    print(f"CATAPULT table build: {results['table_build_s']:.1f} s", flush=True)

    def trace(points: np.ndarray, vpar: np.ndarray, tmax: float) -> np.ndarray:
        out = trace_particles_boozer_with_collisions_gpu(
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
        # (t, s, theta, zeta, vpar, v, dt): drop the final step size
        return np.asarray(out[:, :6], dtype=np.float64)

    def sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        return bc.sample_ensemble(field, n, typed, species.velocity)

    pts, vp = sample(bc.WARMUP_PARTICLES)
    trace(pts, vp, bc.WARMUP_TMAX_S)

    final = bcc.run_workloads(
        typed, trace, sample, results["backend"], results, verbose=True
    )
    bc.write_results(out_path, results, final)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
