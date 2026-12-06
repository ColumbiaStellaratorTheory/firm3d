"""Metal GPU Cartesian benchmark: the Metal Cartesian kernel in a coil field.

The Metal counterpart of tooling/legs/cpu_cartesian.py, on the workload of upstream
firm3d's examples/gpu_cartesian_tracing (tooling/cartesian.py): the coil
field and its plasma boundary's distance function tabulated in single
precision, the same ensembles traced, timings and the loss-fraction curve
written to JSON, final states (t, x, y, z, vpar) to a sibling .npz.
Normally launched by run_benchmark.py; by hand, from benchmarks/:

Usage
-----
python -m tooling.legs.metal_cartesian \
    suite/upstream-cartesian/config.yaml metal.json
"""

import sys
import time
from pathlib import Path

import numpy as np

from tooling import cartesian as cart
from tooling import common as bc
from tooling import config
from firm3d.catapult.field import CatapultCartesianField
from firm3d.catapult.tracing import trace_particles_cartesian_gpu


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
    seed = int(cfg["seed"])
    save = bc.save_options(typed)

    results: dict = {
        "backend": "metal",
        "resolution": int(cfg["interpolation"]["resolution"]),
        "tol": tol,
    }
    t0 = time.time()
    field, classifier, launch = cart.build_field(cfg)
    results["field_build_s"] = time.time() - t0
    print(f"coil field build: {results['field_build_s']:.1f} s", flush=True)

    t0 = time.time()
    cfield = CatapultCartesianField(field, classifier, precision="single")
    results["table_build_s"] = time.time() - t0
    print(f"CATAPULT table build: {results['table_build_s']:.1f} s", flush=True)

    def trace(points: np.ndarray, vpar: np.ndarray, tmax: float) -> list[np.ndarray]:
        res_tys, _ = trace_particles_cartesian_gpu(
            cfield,
            points,
            vpar,
            tmax=tmax,
            mass=species.mass,
            charge=species.charge,
            Ekin=species.energy,
            tol=tol,
            **save,
        )
        return res_tys  # rows (t, x, y, z, vpar)

    def sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        return cart.sample(launch, n, seed, species.velocity)

    # warm up: first use compiles the Metal pipelines (any markers will do)
    pts, vp = sample(bc.WARMUP_PARTICLES)
    trace(pts, vp, bc.WARMUP_TMAX_S)

    final = bc.run_loss_workloads(
        typed, trace, sample, results["backend"], results, verbose=True
    )
    bc.write_results(out_path, results, final)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
