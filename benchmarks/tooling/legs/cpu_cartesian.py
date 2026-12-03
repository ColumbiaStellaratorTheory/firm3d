"""CPU (MPI) Cartesian benchmark: simsopt's guiding-centre tracer in a coil field.

The CPU counterpart of tooling/legs/metal_cartesian.py, on the workload of upstream
firm3d's examples/gpu_cartesian_tracing (tooling/cartesian.py): traces
the same ensembles with simsopt's double-precision tracer, which upstream's
CPU Cartesian tests compare its GPU kernels with, and writes timings and the
loss-fraction curve to JSON, final states (t, x, y, z, vpar) to a sibling
.npz (rank 0 only). Normally launched by run_benchmark.py; by hand, from benchmarks/:

Usage
-----
mpiexec -n 10 python -m mpi4py -m tooling.legs.cpu_cartesian \
    suite/upstream-cartesian/config.yaml cpu.json
"""

import sys
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI  # noqa: F401  (must precede firm3d modules)

from tooling import cartesian as cart
from tooling import common as bc
from firm3d.util.mpi import comm_world, verbose


def main(config_path: Path, out_path: Path) -> None:
    """Run the CPU benchmark and write results from rank 0.

    Parameters
    ----------
    config_path : Path
        Benchmark YAML config.
    out_path : Path
        JSON results file to write.
    """
    from simsopt.field import LevelsetStoppingCriterion, trace_particles

    cfg = bc.load_config(config_path)
    species = bc.particle(cfg)
    tol = bc.tracing_tol(cfg, "cpu")
    seed = int(cfg["seed"])
    save = bc.save_options(cfg)

    results: dict = {
        "backend": "cpu",
        "ranks": comm_world.size if comm_world is not None else 1,
        "resolution": int(cfg["interpolation"]["resolution"]),
        "tol": tol,
    }
    t0 = time.time()
    field, classifier, launch = cart.build_field(cfg)
    results["field_build_s"] = time.time() - t0
    if verbose:
        print(f"coil field build: {results['field_build_s']:.1f} s", flush=True)

    def trace(points: np.ndarray, vpar: np.ndarray, tmax: float) -> list[np.ndarray]:
        res_tys, _ = trace_particles(
            field,
            points,
            vpar,
            tmax=tmax,
            mass=species.mass,
            charge=species.charge,
            Ekin=species.energy,
            tol=tol,
            comm=comm_world,
            stopping_criteria=[LevelsetStoppingCriterion(classifier.dist)],
            mode="gc_vac",
            # simsopt saves every accepted step: it takes no dt_save
            forget_exact_path=save["forget_exact_path"],
        )
        return res_tys  # rows (t, x, y, z, vpar)

    final = bc.run_loss_workloads(
        cfg,
        trace,
        lambda n: cart.sample(launch, n, seed, species.velocity),
        results,
        verbose,
    )
    if verbose:
        bc.write_results(out_path, results, final)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
