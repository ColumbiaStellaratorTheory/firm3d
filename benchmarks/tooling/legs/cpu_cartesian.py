"""CPU (MPI) Cartesian benchmark: firm3d's guiding-centre tracer in a coil field.

The CPU counterpart of tooling/legs/metal_cartesian.py, on the workload of
upstream firm3d's examples/gpu_cartesian_tracing (tooling/cartesian.py) and,
with a tracing.dt_save_s, of its trajectory examples: traces the same
ensembles with firm3d's double-precision Cartesian tracer
(firm3d.field.cartesian_collisions, without collisions): simsopt's
guiding-centre tracer, ported, about twice as fast as simsopt's own. Losses
are where the boundary classifier's signed distance turns negative, as in
simsopt; trajectories are saved every dt_save_s, as the Metal leg saves
them. Writes timings and the loss-fraction curve to JSON, final states
(t, x, y, z, vpar) to a sibling .npz (rank 0 only). Normally launched by
run_benchmark.py; by hand, from benchmarks/:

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
from tooling import config
from firm3d.field.cartesian_collisions import (
    cartesian_collision_field,
    classifier_stopping_criterion,
    trace_particles_cartesian_with_collisions,
)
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
    typed = config.load(config_path)  # a misspelt key fails here
    cfg = typed.raw
    species = bc.particle(cfg)
    tol = bc.tracing_tol(cfg, "cpu")
    seed = int(cfg["seed"])
    save = bc.save_options(typed)
    coils = cart.Coils.from_config(cfg)

    results: dict = {
        "backend": "cpu",
        "ranks": comm_world.size if comm_world is not None else 1,
        "resolution": int(cfg["interpolation"]["resolution"]),
        "tol": tol,
    }
    t0 = time.time()
    coil_field, classifier, launch = cart.build_field(cfg)
    field = cartesian_collision_field(
        coil_field, int(cfg["interpolation"]["degree"]), launch.nfp, True
    )
    stop = classifier_stopping_criterion(
        classifier, coils.classifier_h, coils.classifier_p
    )
    results["field_build_s"] = time.time() - t0
    if verbose:
        print(f"coil field build: {results['field_build_s']:.1f} s", flush=True)

    def trace(points: np.ndarray, vpar: np.ndarray, tmax: float) -> list[np.ndarray]:
        res_tys, _ = trace_particles_cartesian_with_collisions(
            field,
            points,
            vpar,
            [],
            tmax=tmax,
            mass=species.mass,
            charge=species.charge,
            Ekin=species.energy,
            tol=tol,
            comm=comm_world,
            stopping_criteria=[stop],
            dt_save=None if save["forget_exact_path"] else save["dt_save"],
        )
        return [ty[:, :5] for ty in res_tys]  # rows (t, x, y, z, vpar)

    final = bc.run_loss_workloads(
        typed,
        trace,
        lambda n: cart.sample(launch, n, seed, species.velocity),
        results["backend"],
        results,
        verbose,
    )
    if verbose:
        bc.write_results(out_path, results, final)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
