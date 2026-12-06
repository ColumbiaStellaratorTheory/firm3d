"""CPU (MPI) collisional benchmark in Cartesian coordinates.

The CPU leg of the workload of upstream firm3d's
examples/gpu_cartesian_collisional_tracing: the alphas the Metal leg traces
(tooling/legs/metal_cartesian_collisions.py), fusion-birth alphas sampled in
Boozer coordinates of the ATEN equilibrium and mapped to Cartesian ones,
traced with collisions in the ATEN coil field by firm3d's double-precision
Cartesian collisional tracer (firm3d.field.cartesian_collisions): simsopt's
guiding-centre tracer, ported (the CPU legs of the collisionless Cartesian
benchmarks run it without collisions), with the collision kick of the
Boozer CPU tracer after every accepted step, the profiles read at the same
flux label as the Metal leg's. Losses are as simsopt's: where the boundary
classifier's signed distance turns negative.
The final states are filed in the collisional layout (t, s, -, -, v_par, v),
s the flux label at the end point. Normally launched by run_benchmark.py; by
hand, from benchmarks/:

Usage
-----
mpiexec -n 10 python -m mpi4py -m tooling.legs.cpu_cartesian_collisions \
    suite/upstream-cartesian-collisional/config.yaml cpu.json
"""

import sys
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI  # noqa: F401  (must precede firm3d modules)

from tooling import cartesian as cart
from tooling import collisions as bcc
from tooling import common as bc
from tooling import config
from firm3d.field.cartesian_collisions import (
    cartesian_collision_field,
    classifier_stopping_criterion,
    trace_particles_cartesian_with_collisions,
)
from firm3d.field.coordinates import boozer_to_cylindrical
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
    rng_seed = int(cfg["tracing"]["rng_seed"])
    backgrounds = bc.Backgrounds.from_config(cfg).thermal_backgrounds()
    coils = cart.Coils.from_config(cfg)

    results: dict = {
        "backend": "cpu",
        "ranks": comm_world.size if comm_world is not None else 1,
        "resolution": int(cfg["interpolation"]["resolution"]),
        "tol": tol,
    }
    t0 = time.time()
    bri, bfield = bc.build_field(typed, comm=comm_world)  # births and flux label
    coil_field, classifier, launch = cart.build_field(typed)
    label = cart.flux_label(bfield, bri.nfp)
    field = cartesian_collision_field(
        coil_field, int(cfg["interpolation"]["degree"]), launch.nfp, True, label
    )
    stop = classifier_stopping_criterion(
        classifier, coils.classifier_h, coils.classifier_p
    )
    results["field_build_s"] = time.time() - t0
    if verbose:
        print(f"equilibrium and coil field build: {results['field_build_s']:.1f} s")

    def sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        stz, vpar = bc.sample_ensemble(
            bfield, n, typed, species.velocity, comm=comm_world
        )
        xyz = cart.cylindrical_to_cartesian(boozer_to_cylindrical(bfield, stz.copy()))
        return np.ascontiguousarray(xyz), vpar

    def trace(points: np.ndarray, vpar: np.ndarray, tmax: float) -> np.ndarray:
        res_tys, _ = trace_particles_cartesian_with_collisions(
            field,
            points,
            vpar,
            backgrounds,
            tmax=tmax,
            mass=species.mass,
            charge=species.charge,
            Ekin=species.energy,
            tol=tol,
            comm=comm_world,
            stopping_criteria=[stop],
            rng_seed=rng_seed,
        )
        # (t, x, y, z, vpar, v) at the end -> (t, s, -, -, vpar, v)
        end = np.array([ty[-1] for ty in res_tys])
        final = np.full((len(end), 6), np.nan)
        final[:, 0] = end[:, 0]
        final[:, 1] = label(cart.cartesian_to_cylindrical(end[:, 1:4]))
        final[:, 4:6] = end[:, 4:6]
        return final

    final = bcc.run_workloads(
        typed, trace, sample, results["backend"], results, verbose
    )
    if verbose:
        bc.write_results(out_path, results, final)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
