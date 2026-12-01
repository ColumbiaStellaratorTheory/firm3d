"""CPU (MPI) scaling benchmark for FIRM3D tracing.

The CPU counterpart of bench_metal_gpu.py: traces the same fusion-birth
ensembles with the double-precision MPI tracer and writes timings and the
loss-fraction curve to JSON, final states to a sibling .npz (rank 0 only).
Normally launched by run_benchmark.py; by hand, one rank per physical core:

Usage
-----
mpiexec -n 10 python -m mpi4py bench_cpu_scaling.py alpha-loss-wistell-a.yaml cpu.json

(-m mpi4py turns an uncaught exception on any rank into MPI_Abort; without it
the surviving ranks deadlock in the next collective.)
"""

import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from mpi4py import MPI  # noqa: F401  (must precede firm3d modules)

import bench_common as bc
from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
)
from firm3d.field.tracing import (
    MaxToroidalFluxStoppingCriterion,
    trace_particles_boozer,
    trace_particles_boozer_perturbed,
)
from firm3d.trajectory_helpers import compute_loss_fraction
from firm3d.util.mpi import comm_world, verbose


def trace(
    field,
    points: np.ndarray,
    vpar: np.ndarray,
    tmax: float,
    tol: float,
    species: bc.Particle,
) -> list[np.ndarray]:
    """One CPU trace across the MPI ranks; returns per-particle rows."""
    res_tys, _ = trace_particles_boozer(
        field,
        points,
        vpar,
        tmax=tmax,
        mass=species.mass,
        charge=species.charge,
        Ekin=species.energy,
        comm=comm_world,
        abstol=tol,
        reltol=tol,
        stopping_criteria=[MaxToroidalFluxStoppingCriterion(1.0)],
        forget_exact_path=True,
    )
    return res_tys


Tracer = Callable[[np.ndarray, np.ndarray, float], list[np.ndarray]]


def make_tracer(
    cfg: dict,
    bri: BoozerRadialInterpolant,
    field: InterpolatedBoozerField,
    species: bc.Particle,
    tol: float,
) -> Tracer:
    """The benchmark's CPU trace, (points, vpar, tmax) -> per-particle rows.

    With waves (a config's perturbation), the perturbed tracer in the
    equations of the equilibrium's type, from each particle's magnetic
    moment at its start; otherwise the equilibrium tracer.
    """
    waves = bc.build_waves(cfg, field)
    if waves is None:
        return lambda points, vpar, tmax: trace(field, points, vpar, tmax, tol, species)
    mode = bc.perturbed_mode(bri.field_type)

    def trace_waves(points: np.ndarray, vpar: np.ndarray, tmax: float) -> list:
        mus = bc.magnetic_moments(field, points, vpar, species.velocity)
        res_tys, _ = trace_particles_boozer_perturbed(
            waves,
            points,
            vpar,
            mus,
            tmax=tmax,
            mass=species.mass,
            charge=species.charge,
            Ekin=species.energy,
            comm=comm_world,
            abstol=tol,
            reltol=tol,
            stopping_criteria=[MaxToroidalFluxStoppingCriterion(1.0)],
            mode=mode,
            forget_exact_path=True,
        )
        # The perturbed integrator carries time as a fifth state, which it
        # appends as a sixth column; keep (t, s, theta, zeta, vpar).
        return [ty[:, :5] for ty in res_tys]

    return trace_waves


def main(config_path: Path, out_path: Path) -> None:
    """Run the CPU benchmark and write results from rank 0.

    Parameters
    ----------
    config_path : Path
        Benchmark YAML config.
    out_path : Path
        JSON results file to write.
    """
    cfg = bc.load_config(config_path)
    species = bc.particle(cfg)
    tol = float(cfg["tracing"]["tol"])
    tmax = float(cfg["tracing"]["tmax_s"])

    results: dict = {
        "backend": "cpu",
        "ranks": comm_world.size if comm_world is not None else 1,
        "resolution": int(cfg["interpolation"]["resolution"]),
        "tol": tol,
    }

    t0 = time.time()
    bri, field = bc.build_field(cfg, comm=comm_world)
    results["field_build_s"] = time.time() - t0
    if verbose:
        print(f"equilibrium build: {results['field_build_s']:.1f} s", flush=True)
    tracer = make_tracer(cfg, bri, field, species, tol)

    scaling = []
    for n in cfg["scaling_nparticles"]:
        points, vpar = bc.sample_ensemble(
            field, int(n), cfg, species.velocity, comm=comm_world
        )
        t0 = time.time()
        res_tys = tracer(points, vpar, tmax)
        wall = time.time() - t0
        bc.snap_survivor_times_inplace(res_tys, tmax)
        n_lost = bc.n_lost(res_tys, tmax)
        scaling.append(
            {"nparticles": int(n), "tmax_s": tmax, "wall_s": wall, "n_lost": n_lost}
        )
        if verbose:
            print(f"n={n}: {wall:.2f} s wall, {n_lost} lost", flush=True)
    results["scaling"] = scaling

    val = cfg["validation"]
    n_val = int(val["nparticles"])
    tmax_val = float(val["tmax_s"])
    points, vpar = bc.sample_ensemble(
        field, n_val, cfg, species.velocity, comm=comm_world
    )
    t0 = time.time()
    res_tys = tracer(points, vpar, tmax_val)
    wall = time.time() - t0
    bc.snap_survivor_times_inplace(res_tys, tmax_val)
    times, loss_frac = compute_loss_fraction(
        res_tys, tmin=float(val["tmin_s"]), tmax=tmax_val
    )
    final = np.array([ty[-1, :] for ty in res_tys])
    results["validation"] = {
        "nparticles": n_val,
        "tmax_s": tmax_val,
        "wall_s": wall,
        "n_lost": bc.n_lost(res_tys, tmax_val),
        "loss_times_s": times.tolist(),
        "loss_fraction": loss_frac.tolist(),
    }
    if verbose:
        print(
            f"validation n={n_val}, tmax={tmax_val:g}: {wall:.2f} s wall, "
            f"final loss fraction {loss_frac[-1]:.4f}",
            flush=True,
        )
        bc.write_results(out_path, results, final)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
