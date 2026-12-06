"""Metal GPU scaling benchmark for FIRM3D tracing.

Traces fusion-birth ensembles of increasing size with the Metal CATAPULT
backend in single precision, then the validation ensemble, and writes
timings and the loss-fraction curve to JSON, final states to a sibling .npz.
Normally launched by run_benchmark.py; by hand, from benchmarks/:

Usage
-----
python -m tooling.legs.metal_loss \
    suite/alpha-loss-wistell-a/config.yaml metal.json
"""

import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from tooling import common as bc
from tooling import config
from firm3d.catapult.field import CatapultBoozerField, CatapultPerturbedBoozerField
from firm3d.catapult.tracing import (
    trace_particles_boozer_gpu,
    trace_particles_boozer_perturbed_gpu,
)
from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
)


def trace(
    cfield: CatapultBoozerField,
    points: np.ndarray,
    vpar: np.ndarray,
    tmax: float,
    tol: float,
    species: bc.Particle,
    save: dict,
) -> list[np.ndarray]:
    """One Metal trace; returns the per-particle trajectory rows.

    save: the trajectory-saving arguments (tooling.common.save_options).
    """
    res_tys, _ = trace_particles_boozer_gpu(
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
    return res_tys


Tracer = Callable[[np.ndarray, np.ndarray, float], list[np.ndarray]]


def make_tracer(
    cfg: dict,
    bri: BoozerRadialInterpolant,
    field: InterpolatedBoozerField,
    species: bc.Particle,
    tol: float,
) -> Tracer:
    """Tabulate the field and return the Metal trace, (points, vpar, tmax) -> rows.

    With waves (a config's perturbation), their equilibrium (the
    interpolated field) is tabulated with them and traced from each
    particle's magnetic moment at its start, as upstream's SAW examples do;
    otherwise the table comes from the config's gpu_table_from.
    """
    res = int(cfg["interpolation"]["resolution"])
    waves = bc.build_waves(cfg, field)
    if waves is None:
        source = bc.gpu_table_source(cfg, bri, field)
        cfield = CatapultBoozerField(source, res, res, res, precision="single")
        save = bc.save_options(cfg)
        return lambda points, vpar, tmax: trace(
            cfield, points, vpar, tmax, tol, species, save
        )
    pfield = CatapultPerturbedBoozerField(waves, res, res, res, precision="single")

    def trace_waves(points: np.ndarray, vpar: np.ndarray, tmax: float) -> list:
        mus = bc.magnetic_moments(field, points, vpar, species.velocity)
        res_tys, _ = trace_particles_boozer_perturbed_gpu(
            pfield,
            points,
            vpar,
            mus,
            tmax=tmax,
            mass=species.mass,
            charge=species.charge,
            Ekin=species.energy,
            tol=tol,
        )
        return res_tys

    return trace_waves


def main(config_path: Path, out_path: Path) -> None:
    """Run the GPU benchmark and write results.

    Parameters
    ----------
    config_path : Path
        Benchmark YAML config.
    out_path : Path
        JSON results file to write.
    """
    cfg = config.load(config_path).raw  # a misspelt key fails here
    species = bc.particle(cfg)
    res = int(cfg["interpolation"]["resolution"])
    tol = bc.tracing_tol(cfg, "metal")
    seed = int(cfg["seed"])

    results: dict = {"backend": "metal", "resolution": res, "tol": tol}

    t0 = time.time()
    bri, field = bc.build_field(cfg)
    results["field_build_s"] = time.time() - t0
    print(f"equilibrium build: {results['field_build_s']:.1f} s", flush=True)

    t0 = time.time()
    tracer = make_tracer(cfg, bri, field, species, tol)
    results["table_build_s"] = time.time() - t0
    print(f"CATAPULT table build: {results['table_build_s']:.1f} s", flush=True)

    # warm up: first use compiles the Metal pipelines (any markers will do)
    pts, vp = bc.sample_particles(field, bc.WARMUP_PARTICLES, seed, species.velocity)
    tracer(pts, vp, bc.WARMUP_TMAX_S)

    final = bc.run_loss_workloads(
        cfg,
        tracer,
        lambda n: bc.sample_ensemble(field, n, cfg, species.velocity),
        results["backend"],
        results,
        verbose=True,
    )
    bc.write_results(out_path, results, final)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
