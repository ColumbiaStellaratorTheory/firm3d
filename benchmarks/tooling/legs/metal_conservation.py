"""Metal GPU conservation benchmark for FIRM3D tracing.

The GPU counterpart of tooling/legs/cpu_conservation.py: traces the same markers in
the same exactly quasi-symmetric field with the Metal CATAPULT backend in
single precision, at every (resolution, tolerance) of the config, and
records each cell's tracing time and the per-marker drift of p_eta. The GPU
tables are built from the exact field, as in examples/gpu_boozer_tracing.
Normally launched by run_benchmark.py; by hand, from benchmarks/:

Usage
-----
python -m tooling.legs.metal_conservation \
    suite/conservation-qh/config.yaml metal.json
"""

import sys
import time
from pathlib import Path

import numpy as np

from tooling import common as bc
from tooling import conservation as cc
from tooling import machine as mach
from firm3d.catapult.field import CatapultBoozerField
from firm3d.catapult.tracing import trace_particles_boozer_gpu


def trace(
    cfield: CatapultBoozerField,
    points: np.ndarray,
    vpar: np.ndarray,
    tmax: float,
    dt_save: float,
    tol: float,
    species: bc.Particle,
) -> list[np.ndarray]:
    """One Metal trace, saving every dt_save."""
    res_tys, _ = trace_particles_boozer_gpu(
        cfield,
        points,
        vpar,
        tmax=tmax,
        mass=species.mass,
        charge=species.charge,
        Ekin=species.energy,
        tol=tol,
        dt_save=dt_save,
        forget_exact_path=False,
    )
    return res_tys


def main(config_path: Path, out_path: Path) -> None:
    """Run the GPU conservation benchmark and write results.

    Parameters
    ----------
    config_path : Path
        Benchmark YAML config.
    out_path : Path
        JSON results file to write.
    """
    cfg = bc.load_config(config_path)
    species = bc.particle(cfg)
    resolutions = [int(r) for r in cfg["resolutions"]]
    tols = [float(t) for t in cfg["tolerances"]]
    tmax = float(cfg["tracing"]["tmax_s"])
    dt_save = float(cfg["tracing"]["dt_save_s"])
    n = int(cfg["nparticles"])

    results: dict = {
        "backend": "metal",
        "nparticles": n,
        "tmax_s": tmax,
        "dt_save_s": dt_save,
    }
    t0 = time.time()
    spline = cc.build_spline_field(cfg)
    results["spline_build_s"] = time.time() - t0
    points, vpar = cc.sample_particles(spline, n, int(cfg["seed"]), species.velocity)

    cells = []
    drift = np.zeros((len(resolutions), len(tols), n))
    job = mach.job_pids()
    for i, res in enumerate(resolutions):
        t0 = time.time()
        cfield = CatapultBoozerField(spline, res, res, res, precision="single")
        build_s = time.time() - t0
        # warm up: first use compiles the Metal pipelines for this table
        w, t_w = bc.WARMUP_PARTICLES, bc.WARMUP_TMAX_S
        trace(cfield, points[:w], vpar[:w], t_w, t_w, tols[0], species)
        for j, tol in enumerate(tols):
            with mach.Stopwatch(job) as clock:
                res_tys = trace(cfield, points, vpar, tmax, dt_save, tol, species)
            cell = {"resolution": res, "tol": tol, "field_build_s": build_s}
            drift[i, j], record = cc.record_cell(
                spline, res_tys, cfg, {**cell, **clock.timing}
            )
            cells.append(record)
        del cfield
    results["cells"] = cells
    cc.write_results(
        out_path, results, drift, cc.initial_peta(spline, points, vpar, cfg)
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
