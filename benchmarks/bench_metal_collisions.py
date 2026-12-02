"""Metal GPU collisional benchmark for FIRM3D tracing.

Traces fusion-birth ensembles with Monte Carlo Coulomb collisions on the
Metal CATAPULT backend, in single precision, and writes timings and
final-state moments to JSON, final states to a sibling .npz. Normally
launched by run_benchmark.py; by hand:

Usage
-----
python bench_metal_collisions.py upstream-boozer-collisional.yaml metal.json
"""

import sys
import time
from pathlib import Path

import numpy as np

import bench_collisions_common as bcc
import bench_common as bc
from firm3d.catapult.field import CatapultBoozerField
from firm3d.catapult.tracing import trace_particles_boozer_with_collisions_gpu

# markers and tracing time of the warm-up trace, which compiles the pipelines
WARMUP_PARTICLES = 8
WARMUP_TMAX_S = 1e-7


def main(config_path: Path, out_path: Path) -> None:
    """Run the GPU benchmark and write results.

    Parameters
    ----------
    config_path : Path
        Benchmark YAML config.
    out_path : Path
        JSON results file to write.
    """
    cfg = bc.load_config(config_path)
    species = bc.particle(cfg)
    res = int(cfg["interpolation"]["resolution"])
    tol = float(cfg["tracing"]["tol"])
    rng_seed = int(cfg["tracing"]["rng_seed"])
    backgrounds = bc.Backgrounds.from_config(cfg).thermal_backgrounds()

    results: dict = {"backend": "metal", "resolution": res, "tol": tol}
    t0 = time.time()
    bri, field = bc.build_field(cfg)
    results["field_build_s"] = time.time() - t0
    print(f"equilibrium build: {results['field_build_s']:.1f} s", flush=True)

    t0 = time.time()
    source = field if bc.gpu_table_from(cfg) == "interpolated_field" else bri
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
        return bc.sample_ensemble(field, n, cfg, species.velocity)

    pts, vp = sample(WARMUP_PARTICLES)
    trace(pts, vp, WARMUP_TMAX_S)

    final = bcc.run_workloads(cfg, trace, sample, results, verbose=True)
    bc.write_results(out_path, results, final)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
