"""Run one trace of the loss-convergence study, or list the commands of all.

Each run is its own process, so that the machine lock serialises them one
at a time: a Metal run as a plain process, a CPU run under mpiexec on its
configured ranks. From benchmarks/:

Usage
-----
python -m tooling.convergence.run plan studies/loss-convergence/config.yaml OUT
python -m tooling.convergence.run metal studies/loss-convergence/config.yaml \
    OUT CASE RUN
mpiexec -n R python -m mpi4py -m tooling.convergence.run cpu \
    studies/loss-convergence/config.yaml OUT CASE RUN

``plan`` prints one command line per run that OUT does not hold yet, in the
config's order. A run writes OUT/CASE/RUN.json (its resolved config, git
commit and dirty flag, machine, timings, losses, and for a Metal run its
table's field error) and OUT/CASE/RUN_final_states.npz.
"""

import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from tooling import common as bc
from tooling import config
from tooling import fingerprints as fp
from tooling import machine as mach
from tooling.convergence import study as st

STUDY_DIR = bc.BENCH_DIR / "studies" / "loss-convergence"


def main(argv: list[str]) -> None:
    """Dispatch the command line (see the module docstring).

    Raises
    ------
    SystemExit
        On an unknown command or the wrong number of arguments.
    """
    if len(argv) == 3 and argv[0] == "plan":
        print("\n".join(plan(Path(argv[1]), Path(argv[2]))))
        return
    if len(argv) != 5 or argv[0] not in st.BACKENDS:
        sys.exit(__doc__)
    backend, config_path, out_dir, case_name, run_name = argv
    cfg = bc.load_config(Path(config_path))
    case = st.Study.from_config(cfg).cases[case_name]
    spec = case.runs[run_name]
    if spec.backend != backend:
        sys.exit(f"run {run_name} is a {spec.backend} run, not {backend}")
    if backend == "metal":
        run_metal(cfg, case, spec, Path(out_dir))
    else:
        run_cpu(cfg, case, spec, Path(out_dir))


def plan(config_path: Path, out_dir: Path) -> list[str]:
    """Command lines of the runs out_dir does not hold yet, from benchmarks/."""
    study = st.Study.from_config(bc.load_config(config_path))
    python = shlex.quote(sys.executable)
    lines = []
    for case in study.cases.values():
        for spec in case.runs.values():
            if result_path(out_dir, case.name, spec.name).exists():
                continue
            args = f"{config_path} {out_dir} {case.name} {spec.name}"
            if spec.backend == "metal":
                lines.append(f"{python} -m tooling.convergence.run metal {args}")
            else:
                lines.append(
                    f"mpiexec -n {spec.ranks} {python} -m mpi4py "
                    f"-m tooling.convergence.run cpu {args}"
                )
    return lines


def result_path(out_dir: Path, case: str, run: str) -> Path:
    """Where a run's JSON is written."""
    return out_dir / case / f"{run}.json"


def run_metal(
    cfg: dict[str, Any], case: st.Case, spec: st.RunSpec, out_dir: Path
) -> None:
    """Trace a case's markers on the Metal GPU and file the run."""
    from firm3d.catapult.field import CatapultBoozerField
    from tooling.legs import metal_loss

    base = config.load(bc.config_path(case.benchmark))
    species = base.particle
    record = provenance(cfg, case, spec, base)

    t0 = time.time()
    bri, sampling_field = bc.build_field(base)
    if spec.table_from == "radial_interpolant":
        source: Any = bri
    elif spec.resolution == base.resolution():
        source = sampling_field
    else:  # the CPU's interpolant at the run's resolution
        source = bc.build_field(run_config(spec, base))[1]
    cfield = CatapultBoozerField(
        source, spec.resolution, spec.resolution, spec.resolution, precision="single"
    )
    record["table_build_s"] = time.time() - t0
    print(f"{spec.name}: table built in {record['table_build_s']:.1f} s", flush=True)
    record["field_error"] = field_error(cfg, cfield, bri, sampling_field, spec, base)

    def tracer(points: np.ndarray, vpar: np.ndarray, tmax: float) -> list[np.ndarray]:
        return metal_loss.trace(
            cfield, points, vpar, tmax, spec.tol, species, bc.save_options(base)
        )

    warm_points, warm_vpar = bc.sample_particles(
        sampling_field, bc.WARMUP_PARTICLES, base.seed, species.velocity
    )
    tracer(warm_points, warm_vpar, bc.WARMUP_TMAX_S)  # compiles the pipelines
    points, vpar = bc.sample_ensemble(
        sampling_field, case.nparticles, base, species.velocity
    )
    final = trace_and_record(tracer, points, vpar, case, spec, record)
    write_run(out_dir, case, spec, record, final)


def run_cpu(
    cfg: dict[str, Any], case: st.Case, spec: st.RunSpec, out_dir: Path
) -> None:
    """Trace a case's markers with the MPI CPU tracer and file the run (rank 0)."""
    # tooling.common has imported mpi4py, through firm3d.util.mpi
    from firm3d.util.mpi import comm_world, verbose
    from tooling.legs import cpu_loss

    base = config.load(bc.config_path(case.benchmark))
    species = base.particle
    record = provenance(cfg, case, spec, base) if verbose else {}
    ranks = comm_world.size if comm_world is not None else 1
    if ranks != spec.ranks:
        sys.exit(f"run {spec.name} is configured for {spec.ranks} ranks, got {ranks}")

    t0 = time.time()
    bri, sampling_field = bc.build_field(base, comm=comm_world)
    if spec.resolution == base.resolution():
        traced = sampling_field
    else:
        traced = bc.build_field(run_config(spec, base), comm=comm_world)[1]
    record["field_build_s"] = time.time() - t0

    def tracer(points: np.ndarray, vpar: np.ndarray, tmax: float) -> list[np.ndarray]:
        return cpu_loss.trace(
            traced, points, vpar, tmax, spec.tol, species, bc.save_options(base)
        )

    points, vpar = bc.sample_ensemble(
        sampling_field, case.nparticles, base, species.velocity, comm=comm_world
    )
    final = trace_and_record(tracer, points, vpar, case, spec, record, verbose)
    if verbose:
        write_run(out_dir, case, spec, record, final)


def run_config(
    spec: st.RunSpec, base: config.BenchmarkConfig
) -> config.BenchmarkConfig:
    """The base benchmark's config with the run's field and tolerance, checked."""
    return config.parse(spec.benchmark_config(base.raw))


def write_run(
    out_dir: Path,
    case: st.Case,
    spec: st.RunSpec,
    record: dict[str, Any],
    final: np.ndarray,
) -> None:
    """File a run's record and final states in its case's folder."""
    path = result_path(out_dir, case.name, spec.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    bc.write_results(path, record, final)


def trace_and_record(
    tracer: bc.LossTracer,
    points: np.ndarray,
    vpar: np.ndarray,
    case: st.Case,
    spec: st.RunSpec,
    record: dict[str, Any],
    verbose: bool = True,
) -> np.ndarray:
    """Trace the markers (nudged as the run says) once, timed, and add the
    markers' digest, the wall time and the losses to record.

    Returns
    -------
    np.ndarray
        (nparticles, 5) float64 final (t, s, theta, zeta, vpar), survivors'
        times snapped onto tmax.
    """
    record["ensemble_sha256"] = st.ensemble_digest(points, vpar)
    start = st.nudged(points, spec.nudge_s_rel)
    with mach.Stopwatch(bc.stopwatch_job(verbose)) as clock:
        res_tys = tracer(start, vpar.copy(), case.tmax_s)
    bc.snap_survivor_times_inplace(res_tys, case.tmax_s)
    record["trace"] = clock.timing
    record["n_lost"] = bc.n_lost(res_tys, case.tmax_s)
    if verbose:
        print(
            f"{case.name}/{spec.name}: {record['n_lost']} of {case.nparticles} "
            f"lost, {clock.wall_s:.1f} s",
            flush=True,
        )
    return np.array([ty[-1, :] for ty in res_tys])


def field_error(
    cfg: dict[str, Any],
    cfield: Any,
    bri: Any,
    sampling_field: Any,
    spec: st.RunSpec,
    base: config.BenchmarkConfig,
) -> dict[str, Any]:
    """The GPU table's error at the study's points, evaluated by the Metal
    kernel's own interpolation in float32: against the radial interpolant,
    and, at the base benchmark's resolution, against the CPU's interpolant.

    Columns: |B|, d|B|/ds, d|B|/dtheta, d|B|/dzeta, G, iota.
    """
    import firm3dpp

    points = st.Study.from_config(cfg).field_error.points()
    n = points.shape[0]
    # the binding converts (s, theta) to pseudo-Cartesian in place: pass a copy
    table = firm3dpp.test_gpu_interpolation(
        cfield.quad_info,
        cfield.srange,
        cfield.trange,
        cfield.zrange,
        np.ascontiguousarray(points, dtype=np.float32),
        "boozer_vacuum",
        n,
    )
    table = np.asarray(table, dtype=np.float64).reshape(n, -1)
    errors: dict[str, Any] = {
        "vs_radial_interpolant": st.column_errors(table, evaluate(bri, points))
    }
    if spec.resolution == base.resolution():
        errors["vs_cpu_interpolant"] = st.column_errors(
            table, evaluate(sampling_field, points)
        )
    return errors


def evaluate(field: Any, points: np.ndarray) -> np.ndarray:
    """(npoints, 6) |B|, its (s, theta, zeta) derivatives, G and iota."""
    field.set_points(np.ascontiguousarray(points))
    return np.hstack((field.modB(), field.modB_derivs(), field.G(), field.iota()))


def provenance(
    cfg: dict[str, Any],
    case: st.Case,
    spec: st.RunSpec,
    base: config.BenchmarkConfig,
) -> dict[str, Any]:
    """What a run records about what it computed and with which code."""
    import firm3dpp

    extension = firm3dpp.__file__
    if extension is None:
        raise RuntimeError("firm3dpp has no file: the build that traces is unknown")
    return {
        "case": case.name,
        "run": spec.name,
        "spec": {
            "backend": spec.backend,
            "resolution": spec.resolution,
            "tol": spec.tol,
            "table_from": spec.table_from,
            "nudge_s_rel": spec.nudge_s_rel,
            "ranks": spec.ranks,
        },
        "nparticles": case.nparticles,
        "tmax_s": case.tmax_s,
        "study_config": cfg,
        "benchmark_config": spec.benchmark_config(base.raw),
        "fingerprints": {
            **fp.workload_fingerprints(base.raw),
            "metal_sources": fp.metal_sources_sha256(),
        },
        # firm3d is imported from wherever the venv installed it, which
        # need not be this checkout: file the extension that traced
        "firm3d_build": {
            "path": extension,
            "sha256": fp.sha256_file(Path(extension)),
        },
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "machine": mach.machine(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def git(*args: str) -> str:
    """Output of a git command in the repository."""
    return subprocess.run(
        ["git", *args], cwd=bc.REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


if __name__ == "__main__":
    main(sys.argv[1:])
