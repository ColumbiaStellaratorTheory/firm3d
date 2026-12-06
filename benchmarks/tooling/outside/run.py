"""Run the outside-code study: export FIRM3D's markers, set up SIMPLE's runs,
and file what SIMPLE computed. From benchmarks/:

Usage
-----
python -m tooling.outside.run plan CONFIG OUT WORK
python -m tooling.outside.run markers CONFIG OUT CASE
python -m tooling.outside.run setup CONFIG OUT CASE RUN WORK
python -m tooling.outside.run collect CONFIG OUT CASE RUN WORK

OUT is the study's results folder (in the repository); WORK a scratch
folder outside it, where SIMPLE runs and its chartmaps are written. ``plan``
prints, in order, every command still to run: the marker export, the
chartmap conversions, and per SIMPLE run its setup, the run itself (under
the machine lock, timed) and its collection. ``markers`` samples the case's
markers from the benchmark's own field and files them with FIRM3D's |B| and
(R, phi, Z) at each start; ``setup`` writes a run's start.dat and simple.in
into WORK/CASE/RUN; ``collect`` reads SIMPLE's outputs there and files
OUT/CASE/simple-RUN.json and .npz.
"""

import hashlib
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from tooling import common as bc
from tooling import machine as mach
from tooling.convergence import study as conv
from tooling.outside import simple
from tooling.outside import study as st
from tooling.outside import vmec

# where SIMPLE was built, its chartmap converter, and a Python with netCDF4 to
# run it: outside the repository (the README gives the build), so given by
# environment rather than config, as they say where, not what, is computed
SIMPLE_BUILD_ENV = "SIMPLE_BUILD"  # folder holding simple.x
SIMPLE_SRC_ENV = "SIMPLE_SRC"  # SIMPLE's checkout, for tools/
SIMPLE_PYTHON_ENV = "SIMPLE_PYTHON"  # a Python with netCDF4, numpy, scipy
HEAVY_ENV = "HEAVY"  # the machine-lock wrapper the runs go through
CONVERTER = "tools/booz_xform_to_boozer_chartmap.py"
TIME_LOG = "time.log"  # /usr/bin/time -l output of the SIMPLE run
SIMPLE_LOG = "simple.log"
MARKERS = "markers.npz"


def main(argv: list[str]) -> None:
    """Dispatch the command line (see the module docstring).

    Raises
    ------
    SystemExit
        On an unknown command or the wrong number of arguments.
    """
    commands = {"plan": 3, "markers": 3, "setup": 5, "collect": 5}
    if not argv or commands.get(argv[0]) != len(argv) - 1:
        sys.exit(__doc__)
    config_path, out_dir = Path(argv[1]), Path(argv[2])
    raw = bc.load_config(config_path)
    study = st.Study.from_config(raw)
    if argv[0] == "plan":
        print("\n".join(plan(config_path, study, out_dir, Path(argv[3]))))
        return
    case = study.cases[argv[3]]
    if argv[0] == "markers":
        export_markers(raw, case, out_dir)
        return
    run = case.simple_runs[argv[4]]
    work = Path(argv[5])
    if argv[0] == "setup":
        setup(study, case, run, out_dir, work)
    else:
        collect(raw, study, case, run, out_dir, work)


def plan(config_path: Path, study: st.Study, out_dir: Path, work: Path) -> list[str]:
    """Command lines of what is still to do, in order, from benchmarks/."""
    python = shlex.quote(sys.executable)
    me = f"{python} -m tooling.outside.run"
    heavy = os.environ.get(HEAVY_ENV, "heavy.sh")
    lines = []
    for case in study.cases.values():
        if not (out_dir / case.name / MARKERS).exists():
            lines.append(
                f"{heavy} crosscheck {me} markers {config_path} {out_dir} {case.name}"
            )
        runs = case.simple_runs.values()
        grids = {run.chartmap for run in runs if run.chartmap is not None}
        for grid in sorted(grids, key=lambda g: g.file_name(case.name)):
            chartmap = work / "chartmaps" / grid.file_name(case.name)
            if not chartmap.exists():
                lines.append(chartmap_command(case, grid, chartmap))
        for run in case.simple_runs.values():
            if simple_result_path(out_dir, case.name, run.name).exists():
                continue
            args = f"{config_path} {out_dir} {case.name} {run.name} {work}"
            run_dir = work / case.name / run.name
            lines += [
                f"{me} setup {args}",
                f"(cd {run_dir} && OMP_NUM_THREADS={study.simple.threads} {heavy} "
                f"crosscheck /usr/bin/time -l -o {TIME_LOG} "
                f"${SIMPLE_BUILD_ENV}/simple.x simple.in > {SIMPLE_LOG} 2>&1)",
                f"{me} collect {args}",
            ]
    return lines


def chartmap_command(case: st.Case, grid: st.Chartmap, chartmap: Path) -> str:
    """SIMPLE's converter from the case's booz_xform file to its chartmap."""
    boozmn = bc.input_path(case.benchmark_config().equilibrium_file())
    return (
        f"mkdir -p {chartmap.parent} && "
        f"${SIMPLE_PYTHON_ENV} ${SIMPLE_SRC_ENV}/{CONVERTER} {boozmn} {chartmap} "
        f"--nrho {grid.nrho} --ntheta {grid.ntheta} --nzeta {grid.nzeta}"
    )


def export_markers(raw: dict[str, Any], case: st.Case, out_dir: Path) -> None:
    """Sample the case's markers as the benchmark does and file them, with
    FIRM3D's |B| and (R, phi, Z) at each start.

    Raises
    ------
    RuntimeError
        If the markers are not the ones the filed FIRM3D traces followed.
    """
    base = case.benchmark_config()
    bri, field = bc.build_field(base)
    points, vpar = bc.sample_ensemble(
        field, case.nparticles, base, base.particle.velocity
    )
    digest = conv.ensemble_digest(points, vpar)
    if case.ensemble_sha256 is not None and digest != case.ensemble_sha256:
        raise RuntimeError(
            f"{case.name}: markers digest {digest}, filed {case.ensemble_sha256}"
        )
    starts = np.ascontiguousarray(points)
    bri.set_points(starts)
    modb_exact = bri.modB()[:, 0].copy()
    r, z, nu = bri.R()[:, 0].copy(), bri.Z()[:, 0].copy(), bri.nu()[:, 0].copy()
    field.set_points(starts)
    modb_interp = field.modB()[:, 0].copy()
    path = out_dir / case.name / MARKERS
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        points=points,  # (n, 3) s, theta_B, zeta_B [rad]
        vpar=vpar,  # (n,) [m/s]
        modB_exact=modb_exact,  # (n,) |B| of the radial interpolant [T]
        modB_interp=modb_interp,  # (n,) |B| of the traced interpolant [T]
        R=r,  # (n,) [m]
        phi=points[:, 2] - nu,  # (n,) cylindrical angle zeta - nu [rad]
        Z=z,  # (n,) [m]
    )
    record = {
        "case": case.name,
        "nparticles": case.nparticles,
        "ensemble_sha256": digest,
        "benchmark_config": base.raw,
        "study_config": raw,
        **provenance(),
    }
    bc.write_json(path.with_suffix(".json"), record)
    print(f"{case.name}: {case.nparticles} markers filed in {path}", flush=True)


def setup(
    study: st.Study, case: st.Case, run: st.SimpleRun, out_dir: Path, work: Path
) -> None:
    """Write a SIMPLE run's start.dat and simple.in, and link its field file.

    On a chartmap the markers start at their Boozer coordinates; on a wout
    field at the VMEC (s, theta) of FIRM3D's (R, phi, Z) of each start, whose
    inversion is filed in the run folder (start_inversion.json).

    Raises
    ------
    FileNotFoundError
        If the case's markers or the run's chartmap are missing.
    """
    particle = case.benchmark_config().particle
    run_dir = work / case.name / run.name
    run_dir.mkdir(parents=True, exist_ok=True)
    if run.chartmap is None:
        field = Path(bc.input_path(case.benchmark_config().equilibrium_file()))
        rows = wout_start_rows(case, out_dir, run, particle.velocity, run_dir)
    else:
        field = work / "chartmaps" / run.chartmap.file_name(case.name)
        if not field.is_file():
            raise FileNotFoundError(f"no chartmap {field}: run plan's conversion first")
        points, vpar = load_markers(out_dir, case, run.nparticles)
        rows = simple.start_rows(points, vpar, particle.velocity)
    simple.write_start(run_dir / "start.dat", rows)
    values = st.simple_namelist(study, case, run, particle)
    (run_dir / "simple.in").write_text(simple.namelist("config", values))
    link = run_dir / case.field_file(run)
    link.unlink(missing_ok=True)
    link.symlink_to(field)
    print(
        f"{case.name}/{run.name}: {run.nparticles} markers set up in {run_dir}",
        flush=True,
    )


def wout_start_rows(
    case: st.Case, out_dir: Path, run: st.SimpleRun, speed: float, run_dir: Path
) -> np.ndarray:
    """start.dat rows (s_V, theta_V, phi, 1, v_par / v) at FIRM3D's starts,
    and the inversion's residuals and shift in s filed beside them."""
    inversion = case.vmec_inversion
    if inversion is None:
        raise ValueError(f"case {case.name}: a wout field needs a vmec_inversion")
    with np.load(out_dir / case.name / MARKERS) as f:
        m = {k: f[k][: run.nparticles] for k in ("points", "vpar", "R", "phi", "Z")}
    geometry = vmec.VmecGeometry(
        Path(bc.input_path(case.benchmark_config().equilibrium_file()))
    )
    found = geometry.invert(
        m["R"],
        m["Z"],
        m["phi"],
        m["points"][:, 0],
        m["points"][:, 1],
        inversion.tol_m,
        inversion.max_iter,
    )
    ds = found.s - m["points"][:, 0]
    bc.write_json(
        run_dir / "start_inversion.json",
        {
            "max_residual_m": float(found.residual_m.max()),
            "max_abs_ds": float(np.abs(ds).max()),
            "rms_ds": float(np.sqrt(np.mean(ds**2))),
        },
    )
    return simple.vmec_start_rows(found.s, found.theta, m["phi"], m["vpar"], speed)


def load_markers(out_dir: Path, case: st.Case, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The first n of the case's filed markers: (n, 3) points, (n,) v_par."""
    with np.load(out_dir / case.name / MARKERS) as f:
        return f["points"][:n], f["vpar"][:n]


def collect(
    raw: dict[str, Any],
    study: st.Study,
    case: st.Case,
    run: st.SimpleRun,
    out_dir: Path,
    work: Path,
) -> None:
    """Read a finished SIMPLE run and file its results and provenance."""
    run_dir = work / case.name / run.name
    result = simple.read_results(run_dir, run.nparticles)
    particle = case.benchmark_config().particle
    codes, counts = np.unique(result.exit_code, return_counts=True)
    build = Path(os.environ[SIMPLE_BUILD_ENV]) / "simple.x"
    record = {
        "case": case.name,
        "run": run.name,
        "nparticles": run.nparticles,
        "tmax_s": run.tmax_s,
        "namelist": st.simple_namelist(study, case, run, particle),
        "field": {
            "kind": case.simple_field,
            "chartmap_grid": None if run.chartmap is None else vars(run.chartmap),
            "sha256": sha256_file(run_dir / case.field_file(run)),
        },
        "simple": {
            "repository": study.simple.repository,
            "commit": study.simple.commit,
            "binary_sha256": sha256_file(build),
            "threads": study.simple.threads,
        },
        "exit_codes": {str(c): int(k) for c, k in zip(codes, counts, strict=True)},
        "n_lost": int(result.lost().sum()),
        "n_unresolved": int((~result.resolved()).sum()),
        "time": read_time_log(run_dir / TIME_LOG),
        "start_sha256": sha256_file(run_dir / "start.dat"),
        "start_inversion": (
            None
            if run.chartmap is not None
            else bc.load_config(run_dir / "start_inversion.json")
        ),
        "study_config": raw,
        **provenance(),
    }
    path = simple_result_path(out_dir, case.name, run.name)
    bc.write_json(path, record)
    np.savez_compressed(
        path.with_suffix(".npz"),
        exit_code=result.exit_code,
        t_loss=result.t_loss,
        trap_par=result.trap_par,
        perp_inv=result.perp_inv,
        start_rho=result.start_rho,
        end=result.end,
    )
    print(
        f"{case.name}/{run.name}: {record['n_lost']} of {run.nparticles} lost, "
        f"{record['n_unresolved']} unresolved, exit codes {record['exit_codes']}",
        flush=True,
    )


def simple_result_path(out_dir: Path, case: str, run: str) -> Path:
    """Where a SIMPLE run's record is filed (its .npz beside it)."""
    return out_dir / case / f"simple-{run}.json"


TIME_FIELDS = {
    "wall_s": re.compile(r"([\d.]+) real"),
    "user_s": re.compile(r"([\d.]+) user"),
    "max_rss_bytes": re.compile(r"(\d+)\s+maximum resident set size"),
    "peak_footprint_bytes": re.compile(r"(\d+)\s+peak memory footprint"),
}


def read_time_log(path: Path) -> dict[str, float]:
    """Wall time and peak memory from macOS ``/usr/bin/time -l`` output.

    Raises
    ------
    ValueError
        If a field is missing: the log is not from ``time -l``.
    """
    text = path.read_text()
    out = {}
    for key, pattern in TIME_FIELDS.items():
        match = pattern.search(text)
        if match is None:
            raise ValueError(f"{path}: no {key} in /usr/bin/time -l output")
        out[key] = float(match.group(1))
    return out


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance() -> dict[str, Any]:
    """Git commit and dirty flag of the repository, machine, and time."""
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "machine": mach.machine(),
        "filed": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def git(*args: str) -> str:
    """Output of a git command in the repository."""
    return subprocess.run(
        ["git", *args], cwd=bc.REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


if __name__ == "__main__":
    main(sys.argv[1:])
