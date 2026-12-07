"""Set up ASCOT5's runs of a case and file what it computed. From benchmarks/:

Usage
-----
python -m tooling.outside.ascot_run plan CONFIG OUT WORK
python -m tooling.outside.ascot_run setup CONFIG OUT CASE RUN WORK
python -m tooling.outside.ascot_run collect CONFIG OUT CASE RUN WORK

``setup`` writes WORK/CASE/RUN/{markers.npz, spec.json}: the gc markers at
FIRM3D's (R, phi, Z) starts and the driver's spec (field, options).
Between the two, a5py's Python runs tooling/outside/ascot_driver.py to
build the input file, ascot5_main traces, and the driver exports the end
states and evaluates the field at the starts (``plan`` prints every
command still to run, in order, after the case's markers are filed by
tooling.outside.run). ``collect`` files
OUT/CASE/ascot-RUN.json and .npz.
"""

import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any

import numpy as np

from tooling import common as bc
from tooling.outside import ascot
from tooling.outside import run as runner
from tooling.outside import study as st

ASCOT_BUILD_ENV = "ASCOT_BUILD"  # folder holding ascot5_main and libascot.so
ASCOT_PYTHON_ENV = "ASCOT_PYTHON"  # the Python with a5py
DRIVER = Path(__file__).with_name("ascot_driver.py")
INPUT = "ascot.h5"
SPEC = "spec.json"
GC_MARKERS = "markers.npz"
END = "end.npz"
EVALUATED = "evaluated.npz"
INPUTS_TIME = "inputs_time.log"


def main(argv: list[str]) -> None:
    """Dispatch the command line (see the module docstring).

    Raises
    ------
    SystemExit
        On an unknown command or the wrong number of arguments.
    """
    if argv[:1] == ["plan"] and len(argv) == 4:
        study = st.Study.from_config(bc.load_config(Path(argv[1])))
        print("\n".join(plan(Path(argv[1]), study, Path(argv[2]), Path(argv[3]))))
        return
    if len(argv) != 6 or argv[0] not in ("setup", "collect"):
        sys.exit(__doc__)
    config_path, out_dir, case_name, run, work = argv[1:]
    raw = bc.load_config(Path(config_path))
    study = st.Study.from_config(raw)
    case = study.cases[case_name]
    if case.ascot is None or run not in case.ascot.runs:
        sys.exit(f"case {case_name} has no ASCOT5 run {run}")
    if argv[0] == "setup":
        setup(case, run, Path(out_dir), Path(work))
    else:
        collect(raw, study, case, run, Path(out_dir), Path(work))


def plan(config_path: Path, study: st.Study, out_dir: Path, work: Path) -> list[str]:
    """Command lines of the ASCOT5 runs not filed yet, in order, from benchmarks/."""
    me = f"{shlex.quote(sys.executable)} -m tooling.outside.ascot_run"
    heavy = os.environ.get(runner.HEAVY_ENV, "heavy.sh")
    driver = f"${ASCOT_PYTHON_ENV} {DRIVER}"
    lines = []
    for case in study.cases.values():
        if case.ascot is None:
            continue
        for run in case.ascot.runs:
            if result_path(out_dir, case.name, run).exists():
                continue
            args = f"{config_path} {out_dir} {case.name} {run} {work}"
            run_dir = work / case.name / run
            lines += [
                f"{me} setup {args}",
                *run_lines(driver, heavy, study.ascot.threads, run_dir),
                f"{me} collect {args}",
            ]
    return lines


def run_lines(driver: str, heavy: str, threads: int, run_dir: Path) -> list[str]:
    """One ASCOT5 run's commands between its setup and its collection."""
    return [
        f"(cd {run_dir} && {heavy} crosscheck /usr/bin/time -l -o {INPUTS_TIME} "
        f"{driver} inputs {SPEC} {INPUT})",
        f"(cd {run_dir} && OMP_NUM_THREADS={threads} {heavy} crosscheck "
        f"/usr/bin/time -l -o {runner.TIME_LOG} ${ASCOT_BUILD_ENV}/ascot5_main "
        f"--in={INPUT} > ascot.log 2>&1)",
        f"(cd {run_dir} && {driver} results {INPUT} {END} && "
        f"{driver} evaluate {INPUT} {GC_MARKERS} {EVALUATED})",
    ]


def setup(case: st.Case, run: str, out_dir: Path, work: Path) -> None:
    """Write the run's gc markers and the driver's spec."""
    if case.ascot is None:
        raise ValueError(f"case {case.name} has no ASCOT5 section")
    n = case.ascot.runs[run]
    base = case.benchmark_config()
    particle = base.particle
    with np.load(out_dir / case.name / runner.MARKERS) as f:
        m = {k: f[k][:n] for k in ("vpar", "R", "phi", "Z")}
    markers: dict[str, Any] = ascot.gc_markers(
        m["R"],
        m["phi"],
        m["Z"],
        m["vpar"],
        particle.velocity,
        particle.mass,
        particle.charge,
        particle.energy,
    )
    run_dir = work / case.name / run
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez(run_dir / GC_MARKERS, **markers)
    spec = {
        "wout": bc.input_path(base.equilibrium_file()),
        "field": case.ascot.field,
        "markers": str(run_dir / GC_MARKERS),
        "options": case.ascot.options,
    }
    (run_dir / SPEC).write_text(json.dumps(spec, indent=2) + "\n")
    print(f"{case.name}/{run}: {n} ASCOT5 markers set up in {run_dir}", flush=True)


def collect(
    raw: dict[str, Any],
    study: st.Study,
    case: st.Case,
    run: str,
    out_dir: Path,
    work: Path,
) -> None:
    """Read a finished ASCOT5 run and file its results and provenance."""
    if case.ascot is None:
        raise ValueError(f"case {case.name} has no ASCOT5 section")
    n = case.ascot.runs[run]
    run_dir = work / case.name / run
    with np.load(run_dir / END) as f:
        end = ascot.read_end({k: f[k] for k in f.files}, n)
    with np.load(run_dir / EVALUATED) as f:
        bnorm, rho = f["bnorm"], f["rho"]
    build = Path(os.environ[ASCOT_BUILD_ENV])
    aborted = ~end.resolved()
    record = {
        "case": case.name,
        "run": run,
        "nparticles": n,
        "tmax_s": case.tmax_s,
        "field": case.ascot.field,
        "options": case.ascot.options,
        "ascot": {
            "repository": study.ascot.repository,
            "commit": study.ascot.commit,
            "ascot5_main_sha256": runner.sha256_file(build / "ascot5_main"),
            "libascot_sha256": runner.sha256_file(build / "libascot.so"),
            "threads": study.ascot.threads,
        },
        "n_lost": int(end.lost().sum()),
        "n_aborted": int(aborted.sum()),
        "aborted_errormsg": sorted({int(e) for e in end.errormsg[aborted]}),
        "time": runner.read_time_log(run_dir / runner.TIME_LOG),
        "inputs_time": runner.read_time_log(run_dir / INPUTS_TIME),
        "study_config": raw,
        **runner.provenance(),
    }
    path = result_path(out_dir, case.name, run)
    bc.write_json(path, record)
    np.savez_compressed(
        path.with_suffix(".npz"),
        endcond=end.endcond,
        mileage=end.mileage,
        rho=end.rho,
        errormsg=end.errormsg,
        bnorm_start=bnorm,
        rho_start=rho,
    )
    print(
        f"{case.name}/{run}: {record['n_lost']} of {n} lost, "
        f"{record['n_aborted']} aborted",
        flush=True,
    )


def result_path(out_dir: Path, case: str, run: str) -> Path:
    """Where an ASCOT5 run's record is filed (its .npz beside it)."""
    return out_dir / case / f"ascot-{run}.json"


if __name__ == "__main__":
    main(sys.argv[1:])
