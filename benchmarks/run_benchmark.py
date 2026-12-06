"""Benchmark this Mac: CPU (MPI) vs Metal GPU tracing, filed for comparison.

The one command contributors run. It checks the machine is fit to benchmark,
traces the benchmark's workloads with the MPI CPU tracer (one rank per
physical core, fewer on a Mac whose memory cannot hold the ranks the config
says it needs; when the memory free cannot hold them, it skips the
benchmark and asks to close apps),
pauses so the machine cools, traces them again with the Metal GPU tracer, and
files everything in a new folder results/<benchmark>/<run-id>/:

- run.json: machine, run conditions, code and config fingerprints, and a
  CPU-vs-GPU sanity check
- cpu.json, metal.json: per-backend results, by kind of benchmark (tooling/kinds.py)
- cpu_*.npz, metal_*.npz: per-marker data

A benchmark is a folder of suite/ holding its config.yaml: upstream-saw
files its runs under results/upstream-saw/. make_plots.py reads them all.
A run in progress (or one that crashed) is kept in <run-id>.incomplete/.

Usage
-----
cd benchmarks
../.venv/bin/python run_benchmark.py <benchmark> [<benchmark> ...] --tag <github-handle>
../.venv/bin/python run_benchmark.py --all --tag <github-handle>
"""

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import firm3dpp

from tooling import common as bc
from tooling import config
from tooling import fingerprints as fp
from tooling import kinds
from tooling import machine as mach

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
RESULTS_DIR = BENCH_DIR / "results"
INSTALL_SCRIPT = "install/macOS/install_firm3d_metal.sh"

# Pause between the CPU and GPU legs, and between benchmarks run together
# [s], so that no leg starts on a machine heat-soaked by the one before
# (sustained load costs the M4 ~8%).
COOLDOWN_S = 60
# Memory left to macOS and other apps when the CPU leg's ranks are capped by
# the config's per-rank need [GB]: macOS alone holds about 3, and a terminal
# with an assistant or an IDE open about 2 more, which a 16 GB Mac must keep
# open and still start its largest legs (FREE_MEMORY_MARGIN_GB on top)
MEMORY_RESERVE_GB = 5.0
# Memory a CPU leg needs free as it starts beyond its ranks' need [GB]: the
# free share moves while a leg runs (other apps, the file cache)
FREE_MEMORY_MARGIN_GB = 1.0
# A Python process can die at random, mostly at exit, in the memory
# allocator of macOS 26 and later, on an assertion of its deferred-reclaim
# path that macOS's crash report names: one of 10 CPU ranks did in a smoke
# run of the suite (2026-12-04), and llama.cpp issue 28357 reports the same.
# A leg so killed is run once more: its results are bit-identical, so the
# rerun costs only time. Any other failure is reported as before.
# the assertion as a crash report holds it (JSON, its quotes escaped)
ALLOCATOR_FAULT = "err == VM_RECLAIM_SUCCESS"
CRASH_REPORTS = Path.home() / "Library" / "Logs" / "DiagnosticReports"
# how long to wait for macOS to write a crash report after a leg fails [s]
CRASH_REPORT_WAIT_S = 10.0
# 1-minute load average per CPU core above which the preflight warns that
# other processes compete with the CPU leg. macOS counts load generously: a
# base M4 with a browser open idles near 4 on 10 cores, so lower bounds would
# warn on every run.
BUSY_LOAD_PER_CORE = 0.5


def main() -> None:
    """Check the machine once, then run each requested benchmark in turn.

    Every requested config is validated before anything runs. A benchmark
    whose leg fails or whose sanity check fails does not stop the others,
    nor does one skipped for too little free memory (MemoryShortageError); they
    are listed at the end, and the exit status is then non-zero.
    """
    args = parse_args()
    names = bc.suite_benchmarks() if args.all else args.benchmarks
    plans = [plan(name) for name in names]  # a bad config fails before any run
    at_launch = preflight(args.allow_dirty)
    failed, skipped = [], []
    ran_before = False  # whether a benchmark has run a leg yet
    for i, (name, cfg, kind) in enumerate(plans):
        if ran_before:
            # the last benchmark's GPU leg has just ended: let the machine cool,
            # as between a benchmark's two legs, and check it afresh
            print(f"\ncooling down for {COOLDOWN_S} s", flush=True)
            time.sleep(COOLDOWN_S)
        print(f"\n=== {name} ({i + 1} of {len(plans)})", flush=True)
        launch = checked_conditions() if ran_before else at_launch
        try:
            passed = run(name, cfg, kind, args.tag, launch)
        except subprocess.CalledProcessError as e:
            print(f"{name}: a leg failed ({e}); its run folder stays .incomplete")
            passed = False
        except MemoryShortageError as e:
            print(e, flush=True)
            skipped.append(name)
            continue
        ran_before = True
        if not passed:
            failed.append(name)
    if len(plans) > 1:
        passed_n = len(plans) - len(failed) - len(skipped)
        print(f"\n{passed_n} of {len(plans)} benchmarks ran and passed")
    problems = []
    if failed:
        problems.append(f"failed or did not pass the sanity check: {', '.join(failed)}")
    if skipped:
        dirty = " --allow-dirty" if args.allow_dirty else ""
        problems.append(
            f"skipped, too little memory free: {', '.join(skipped)}; close other "
            "apps, then run them with: ../.venv/bin/python run_benchmark.py "
            f"{' '.join(skipped)} --tag {args.tag}{dirty}"
        )
    if problems:
        sys.exit("\n".join(problems))


class MemoryShortageError(Exception):
    """Too little memory is free for a benchmark's CPU leg on its ranks."""


def plan(name: str) -> tuple[str, dict[str, Any], kinds.Kind]:
    """A requested benchmark's config and kind, checked before anything runs.

    Raises
    ------
    SystemExit
        If the suite has no such benchmark, its legs need a package that is
        not installed, or its config is invalid.
    """
    path = bc.config_path(name)
    if not path.exists():
        sys.exit(
            f"no benchmark {name!r}; the suite has: {', '.join(bc.suite_benchmarks())}"
        )
    cfg = bc.load_config(path)
    kind = kinds.kind(cfg)
    if missing := missing_packages(kind):
        sys.exit(
            f"{name} needs {', '.join(missing)}, which is not installed; "
            f"run {INSTALL_SCRIPT} again (it installs the benchmarks extra)"
        )
    config.parse(cfg)  # every key checked, the workload validated
    return name, cfg, kind


def run(
    benchmark: str,
    cfg: dict[str, Any],
    kind: kinds.Kind,
    tag: str,
    at_launch: dict[str, Any],
) -> bool:
    """Run one benchmark's two legs, sanity-check them, and file the run.

    Returns
    -------
    bool
        Whether the run passed its sanity check.

    Raises
    ------
    subprocess.CalledProcessError
        If a leg fails; its run folder is left as <run-id>.incomplete.
    MemoryShortageError
        If the memory free cannot hold the CPU leg's ranks; nothing has run
        then, and no run folder is made.
    """
    config_path = bc.config_path(benchmark)
    # the code and inputs the run starts from; edits made while it runs must
    # not change what it records
    prints, sw = fingerprints(cfg), software()

    hw = mach.machine()
    # the ranks follow from the machine alone, so that its runs pool; free
    # memory only decides whether they can run now
    ranks = cpu_ranks(hw, cfg)
    free_gb = mach.free_memory_gb(hw)
    needed_gb = memory_needed_gb(cfg, ranks)
    if free_gb < needed_gb:
        raise MemoryShortageError(
            memory_shortage(benchmark, hw, free_gb, needed_gb, ranks)
        )
    created = datetime.now().astimezone()
    run_id = f"{created:%Y-%m-%d-%H%M}_{mach.slug(hw)}_{tag}"
    out = RESULTS_DIR / benchmark / f"{run_id}.incomplete"
    out.mkdir(parents=True)
    print(f"benchmarking {mach.label(hw)}", flush=True)

    if ranks < hw["cpu_cores"]:
        print(f"CPU leg capped at {ranks} MPI ranks by memory", flush=True)
    legs = {"cpu": run_leg(cpu_command(kind, ranks, config_path, out / "cpu.json"))}
    print(f"cooling down for {COOLDOWN_S} s", flush=True)
    time.sleep(COOLDOWN_S)
    legs["metal"] = run_leg(
        [
            sys.executable,
            "-m",
            kind.metal_script,
            str(config_path),
            str(out / "metal.json"),
        ]
    )

    cpu = json.loads((out / "cpu.json").read_text())
    metal = json.loads((out / "metal.json").read_text())
    record = {
        "benchmark": benchmark,
        "suite_version": bc.SUITE_VERSION,
        "kind": kinds.kind_of(cfg),
        "run_id": run_id,
        "created": created.isoformat(timespec="seconds"),
        "tag": tag,
        "machine": hw,
        "mpi_ranks": ranks,
        "memory_free_gb": round(free_gb, 1),
        "conditions_at_launch": at_launch,
        "legs": legs,
        "fingerprints": prints,
        "software": sw,
        "config": cfg,
        "sanity": kind.sanity_check(cpu, metal),
    }
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    final = out.rename(out.with_name(run_id))
    return report(record, kind.summary(cpu, metal), final)


def parse_args() -> argparse.Namespace:
    """Command line: the benchmarks (or --all), the contributor tag, and overrides."""
    parser = argparse.ArgumentParser(
        description="Benchmark this Mac: CPU (MPI) vs Metal GPU tracing."
    )
    parser.add_argument(
        "benchmarks",
        nargs="*",
        help="benchmarks to run, by name, e.g. upstream-saw (folders of suite/)",
    )
    parser.add_argument(
        "--all", action="store_true", help="run every benchmark of the suite"
    )
    parser.add_argument(
        "--tag",
        required=True,
        help="your GitHub handle (or initials): names the run folders",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="benchmark with uncommitted changes (recorded in run.json)",
    )
    args = parser.parse_args()
    if bool(args.benchmarks) == args.all:
        parser.error("name the benchmarks to run, or pass --all (not both)")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", args.tag):
        parser.error(f"--tag {args.tag!r}: use letters, digits, and hyphens only")
    return args


def missing_packages(kind: kinds.Kind) -> list[str]:
    """The packages a kind's legs need that this environment lacks."""
    return [name for name in kind.requires if importlib.util.find_spec(name) is None]


def preflight(allow_dirty: bool) -> dict[str, Any]:
    """Refuse to benchmark when the results would be wrong or not comparable.

    Parameters
    ----------
    allow_dirty : bool
        Accept uncommitted changes to tracked files.

    Returns
    -------
    dict[str, Any]
        Run conditions at launch, before the test suite loads the machine.

    Raises
    ------
    SystemExit
        With the reason and the fix, at the first failed check.
    """
    backend = getattr(firm3dpp, "gpu_backend", None)
    if backend != "metal":
        sys.exit(
            f"firm3dpp was built without Metal (gpu_backend = {backend!r}); "
            f"run {INSTALL_SCRIPT}"
        )
    problem = build_problem(
        firm3dpp.__file__,
        getattr(firm3dpp, "metal_sources_sha256", None),
        fp.metal_sources_sha256(),
    )
    if problem is not None:
        sys.exit(f"{problem}; re-run {INSTALL_SCRIPT}")
    knobs = sorted(k for k in os.environ if k.startswith("FIRM3D_METAL_"))
    if knobs:
        sys.exit(f"unset the Metal debug variables first: {', '.join(knobs)}")
    if shutil.which("mpiexec") is None:
        sys.exit(f"mpiexec not found; run {INSTALL_SCRIPT}")
    try:
        # each benchmark reads it before its CPU leg (run)
        mach.free_memory_gb(mach.machine())
    except (subprocess.CalledProcessError, ValueError) as e:
        sys.exit(f"cannot read the memory free from macOS's memory_pressure: {e}")

    now = checked_conditions()
    if git("status", "--porcelain", "--untracked-files=no") and not allow_dirty:
        sys.exit(
            "tracked files have uncommitted changes: "
            "commit or stash them, or pass --allow-dirty"
        )

    print("running tests/field/test_metal.py", flush=True)
    tests = [sys.executable, "-m", "pytest", "tests/field/test_metal.py", "-q"]
    if subprocess.run(tests, cwd=REPO_ROOT).returncode != 0:
        sys.exit("the Metal tests failed; fix the install before benchmarking")
    return now


def checked_conditions() -> dict[str, Any]:
    """The machine's run conditions, refused on battery or in Low Power Mode,
    and warned about when it is warm or busy.

    Raises
    ------
    SystemExit
        On battery power or in Low Power Mode.
    """
    now = mach.conditions()
    if now["power_source"] != "AC Power":
        sys.exit("plug in the power adapter: on battery macOS caps performance")
    if now["low_power_mode"]:
        sys.exit("turn off Low Power Mode (System Settings > Battery)")
    if now["thermal_state"] != "nominal":
        print(
            "warning: the machine is already warm "
            f"(thermal state {now['thermal_state']})",
            flush=True,
        )
    if now["load_average"] > BUSY_LOAD_PER_CORE * (os.cpu_count() or 1):
        print(
            f"warning: other processes are busy (load average "
            f"{now['load_average']:.1f}); quit them for clean CPU timings",
            flush=True,
        )
    return now


def build_problem(
    built: str | None, built_sources: str | None, sources: str
) -> str | None:
    """Why the built extension must not be benchmarked, if it must not.

    Parameters
    ----------
    built : str or None
        Path of the built firm3dpp extension (``firm3dpp.__file__``).
    built_sources : str or None
        The Metal sources hash the build embedded
        (``firm3dpp.metal_sources_sha256``; None for builds that predate it).
    sources : str
        The checkout's Metal sources hash (``metal_sources_sha256()``).

    Returns
    -------
    str or None
        What is wrong with the build, or None if nothing is.
    """
    if built is None:
        return "cannot locate the built firm3dpp extension"
    # Both sources are compiled into the extension, so a build that predates
    # the last `git pull` would run old Metal code under the new fingerprint.
    if built_sources != sources:
        return "the built Metal code is stale (it differs from the checkout's)"
    binary = Path(built).read_bytes()
    # An OpenMP build segfaults alongside the libomp booz_xform bundles (see
    # the install script). The extension names the libomp it links.
    if b"libomp.dylib" in binary:
        return (
            "firm3dpp was built with OpenMP, which crashes alongside "
            "booz_xform's own OpenMP runtime"
        )
    return None


def cpu_ranks(hw: dict[str, Any], cfg: dict[str, Any]) -> int:
    """One MPI rank per physical core, capped by memory if the config says.

    A config's ``execution.cpu_rank_memory_gb`` is the peak memory one rank
    needs; the ranks then fit in the machine's memory less
    MEMORY_RESERVE_GB, so a smaller Mac runs fewer ranks rather than swapping.
    """
    per_rank = cfg.get("execution", {}).get("cpu_rank_memory_gb")
    if per_rank is None:
        return hw["cpu_cores"]
    fit = int((hw["memory_gb"] - MEMORY_RESERVE_GB) // float(per_rank))
    return max(1, min(hw["cpu_cores"], fit))


def memory_needed_gb(cfg: dict[str, Any], ranks: int) -> float:
    """Memory that must be free for a CPU leg on ``ranks`` ranks to start [GB]:
    their need (the config's ``execution.cpu_rank_memory_gb``, none if it
    gives none) and FREE_MEMORY_MARGIN_GB."""
    per_rank = cfg.get("execution", {}).get("cpu_rank_memory_gb")
    if per_rank is None:
        return 0.0
    return ranks * float(per_rank) + FREE_MEMORY_MARGIN_GB


def memory_shortage(
    benchmark: str,
    hw: dict[str, Any],
    free_gb: float,
    needed_gb: float,
    ranks: int,
) -> str:
    """Why a benchmark will not run with this little memory free, and what to do."""
    return (
        f"{benchmark}: its CPU leg on {ranks} ranks needs {needed_gb:.1f} GB of "
        f"memory free, and only {free_gb:.1f} of {hw['memory_gb']} GB is, so it "
        "is skipped. Close other apps (browsers, chat, IDEs) and run it again."
    )


def cpu_command(
    kind: kinds.Kind, ranks: int, config_path: Path, out_path: Path
) -> list[str]:
    """mpiexec command line of the CPU leg."""
    env = [arg for var in kind.mpi_env for arg in ("-x", var)]
    # -m mpi4py turns an uncaught exception on any rank into MPI_Abort instead
    # of leaving the other ranks deadlocked in their next collective
    return [
        "mpiexec",
        "-n",
        str(ranks),
        *env,
        sys.executable,
        "-m",
        "mpi4py",
        "-m",
        kind.cpu_script,
        str(config_path),
        str(out_path),
    ]


def run_leg(cmd: list[str]) -> dict[str, Any]:
    """Run one benchmark leg; return its run conditions and duration.

    A leg killed by the macOS allocator fault (ALLOCATOR_FAULT) is run once
    more, which the result records as ``reruns`` and its duration includes.

    Raises
    ------
    subprocess.CalledProcessError
        If the leg fails otherwise, or again; the run folder is then left as
        <run-id>.incomplete.
    """
    before = mach.conditions()
    t0 = time.time()
    try:
        subprocess.run(cmd, cwd=BENCH_DIR, check=True)
        reruns = 0
    except subprocess.CalledProcessError:
        if not allocator_fault_since(t0):
            raise
        print(
            "a process of this leg died on a known fault of macOS's memory "
            "allocator (not of this code); running the leg again",
            flush=True,
        )
        subprocess.run(cmd, cwd=BENCH_DIR, check=True)
        reruns = 1
    leg = {
        "conditions_before": before,
        "conditions_after": mach.conditions(),
        "duration_s": time.time() - t0,
    }
    if reruns:
        leg["reruns"] = reruns
    return leg


def allocator_fault_since(
    t0: float, reports: Path = CRASH_REPORTS, wait_s: float = CRASH_REPORT_WAIT_S
) -> bool:
    """Whether a Python process died on ALLOCATOR_FAULT since time t0, as its
    crash report says; macOS writes the report shortly after the death, so
    this waits up to wait_s for one."""
    deadline = time.time() + wait_s
    while True:
        for path in reports.glob("python*.ips"):
            try:
                if path.stat().st_mtime >= t0 and ALLOCATOR_FAULT in path.read_text():
                    return True
            except OSError:  # a report deleted or unreadable meanwhile
                continue
        if time.time() >= deadline:
            return False
        time.sleep(0.5)


def fingerprints(cfg: dict[str, Any]) -> dict[str, str]:
    """What a run records about its workload and code.

    ``config`` and ``equilibrium`` define the workload
    (fp.workload_fingerprints); ``metal_sources`` is the GPU code: runs that
    differ in it are plotted together, with a warning.
    """
    return {**fp.workload_fingerprints(cfg), "metal_sources": fp.metal_sources_sha256()}


def software() -> dict[str, Any]:
    """Code version and toolchain of this run."""
    mpi = subprocess.run(["mpiexec", "--version"], capture_output=True, text=True)
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "python": sys.version.split()[0],
        "mpi": mpi.stdout.splitlines()[0] if mpi.stdout else "unknown",
    }


def report(record: dict[str, Any], summary: list[str], folder: Path) -> bool:
    """Print the run's headline numbers and what to do with the results.

    Returns
    -------
    bool
        Whether the run passed its sanity check.
    """
    print("\n" + "\n".join(summary))
    print(f"\nresults: {folder.relative_to(BENCH_DIR)}")
    if not record["sanity"]["passed"]:
        print(
            "SANITY CHECK FAILED: CPU and GPU disagree beyond what numerics "
            "explain (see run.json). Do not submit this run; report it.",
            flush=True,
        )
        return False
    print(
        "Sanity check passed. To submit, see 'Submitting a run' in "
        "benchmarks/README.md.",
        flush=True,
    )
    return True


def git(*args: str) -> str:
    """Output of a git command in the repository."""
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


if __name__ == "__main__":
    main()
