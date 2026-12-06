import contextlib
import dataclasses
import io
import json
import subprocess
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from tooling.plotting import common as pc
from tests.benchmarks.support import machine_record, write_loss_run


def run(
    name: str,
    created: str,
    tag: str = "neil",
    sanity: bool = True,
    metal: str = "m0",
    config: str = "c0",
    **machine: object,
) -> pc.Run:
    record = {
        "created": created,
        "tag": tag,
        "machine": machine_record(**machine),
        "mpi_ranks": 10,  # as run_benchmark.py files every run
        "sanity": {"passed": sanity},
        "fingerprints": {"config": config, "equilibrium": "e0", "metal_sources": metal},
    }
    return pc.Run(Path(name), record, {}, {})


def timed(
    name: str, created: str, wall_s: float, ranks: int = 10, **conditions: object
) -> pc.Run:
    """A run of one timed entry on both legs, filed with conditions."""
    entry = {"nparticles": 100, "wall_s": wall_s, **conditions}
    base = run(name, created)
    record = {**base.record, "mpi_ranks": ranks}
    leg = {"scaling": [entry], "validation": {**entry, "n_lost": 0}}
    return dataclasses.replace(base, record=record, cpu=leg, metal=leg)


def quietly(function, *args):
    """Call function, returning its result and what it warned on stderr."""
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        result = function(*args)
    return result, err.getvalue()


class TestSelectSeries(unittest.TestCase):
    def test_latest_run_per_machine_with_first_run_date(self) -> None:
        runs = [
            run("old", "2026-11-01T10:00:00+00:00", macos="26.6"),
            run("new", "2026-11-03T10:00:00+00:00", macos="26.7"),
        ]
        (series,) = pc.select_series(runs)
        self.assertEqual(series.run.folder.name, "new")
        self.assertIn("macOS 26.7", series.label)
        self.assertEqual(
            series.first_run, datetime.fromisoformat("2026-11-01T10:00:00+00:00")
        )

    def test_line_styles_follow_first_runs(self) -> None:
        runs = [
            run("m4", "2026-11-01T10:00:00+00:00"),
            run("m1", "2026-11-02T10:00:00+00:00", chip="Apple M1", gpu_cores=7),
            run("m4-again", "2026-11-05T10:00:00+00:00"),
        ]
        series = pc.select_series(runs)
        self.assertEqual([s.linestyle for s in series], ["-", "--"])
        self.assertEqual(series[0].run.folder.name, "m4-again")

    def test_failed_runs_are_skipped_with_a_warning(self) -> None:
        runs = [
            run("ok", "2026-11-01T10:00:00+00:00"),
            run("bad", "2026-11-02T10:00:00+00:00", tag="x", sanity=False),
        ]
        series, warned = quietly(pc.select_series, runs)
        self.assertEqual([s.run.folder.name for s in series], ["ok"])
        self.assertIn("bad", warned)

    def test_fifth_machine_is_an_error(self) -> None:
        runs = [
            run(f"r{i}", f"2026-11-0{i + 1}T10:00:00+00:00", gpu_cores=10 + i)
            for i in range(5)
        ]
        with self.assertRaisesRegex(ValueError, "5 machines"):
            pc.select_series(runs)

    def test_identical_hardware_is_told_apart_by_tag(self) -> None:
        runs = [
            run("a", "2026-11-01T10:00:00+00:00", tag="neil"),
            run("b", "2026-11-02T10:00:00+00:00", tag="colleague"),
        ]
        labels = [s.label for s in pc.select_series(runs)]
        self.assertTrue(
            labels[0].endswith("[neil]") and labels[1].endswith("[colleague]")
        )

    def test_different_metal_sources_warn(self) -> None:
        runs = [
            run("a", "2026-11-01T10:00:00+00:00"),
            run("b", "2026-11-02T10:00:00+00:00", tag="x", metal="m1"),
        ]
        _, warned = quietly(pc.select_series, runs)
        self.assertIn("Metal kernel sources", warned)


class TestCombinedRuns(unittest.TestCase):
    """A machine's timings are medians over its runs, without busy or warm
    ones when it has others (FREE_SHARE: 10 ranks on a 10-core Mac are busy
    beyond one core of other work, the GPU leg's one host thread beyond 9.1)."""

    def combined(self, *walls_and_conditions: tuple[float, dict]) -> dict:
        runs = [
            timed(f"r{i}", f"2026-11-0{i + 1}T10:00:00+00:00", wall, **cond)
            for i, (wall, cond) in enumerate(walls_and_conditions)
        ]
        return pc.combined_run(runs).cpu["scaling"][0]

    def test_median_and_range_over_runs(self) -> None:
        entry = self.combined((1.0, {}), (6.0, {}), (2.0, {}))  # mean 3
        self.assertEqual(entry["wall_s"], 2.0)
        self.assertEqual(entry["wall_s_range"], (1.0, 6.0))
        self.assertEqual(entry["runs"], 3)
        self.assertFalse(entry["flagged"])

    def test_busy_and_warm_timings_are_left_out(self) -> None:
        entry = self.combined(
            (1.0, {"others_cores": 0.4}),
            (3.0, {"thermal_state": "nominal"}),
            (100.0, {"others_cores": 2.0}),
            (50.0, {"thermal_state": "fair"}),
        )
        self.assertEqual((entry["wall_s"], entry["runs"]), (2.0, 2))
        self.assertFalse(entry["flagged"])

    def test_busy_timings_alone_are_flagged(self) -> None:
        entry = self.combined((4.0, {"others_cores": 2.0}), (6.0, {"others_cores": 3}))
        self.assertEqual((entry["wall_s"], entry["runs"]), (5.0, 2))
        self.assertTrue(entry["flagged"])

    def test_the_gpu_leg_tolerates_more_other_work(self) -> None:
        runs = [
            timed(f"r{i}", f"2026-11-0{i + 1}T10:00:00+00:00", wall, others_cores=c)
            for i, (wall, c) in enumerate(((1.0, 0.0), (3.0, 5.0), (8.0, 9.5)))
        ]
        combined = pc.combined_run(runs)
        cpu, gpu = combined.cpu["scaling"][0], combined.metal["scaling"][0]
        self.assertEqual((cpu["wall_s"], cpu["runs"]), (1.0, 1))
        self.assertEqual((gpu["wall_s"], gpu["runs"]), (2.0, 2))

    def test_repeats_within_a_run_are_timings_of_their_own(self) -> None:
        busy = {"wall_s": 50.0, "others_cores": 2.0}
        repeated = {
            "wall_s": 2.0,  # the run's own median, superseded by the pooled one
            "field_build_s": 7.0,
            "repeats": [{"wall_s": 1.0}, {"wall_s": 2.0}, {"wall_s": 9.0}, busy],
        }
        runs = [
            timed("a", "2026-11-01T10:00:00+00:00", 3.0, field_build_s=5.0),
            timed("b", "2026-11-02T10:00:00+00:00", 0.0),
        ]
        leg = {"scaling": [repeated], "validation": {**repeated, "n_lost": 0}}
        runs[1] = dataclasses.replace(runs[1], cpu=leg)
        entry = pc.combined_run(runs).cpu["scaling"][0]
        self.assertEqual(entry["wall_s"], 2.5)  # median of 1, 2, 3, 9
        self.assertEqual((entry["timings"], entry["runs"]), (4, 2))
        self.assertEqual(entry["wall_s_range"], (1.0, 9.0))
        self.assertEqual(entry["field_build_s"], 7.0)  # median of 5, 7, 7, 7
        self.assertNotIn("repeats", entry)
        self.assertFalse(entry["flagged"])

    def test_traces_and_counts_come_from_the_latest_run(self) -> None:
        runs = [
            timed("old", "2026-11-01T10:00:00+00:00", 1.0),
            timed("new", "2026-11-02T10:00:00+00:00", 3.0),
        ]
        combined = pc.combined_run(runs)
        self.assertEqual(combined.folder.name, "new")
        self.assertEqual(combined.cpu["validation"]["n_lost"], 0)

    def test_runs_on_other_macos_are_left_out(self) -> None:
        """A macOS update brings a new Metal shader compiler."""
        runs = [
            timed("a", "2026-11-01T10:00:00+00:00", 1.0),
            timed("b", "2026-11-02T10:00:00+00:00", 3.0),
        ]
        old_machine = {**runs[0].record["machine"], "macos": "26.6"}
        runs[0] = dataclasses.replace(
            runs[0], record={**runs[0].record, "machine": old_machine}
        )
        (series,), warned = quietly(pc.select_series, runs)
        self.assertEqual(series.runs, 1)
        self.assertEqual(series.run.metal["scaling"][0]["wall_s"], 3.0)
        self.assertTrue(warned.rstrip().endswith("timings: a"), warned)

    def test_runs_with_other_ranks_are_left_out(self) -> None:
        runs = [
            timed("a", "2026-11-01T10:00:00+00:00", 1.0, ranks=10),
            timed("capped", "2026-11-02T10:00:00+00:00", 9.0, ranks=5),
            timed("b", "2026-11-03T10:00:00+00:00", 3.0, ranks=10),
        ]
        (series,), warned = quietly(pc.select_series, runs)
        self.assertEqual(series.runs, 2)
        self.assertEqual(series.run.cpu["scaling"][0]["wall_s"], 2.0)
        self.assertIn("capped", warned)

    def test_runs_with_other_gpu_host_code_are_left_out(self) -> None:
        # the same kernel, driven by other Python: its GPU timings differ
        runs = [
            timed("before", "2026-11-01T10:00:00+00:00", 9.0),
            timed("after", "2026-11-02T10:00:00+00:00", 3.0),
        ]
        runs = [
            dataclasses.replace(r, record={**r.record, "software": {"commit": c}})
            for r, c in zip(runs, ("c-before", "c-after"), strict=True)
        ]
        trees = {"c-before": "tree-1", "c-after": "tree-2"}
        with patch.object(pc, "gpu_host_code", trees.get):
            (series,), warned = quietly(pc.select_series, runs)
        self.assertEqual(series.runs, 1)
        self.assertEqual(series.run.metal["scaling"][0]["wall_s"], 3.0)
        self.assertIn("before", warned)


class TestGpuHostCode(unittest.TestCase):
    def test_tree_of_the_host_code_at_a_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)

            def git(*args: str) -> str:
                return subprocess.run(
                    ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                    cwd=repo,
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()

            git("init", "-q")
            host = repo / pc.GPU_HOST_CODE
            host.mkdir(parents=True)
            (host / "field.py").write_text("copy = True\n")
            (repo / "other.py").write_text("x = 1\n")
            git("add", ".")
            git("commit", "-q", "-m", "a")
            first = git("rev-parse", "HEAD")
            (repo / "other.py").write_text("x = 2\n")  # outside the host code
            git("commit", "-q", "-am", "b")
            second = git("rev-parse", "HEAD")
            (host / "field.py").write_text("copy = False\n")
            git("commit", "-q", "-am", "c")
            third = git("rev-parse", "HEAD")
            trees = [pc.gpu_host_code(c, repo) for c in (first, second, third)]
            self.assertIsNotNone(trees[0])
            self.assertEqual(trees[0], trees[1])
            self.assertNotEqual(trees[1], trees[2])
            self.assertIsNone(pc.gpu_host_code("0" * 40, repo))
            self.assertIsNone(pc.gpu_host_code(None, repo))


class TestCheckComparable(unittest.TestCase):
    def test_different_workloads_are_refused(self) -> None:
        runs = [
            run("a", "2026-11-01T10:00:00+00:00"),
            run("b", "2026-11-02T10:00:00+00:00", config="c1"),
        ]
        with self.assertRaisesRegex(ValueError, "different workloads"):
            pc.check_comparable(runs)

    def test_same_workload_passes(self) -> None:
        pc.check_comparable(
            [
                run("a", "2026-11-01T10:00:00+00:00"),
                run("b", "2026-11-02T10:00:00+00:00"),
            ]
        )


class TestLoadRuns(unittest.TestCase):
    def test_skips_incomplete_runs_and_sorts_by_date(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bench = Path(tmp)
            write_loss_run(bench, "z_first", created="2026-11-01T10:00:00+00:00")
            write_loss_run(bench, "a_second", created="2026-11-02T10:00:00+00:00")
            (bench / "crashed.incomplete").mkdir()
            (bench / "no_record").mkdir()
            runs, warned = quietly(pc.load_runs, bench)
        self.assertEqual([r.folder.name for r in runs], ["z_first", "a_second"])
        self.assertIn("crashed.incomplete", warned)
        self.assertIn("no_record", warned)
        self.assertEqual(json.dumps(runs[0].cpu)[:1], "{")


if __name__ == "__main__":
    unittest.main()
