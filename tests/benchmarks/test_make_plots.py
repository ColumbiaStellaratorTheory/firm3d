import contextlib
import io
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock


import make_plots as mp
from plot_common import Headline
from tests.benchmarks.support import (
    LOSS_CONFIG,
    N,
    TMAX,
    final_states,
    machine_record,
    write_conservation_run,
    write_loss_run,
)

PAGE = (
    "intro\n<!-- make_plots:summary -->\nstale\n<!-- /make_plots:summary -->\noutro\n"
)


class TestFillPage(unittest.TestCase):
    def test_replaces_between_markers_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "b.md"
            page.write_text(PAGE)
            mp.fill_page(page, {"summary": "| table |"})
            text = page.read_text()
        self.assertEqual(
            text,
            "intro\n<!-- make_plots:summary -->\n| table |\n"
            "<!-- /make_plots:summary -->\noutro\n",
        )

    def test_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "b.md"
            page.write_text(PAGE)
            mp.fill_page(page, {"summary": "| table |"})
            once = page.read_text()
            mp.fill_page(page, {"summary": "| table |"})
            self.assertEqual(page.read_text(), once)

    def test_missing_markers_or_page_only_warn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "b.md"
            page.write_text(PAGE)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                mp.fill_page(page, {"physics": "| table |"})
                mp.fill_page(Path(tmp) / "missing.md", {"summary": "| t |"})
            self.assertEqual(page.read_text(), PAGE)
        self.assertIn("make_plots:physics", err.getvalue())
        self.assertIn("missing.md", err.getvalue())


class TestDefaultBenchmarks(unittest.TestCase):
    def test_skips_the_archive_and_superseded_benchmarks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results"
            for name in ("old", "old-v2", "other", mp.ARCHIVE):
                (results / name).mkdir(parents=True)
            (root / "old.yaml").write_text("seed: 1\n")
            (root / "old-v2.yaml").write_text("supersedes: old\nseed: 1\n")
            (root / "other.yaml").write_text("seed: 1\n")
            self.assertEqual(
                [d.name for d in mp.default_benchmarks(results, root)],
                ["old-v2", "other"],
            )


class TestGlanceTable(unittest.TestCase):
    def test_rows_by_first_run_and_dashes_for_missing_benchmarks(self) -> None:
        early = datetime.fromisoformat("2026-11-01T10:00:00+00:00")
        late = datetime.fromisoformat("2026-11-03T10:00:00+00:00")
        loss: dict[tuple[str | int, ...], Headline] = {
            ("a",): Headline(late, "Mac A", {"Loss": "6.7×"}, late)
        }
        conservation: dict[tuple[str | int, ...], Headline] = {
            ("a",): Headline(late, "Mac A", {"Drift": "2e-6"}, late),
            ("b",): Headline(early, "Mac B", {"Drift": "3e-6"}, early),
        }
        lines = mp.glance_table([loss, conservation]).splitlines()
        self.assertEqual(lines[0], "| Machine | Loss | Drift |")
        self.assertEqual(lines[2], "| Mac B | — | 3e-6 |")
        self.assertEqual(lines[3], "| Mac A | 6.7× | 2e-6 |")
        self.assertEqual(len(lines), 4)  # a bare table, no markdownlint comments

    def test_row_named_as_in_the_latest_run(self) -> None:
        # the label carries the macOS version, upgraded between the two runs
        early = datetime.fromisoformat("2026-11-01T10:00:00+00:00")
        late = datetime.fromisoformat("2026-11-03T10:00:00+00:00")
        loss: dict[tuple[str | int, ...], Headline] = {
            ("a",): Headline(early, "Mac A · macOS 26", {"Loss": "6.7×"}, early)
        }
        conservation: dict[tuple[str | int, ...], Headline] = {
            ("a",): Headline(early, "Mac A · macOS 27", {"Drift": "2e-6"}, late)
        }
        lines = mp.glance_table([loss, conservation]).splitlines()
        self.assertEqual(lines[2], "| Mac A · macOS 27 | 6.7× | 2e-6 |")


class TestEndToEnd(unittest.TestCase):
    """make_plots.main over synthetic runs of both kinds and two machines."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.results, self.plots = root / "results", root / "plots"
        m1 = machine_record(
            chip="Apple M1", gpu_cores=7, model_identifier="MacBookAir10,1"
        )
        loss = self.results / "loss-bench"
        write_loss_run(loss, "m4", created="2026-11-01T10:00:00+00:00")
        biased = final_states(N, TMAX, 0.1)
        biased[N // 10 : N // 10 + 40, 0] = 0.5 * TMAX  # 40 extra GPU losses
        write_loss_run(
            loss,
            "m1",
            created="2026-11-02T10:00:00+00:00",
            tag="c",
            machine=m1,
            gpu_states=biased,
        )
        cons = self.results / "cons-bench"
        write_conservation_run(cons, "m4", created="2026-11-01T11:00:00+00:00")
        write_conservation_run(  # a Mac whose CPU leg was memory-capped
            cons,
            "m1",
            created="2026-11-02T11:00:00+00:00",
            tag="c",
            machine=m1,
            mpi_ranks=5,
        )
        for page, markers in (
            ("loss-bench.md", ("summary", "physics")),
            ("cons-bench.md", ("summary", "agreement")),
            ("README.md", ("at-a-glance",)),
        ):
            text = "".join(
                f"<!-- make_plots:{m} -->\n<!-- /make_plots:{m} -->\n" for m in markers
            )
            (root / page).write_text(text)
        self.root = root
        err, out = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(mp, "RESULTS_DIR", self.results),
            mock.patch.object(mp, "PLOTS_DIR", self.plots),
            mock.patch.object(mp, "BENCH_DIR", root),
            contextlib.redirect_stderr(err),
            contextlib.redirect_stdout(out),
        ):
            mp.main([])
        self.warned = err.getvalue()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_writes_every_figure(self) -> None:
        for figure in (
            "loss-bench/scaling.png",
            "loss-bench/validation.png",
            "loss-bench/gpu_machines.png",
            "cons-bench/drift_vs_tolerance.png",
            "cons-bench/work_precision.png",
        ):
            self.assertGreater((self.plots / figure).stat().st_size, 10_000, figure)

    def test_fills_every_page(self) -> None:
        loss_page = (self.root / "loss-bench.md").read_text()
        self.assertIn("Apple M1", loss_page)
        self.assertIn("fates differ", loss_page)  # the biased GPU, as numbers
        self.assertNotIn("FAIL", loss_page)
        cons_page = (self.root / "cons-bench.md").read_text()
        self.assertIn("identical", cons_page)  # same synthetic drifts on both machines
        glance = (self.root / "README.md").read_text()
        self.assertIn("Alpha losses: speedup", glance)
        self.assertIn("Conservation: best median drift", glance)
        self.assertEqual(glance.count("| MacBook"), 2)
        self.assertEqual(glance.count("memory-capped"), 1)  # only the capped Mac

    def test_biased_gpu_is_not_graded(self) -> None:
        self.assertNotIn("physics check", self.warned)


class TestTwoLossBenchmarks(unittest.TestCase):
    """Each loss benchmark gets at-a-glance columns of its own."""

    def test_glance_titles_keep_their_columns_apart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results"
            titled = {**LOSS_CONFIG, "glance_title": "Upstream losses"}
            write_loss_run(results / "untitled", "m4", created="2026-11-01T10:00:00Z")
            write_loss_run(
                results / "titled", "m4", created="2026-11-01T11:00:00Z", config=titled
            )
            (root / "README.md").write_text(
                "<!-- make_plots:at-a-glance -->\n<!-- /make_plots:at-a-glance -->\n"
            )
            with (
                mock.patch.object(mp, "RESULTS_DIR", results),
                mock.patch.object(mp, "PLOTS_DIR", root / "plots"),
                mock.patch.object(mp, "BENCH_DIR", root),
                contextlib.redirect_stderr(io.StringIO()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                mp.main([])
            header = (root / "README.md").read_text().splitlines()[1]
        self.assertIn("| Alpha losses: speedup", header)
        self.assertIn("| Upstream losses: speedup", header)
        self.assertEqual(header.count("markers lost"), 2)


if __name__ == "__main__":
    unittest.main()
