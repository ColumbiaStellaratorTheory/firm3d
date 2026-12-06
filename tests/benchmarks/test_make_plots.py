import contextlib
import io
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock


from tooling import common as bc
from tooling import config
from tooling import fingerprints as fp
from tooling import kinds
import make_plots as mp
from tooling.plotting.common import ONE_CPU_TIMING, TIMING_NOTE, Headline
from tests.benchmarks.support import (
    LOSS_CONFIG,
    N,
    TMAX,
    collisional_final_states,
    final_states,
    loss_results,
    machine_record,
    marker_page,
    rng,
    run_make_plots,
    suite_file,
    write_collision_run,
    write_conservation_run,
    write_loss_run,
    write_run,
)
from tests.benchmarks.test_reference_runs import write_collisional_csv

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


class TestPlotters(unittest.TestCase):
    def test_every_kind_has_a_plotter(self) -> None:
        self.assertEqual(set(mp.PLOTTERS), set(kinds.KINDS))


class TestWorkloadSubtitle(unittest.TestCase):
    CFG = {
        **LOSS_CONFIG,
        "description": "alphas",
        "interpolation": {"resolution": 15, "degree": 3},
    }

    def workload(self, tol: float | dict[str, float]) -> str:
        """The subtitle of the config with this tracing.tol."""
        tracing = {"tmax_s": 1e-3, "tol": tol}
        return mp.workload(config.parse({**self.CFG, "tracing": tracing}), 1e-2)

    def test_one_tolerance_prints_once(self) -> None:
        self.assertIn("tol 1e-6 ·", self.workload(1e-6))

    def test_tolerances_by_leg_print_by_leg(self) -> None:
        self.assertIn(
            "tol 1e-8 CPU, 1e-7 GPU ·", self.workload({"cpu": 1e-8, "metal": 1e-7})
        )

    def test_tolerances_differing_past_print_precision_print_by_leg(self) -> None:
        # :g keeps 6 digits: the legs differ, so the subtitle must not merge them
        self.assertIn(" CPU, ", self.workload({"cpu": 1e-7, "metal": 1.0000001e-7}))


class TestDefaultBenchmarks(unittest.TestCase):
    def test_every_config_and_results_folder_but_the_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results"
            for name in ("filed", mp.ARCHIVE):
                (results / name).mkdir(parents=True)
            suite_file(root, "unrun", "config.yaml").write_text(
                "seed: 1\n"
            )  # in the suite, never run
            self.assertEqual(
                [d.name for d in mp.default_benchmarks(results, root)],
                ["filed", "unrun"],
            )


class TestPlaceholders(unittest.TestCase):
    """Before any run of the current suite, the tables say so."""

    def test_unrun_benchmarks_and_the_readme_get_placeholders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "results").mkdir()
            suite_file(root, "unrun", "config.yaml").write_text("seed: 1\n")
            suite_file(root, "unrun", "README.md").write_text(
                marker_page("summary", "physics")
            )
            (root / "README.md").write_text(marker_page("at-a-glance"))
            run_make_plots(root)
            page = suite_file(root, "unrun", "README.md").read_text()
            readme = (root / "README.md").read_text()
        self.assertEqual(page.count(mp.PLACEHOLDER), 2)  # every table
        self.assertIn(mp.GLANCE_EMPTY, readme)

    def test_a_first_plotted_benchmark_replaces_the_readme_placeholder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_loss_run(
                root / "results" / "loss-bench", "m4", created="2026-11-01T10:00Z"
            )
            (root / "README.md").write_text(
                "<!-- make_plots:at-a-glance -->\n"
                f"{mp.GLANCE_EMPTY}\n<!-- /make_plots:at-a-glance -->\n"
            )
            run_make_plots(root, ["loss-bench"])
            readme = (root / "README.md").read_text()
        self.assertNotIn("No runs of the current suite yet", readme)
        self.assertIn('<a href="suite/loss-bench/README.md">', readme)


class TestCurrentRuns(unittest.TestCase):
    """A benchmark keeps its name when its workload changes: only the runs
    of its config as it is now are plotted, the others named in a warning."""

    def test_runs_of_an_earlier_workload_are_left_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # a repository: input files relative to it, the benchmarks inside
            repo = Path(tmp)
            root = repo / "benchmarks"
            (repo / "field.nc").write_text("an equilibrium")
            cfg = {**LOSS_CONFIG, "boozmn_file": "field.nc"}
            suite_file(root, "bench", "config.yaml").write_text(
                json.dumps(cfg)
            )  # YAML reads JSON
            current = fp.workload_fingerprints(cfg, repo)
            old = {**current, "config": "an earlier config"}
            for name, prints, created in (
                ("now", current, "2026-11-02T10:00Z"),
                ("before", old, "2026-11-01T10:00Z"),
            ):
                write_loss_run(
                    root / "results" / "bench",
                    name,
                    created=created,
                    fingerprints={**prints, "metal_sources": "m0"},
                )
            err = io.StringIO()
            with (
                mock.patch.object(mp, "BENCH_DIR", root),
                contextlib.redirect_stderr(err),
            ):
                kept = mp.current_runs(
                    mp.load_runs(root / "results" / "bench"), "bench"
                )
        self.assertEqual([r.folder.name for r in kept], ["now"])
        self.assertIn(
            "1 run(s) of an earlier suite version or workload", err.getvalue()
        )
        self.assertIn("before", err.getvalue())

    def test_runs_of_an_earlier_suite_version_are_left_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results" / "gone"  # no config: filtered by version only
            write_run(
                results,
                "old",
                created="2026-11-01T10:00Z",
                tag="t",
                machine=machine_record(),
                config=LOSS_CONFIG,
                cpu={},
                metal={},
                arrays={},
                suite_version=bc.SUITE_VERSION - 1,
            )
            write_loss_run(results, "new", created="2026-11-02T10:00Z")
            with (
                mock.patch.object(mp, "BENCH_DIR", root),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                kept = mp.current_runs(mp.load_runs(results), "gone")
        self.assertEqual([r.folder.name for r in kept], ["new"])

    def test_runs_without_a_suite_version_are_left_out(self) -> None:
        # runs filed before suite versions existed (2026-12-03) record none
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = write_loss_run(
                root / "results" / "b", "a", created="2026-11-01T10:00Z"
            )
            record = json.loads((run / "run.json").read_text())
            del record["suite_version"]
            (run / "run.json").write_text(json.dumps(record))
            with (
                mock.patch.object(mp, "BENCH_DIR", root),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(
                    mp.current_runs(mp.load_runs(root / "results" / "b"), "b"), []
                )

    def test_a_benchmark_without_a_config_keeps_every_current_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_loss_run(root / "results" / "gone", "a", created="2026-11-01T10:00Z")
            with mock.patch.object(mp, "BENCH_DIR", root):
                runs = mp.load_runs(root / "results" / "gone")
                self.assertEqual(mp.current_runs(runs, "gone"), runs)


def glance_block(name: str, title: str, *rows: tuple[str, str, str]) -> str:
    """A glance-table block of one benchmark: (machine, speedup, physics) rows."""
    return mp.glance_block(
        name,
        title,
        {(i,): Headline(datetime(2026, 11, 1 + i), *row) for i, row in enumerate(rows)},
    )


def glance_readme(*blocks: str) -> str:
    """A README whose at-a-glance table holds the given blocks."""
    table = "\n".join([mp.GLANCE_OPEN, *blocks, mp.GLANCE_CLOSE])
    return (
        f"<!-- make_plots:at-a-glance -->\n{table}\n<!-- /make_plots:at-a-glance -->\n"
    )


class TestGlanceTable(unittest.TestCase):
    EARLY = datetime.fromisoformat("2026-11-01T10:00:00+00:00")
    LATE = datetime.fromisoformat("2026-11-03T10:00:00+00:00")

    def test_a_benchmark_spans_its_machines_rows(self) -> None:
        loss: dict[tuple[str | int, ...], Headline] = {
            ("a",): Headline(self.LATE, "Mac A", "6.7×", "lost +1%")
        }
        conservation: dict[tuple[str | int, ...], Headline] = {
            ("a",): Headline(self.LATE, "Mac A", "5.0×", "drift 2e-6"),
            ("b",): Headline(self.EARLY, "Mac B", "4.0×", "drift 3e-6"),
        }
        table = mp.glance_table(
            [("loss", "Loss", loss), ("cons", "Cons", conservation)]
        )
        lines = table.splitlines()
        self.assertTrue(table.startswith(mp.GLANCE_OPEN))
        self.assertTrue(table.endswith(mp.GLANCE_CLOSE))
        rows = [line for line in lines if line.startswith("<tr>")]
        # benchmarks in the order given; the title spans its machines' rows,
        # which follow their first run
        self.assertEqual(
            rows[0],
            '<tr><td rowspan="1"><a href="suite/loss/README.md">Loss</a></td>'
            "<td>Mac A</td><td>6.7×</td><td>lost +1%</td></tr>",
        )
        self.assertIn(
            '<td rowspan="2"><a href="suite/cons/README.md">Cons</a></td>'
            "<td>Mac B</td>",
            rows[1],
        )
        self.assertEqual(
            rows[2], "<tr><td>Mac A</td><td>5.0×</td><td>drift 2e-6</td></tr>"
        )
        self.assertEqual(table.count("<tbody>"), 2)  # one block per benchmark

    def test_cells_are_escaped(self) -> None:
        rows: dict[tuple[str | int, ...], Headline] = {
            ("a",): Headline(self.EARLY, "Mac <A> & co", "6.7×", "p < 0.05")
        }
        table = mp.glance_table([("b", "B & C", rows)])
        self.assertIn("Mac &lt;A&gt; &amp; co", table)
        self.assertIn("p &lt; 0.05", table)
        self.assertIn(">B &amp; C</a>", table)


class TestEndToEnd(unittest.TestCase):
    """make_plots.main over synthetic runs of both kinds and two machines."""

    @classmethod
    def setUpClass(cls) -> None:
        # the tests only read what it wrote: one make_plots run serves them all
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.results, cls.plots = root / "results", root / "suite"
        m1 = machine_record(
            chip="Apple M1", gpu_cores=7, model_identifier="MacBookAir10,1"
        )
        loss = cls.results / "loss-bench"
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
        cons = cls.results / "cons-bench"
        write_conservation_run(cons, "m4", created="2026-11-01T11:00:00+00:00")
        write_conservation_run(  # a Mac whose CPU leg was memory-capped
            cons,
            "m1",
            created="2026-11-02T11:00:00+00:00",
            tag="c",
            machine=m1,
            mpi_ranks=5,
        )
        suite_file(root, "loss-bench", "README.md").write_text(
            marker_page("summary", "physics")
        )
        suite_file(root, "cons-bench", "README.md").write_text(
            marker_page("summary", "agreement")
        )
        (root / "README.md").write_text(marker_page("at-a-glance"))
        cls.root = root
        cls.warned = run_make_plots(root)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_writes_every_figure(self) -> None:
        for figure in (
            "loss-bench/plots/scaling.png",
            "loss-bench/plots/validation.png",
            "loss-bench/plots/gpu_machines.png",
            "cons-bench/plots/drift_vs_tolerance.png",
            "cons-bench/plots/work_precision.png",
        ):
            self.assertGreater((self.plots / figure).stat().st_size, 10_000, figure)

    def test_fills_every_page(self) -> None:
        loss_page = suite_file(self.root, "loss-bench", "README.md").read_text()
        self.assertIn("Apple M1", loss_page)
        self.assertIn("fates differ", loss_page)  # the biased GPU, as numbers
        self.assertNotIn("FAIL", loss_page)
        cons_page = suite_file(self.root, "cons-bench", "README.md").read_text()
        self.assertIn("identical", cons_page)  # same synthetic drifts on both machines
        glance = (self.root / "README.md").read_text()
        self.assertIn(
            '<td rowspan="2"><a href="suite/loss-bench/README.md">'
            "Alpha losses</a></td>",
            glance,
        )
        self.assertIn(
            '<td rowspan="2"><a href="suite/cons-bench/README.md">'
            "Conservation</a></td>",
            glance,
        )
        self.assertIn("best median drift", glance)
        self.assertEqual(glance.count("<td>MacBook"), 4)  # 2 benchmarks x 2 machines
        self.assertEqual(glance.count("memory-capped"), 1)  # only the capped Mac

    def test_biased_gpu_is_not_graded(self) -> None:
        self.assertNotIn("physics check", self.warned)


class TestRepeatedRuns(unittest.TestCase):
    """A machine's runs combine: medians, the Runs column, the note."""

    def test_page_reports_medians_over_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            loss = root / "results" / "loss-bench"
            # CPU validation timings 140 s, 180 s, and a busy 900 s
            for i, (scale, busy) in enumerate(((7.0, 0.0), (9.0, 0.0), (45.0, 3.0))):
                write_loss_run(
                    loss,
                    f"run{i}",
                    created=f"2026-11-0{i + 1}T10:00:00+00:00",
                    cpu_wall_scale=scale,
                    conditions={"others_cores": busy, "thermal_state": "nominal"},
                )
            suite_file(root, "loss-bench", "README.md").write_text(
                marker_page("summary", "physics")
            )
            (root / "README.md").write_text(marker_page("at-a-glance"))
            run_make_plots(root)
            page = suite_file(root, "loss-bench", "README.md").read_text()
            glance = (root / "README.md").read_text()
        row = next(line for line in page.splitlines() if "MacBook" in line)
        self.assertIn("| 3 | 10 |", row)  # three runs, ten ranks
        self.assertIn("160.0 s / 20.0 s", row)  # the busy run left out
        self.assertIn(TIMING_NOTE, page)
        self.assertIn("3 runs", glance)

    def test_a_single_cpu_timing_is_named_in_the_glance_table(self) -> None:
        def glance_after(runs: int) -> str:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for i in range(runs):
                    write_loss_run(
                        root / "results" / "loss-bench",
                        f"run{i}",
                        created=f"2026-11-0{i + 1}T10:00:00+00:00",
                    )
                suite_file(root, "loss-bench", "README.md").write_text(
                    marker_page("summary", "physics")
                )
                (root / "README.md").write_text(marker_page("at-a-glance"))
                run_make_plots(root)
                return (root / "README.md").read_text()

        self.assertIn(ONE_CPU_TIMING, glance_after(1))
        self.assertNotIn(ONE_CPU_TIMING, glance_after(2))


class TestTwoLossBenchmarks(unittest.TestCase):
    """Each loss benchmark gets at-a-glance rows of its own, named by its title."""

    def test_glance_titles_name_their_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results"
            titled = {**LOSS_CONFIG, "glance_title": "Upstream losses"}
            write_loss_run(results / "untitled", "m4", created="2026-11-01T10:00:00Z")
            write_loss_run(
                results / "titled", "m4", created="2026-11-01T11:00:00Z", config=titled
            )
            (root / "README.md").write_text(marker_page("at-a-glance"))
            run_make_plots(root)
            glance = (root / "README.md").read_text()
        self.assertIn('<a href="suite/untitled/README.md">Alpha losses</a>', glance)
        self.assertIn('<a href="suite/titled/README.md">Upstream losses</a>', glance)
        self.assertEqual(glance.count("markers lost"), 2)


class TestLossBenchmarkWithoutLosses(unittest.TestCase):
    """With no marker lost, the survivors carry the page and the glance row."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cpu_states = final_states(N, TMAX, 0.0)
        gpu_states = final_states(N, TMAX, 0.0, offset=1)  # decorrelated
        write_run(
            root / "results" / "loss-bench",
            "m4",
            created="2026-11-01T10:00Z",
            tag="neil",
            machine=machine_record(),
            config=LOSS_CONFIG,
            cpu=loss_results(cpu_states, 7.0),
            metal=loss_results(gpu_states, 1.0),
            arrays={
                "cpu_final_states.npz": {"final_states": cpu_states},
                "metal_final_states.npz": {"final_states": gpu_states},
            },
        )
        suite_file(root, "loss-bench", "README.md").write_text(
            marker_page("summary", "physics", "survivors")
        )
        (root / "README.md").write_text(marker_page("at-a-glance"))
        run_make_plots(root)
        cls.root = root

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_writes_the_survivors_figure(self) -> None:
        figure = suite_file(self.root, "loss-bench", "plots/survivors.png")
        self.assertGreater(figure.stat().st_size, 10_000)

    def test_page_compares_the_survivors(self) -> None:
        page = suite_file(self.root, "loss-bench", "README.md").read_text()
        self.assertIn("no marker lost in either trace", page)
        self.assertIn("| Machine | Traces | Paired | s | pitch | energy error |", page)
        self.assertIn(f"| CPU vs GPU | {N:,} |", page)

    def test_glance_row_reports_the_survivors(self) -> None:
        glance = (self.root / "README.md").read_text()
        self.assertIn(
            "no marker lost on either backend; survivors at tmax: s KS p", glance
        )
        self.assertIn("energy error, median abs, CPU ", glance)


class TestPlottingNamedBenchmarks(unittest.TestCase):
    """Plotting some benchmarks keeps the other benchmarks' glance rows."""

    def test_other_rows_survive(self) -> None:
        other = glance_block(
            "upstream-saw",
            "Upstream SAW",
            ("M4", "46.8×", "markers lost +1%"),
            ("M1 Pro", "30.1×", "markers lost +2%"),
        )
        later = glance_block("zeta", "Zeta", ("M4", "2.0×", "markers lost +0%"))
        stale = glance_block("loss-bench", "Alpha losses", ("stale", "1.0×", "stale"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results"
            write_loss_run(results / "loss-bench", "m4", created="2026-11-01T10:00Z")
            (root / "README.md").write_text(glance_readme(stale, other, later))
            run_make_plots(root, ["loss-bench"])
            glance = (root / "README.md").read_text()
        self.assertNotIn("stale", glance)
        blocks = mp.GLANCE_BLOCK.findall(glance)
        self.assertEqual(len(blocks), 3)
        self.assertIn("suite/loss-bench/", blocks[0])  # ordered by benchmark name
        self.assertEqual(blocks[1:], [other, later])


class TestPlottingUnplottableBenchmarks(unittest.TestCase):
    """A named benchmark with nothing to plot keeps its glance row; a name
    typed with a trailing slash replaces its row rather than adding one."""

    STALE = glance_block("loss-bench", "Alpha losses", ("M4", "1.0×", "stale"))

    def plot(self, names: list[str], sanity: bool) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results"
            write_loss_run(
                results / "loss-bench", "m4", created="2026-11-01T10:00Z", sanity=sanity
            )
            (root / "README.md").write_text(glance_readme(self.STALE))
            run_make_plots(root, names)
            return (root / "README.md").read_text()

    def test_benchmark_with_no_passing_run_keeps_its_row(self) -> None:
        glance = self.plot(["loss-bench"], sanity=False)
        self.assertIn(self.STALE, glance)

    def test_trailing_slash_replaces_the_row(self) -> None:
        glance = self.plot(["loss-bench/"], sanity=True)
        self.assertNotIn("stale", glance)
        self.assertEqual(glance.count('href="suite/loss-bench/README.md"'), 1)


class TestCollisionBenchmark(unittest.TestCase):
    """A collisional benchmark: its figures, tables, reference, and glance row."""

    @classmethod
    def setUpClass(cls) -> None:
        # the tests only read what it wrote: one make_plots run serves them all
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.plots = root / "suite"
        results = root / "results" / "coll-bench"
        write_collision_run(results, "m4", created="2026-12-01T10:00:00Z")
        write_collision_run(  # a GPU that slows the alphas too little
            results,
            "m1",
            created="2026-12-02T10:00:00Z",
            tag="c",
            machine=machine_record(chip="Apple M1", model_identifier="Air10,1"),
            speed_shift=0.01,
        )
        data = root / "data"
        data.mkdir()
        write_collisional_csv(
            data / "coll.csv",
            rng(30).uniform(0.0, 1.0, (N, 4)),
            collisional_final_states(N, TMAX, offset=3),
        )
        (root / "references").mkdir()
        (root / "references" / "cuda.yaml").write_text(
            "label: CUDA\ndescription: a synthetic run\n"
            f"data_dir: {data}\nparticle_data:\n  coll-bench: coll.csv\n"
        )
        markers = ("summary", "distributions", "reference")
        suite_file(root, "coll-bench", "README.md").write_text(marker_page(*markers))
        (root / "README.md").write_text(marker_page("at-a-glance"))
        cls.root = root
        run_make_plots(root)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_writes_every_figure(self) -> None:
        for figure in ("scaling.png", "gpu_machines.png", "distributions.png"):
            path = self.plots / "coll-bench" / "plots" / figure
            self.assertGreater(path.stat().st_size, 10_000, figure)

    def test_fills_the_page(self) -> None:
        page = suite_file(self.root, "coll-bench", "README.md").read_text()
        self.assertEqual(page.count("| CPU vs GPU |"), 2)  # one per machine
        self.assertEqual(page.count("| CUDA double vs GPU |"), 2)
        self.assertIn("sha256", page)
        self.assertIn("KS D", page)

    def test_glance_row_reports_the_speed_shift(self) -> None:
        glance = (self.root / "README.md").read_text()
        self.assertIn(
            '<a href="suite/coll-bench/README.md">Collisional alphas</a>', glance
        )
        (block,) = mp.GLANCE_BLOCK.findall(glance)
        m4, m1 = (line for line in block.splitlines() if line.startswith("<tr>"))
        self.assertIn("mean speed at tmax vs CPU", m4)
        self.assertIn("; vs CUDA ", m4)  # and against the reference run
        self.assertIn("(95% CI +", m1)  # the M1's shift of 0.01 v0 is resolved

    def test_a_speed_shift_flags_the_speedup(self) -> None:
        glance = (self.root / "README.md").read_text()
        (block,) = mp.GLANCE_BLOCK.findall(glance)
        m4, m1 = (line for line in block.splitlines() if line.startswith("<tr>"))
        flag = "not like for like: at tol 1e-6 the CPU and GPU mean speeds"
        self.assertNotIn(flag, m4)  # its backends agree
        self.assertIn(flag, m1)
        page = suite_file(self.root, "coll-bench", "README.md").read_text()
        summary = page[: page.index("<!-- /make_plots:summary -->")]
        self.assertEqual(summary.count("**Speedup not like for like**"), 1)
        self.assertIn("Apple M1", summary[summary.index("**Speedup not") :])


if __name__ == "__main__":
    unittest.main()
