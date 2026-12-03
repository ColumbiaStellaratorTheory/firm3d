import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from tooling.analysis import reference_runs as refs
from tests.benchmarks.support import (
    N,
    TMAX,
    final_states,
    rng,
    run_make_plots,
    suite_file,
    write_loss_run,
)

ENTRY: dict[str, Any] = {
    "label": "CUDA",
    "description": "a  synthetic\n  reference run",
    "data_dir": "~/nowhere",
    "particle_data": {"loss-bench": "loss_particle_data.csv"},
}


def write_reference_csv(
    path: Path, starts: np.ndarray, double: np.ndarray, single: np.ndarray
) -> None:
    """A reference CSV in upstream's layout: unnamed index, starts, both traces."""
    header = ["", *refs.START_COLUMNS] + [
        f"{c}_{suffix}" for suffix in ("dbl", "flt") for c in refs.END_COLUMNS
    ]
    rows = np.column_stack([np.arange(len(starts)), starts, double, single])
    np.savetxt(path, rows, delimiter=",", header=",".join(header), comments="")


def reference_in(data_dir: Path) -> refs.Reference:
    return refs.Reference.from_entry("synthetic", {**ENTRY, "data_dir": str(data_dir)})


def write_collisional_csv(path: Path, starts: np.ndarray, final: np.ndarray) -> None:
    """A collisional example's CSV: starts, one unsuffixed trace, v_end."""
    header = ["", *refs.START_COLUMNS, *refs.END_COLUMNS, refs.SPEED_COLUMN]
    rows = np.column_stack([np.arange(len(starts)), starts, final])
    np.savetxt(path, rows, delimiter=",", header=",".join(header), comments="")


class TestReferenceEntry(unittest.TestCase):
    def test_reads_an_entry(self) -> None:
        ref = refs.Reference.from_entry("synthetic", ENTRY)
        self.assertEqual(ref.label, "CUDA")
        self.assertEqual(ref.description, "a synthetic reference run")
        self.assertEqual(ref.data_dir, Path.home() / "nowhere")
        self.assertEqual(ref.particle_data, {"loss-bench": "loss_particle_data.csv"})

    def test_misspelt_key_fails_at_load(self) -> None:
        entry = {k: v for k, v in ENTRY.items() if k != "data_dir"} | {"datadir": "x"}
        with self.assertRaisesRegex(
            ValueError, r"missing \['data_dir'\].*\['datadir'\]"
        ):
            refs.Reference.from_entry("synthetic", entry)

    def test_the_repository_files_load(self) -> None:
        names = [r.name for r in refs.load_references()]
        self.assertIn("perlmutter-a100", names)


class TestReferenceFor(unittest.TestCase):
    def test_benchmark_without_a_reference(self) -> None:
        self.assertIsNone(refs.reference_for("other", [reference_in(Path("."))]))

    def test_benchmark_with_one(self) -> None:
        ref = reference_in(Path("."))
        self.assertIs(refs.reference_for("loss-bench", [ref]), ref)

    def test_two_references_of_one_benchmark_raise(self) -> None:
        ref = reference_in(Path("."))
        with self.assertRaisesRegex(ValueError, "several reference runs"):
            refs.reference_for("loss-bench", [ref, ref])


class TestLoadTraces(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.starts = rng(10).uniform(0.0, 1.0, (N, 4))
        self.double = final_states(N, TMAX, 0.1, offset=11)
        self.single = final_states(N, TMAX, 0.1, offset=12)
        csv = self.dir / "loss_particle_data.csv"
        write_reference_csv(csv, self.starts, self.double, self.single)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_absent_data_give_none(self) -> None:
        self.assertIsNone(
            refs.load_traces(reference_in(self.dir / "x"), "loss-bench", N)
        )

    def test_first_n_particles_in_final_state_layout(self) -> None:
        data = refs.load_traces(reference_in(self.dir), "loss-bench", N // 2)
        assert data is not None
        np.testing.assert_array_equal(data.starts, self.starts[: N // 2])
        np.testing.assert_array_equal(data.traces["double"], self.double[: N // 2])
        np.testing.assert_array_equal(data.traces["single"], self.single[: N // 2])
        self.assertEqual(len(data.sha256), 64)

    def test_too_few_particles_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, f"{N} particles, the benchmark traces"):
            refs.load_traces(reference_in(self.dir), "loss-bench", N + 1)

    def test_missing_column_raises(self) -> None:
        csv = self.dir / "loss_particle_data.csv"
        lines = csv.read_text().splitlines()
        csv.write_text("\n".join([lines[0].replace("vpar_end_flt", "v"), *lines[1:]]))
        with self.assertRaisesRegex(ValueError, "vpar_end_flt"):
            refs.load_traces(reference_in(self.dir), "loss-bench", N)


class TestTable(unittest.TestCase):
    def test_biased_gpu_stands_out_against_the_reference(self) -> None:
        double = final_states(N, TMAX, 0.1)
        gpu = double.copy()
        gpu[N // 10 : N // 10 + 30, 0] = 0.5 * TMAX  # 30 extra GPU losses
        data = refs.ReferenceTraces(
            path=Path("ref_particle_data.csv"),
            sha256="ab" * 32,
            starts=np.zeros((N, 4)),
            traces={"double": double, "single": double},
        )
        ref = reference_in(Path("."))
        text = refs.table(ref, data, ["Mac A"], [(double, gpu)], TMAX)
        header, _, row = text.splitlines()[:3]
        self.assertEqual(
            header,
            "| Machine | CUDA double vs CPU | CUDA double vs GPU "
            "| CUDA single vs GPU |",
        )
        cpu_cell, gpu_cell, single_cell = row.split(" | ")[1:]
        self.assertEqual(cpu_cell, "identical")
        self.assertTrue(gpu_cell.startswith("30 fates differ (0 / 30)"))
        self.assertTrue(single_cell.startswith("30 fates differ (0 / 30)"))
        prose = " ".join(text.split("\n\n", 1)[1].split())
        self.assertIn(
            "CUDA double vs CUDA single, the same 400 particles: identical.", prose
        )
        self.assertIn("`ref_particle_data.csv` (sha256 `abababababab`)", prose)
        notes = text.split("\n\n", 1)[1].splitlines()
        self.assertTrue(all(len(line) <= refs.PROSE_WIDTH for line in notes))


class TestMakePlotsReference(unittest.TestCase):
    """make_plots fills the reference table, or leaves it alone without the data."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_loss_run(
            self.root / "results" / "loss-bench", "m4", created="2026-11-01T10:00:00Z"
        )
        markers = ("summary", "physics", "reference")
        self.page = suite_file(self.root, "loss-bench", "README.md")
        self.page.write_text(
            "".join(
                f"<!-- make_plots:{m} -->\nstale\n<!-- /make_plots:{m} -->\n"
                for m in markers
            )
        )
        self.data = self.root / "data"
        self.data.mkdir()
        (self.root / "references").mkdir()
        (self.root / "references" / "synthetic.yaml").write_text(
            "label: CUDA\ndescription: a synthetic run\n"
            f"data_dir: {self.data}\n"
            "particle_data:\n  loss-bench: loss_particle_data.csv\n"
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_make_plots(self) -> str:
        return run_make_plots(self.root)

    def block(self, name: str) -> str:
        """What lies between a marker pair of the page."""
        text = self.page.read_text()
        start, end = f"<!-- make_plots:{name} -->", f"<!-- /make_plots:{name} -->"
        return text[text.index(start) + len(start) : text.index(end)]

    def test_fills_the_reference_table(self) -> None:
        states = final_states(N, TMAX, 0.1)  # the synthetic run's CPU and GPU states
        write_reference_csv(
            self.data / "loss_particle_data.csv", np.zeros((N, 4)), states, states
        )
        self.assertNotIn("reference", self.run_make_plots())
        block = self.block("reference")
        self.assertIn("| Machine | CUDA double vs CPU |", block)
        self.assertIn("identical", block)
        self.assertNotIn("stale", block)

    def test_absent_data_warn_and_leave_the_table(self) -> None:
        warned = self.run_make_plots()
        self.assertIn("left as last written", warned)
        self.assertEqual(self.block("reference"), "\nstale\n")
        self.assertNotIn("stale", self.block("physics"))  # the rest is refreshed


class TestLoadCollisionalTraces(unittest.TestCase):
    def test_one_double_trace_with_speeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            starts = rng(20).uniform(0.0, 1.0, (N, 4))
            final = rng(21).uniform(0.0, 1.0, (N, 6))
            write_collisional_csv(Path(tmp) / "coll.csv", starts, final)
            ref = refs.Reference.from_entry(
                "synthetic",
                {**ENTRY, "data_dir": tmp, "particle_data": {"coll": "coll.csv"}},
            )
            data = refs.load_traces(ref, "coll", N // 2)
            assert data is not None
            self.assertEqual(list(data.traces), ["double"])
            np.testing.assert_array_equal(data.starts, starts[: N // 2])
            np.testing.assert_array_equal(
                data.collisional_final_states(), final[: N // 2]
            )

    def test_a_cartesian_file_maps_its_ends_to_the_flux_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            starts = rng(22).uniform(1.0, 2.0, (N, 4))  # x, y, z, vpar
            ends = rng(23).uniform(1.0, 2.0, (N, 6))  # t, x, y, z, vpar, v
            header = [
                "",
                *refs.CARTESIAN_START_COLUMNS,
                *refs.CARTESIAN_END_COLUMNS,
                refs.SPEED_COLUMN,
            ]
            rows = np.column_stack([np.arange(N), starts, ends])
            path = Path(tmp) / "cart.csv"
            np.savetxt(path, rows, delimiter=",", header=",".join(header), comments="")
            ref = refs.Reference.from_entry(
                "synthetic",
                {**ENTRY, "data_dir": tmp, "particle_data": {"cart": "cart.csv"}},
            )
            data = refs.load_traces(ref, "cart", N)
            assert data is not None
            self.assertEqual(data.coordinates, "cartesian")
            np.testing.assert_array_equal(data.starts, starts)
            with self.assertRaisesRegex(ValueError, "need a flux_label"):
                data.collisional_final_states()

            def radius(rphiz: np.ndarray) -> np.ndarray:  # a stand-in label
                return rphiz[:, 0]

            final = data.collisional_final_states(radius)
            np.testing.assert_array_equal(final[:, [0, 4, 5]], ends[:, [0, 4, 5]])
            np.testing.assert_allclose(final[:, 1], np.hypot(ends[:, 1], ends[:, 2]))
            self.assertTrue(np.all(np.isnan(final[:, 2:4])))

    def test_a_loss_file_has_no_collisional_states(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            starts = rng(10).uniform(0.0, 1.0, (N, 4))
            states = final_states(N, TMAX, 0.1, offset=11)
            write_reference_csv(Path(tmp) / "l.csv", starts, states, states)
            ref = refs.Reference.from_entry(
                "synthetic",
                {**ENTRY, "data_dir": tmp, "particle_data": {"l": "l.csv"}},
            )
            data = refs.load_traces(ref, "l", N)
            assert data is not None
            with self.assertRaisesRegex(ValueError, "no v_end"):
                data.collisional_final_states()


if __name__ == "__main__":
    unittest.main()
