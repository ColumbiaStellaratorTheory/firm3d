"""Tests of the loss-convergence study's config and analysis (no tracing)."""

import contextlib
import copy
import io
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from ruamel.yaml import YAML

from tooling import common as bc
from tooling.convergence import report
from tooling.convergence import study as st
from tests.benchmarks.support import CONFIG, N, SEED, TMAX, final_states, rng

STUDY_CONFIG = bc.BENCH_DIR / "studies" / "loss-convergence" / "config.yaml"
LOST_FRACTION = float(CONFIG["lost_fraction"])
FIELD_COLUMNS = 6
SYNTHETIC_STUDY: dict[str, Any] = {
    "description": "synthetic study",
    "field_error": {"npoints": 50, "s_min": 0.01, "seed": SEED},
    "cases": {
        "toy": {
            "benchmark": "alpha-loss-wistell-a",
            "nparticles": N,
            "tmax_s": TMAX,
            "scan_tol": 1e-6,
            "runs": {
                "gpu-16": {"backend": "metal", "resolution": 16, "tol": 1e-6},
                "gpu-32": {"backend": "metal", "resolution": 32, "tol": 1e-6},
                "gpu-16-nudged": {
                    "backend": "metal",
                    "resolution": 16,
                    "tol": 1e-6,
                    "nudge_s_rel": 2.4e-7,
                },
                "cpu-16": {"backend": "cpu", "resolution": 16, "tol": 1e-6, "ranks": 2},
                "cpu-16-tol1e-8": {
                    "backend": "cpu",
                    "resolution": 16,
                    "tol": 1e-8,
                    "ranks": 2,
                },
            },
            "comparisons": [
                {"a": "gpu-16", "b": "gpu-16-nudged", "isolates": "floor: nudged"},
                {"a": "gpu-32", "b": "gpu-16", "isolates": "(b) GPU table"},
                {"a": "cpu-16", "b": "gpu-16", "isolates": "(c) GPU vs CPU"},
                {"a": "cpu-16-tol1e-8", "b": "cpu-16", "isolates": "(d) CPU tol"},
            ],
        }
    },
}


def synthetic_study() -> dict[str, Any]:
    """A fresh copy of the synthetic study config, for tests to alter."""
    return copy.deepcopy(SYNTHETIC_STUDY)


class TestStudyConfig(unittest.TestCase):
    def test_the_study_config_parses_and_names_suite_benchmarks(self) -> None:
        study = st.Study.from_config(bc.load_config(STUDY_CONFIG))
        suite = bc.suite_benchmarks()
        for case in study.cases.values():
            self.assertIn(case.benchmark, suite)
            self.assertTrue(case.comparisons)

    def test_run_defaults(self) -> None:
        spec = st.RunSpec.from_entry(
            "g", {"backend": "metal", "resolution": 24, "tol": 1e-6}
        )
        self.assertEqual(spec.table_from, "radial_interpolant")
        self.assertEqual((spec.nudge_s_rel, spec.ranks), (0.0, 1))

    def test_unknown_or_missing_keys_fail(self) -> None:
        cfg = synthetic_study()
        cfg["cases"]["toy"]["runs"]["gpu-16"]["resolutoin"] = 16
        with self.assertRaisesRegex(st.StudyConfigError, "resolutoin"):
            st.Study.from_config(cfg)
        cfg = synthetic_study()
        del cfg["cases"]["toy"]["scan_tol"]
        with self.assertRaisesRegex(st.StudyConfigError, "scan_tol"):
            st.Study.from_config(cfg)

    def test_backend_specific_keys_fail_on_the_other_backend(self) -> None:
        for entry in (
            {"backend": "cpu", "resolution": 8, "tol": 1e-6, "table_from": "x"},
            {"backend": "metal", "resolution": 8, "tol": 1e-6, "ranks": 4},
            {"backend": "cuda", "resolution": 8, "tol": 1e-6},
            {"backend": "metal", "resolution": 8, "tol": 0.0},
        ):
            with self.subTest(entry=entry), self.assertRaises(st.StudyConfigError):
                st.RunSpec.from_entry("r", entry)

    def test_comparison_of_unknown_run_fails(self) -> None:
        cfg = synthetic_study()
        cfg["cases"]["toy"]["comparisons"].append(
            {"a": "gpu-16", "b": "gpu-99", "isolates": "x"}
        )
        with self.assertRaisesRegex(st.StudyConfigError, "gpu-99"):
            st.Study.from_config(cfg)

    def test_benchmark_config_overrides_field_and_tolerance_only(self) -> None:
        base = bc.load_config(bc.config_path("alpha-loss-wistell-a"))
        before = copy.deepcopy(base)
        spec = st.RunSpec.from_entry(
            "g", {"backend": "metal", "resolution": 80, "tol": 1e-7}
        )
        cfg = spec.benchmark_config(base)
        self.assertEqual(base, before)  # the base is left as it was
        self.assertEqual(cfg["interpolation"]["resolution"], 80)
        self.assertEqual(bc.tracing_tol(cfg, "metal"), 1e-7)
        self.assertEqual(bc.gpu_table_from(cfg), "radial_interpolant")
        self.assertEqual(cfg["seed"], base["seed"])
        self.assertEqual(cfg["particle"], base["particle"])
        bc.validate_workload(cfg)

    def test_field_error_points_are_seeded_and_in_range(self) -> None:
        fe = st.Study.from_config(synthetic_study()).field_error
        points = fe.points()
        np.testing.assert_array_equal(points, fe.points())
        self.assertEqual(points.shape, (fe.npoints, 3))
        self.assertTrue(np.all((points[:, 0] >= fe.s_min) & (points[:, 0] <= 1.0)))


class TestLossFraction(unittest.TestCase):
    def test_clopper_pearson_known_values(self) -> None:
        # k = 0: the upper bound solves (1 - p)^n = alpha / 2 exactly
        low, high = st.clopper_pearson(0, 10, 0.95)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 1 - 0.025 ** (1 / 10), places=12)
        low, high = st.clopper_pearson(10, 10, 0.95)
        self.assertAlmostEqual(low, 0.025 ** (1 / 10), places=12)
        self.assertEqual(high, 1.0)

    def test_clopper_pearson_is_symmetric_and_contains_the_estimate(self) -> None:
        low, high = st.clopper_pearson(45, 5000, 0.95)
        low_c, high_c = st.clopper_pearson(5000 - 45, 5000, 0.95)
        self.assertAlmostEqual(low, 1 - high_c, places=12)
        self.assertAlmostEqual(high, 1 - low_c, places=12)
        self.assertLess(low, 45 / 5000)
        self.assertGreater(high, 45 / 5000)

    def test_clopper_pearson_rejects_impossible_counts(self) -> None:
        for k, n in ((-1, 10), (11, 10), (0, 0)):
            with self.subTest(k=k, n=n), self.assertRaises(ValueError):
                st.clopper_pearson(k, n, 0.95)

    def test_loss_fraction_counts_float32_survivors_as_survivors(self) -> None:
        states = final_states(N, TMAX, LOST_FRACTION)
        loss = st.loss_fraction(states, TMAX)
        self.assertEqual(loss.n_lost, int(LOST_FRACTION * N), f"seed {SEED}")
        self.assertEqual(loss.nparticles, N)
        self.assertLess(loss.low, loss.fraction)
        self.assertGreater(loss.high, loss.fraction)


class TestMarkers(unittest.TestCase):
    def setUp(self) -> None:
        generator = rng()
        self.points = generator.uniform(0.0, 1.0, (N, 3))
        self.vpar = generator.uniform(-1.0, 1.0, N)

    def test_digest_changes_with_any_marker(self) -> None:
        digest = st.ensemble_digest(self.points, self.vpar)
        self.assertEqual(digest, st.ensemble_digest(self.points.copy(), self.vpar))
        other = self.vpar.copy()
        other[-1] = np.nextafter(other[-1], 2.0)
        self.assertNotEqual(digest, st.ensemble_digest(self.points, other))

    def test_nudge_scales_s_only_and_copies(self) -> None:
        before = self.points.copy()
        out = st.nudged(self.points, 1e-3)
        np.testing.assert_array_equal(self.points, before)
        # rtol: a product's rounding, a few float64 ulps
        np.testing.assert_allclose(out[:, 0], before[:, 0] * 1.001, rtol=1e-15)
        np.testing.assert_array_equal(out[:, 1:], before[:, 1:])

    def test_a_nudge_of_two_ulps_survives_float32_rounding(self) -> None:
        nudge = 2.4e-7  # the study's: about two float32 ulps
        s = self.points[:, 0].astype(np.float32)
        moved = st.nudged(self.points, nudge)[:, 0].astype(np.float32)
        self.assertTrue(np.all(moved != s), f"seed {SEED}")

    def test_check_same_markers_names_the_odd_run(self) -> None:
        st.check_same_markers({"a": "x", "b": "x"})
        st.check_same_markers({})
        with self.assertRaisesRegex(ValueError, r"\['c'\]"):
            st.check_same_markers({"a": "x", "b": "x", "c": "y"})


class TestComparisons(unittest.TestCase):
    def test_compare_runs_skips_missing_runs(self) -> None:
        a = final_states(N, TMAX, LOST_FRACTION)
        b = a.copy()
        b[N - 1, 0] = 0.5 * TMAX  # one more marker lost in b
        specs = [
            st.ComparisonSpec("a", "b", "x"),
            st.ComparisonSpec("a", "missing", "y"),
        ]
        checks = st.compare_runs({"a": a, "b": b}, specs, TMAX)
        self.assertEqual(len(checks), 1)
        spec, c = checks[0]
        self.assertEqual(spec.isolates, "x")
        self.assertEqual((c.only_a, c.only_b), (0, 1))


class TestFloor(unittest.TestCase):
    def test_floor_is_a_pair_differing_only_in_the_nudge(self) -> None:
        runs = st.Study.from_config(synthetic_study()).cases["toy"].runs
        self.assertTrue(report.is_floor(runs["gpu-16"], runs["gpu-16-nudged"]))
        self.assertFalse(report.is_floor(runs["gpu-32"], runs["gpu-16-nudged"]))
        self.assertFalse(report.is_floor(runs["gpu-32"], runs["gpu-16"]))


class TestColumnErrors(unittest.TestCase):
    def test_errors_are_scaled_by_each_columns_largest_value(self) -> None:
        exact = np.array([[1.0, 10.0], [2.0, -20.0]])
        approx = exact + np.array([[0.02, 0.0], [0.0, 2.0]])
        err = st.column_errors(approx, exact)
        np.testing.assert_allclose(err["max"], [0.01, 0.1], rtol=1e-12)
        np.testing.assert_allclose(
            err["rms"], [0.01 / np.sqrt(2), 0.1 / np.sqrt(2)], rtol=1e-12
        )

    def test_shapes_must_match(self) -> None:
        with self.assertRaises(ValueError):
            st.column_errors(np.zeros((3, 2)), np.zeros((3, 3)))


def write_synthetic_runs(out: Path, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """File every run of the synthetic study's case as run.py would, each
    with its own synthetic fates; returns their final states."""
    case = st.Study.from_config(cfg).cases["toy"]
    finals = {}
    for i, (name, spec) in enumerate(case.runs.items()):
        states = final_states(N, TMAX, LOST_FRACTION)
        # each run loses i further markers, from the survivors' end
        states[N - i :, 0] = 0.5 * TMAX
        record: dict[str, Any] = {
            "case": case.name,
            "run": name,
            "spec": {
                "backend": spec.backend,
                "resolution": spec.resolution,
                "tol": spec.tol,
                "table_from": spec.table_from,
                "nudge_s_rel": spec.nudge_s_rel,
                "ranks": spec.ranks,
            },
            "nparticles": N,
            "tmax_s": TMAX,
            "ensemble_sha256": "same markers",
            "trace": {"wall_s": 1.0 + i},
            "n_lost": int(bc.n_lost([s[None, :] for s in states], TMAX)),
        }
        if spec.backend == "metal":
            err = {"max": [1e-3 / spec.resolution] * FIELD_COLUMNS}
            err["rms"] = err["max"]
            record["field_error"] = {"vs_radial_interpolant": err}
        (out / case.name).mkdir(parents=True, exist_ok=True)
        bc.write_results(out / case.name / f"{name}.json", record, states)
        finals[name] = states
    return finals


def write_config(path: Path, cfg: dict[str, Any]) -> None:
    yaml = YAML(typ="safe")
    with open(path, "w") as f:
        yaml.dump(cfg, f)


class TestReport(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.cfg = synthetic_study()
        self.config = self.out / "config.yaml"
        write_config(self.config, self.cfg)

    def test_report_writes_tables_and_plots(self) -> None:
        write_synthetic_runs(self.out, self.cfg)
        with contextlib.redirect_stderr(io.StringIO()):
            report.main([str(self.config), str(self.out)])
        summary = (self.out / "summary.md").read_text()
        self.assertIn("## toy", summary)
        self.assertIn("| (c) GPU vs CPU | cpu-16 → gpu-16 |", summary)
        self.assertIn("exact field", summary)  # the field-error table
        for name in ("loss_vs_resolution", "comparisons", "field_error"):
            self.assertTrue((self.out / "plots" / f"{name}.png").stat().st_size > 0)
        numbers = bc.load_config(self.out / "summary.json")  # JSON is YAML
        runs = numbers["toy"]["runs"]
        self.assertEqual(runs["gpu-16"]["n_lost"], int(LOST_FRACTION * N))
        self.assertEqual(runs["gpu-32"]["n_lost"], int(LOST_FRACTION * N) + 1)

    def test_comparison_counts_the_differing_fates(self) -> None:
        write_synthetic_runs(self.out, self.cfg)
        case = st.Study.from_config(self.cfg).cases["toy"]
        results = report.load_case(self.out, case)
        checks = st.compare_runs(
            report.filed_final_states(results), case.comparisons, TMAX
        )
        by_name = {spec.isolates: c for spec, c in checks}
        # gpu-16 is run 0 and loses none extra; gpu-32 (run 1) loses one more
        self.assertEqual(
            (by_name["(b) GPU table"].only_a, by_name["(b) GPU table"].only_b), (1, 0)
        )

    def test_missing_run_is_left_out(self) -> None:
        write_synthetic_runs(self.out, self.cfg)
        (self.out / "toy" / "gpu-32.json").unlink()
        case = st.Study.from_config(self.cfg).cases["toy"]
        with contextlib.redirect_stderr(io.StringIO()) as err:
            results = report.load_case(self.out, case)
        self.assertNotIn("gpu-32", results)
        self.assertIn("gpu-32", err.getvalue())

    def test_run_without_per_marker_file_keeps_its_losses(self) -> None:
        write_synthetic_runs(self.out, self.cfg)
        bc.final_states_path(self.out / "toy" / "gpu-32.json").unlink()
        case = st.Study.from_config(self.cfg).cases["toy"]
        with contextlib.redirect_stderr(io.StringIO()) as err:
            results = report.load_case(self.out, case)
        self.assertIn("gpu-32", err.getvalue())
        self.assertIsNone(results["gpu-32"].final_states)
        self.assertEqual(results["gpu-32"].loss.n_lost, int(LOST_FRACTION * N) + 1)
        self.assertNotIn("gpu-32", report.filed_final_states(results))
        checks = st.compare_runs(
            report.filed_final_states(results), case.comparisons, TMAX
        )
        self.assertNotIn("(b) GPU table", [s.isolates for s, _ in checks])

    def test_runs_of_other_markers_fail(self) -> None:
        write_synthetic_runs(self.out, self.cfg)
        path = self.out / "toy" / "cpu-16.json"
        record = bc.load_config(path)
        record["ensemble_sha256"] = "other markers"
        bc.write_json(path, record)
        case = st.Study.from_config(self.cfg).cases["toy"]
        with self.assertRaisesRegex(ValueError, "cpu-16"):
            report.load_case(self.out, case)

    def test_run_filed_under_another_spec_fails(self) -> None:
        write_synthetic_runs(self.out, self.cfg)
        self.cfg["cases"]["toy"]["runs"]["gpu-32"]["tol"] = 1e-7
        case = st.Study.from_config(self.cfg).cases["toy"]
        with self.assertRaisesRegex(ValueError, "spec differs"):
            report.load_case(self.out, case)


if __name__ == "__main__":
    unittest.main()
