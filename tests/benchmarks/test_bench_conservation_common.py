import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest import mock

import numpy as np

from tooling import common as bc
from tooling import config
from tooling import conservation as cc
from firm3d.field.boozermagneticfield import BoozerAnalytic, BoozerSplineField
from firm3d.trajectory_helpers import compute_peta

# the benchmark's config, with the helicity of analytic_field
SUITE_CFG = bc.load_config(bc.config_path("conservation-qh"))
CFG = config.parse({**SUITE_CFG, "helicity": {"m": 1, "n": 4}})
SPECIES = CFG.particle  # the species the benchmark traces


def field_with_psi0(psi0: float | None) -> BoozerSplineField:
    """A stand-in carrying only the edge flux, all peta_scale reads."""
    return cast(BoozerSplineField, SimpleNamespace(psi0=psi0))


def analytic_field() -> BoozerAnalytic:
    """A cheap, exactly quasi-helical (M, N) = (1, 4) field."""
    return BoozerAnalytic(etabar=1.0, B0=1.0, N=4, G0=1.1, psi0=0.8, iota0=0.6)


class TestPetaDrift(unittest.TestCase):
    def test_unchanged_state_has_zero_drift(self) -> None:
        row = [0.0, 0.5, 0.1, 0.2, 1e6]
        traces = [np.array([row, row, row])]
        np.testing.assert_array_equal(
            cc.peta_drift(analytic_field(), traces, CFG), [0.0]
        )

    def test_drift_is_largest_change_over_scale(self) -> None:
        field = analytic_field()
        trace = np.array(
            [
                [0.0, 0.5, 0.1, 0.2, 1.0e6],
                [1e-5, 0.6, 0.3, 0.1, 0.9e6],
                [2e-5, 0.55, 0.2, 0.15, 0.95e6],
            ]
        )
        peta = compute_peta(
            field,
            np.ascontiguousarray(trace[:, 1:4]),
            trace[:, 4].copy(),
            SPECIES.mass,
            SPECIES.charge,
            1,
            4,
        )
        expected = np.max(np.abs(peta - peta[0])) / (SPECIES.charge * 0.8)
        (drift,) = cc.peta_drift(field, [trace], CFG)
        self.assertGreater(drift, 0.0)
        self.assertAlmostEqual(drift, expected, delta=1e-12 * expected)

    def test_markers_of_different_lengths_are_measured_apart(self) -> None:
        # one batched p_eta call for all markers: each marker's drift must be
        # what it would be alone, bit for bit
        field = analytic_field()
        rng = np.random.default_rng(7)
        traces = []
        for length in (1, 4, 2, 7):
            rows = np.column_stack(
                (
                    np.arange(length) * 1e-5,
                    rng.uniform(0.1, 0.9, length),
                    rng.uniform(0, 2 * np.pi, (length, 2)),
                    rng.uniform(-1e6, 1e6, length),
                )
            )
            traces.append(rows)
        alone = [cc.peta_drift(field, [t], CFG)[0] for t in traces]
        np.testing.assert_array_equal(cc.peta_drift(field, traces, CFG), alone)
        self.assertEqual(alone[0], 0.0)  # a single row has not drifted

    def test_no_markers_no_drifts(self) -> None:
        self.assertEqual(len(cc.peta_drift(analytic_field(), [], CFG)), 0)

    def test_scale_is_charge_times_edge_flux(self) -> None:
        self.assertEqual(cc.peta_scale(field_with_psi0(-2.0), 3.0), 6.0)

    def test_scale_needs_edge_flux(self) -> None:
        with self.assertRaisesRegex(ValueError, "psi0"):
            cc.peta_scale(field_with_psi0(None), 3.0)


class TestTimeCells(unittest.TestCase):
    """A resolution's cells, timed in rounds over the tolerances."""

    CFG = config.parse(
        {
            **SUITE_CFG,
            "helicity": {"m": 1, "n": 4},
            "tolerances": [1e-6, 1e-8],
            "nparticles": 2,
        }
    )
    CELL = {"resolution": 16, "field_build_s": 1.0}

    def time_cells(self, backend: str, verbose: bool) -> tuple[list, np.ndarray]:
        def record_cell(
            field: object, res_tys: list[np.ndarray], cfg: dict, cell: dict
        ) -> tuple[np.ndarray, dict]:
            traced_at = float(res_tys[0][0])
            return np.full(2, cell["tol"]), {**cell, "traced_at": traced_at}

        tols: list[float] = []

        def trace(tol: float) -> list[np.ndarray]:
            tols.append(tol)
            return [np.full(1, tol)]

        with (
            mock.patch.object(cc, "record_cell", record_cell),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            records, drift = cc.time_cells(
                trace, field_with_psi0(1.0), self.CFG, self.CELL, backend, verbose
            )
        self.assertEqual(tols, [1e-6, 1e-8] * bc.repeats(backend, 2))
        return records, drift

    def test_cells_record_first_traces_with_their_repeats(self) -> None:
        records, drift = self.time_cells("metal", verbose=True)
        self.assertEqual([r["tol"] for r in records], [1e-6, 1e-8])
        self.assertEqual([r["traced_at"] for r in records], [1e-6, 1e-8])
        self.assertTrue(all(r["resolution"] == 16 for r in records))
        self.assertEqual([len(r["repeats"]) for r in records], [bc.TIMING_REPEATS] * 2)
        np.testing.assert_array_equal(drift, [[1e-6, 1e-6], [1e-8, 1e-8]])

    def test_other_ranks_only_time(self) -> None:
        records, drift = self.time_cells("cpu", verbose=False)
        self.assertTrue(all(set(r) <= {"wall_s", "repeats"} for r in records))
        np.testing.assert_array_equal(drift, 0.0)


class TestSummarise(unittest.TestCase):
    def test_percentiles_and_max(self) -> None:
        stats = cc.summarise(np.arange(1.0, 101.0))
        self.assertEqual(set(stats), {"p50", "p90", "p99", "max"})
        self.assertAlmostEqual(stats["p50"], 50.5)
        self.assertAlmostEqual(stats["p90"], 90.1)
        self.assertEqual(stats["max"], 100.0)


class TestWriteResults(unittest.TestCase):
    def test_drift_stored_in_float32_and_peta0_in_float64(self) -> None:
        drift = np.full((2, 3, 4), 1.5e-6)
        peta0 = np.linspace(1e-19, 2e-19, 4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metal.json"
            cc.write_results(path, {"cells": []}, drift, peta0)
            self.assertTrue(path.read_text().endswith("\n"))
            self.assertEqual(json.loads(path.read_text()), {"cells": []})
            stored = np.load(cc.drift_path(path))
            self.assertEqual(stored["drift"].dtype, np.float32)
            self.assertEqual(stored["peta0"].dtype, np.float64)
            np.testing.assert_allclose(stored["drift"], drift, rtol=1e-7)
            np.testing.assert_array_equal(stored["peta0"], peta0)

    def test_drift_file_sits_beside_the_json(self) -> None:
        self.assertEqual(cc.drift_path(Path("/x/cpu.json")), Path("/x/cpu_drift.npz"))


if __name__ == "__main__":
    unittest.main()
