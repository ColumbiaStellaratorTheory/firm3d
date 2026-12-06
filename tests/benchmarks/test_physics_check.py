import math
import unittest

import numpy as np

from tooling.analysis import physics_check as phys
from tests.benchmarks.support import SEED, TMAX, final_states, rng

N = 2000


def survive(states: np.ndarray, idx: np.ndarray) -> None:
    """Make the markers idx survive (in place)."""
    states[idx, 0] = TMAX


def lose(states: np.ndarray, idx: np.ndarray) -> None:
    """Make the markers idx lost mid-trace (in place)."""
    states[idx, 0] = 0.5 * TMAX


class TestCompare(unittest.TestCase):
    def setUp(self) -> None:
        self.a = final_states(N, TMAX, 0.05)  # first 100 lost
        self.lost = np.arange(100)
        self.alive = np.arange(100, N)

    def test_identical_traces(self) -> None:
        c = phys.compare(self.a, self.a.copy(), TMAX)
        self.assertTrue(c.identical)
        self.assertEqual((c.only_a, c.only_b), (0, 0))
        self.assertEqual((c.fate_p, c.time_p, c.loss_change), (1.0, 1.0, 0.0))

    def test_symmetric_scatter_passes(self) -> None:
        b = self.a.copy()
        survive(b, self.lost[:6])
        lose(b, self.alive[:6])
        c = phys.compare(self.a, b, TMAX)
        self.assertEqual((c.only_a, c.only_b), (6, 6))
        self.assertEqual(c.fate_p, 1.0)
        self.assertEqual(c.loss_change, 0.0)
        lo, hi = c.loss_change_ci
        self.assertLess(lo, 0.0)  # an interval about zero
        self.assertGreater(hi, 0.0)

    def test_systematic_extra_losses_are_caught(self) -> None:
        b = self.a.copy()
        lose(b, self.alive[:25])
        c = phys.compare(self.a, b, TMAX)
        self.assertEqual((c.only_a, c.only_b), (0, 25))
        self.assertLess(c.fate_p, 1e-6, f"seed {SEED}")
        self.assertAlmostEqual(c.loss_change, 25 / 100)
        # every discordant marker on b's side: another ensemble could have
        # more of them, so the upper bound lies past the observed change
        self.assertGreater(c.loss_change_ci[1], 25 / 100)
        self.assertGreater(c.loss_change_ci[0], 0.0)

    def test_systematically_earlier_losses_are_caught(self) -> None:
        b = self.a.copy()
        b[self.lost, 0] *= 0.7
        c = phys.compare(self.a, b, TMAX)
        self.assertEqual((c.only_a, c.only_b), (0, 0))
        self.assertAlmostEqual(c.time_ratio, 0.7)
        self.assertLess(c.time_p, 1e-6, f"seed {SEED}")

    def test_shape_mismatch_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "different ensembles"):
            phys.compare(self.a, self.a[:10], TMAX)


class TestLossChange(unittest.TestCase):
    def test_no_discordant_markers(self) -> None:
        # seeing none bounds the discordant count by the Poisson limit for
        # zero counts, 3.69 at 95%, not by zero
        change, (lo, hi) = phys.loss_change(0, 0, 40, N)
        self.assertEqual(change, 0.0)
        self.assertAlmostEqual(hi, 3.6889 / 40, places=4)
        self.assertAlmostEqual(lo, -hi)

    def test_nothing_lost_anywhere_has_no_interval(self) -> None:
        change, (lo, hi) = phys.loss_change(0, 0, 0, N)
        self.assertEqual(change, 0.0)
        self.assertTrue(math.isnan(lo) and math.isnan(hi))

    def test_nothing_lost_in_reference_is_undefined(self) -> None:
        change, (lo, hi) = phys.loss_change(0, 3, 0, N)
        self.assertTrue(math.isnan(change) and math.isnan(lo) and math.isnan(hi))

    def test_interval_contains_estimate(self) -> None:
        change, (lo, hi) = phys.loss_change(5, 3, 39, N)
        self.assertAlmostEqual(change, -2 / 44)
        self.assertLess(lo, change)
        self.assertGreater(hi, change)

    def test_interval_is_not_pinned_to_the_discordant_count(self) -> None:
        # alpha-loss-wistell-a's first full run: 1 / 6 discordant, 43 lost by
        # the CPU, of 5,000. Conditional on the 7 discordant markers the
        # change could not exceed 7 / 43, so +5 / 43 sat near the upper edge
        # (+12%, CI -3% to +16%); another ensemble could discord more.
        change, (lo, hi) = phys.loss_change(1, 6, 42, 5000)
        self.assertAlmostEqual(change, 5 / 43)
        self.assertGreater(hi, 7 / 43)
        self.assertLess(lo, change)
        self.assertGreater(hi - change, change - lo)  # a ratio's skew

    def test_interval_is_reproducible(self) -> None:
        self.assertEqual(
            phys.loss_change(1, 6, 42, 5000), phys.loss_change(1, 6, 42, 5000)
        )

    def test_resamples_without_losses_in_a_widen_the_interval(self) -> None:
        # one marker lost by a, none by b: some resamples lose none in a
        change, (lo, hi) = phys.loss_change(1, 0, 0, 5000)
        self.assertEqual(change, -1.0)
        self.assertEqual(lo, -1.0)
        self.assertEqual(hi, 0.0)
        _, (_, hi) = phys.loss_change(1, 2, 0, 5000)
        self.assertEqual(hi, math.inf)


class TestMachineChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.cpu = final_states(N, TMAX, 0.05)

    def test_first_machine_is_the_reference(self) -> None:
        checks = phys.check_machines([(self.cpu, self.cpu), (self.cpu, self.cpu)], TMAX)
        self.assertIsNone(checks[0].gpu_vs_reference)
        self.assertIsNotNone(checks[1].gpu_vs_reference)
        self.assertEqual(len(checks[0].comparisons), 1)
        self.assertEqual(len(checks[1].comparisons), 3)

    def test_biased_gpu_stands_out_and_clean_one_does_not(self) -> None:
        biased = self.cpu.copy()
        lose(biased, np.arange(100, 130))
        checks = phys.check_machines([(self.cpu, self.cpu), (self.cpu, biased)], TMAX)
        self.assertTrue(checks[0].backends.identical)
        self.assertEqual(checks[1].backends.only_b, 30)
        self.assertLess(checks[1].backends.fate_p, 1e-6)
        self.assertGreater(checks[1].backends.loss_change_ci[0], 0.0)


class TestTable(unittest.TestCase):
    def test_rows_show_reference_identical_and_numbers(self) -> None:
        cpu = final_states(N, TMAX, 0.05)
        biased = cpu.copy()
        lose(biased, np.arange(100, 130))
        checks = phys.check_machines([(cpu, cpu), (cpu, biased)], TMAX)
        text = phys.table(["ref machine", "other machine"], checks)
        ref_row, other_row = [line for line in text.splitlines() if "machine |" in line]
        self.assertIn("reference", ref_row)
        self.assertIn("identical", other_row)  # its CPU matches the reference CPU
        self.assertIn("30 fates differ (0 / 30)", other_row)
        self.assertNotIn("FAIL", text)
        self.assertNotIn("| Check |", text)
        self.assertTrue(text.startswith("| Machine |"))  # a bare table

    def test_describe_agreeing_fates(self) -> None:
        a = final_states(N, TMAX, 0.05)
        b = a.copy()
        b[:100, 0] *= rng(5).uniform(0.9, 1.1, 100)
        self.assertTrue(
            phys.describe(phys.compare(a, b, TMAX)).startswith("fates agree")
        )

    def test_describe_no_losses(self) -> None:
        # with nothing lost, a loss change or loss time means nothing
        a = final_states(N, TMAX, 0.0)
        b = a.copy()
        b[:, 1] *= 1.01
        c = phys.compare(a, b, TMAX)
        self.assertFalse(c.identical)
        self.assertTrue(c.lost_none)
        self.assertEqual(phys.describe(c), "no marker lost in either trace")
        lost = phys.compare(final_states(N, TMAX, 0.05), b, TMAX)
        self.assertFalse(lost.lost_none)


if __name__ == "__main__":
    unittest.main()
