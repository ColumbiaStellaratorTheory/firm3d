import unittest

import numpy as np

from tooling.analysis import collision_stats as cs
from tests.benchmarks.support import N, TMAX, collisional_final_states


class TestFinalVariables(unittest.TestCase):
    def test_speed_pitch_and_flux_label(self) -> None:
        final = np.array([[TMAX, 0.3, 1.0, 2.0, -2.0, 4.0]])
        x = cs.final_variables(final, 2.0)
        self.assertEqual((x["v"][0], x["xi"][0], x["s"][0]), (2.0, -0.5, 0.3))

    def test_moments_leave_out_lost_markers(self) -> None:
        final = collisional_final_states(N, TMAX)
        final[:2, 5] = 100.0  # the two lost markers, absurdly fast
        m = cs.moments(final, TMAX, 1.0)
        self.assertLess(m["v"]["mean"], 1.0)


class TestCompare(unittest.TestCase):
    def setUp(self) -> None:
        self.a = collisional_final_states(N, TMAX, offset=1)

    def test_identical_traces_do_not_differ(self) -> None:
        c = cs.compare(self.a, self.a, TMAX, 1.0)
        self.assertEqual(c.n_paired, N - 2)
        for v in c.variables.values():
            self.assertEqual(v.mean_shift, 0.0)
            self.assertEqual(v.spread_ratio, 1.0)
            self.assertEqual(v.ks_statistic, 0.0)

    def test_independent_kicks_bracket_zero(self) -> None:
        b = collisional_final_states(N, TMAX, offset=2)
        lo, hi = cs.compare(self.a, b, TMAX, 1.0).variables["v"].mean_shift_ci
        self.assertLess(lo, 0.0)
        self.assertGreater(hi, 0.0)

    def test_pairing_resolves_a_shift_below_the_spread(self) -> None:
        # the speeds spread by ~0.03 across markers; the kicks by 0.01
        b = collisional_final_states(N, TMAX, offset=2, speed_shift=0.005)
        v = cs.compare(self.a, b, TMAX, 1.0).variables["v"]
        self.assertGreater(v.mean_shift_ci[0], 0.0)
        self.assertGreater(v.ks_p, 0.05)  # unpaired, KS does not see it

    def test_markers_lost_in_either_trace_are_left_out(self) -> None:
        b = self.a.copy()
        b[10, 0] = 0.1 * TMAX
        self.assertEqual(cs.compare(self.a, b, TMAX, 1.0).n_paired, N - 3)

    def test_different_ensembles_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "different ensembles"):
            cs.compare(self.a, self.a[:-1], TMAX, 1.0)


class TestDescribe(unittest.TestCase):
    def test_cell_names_every_statistic(self) -> None:
        a = collisional_final_states(N, TMAX, offset=1)
        cell = cs.describe(cs.compare(a, a, TMAX, 1.0).variables["v"])
        for word in ("shift", "spread", "KS D", "AD p ≥ 0.25"):
            self.assertIn(word, cell)

    def test_anderson_darling_p_as_its_table_resolves_it(self) -> None:
        self.assertEqual(cs.ad_p_text(0.001), "≤ 0.001")
        self.assertEqual(cs.ad_p_text(0.25), "≥ 0.25")
        self.assertEqual(cs.ad_p_text(0.0412), "0.041")


if __name__ == "__main__":
    unittest.main()
