import unittest

import numpy as np

from tooling import common as bc
from tooling import config
from tooling import survivor_fields as sf
from tooling.analysis import survivors as sv
from tests.benchmarks import BENCH_DIR
from tests.benchmarks.support import SEED, N, TMAX, rng


def survivors(
    offset: int, energy_scale: float | None = 1e-6, n_lost: int = 0
) -> sv.Survivors:
    """N markers: uniform s and pitch, energy errors uniform in
    [0, energy_scale) (None: not conserved), the first n_lost lost."""
    generator = rng(offset)
    confined = np.ones(N, dtype=bool)
    confined[:n_lost] = False
    return sv.Survivors(
        confined=confined,
        radial=generator.uniform(0.0, 1.0, N),
        pitch=generator.uniform(-1.0, 1.0, N),
        energy_error=None
        if energy_scale is None
        else energy_scale * generator.uniform(0.0, 1.0, N),
    )


class TestEnergyError(unittest.TestCase):
    def test_energy_at_the_start_has_no_error(self) -> None:
        v0, vpar, mod_b = 2.0, np.array([0.0, 1.0, -2.0]), np.array([1.0, 3.0, 0.5])
        mu = (v0**2 - vpar**2) / (2.0 * mod_b)
        np.testing.assert_allclose(sv.energy_error(vpar, mod_b, mu, v0), 0.0, atol=0)

    def test_a_gain_is_positive(self) -> None:
        # v_par^2 grows by 1% of v0^2 at fixed |B| and mu
        mu = np.array([1.5])
        error = sv.energy_error(np.array([np.sqrt(1.01)]), np.array([1.0]), mu, 2.0)
        # roundoff of the square root only
        np.testing.assert_allclose(error, 0.01 / 4.0, rtol=1e-12)


class TestCompare(unittest.TestCase):
    def test_independent_draws_agree_in_distribution(self) -> None:
        c = sv.compare(survivors(1), survivors(2))
        self.assertEqual(c.n_paired, N)
        self.assertGreater(c.radial.ks_p, 1e-3, f"seed {SEED}")
        self.assertGreater(c.pitch.ks_p, 1e-3, f"seed {SEED}")
        assert c.energy is not None
        lo, hi = c.energy.variable.mean_shift_ci
        self.assertLess(lo, 0.0, f"seed {SEED}")
        self.assertGreater(hi, 0.0, f"seed {SEED}")

    def test_a_larger_energy_error_stands_out(self) -> None:
        c = sv.compare(survivors(1), survivors(2, energy_scale=4e-6))
        assert c.energy is not None
        self.assertLess(c.energy.median_abs_a, 1e-6)
        self.assertGreater(c.energy.median_abs_b, 1e-6)
        self.assertGreater(c.energy.variable.mean_shift_ci[0], 0.0, f"seed {SEED}")

    def test_markers_lost_in_either_trace_are_left_out(self) -> None:
        c = sv.compare(survivors(1, n_lost=10), survivors(2, n_lost=30))
        self.assertEqual(c.n_paired, N - 30)

    def test_no_energy_without_both_errors(self) -> None:
        c = sv.compare(survivors(1), survivors(2, energy_scale=None))
        self.assertIsNone(c.energy)
        self.assertEqual(
            sv.describe_energy(c.energy, "CPU", "GPU"), "not conserved (waves)"
        )

    def test_ensembles_must_match(self) -> None:
        short = survivors(2)
        short = sv.Survivors(
            short.confined[:10], short.radial[:10], short.pitch[:10], None
        )
        with self.assertRaisesRegex(ValueError, "different ensembles"):
            sv.compare(survivors(1), short)

    def test_too_few_confined_in_both_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "1 markers confined"):
            sv.compare(survivors(1, n_lost=N - 1), survivors(2))


class TestTables(unittest.TestCase):
    def test_table_names_traces_and_variables(self) -> None:
        c = sv.compare(survivors(1), survivors(2, energy_scale=4e-6))
        text = sv.table([("machine", "CPU", "GPU", c)], "s")
        header, rule, row = text.splitlines()
        self.assertEqual(
            header, "| Machine | Traces | Paired | s | pitch | energy error |"
        )
        self.assertEqual(rule.count("---"), 6)
        self.assertIn("| machine | CPU vs GPU |", row)
        self.assertIn("(CPU) /", row)
        self.assertIn("(GPU); shift +", row)

    def test_glance_names_the_radial_label_and_energy(self) -> None:
        c = sv.compare(survivors(1), survivors(2))
        text = sv.glance(c, "depth")
        self.assertTrue(text.startswith("survivors at tmax: depth KS p "))
        self.assertIn("energy error, median abs, CPU ", text)
        without = sv.compare(survivors(1), survivors(2, energy_scale=None))
        self.assertNotIn("energy", sv.glance(without, "s"))


class TestBoozerSurvivorFields(unittest.TestCase):
    """The field and moments survivor_fields rebuilds, on a small equilibrium."""

    CFG = config.parse(
        {
            "description": "alphas in a small equilibrium",
            "boozmn_file": str(
                BENCH_DIR.parent / "examples/inputs/boozmn_aten_rescaled_low_res.nc"
            ),
            "interpolation": {"resolution": 5, "degree": 3},
            "particle": {"mass_kg": 6.6e-27, "charge_C": 3.2e-19, "energy_J": 5.6e-13},
            "seed": SEED,
            "tracing": {"tmax_s": TMAX, "tol": 1e-6},
            "scaling_nparticles": [20],
            "validation": {"nparticles": 20, "tmax_s": TMAX, "tmin_s": 1e-5},
        }
    )

    @classmethod
    def setUpClass(cls) -> None:
        cls.v0 = cls.CFG.particle.velocity
        _, field = bc.build_field(cls.CFG.raw)
        points, vpar = bc.sample_ensemble(field, 20, cls.CFG.raw, cls.v0)
        # markers that end where they start: the energy is the start's
        cls.start = np.column_stack((np.full(20, TMAX), points, vpar))

    def test_markers_at_their_start_have_no_energy_error(self) -> None:
        moved = self.start.copy()
        moved[:3, 0] = 0.5 * TMAX  # lost
        (ends,) = sf.survivors(self.CFG, [moved], TMAX)
        self.assertEqual(int(ends.confined.sum()), 17)
        assert ends.energy_error is not None
        self.assertTrue(np.all(np.isnan(ends.energy_error[:3])))
        # the same field at the same points: roundoff only
        np.testing.assert_allclose(ends.energy_error[3:], 0.0, atol=1e-12)
        np.testing.assert_array_equal(ends.radial[3:], self.start[3:, 1])
        np.testing.assert_allclose(ends.pitch, self.start[:, 4] / self.v0, rtol=0)

    def test_another_draw_shows_an_energy_error(self) -> None:
        # the redraw must be the traced ensemble: swapping the markers' speeds
        # gives them other moments, and errors of order one
        swapped = self.start.copy()
        swapped[:, 4] = swapped[::-1, 4]
        (ends,) = sf.survivors(self.CFG, [swapped], TMAX)
        assert ends.energy_error is not None
        self.assertGreater(float(np.max(np.abs(ends.energy_error))), 1e-2)

    def test_radial_names(self) -> None:
        self.assertEqual(sf.radial_name(self.CFG), "s")
        cartesian = config.load(bc.config_path("upstream-cartesian-trajectories"))
        self.assertEqual(sf.radial_name(cartesian), "depth inside boundary [m]")
        self.assertEqual(sf.radial_name(cartesian, short=True), "depth")


if __name__ == "__main__":
    unittest.main()
