import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import bench_common as bc
from tests.benchmarks import BENCH_DIR

TMAX = 1e-2


class TestParticle(unittest.TestCase):
    """Benchmarks trace the species their config pins, not firm3d's constants."""

    def test_reads_the_pinned_species(self) -> None:
        cfg = {"particle": {"mass_kg": 2.0, "charge_C": 3.0, "energy_J": 4.0}}
        species = bc.particle(cfg)
        self.assertEqual(species, bc.Particle(mass=2.0, charge=3.0, energy=4.0))
        self.assertEqual(species.velocity, 2.0)  # sqrt(2 E / m)

    def test_superseded_configs_no_longer_run(self) -> None:
        # written before the pinning: their runs used firm3d's old alpha mass
        for name in ("alpha-loss-wistell-a", "conservation-qh"):
            cfg = bc.load_config(BENCH_DIR / f"{name}.yaml")
            with self.assertRaisesRegex(ValueError, "-v2"):
                bc.particle(cfg)

    def test_every_current_config_pins_a_particle(self) -> None:
        superseded = {
            bc.load_config(p).get("supersedes") for p in BENCH_DIR.glob("*.yaml")
        }
        for path in BENCH_DIR.glob("*.yaml"):
            if path.stem not in superseded:
                self.assertGreater(bc.particle(bc.load_config(path)).mass, 0.0)


class TestFieldOptions(unittest.TestCase):
    """Configs from before the field options keep tracing what they did."""

    def test_vacuum_unless_the_config_says_otherwise(self) -> None:
        self.assertTrue(bc.enforce_vacuum({}))
        self.assertFalse(bc.enforce_vacuum({"enforce_vacuum": False}))

    def test_gpu_table_from_the_interpolated_field_by_default(self) -> None:
        self.assertEqual(bc.gpu_table_from({}), "interpolated_field")
        cfg = {"gpu_table_from": "radial_interpolant"}
        self.assertEqual(bc.gpu_table_from(cfg), "radial_interpolant")

    def test_unknown_gpu_table_source_fails_loudly(self) -> None:
        with self.assertRaisesRegex(ValueError, "radial_interpolant"):
            bc.gpu_table_from({"gpu_table_from": "radial-interpolant"})

    def test_every_config_names_a_known_gpu_table_source(self) -> None:
        for path in BENCH_DIR.glob("*.yaml"):
            bc.gpu_table_from(bc.load_config(path))


class TestLossClassification(unittest.TestCase):
    """Survivors that end on float32(tmax) must not count as lost."""

    def test_float32_survivor_is_not_lost(self) -> None:
        final_times = np.array([np.float64(np.float32(TMAX))])
        self.assertLess(final_times[0], TMAX)  # the case the margin exists for
        self.assertFalse(bc.lost_mask(final_times, TMAX)[0])

    def test_survivor_at_tmax_is_not_lost(self) -> None:
        self.assertFalse(bc.lost_mask(np.array([TMAX]), TMAX)[0])

    def test_early_end_is_lost(self) -> None:
        self.assertTrue(bc.lost_mask(np.array([0.5 * TMAX]), TMAX)[0])

    def test_n_lost_counts_traces_ending_early(self) -> None:
        res_tys = [
            np.array([[0.0, 0.5], [t, 0.5]])
            for t in (0.1 * TMAX, np.float32(TMAX), TMAX, 0.9 * TMAX)
        ]
        self.assertEqual(bc.n_lost(res_tys, TMAX), 2)


class TestSnapSurvivorTimes(unittest.TestCase):
    def test_snaps_float32_survivors_and_leaves_losses(self) -> None:
        survivor = np.array([[0.0, 1.0], [np.float32(TMAX), 2.0]])
        lost = np.array([[0.0, 1.0], [0.5 * TMAX, 2.0]])
        bc.snap_survivor_times_inplace([survivor, lost], TMAX)
        self.assertEqual(survivor[-1, 0], TMAX)
        self.assertEqual(lost[-1, 0], 0.5 * TMAX)
        self.assertEqual(survivor[-1, 1], 2.0)  # only the time moves


class TestWriteResults(unittest.TestCase):
    def test_json_ends_with_newline_and_states_round_trip(self) -> None:
        states = np.arange(15, dtype=np.float64).reshape(3, 5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cpu.json"
            bc.write_results(path, {"backend": "cpu"}, states)
            text = path.read_text()
            self.assertTrue(text.endswith("\n"))
            self.assertEqual(json.loads(text), {"backend": "cpu"})
            stored = np.load(bc.final_states_path(path))["final_states"]
        np.testing.assert_array_equal(stored, states)

    def test_final_states_sit_beside_the_json(self) -> None:
        path = Path("/x/metal.json")
        self.assertEqual(bc.final_states_path(path), Path("/x/metal_final_states.npz"))


if __name__ == "__main__":
    unittest.main()
