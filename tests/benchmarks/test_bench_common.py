import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import cast

import numpy as np

from tooling import common as bc
from tooling import config
from tests.benchmarks import BENCH_DIR

TMAX = 1e-2


class TestParticle(unittest.TestCase):
    """Benchmarks trace the species their config pins, not firm3d's constants."""

    def test_reads_the_pinned_species(self) -> None:
        cfg = {"particle": {"mass_kg": 2.0, "charge_C": 3.0, "energy_J": 4.0}}
        species = bc.particle(cfg)
        self.assertEqual(species, bc.Particle(mass=2.0, charge=3.0, energy=4.0))
        self.assertEqual(species.velocity, 2.0)  # sqrt(2 E / m)

    def test_a_config_without_a_particle_does_not_run(self) -> None:
        with self.assertRaisesRegex(ValueError, "no particle section"):
            bc.particle({"seed": 1})

    def test_every_config_pins_a_particle(self) -> None:
        for path in bc.SUITE_DIR.glob("*/config.yaml"):
            with self.subTest(config=path.name):
                self.assertGreater(bc.particle(bc.load_config(path)).mass, 0.0)


SPECIES = {"name": "D", "mass_kg": 3.3e-27, "charge_C": 1.6e-19}


class TestBackgrounds(unittest.TestCase):
    SECTION = {
        "density_m3": 1.0e20,
        "temperature_eV": 1.0e4,
        "grid_points": 64,
        "species": [
            {**SPECIES, "density_fraction": 0.5},
            {**SPECIES, "name": "e", "charge_C": -1.6e-19, "density_fraction": 1.0},
        ],
    }

    def test_profiles_are_the_birth_distributions(self) -> None:
        backgrounds = bc.Backgrounds.from_config({"backgrounds": self.SECTION})
        deuterium, electrons = backgrounds.thermal_backgrounds()
        self.assertEqual(deuterium.n_profile(0.0), 0.5e20)
        # ThermalBackground leaves its profiles untyped: they return object
        density = cast(float, electrons.n_profile(0.5))
        self.assertAlmostEqual(density, 1e20 * (1 - 0.5**5))
        self.assertEqual(deuterium.T_profile(0.25), 0.75e4)
        self.assertEqual(electrons.charge, -1.6e-19)

    def test_misspelt_keys_fail_loudly(self) -> None:
        for section, message in (
            ({**self.SECTION, "temperature_keV": 10}, "needs exactly"),
            ({**self.SECTION, "species": [SPECIES]}, "density_fraction"),
            ({**self.SECTION, "species": []}, "no species"),
        ):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                bc.Backgrounds.from_config({"backgrounds": section})

    def test_the_upstream_example_s_plasma(self) -> None:
        cfg = bc.load_config(bc.config_path("upstream-boozer-collisional"))
        backgrounds = bc.Backgrounds.from_config(cfg)
        fractions = [s.density_fraction for s in backgrounds.species]
        self.assertEqual(fractions, [0.5, 0.5, 1.0])  # quasi-neutral D-T
        charges = sum(s.charge * s.density_fraction for s in backgrounds.species)
        self.assertEqual(charges, 0.0)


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
        for path in bc.SUITE_DIR.glob("*/config.yaml"):
            bc.gpu_table_from(bc.load_config(path))


# the plain sections every loss config needs, under the options a test adds
WORKLOAD = {
    "tracing": {"tmax_s": 1e-3, "tol": 1e-6},
    "validation": {"nparticles": 100, "tmax_s": 1e-3, "tmin_s": 1e-6},
    "interpolation": {"degree": 3, "resolution": 16},
}


# the keys a loss config needs beyond WORKLOAD's
LOSS = {
    "description": "a stand-in loss benchmark",
    "boozmn_file": "examples/inputs/boozmn_aten_rescaled_low_res.nc",
    "particle": {"mass_kg": 2.0, "charge_C": 3.0, "energy_J": 4.0},
    "seed": 1,
    "scaling_nparticles": [10],
}


def loss_config(cfg: dict) -> config.BenchmarkConfig:
    """cfg completed with LOSS's keys into a typed config: of the
    trajectories kind if it saves trajectories (tracing.dt_save_s), else of
    the loss kind."""
    kind = "trajectories" if "dt_save_s" in cfg["tracing"] else "loss"
    return config.parse({**LOSS, "kind": kind, **cfg})


def with_tol(tol: object) -> dict:
    """WORKLOAD with tracing.tol set to tol."""
    return {**WORKLOAD, "tracing": {"tmax_s": 1e-3, "tol": tol}}


class TestWorkloadOptions(unittest.TestCase):
    """The no-K, waves and sampling options of upstream's SAW examples."""

    WAVES = {
        "ae3d_file": "ae.npy",
        "max_dB_normal_by_B0": 5e-3,
        "minor_radius_m": 1.7,
    }

    def test_no_k_only_when_the_config_says_so(self) -> None:
        self.assertFalse(bc.no_k({}))
        self.assertTrue(bc.no_k({"no_K": True}))

    def test_seeded_sampling_by_default(self) -> None:
        self.assertEqual(bc.Sampling.from_config({}), bc.Sampling("seeded", None))
        cfg = {"sampling": {"scheme": "global_seed", "population": 100}}
        self.assertEqual(bc.Sampling.from_config(cfg), bc.Sampling("global_seed", 100))

    def test_bad_sampling_fails_loudly(self) -> None:
        for section, message in (
            ({"scheme": "global"}, "not one of"),
            ({"scheme": "global_seed"}, "needs a population"),
            ({"scheme": "seeded", "population": 100}, "needs a population"),
            ({"scheme": "seeded", "seed": 1}, "unknown key"),
        ):
            with (
                self.subTest(section=section),
                self.assertRaisesRegex(ValueError, message),
            ):
                bc.Sampling.from_config({"sampling": section})

    def test_waves_only_when_configured(self) -> None:
        self.assertIsNone(bc.Perturbation.from_config({}))
        waves = bc.Perturbation.from_config({"perturbation": self.WAVES})
        self.assertEqual(waves, bc.Perturbation("ae.npy", 5e-3, 1.7))

    def test_misspelt_wave_key_fails_loudly(self) -> None:
        section = {**self.WAVES, "minor_radius": 1.7}
        with self.assertRaisesRegex(ValueError, "minor_radius"):
            bc.Perturbation.from_config({"perturbation": section})

    def test_inconsistent_workloads_fail_before_any_leg(self) -> None:
        waves = {"perturbation": self.WAVES}
        for cfg, message in (
            ({"no_K": True}, "enforce_vacuum: false"),
            ({**waves, "gpu_table_from": "radial_interpolant"}, "interpolated_field"),
            ({**waves, "enforce_vacuum": False}, "vacuum .* or no-K"),
        ):
            with self.subTest(cfg=cfg), self.assertRaisesRegex(ValueError, message):
                bc.validate_workload({**WORKLOAD, **cfg})
        bc.validate_workload(
            {**WORKLOAD, **waves, "enforce_vacuum": False, "no_K": True}
        )
        bc.validate_workload({**WORKLOAD, **waves})

    def test_every_config_passes_workload_validation(self) -> None:
        for path in bc.SUITE_DIR.glob("*/config.yaml"):
            with self.subTest(config=path.name):
                bc.validate_workload(bc.load_config(path))

    def test_collisional_benchmark_needs_backgrounds(self) -> None:
        tracing = {**WORKLOAD["tracing"], "rng_seed": 0}
        with self.assertRaisesRegex(ValueError, "backgrounds section"):
            bc.validate_workload({**WORKLOAD, "kind": "collisions", "tracing": tracing})

    def test_one_tolerance_serves_both_legs(self) -> None:
        cfg = {"tracing": {"tol": 1e-6}}
        self.assertEqual(bc.tracing_tol(cfg, "cpu"), 1e-6)
        self.assertEqual(bc.tracing_tol(cfg, "metal"), 1e-6)

    def test_each_leg_can_have_its_own_tolerance(self) -> None:
        cfg = {"tracing": {"tol": {"cpu": 1e-8, "metal": 1e-7}}}
        self.assertEqual(bc.tracing_tol(cfg, "cpu"), 1e-8)
        self.assertEqual(bc.tracing_tol(cfg, "metal"), 1e-7)

    def test_a_tolerance_mapping_names_exactly_the_legs(self) -> None:
        for tol in (
            {"cpu": 1e-8},
            {"cpu": 1e-8, "gpu": 1e-7},
            {"cpu": 1e-8, "metal": 1e-7, "cuda": 1e-6},
        ):
            with (
                self.subTest(tol=tol),
                self.assertRaisesRegex(ValueError, "expected exactly"),
            ):
                bc.validate_workload(
                    {**WORKLOAD, "tracing": {"tmax_s": 1e-3, "tol": tol}}
                )
        with self.assertRaisesRegex(ValueError, "unknown leg"):
            bc.tracing_tol({"tracing": {"tol": 1e-6}}, "cuda")

    def test_valid_tolerances_pass_validation(self) -> None:
        for tol in (1e-6, {"cpu": 1e-8, "metal": 1e-7}):
            with self.subTest(tol=tol):
                bc.validate_workload(
                    {**WORKLOAD, "tracing": {"tmax_s": 1e-3, "tol": tol}}
                )

    def test_tolerances_must_be_positive_finite_numbers(self) -> None:
        for tol in (
            0,
            -1e-6,
            float("inf"),
            None,
            True,
            "1e-6",
            {"cpu": 1e-8, "metal": None},
        ):
            with (
                self.subTest(tol=tol),
                self.assertRaisesRegex(ValueError, "positive finite number"),
            ):
                bc.validate_workload(
                    {**WORKLOAD, "tracing": {"tmax_s": 1e-3, "tol": tol}}
                )

    def test_sections_need_exactly_their_keys(self) -> None:
        misspelt = {**WORKLOAD["validation"], "tmin": 1e-6}
        del misspelt["tmin_s"]
        for cfg, section in (
            ({**WORKLOAD, "validation": misspelt}, "validation"),
            ({**WORKLOAD, "tracing": {"tmax_s": 1e-3}}, "tracing"),
            (
                {k: v for k, v in WORKLOAD.items() if k != "interpolation"},
                "interpolation",
            ),
            ({**WORKLOAD, "kind": "collisions"}, "tracing"),  # no rng_seed
        ):
            with (
                self.subTest(section=section),
                self.assertRaisesRegex(ValueError, f"{section} section needs exactly"),
            ):
                bc.validate_workload(cfg)

    def test_conservation_sections_have_no_tol(self) -> None:
        bc.check_sections(
            {
                "kind": "conservation",
                "tracing": {"tmax_s": 1e-4, "dt_save_s": 1e-5},
                "interpolation": {"degree": 3},
            }
        )

    def test_unknown_kind_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "kind 'orbits'"):
            bc.check_sections({**WORKLOAD, "kind": "orbits"})

    def test_empty_sampling_section_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "sampling: expected a section"):
            bc.Sampling.from_config({"sampling": None})

    def test_perturbed_equations_follow_the_equilibrium(self) -> None:
        self.assertEqual(bc.perturbed_mode("vac"), "gc_vac")
        self.assertEqual(bc.perturbed_mode("nok"), "gc_noK")
        with self.assertRaisesRegex(ValueError, "vacuum or no-K"):
            bc.perturbed_mode("")

    def test_magnetic_moments_from_the_speed(self) -> None:
        class Field:
            """|B| = 2 T everywhere."""

            def set_points(self, points: np.ndarray) -> None:
                self.n = len(points)

            def modB(self) -> np.ndarray:  # noqa: N802 (firm3d's name)
                return np.full((self.n, 1), 2.0)

        vpar = np.array([0.0, 3.0, -5.0])
        stand_in = Field()  # duck-typed for the two methods magnetic_moments calls
        mus = bc.magnetic_moments(stand_in, np.zeros((3, 3)), vpar, 5.0)  # pyright: ignore[reportArgumentType]
        np.testing.assert_allclose(mus, [25.0 / 4.0, 16.0 / 4.0, 0.0])


class TestGlobalSeedSampling(unittest.TestCase):
    """An ensemble of upstream's SAW examples' sampling is its population's first n."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = loss_config(
            {
                **WORKLOAD,
                "boozmn_file": str(
                    BENCH_DIR.parent / "examples/inputs/boozmn_aten_rescaled_low_res.nc"
                ),
                "interpolation": {"resolution": 5, "degree": 3},
                "seed": 1800,
                "sampling": {"scheme": "global_seed", "population": 50},
            }
        )
        cls.bri, cls.field = bc.build_field(cls.cfg)

    def test_ensemble_is_the_population_prefix(self) -> None:
        points, vpar = bc.sample_ensemble(self.field, 20, self.cfg, 1e7)
        all_points, all_vpar = bc.sample_ensemble(self.field, 50, self.cfg, 1e7)
        np.testing.assert_array_equal(points, all_points[:20])
        np.testing.assert_array_equal(vpar, all_vpar[:20])

    def test_drawing_only_n_would_change_the_speeds(self) -> None:
        # why the whole population is drawn: positions alone are a prefix
        np.random.seed(1800)  # the scheme's own legacy global generator
        points = bc.initialize_position_profile(self.field, 20, bc.reactivity)
        vpar = np.random.uniform(-1e7, 1e7, (20,))
        ensemble_points, ensemble_vpar = bc.sample_ensemble(
            self.field, 20, self.cfg, 1e7
        )
        np.testing.assert_array_equal(points, ensemble_points)
        self.assertFalse(np.allclose(vpar, ensemble_vpar))

    def test_ensemble_larger_than_the_population_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "population of 50"):
            bc.sample_ensemble(self.field, 51, self.cfg, 1e7)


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


class TestRunLossWorkloads(unittest.TestCase):
    """The loss legs' shared driver, with a stand-in tracer."""

    CFG = {
        **WORKLOAD,
        "scaling_nparticles": [4, 8],
        "validation": {"nparticles": 10, "tmax_s": 1e-3, "tmin_s": 1e-6},
    }

    @staticmethod
    def trace(points: np.ndarray, vpar: np.ndarray, tmax: float) -> list[np.ndarray]:
        # the first particle is lost halfway; the rest survive on float32(tmax)
        ends = np.full(len(points), float(np.float32(tmax)))
        ends[0] = tmax / 2
        return [
            np.array([[0.0, *p, v], [t, *p, v]])
            for p, v, t in zip(points, vpar, ends, strict=True)
        ]

    @staticmethod
    def sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        return np.full((n, 3), 0.5), np.zeros(n)

    def test_records_every_ensemble_and_the_validation(self) -> None:
        results: dict = {}
        with contextlib.redirect_stdout(io.StringIO()):
            final = bc.run_loss_workloads(
                loss_config(self.CFG), self.trace, self.sample, "cpu", results, True
            )
        self.assertEqual([r["nparticles"] for r in results["scaling"]], [4, 8])
        self.assertEqual([r["n_lost"] for r in results["scaling"]], [1, 1])
        val = results["validation"]
        self.assertEqual((val["nparticles"], val["n_lost"]), (10, 1))
        self.assertAlmostEqual(val["loss_fraction"][-1], 0.1)
        # survivors' float32 end times snapped onto tmax
        self.assertEqual(final.shape, (10, 5))
        np.testing.assert_array_equal(final[1:, 0], 1e-3)


class TestTimingRepeats(unittest.TestCase):
    """Legs time ensembles several times, in rounds, keeping first results."""

    def test_metal_repeats_every_ensemble_and_the_cpu_small_ones(self) -> None:
        limit = bc.CPU_REPEAT_MAX_PARTICLES
        self.assertEqual(bc.repeats("metal", 10 * limit), bc.TIMING_REPEATS)
        self.assertEqual(bc.repeats("cpu", limit), bc.TIMING_REPEATS)
        self.assertEqual(bc.repeats("cpu", limit + 1), 1)
        self.assertGreater(bc.TIMING_REPEATS, 1)

    def test_rounds_alternate_and_keep_first_results(self) -> None:
        calls: list[int] = []
        recorded: list[tuple[int, int]] = []

        def trace(i: int) -> int:
            calls.append(i)
            return len(calls)  # which call this was

        def record(i: int, result: int) -> dict:
            recorded.append((i, result))
            return {"workload": i}

        with contextlib.redirect_stdout(io.StringIO()):
            entries = bc.time_in_rounds(["a", "b", "c"], [3, 1, 2], trace, record, True)
        self.assertEqual(calls, [0, 1, 2, 0, 2, 0])
        self.assertEqual(recorded, [(0, 1), (1, 2), (2, 3)])
        self.assertEqual([e["workload"] for e in entries], [0, 1, 2])
        self.assertEqual([len(e.get("repeats", [e])) for e in entries], [3, 1, 2])
        once = entries[1]
        self.assertIn("others_cores", once)  # its one timing, conditions and all
        for e in (entries[0], entries[2]):
            walls = [t["wall_s"] for t in e["repeats"]]
            self.assertEqual(e["wall_s"], float(np.median(walls)))
            self.assertTrue(all("others_cores" in t for t in e["repeats"]))

    def test_every_trace_gets_a_fresh_ensemble(self) -> None:
        seen: list[float] = []

        def trace(points: np.ndarray, vpar: np.ndarray, tmax: float) -> list:
            seen.append(float(points[0, 0]))
            points[:] = -1.0  # a tracer may modify its inputs
            return TestRunLossWorkloads.trace(points, vpar, tmax)

        results: dict = {}
        with contextlib.redirect_stdout(io.StringIO()):
            bc.run_loss_workloads(
                loss_config(TestRunLossWorkloads.CFG),
                trace,
                TestRunLossWorkloads.sample,
                "metal",
                results,
                True,
            )
        self.assertEqual(len(seen), 3 * bc.TIMING_REPEATS)
        self.assertEqual(set(seen), {0.5})

    def test_loss_legs_file_repeats_by_backend(self) -> None:
        limit = bc.CPU_REPEAT_MAX_PARTICLES
        cfg = {
            **TestRunLossWorkloads.CFG,
            "scaling_nparticles": [limit, limit + 1],
            "validation": {"nparticles": 4, "tmax_s": 1e-3, "tmin_s": 1e-6},
        }

        def counts(backend: str) -> list[int]:
            results: dict = {}
            with contextlib.redirect_stdout(io.StringIO()):
                bc.run_loss_workloads(
                    loss_config(cfg),
                    TestRunLossWorkloads.trace,
                    TestRunLossWorkloads.sample,
                    backend,
                    results,
                    True,
                )
            entries = [*results["scaling"], results["validation"]]
            return [len(e.get("repeats", [e])) for e in entries]

        r = bc.TIMING_REPEATS
        self.assertEqual(counts("metal"), [r, r, r])
        self.assertEqual(counts("cpu"), [r, 1, r])


class TestTrajectorySaving(unittest.TestCase):
    def test_only_a_save_interval_saves_trajectories(self) -> None:
        self.assertEqual(
            bc.save_options(loss_config(WORKLOAD)), {"forget_exact_path": True}
        )
        saving = {
            **WORKLOAD,
            "tracing": {"tmax_s": 1e-3, "tol": 1e-8, "dt_save_s": 1e-6},
        }
        self.assertEqual(
            bc.save_options(loss_config(saving)),
            {"forget_exact_path": False, "dt_save": 1e-6},
        )

    def test_saved_rows_are_counted_only_when_saving(self) -> None:
        def run(cfg: dict) -> dict:
            results: dict = {}
            with contextlib.redirect_stdout(io.StringIO()):
                bc.run_loss_workloads(
                    loss_config(cfg),
                    TestRunLossWorkloads.trace,
                    TestRunLossWorkloads.sample,
                    "cpu",
                    results,
                    True,
                )
            return results["validation"]

        cfg = TestRunLossWorkloads.CFG
        self.assertNotIn("saved_rows", run(cfg))
        tracing = {**cfg["tracing"], "dt_save_s": 1e-6}
        # the stand-in tracer returns two rows per particle
        self.assertEqual(run({**cfg, "tracing": tracing})["saved_rows"], 20)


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
