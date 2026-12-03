import unittest

import bench_common as bc
import kinds
from tests.benchmarks import BENCH_DIR


def loss_leg(scaling_lost: list[int], validation_lost: int) -> dict:
    return {
        "scaling": [
            {"nparticles": 100 * (i + 1), "tmax_s": 1e-3, "wall_s": 1.0, "n_lost": n}
            for i, n in enumerate(scaling_lost)
        ],
        "validation": {
            "nparticles": 5000,
            "tmax_s": 1e-2,
            "wall_s": 10.0,
            "n_lost": validation_lost,
        },
    }


def conservation_leg(drifts: dict[float, float]) -> dict:
    return {
        "cells": [
            {"resolution": 16, "tol": tol, "wall_s": 1.0, "drift": {"p50": d}}
            for tol, d in drifts.items()
        ]
    }


class TestKindOf(unittest.TestCase):
    def test_configs_without_a_kind_are_loss_benchmarks(self) -> None:
        self.assertEqual(kinds.kind_of({}), "loss")

    def test_every_kind_s_leg_scripts_exist(self) -> None:
        for name, kind in kinds.KINDS.items():
            for script in (kind.cpu_script, kind.metal_script):
                with self.subTest(kind=name, script=script):
                    self.assertTrue((BENCH_DIR / script).is_file())

    def test_every_config_names_a_kind(self) -> None:
        for path in BENCH_DIR.glob("*.yaml"):
            with self.subTest(config=path.name):
                kinds.kind(bc.load_config(path))

    def test_explicit_kind(self) -> None:
        self.assertEqual(kinds.kind_of({"kind": "conservation"}), "conservation")

    def test_every_kind_names_scripts_that_exist(self) -> None:
        for name, kind in kinds.KINDS.items():
            for script in (kind.cpu_script, kind.metal_script):
                self.assertTrue((BENCH_DIR / script).exists(), f"{name}: {script}")


class TestLossSanity(unittest.TestCase):
    def test_close_counts_pass(self) -> None:
        result = kinds.loss_sanity(loss_leg([1, 7], 44), loss_leg([1, 8], 42))
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["checks"]), 3)

    def test_zero_losses_on_both_pass(self) -> None:
        self.assertTrue(kinds.loss_sanity(loss_leg([0], 0), loss_leg([0], 0))["passed"])

    def test_wildly_different_counts_fail(self) -> None:
        # |44 - 100| = 56 exceeds 3 sqrt(144) = 36
        result = kinds.loss_sanity(loss_leg([1], 44), loss_leg([1], 100))
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"][-1]["passed"])


class TestConservationSanity(unittest.TestCase):
    def test_matching_drifts_pass(self) -> None:
        cpu = conservation_leg({1e-4: 3e-3, 1e-6: 1.5e-5})
        gpu = conservation_leg({1e-4: 3e-3, 1e-6: 1.4e-5})
        self.assertTrue(kinds.conservation_sanity(cpu, gpu)["passed"])

    def test_tolerances_below_float32_resolution_are_not_checked(self) -> None:
        cpu = conservation_leg({1e-6: 1.5e-5, 1e-10: 1e-7})
        gpu = conservation_leg({1e-6: 1.5e-5, 1e-10: 5e-6})  # 50x, at the float32 floor
        result = kinds.conservation_sanity(cpu, gpu)
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["checks"]), 1)

    def test_too_large_or_too_small_gpu_drift_fails(self) -> None:
        cpu = conservation_leg({1e-6: 1.5e-5})
        for gpu_drift in (1.6e-4, 1.4e-6):  # beyond 10x either way
            gpu = conservation_leg({1e-6: gpu_drift})
            self.assertFalse(kinds.conservation_sanity(cpu, gpu)["passed"], gpu_drift)

    def test_zero_cpu_drift_fails(self) -> None:
        cpu = conservation_leg({1e-6: 0.0})
        gpu = conservation_leg({1e-6: 1e-5})
        self.assertFalse(kinds.conservation_sanity(cpu, gpu)["passed"])

    def test_two_zero_drifts_agree(self) -> None:
        leg = conservation_leg({1e-6: 0.0})
        self.assertTrue(kinds.conservation_sanity(leg, leg)["passed"])

    def test_nothing_checkable_fails(self) -> None:
        # every tolerance below float32's resolution: nothing is compared
        leg = conservation_leg({1e-8: 1e-7, 1e-10: 1e-7})
        result = kinds.conservation_sanity(leg, leg)
        self.assertFalse(result["passed"])
        self.assertIn("no cell", result["checks"][0]["workload"])


def collision_leg(validation_lost: int, mean_speed: float) -> dict:
    leg = loss_leg([0], validation_lost)
    leg["validation"]["moments"] = {
        "v": {"mean": mean_speed, "std": 0.03},
        "xi": {"mean": 0.0, "std": 0.58},
        "s": {"mean": 0.25, "std": 0.2},
    }
    return leg


class TestCollisionsSanity(unittest.TestCase):
    def test_close_mean_speeds_pass(self) -> None:
        result = kinds.collisions_sanity(
            collision_leg(3, 0.9603), collision_leg(4, 0.9605)
        )
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["checks"]), 3)  # 1 scaling, validation, speed

    def test_a_missing_kick_fails(self) -> None:
        # without collisions the alphas keep their birth speed
        result = kinds.collisions_sanity(collision_leg(3, 0.96), collision_leg(3, 1.0))
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"][-1]["passed"])


class TestSummaries(unittest.TestCase):
    def test_loss_summary_has_a_line_per_workload(self) -> None:
        lines = kinds.loss_summary(loss_leg([1, 2], 44), loss_leg([1, 2], 42))
        self.assertEqual(len(lines), 1 + 3)
        self.assertIn("44 / 42", lines[-1])

    def test_conservation_summary_has_a_line_per_cell(self) -> None:
        cpu = conservation_leg({1e-4: 3e-3, 1e-6: 1.5e-5})
        lines = kinds.conservation_summary(cpu, cpu)
        self.assertEqual(len(lines), 1 + 2)

    def test_collisions_summary_adds_the_moments(self) -> None:
        lines = kinds.collisions_summary(
            collision_leg(3, 0.9603), collision_leg(4, 0.9605)
        )
        self.assertEqual(len(lines), 1 + 2 + 1 + 3)
        self.assertIn("0.96030", lines[-3])


if __name__ == "__main__":
    unittest.main()
