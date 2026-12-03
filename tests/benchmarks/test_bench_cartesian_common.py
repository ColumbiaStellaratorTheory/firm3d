import unittest

import numpy as np

import bench_cartesian_common as cart
import bench_common as bc
from tests.benchmarks import BENCH_DIR

try:
    import simsopt  # noqa: F401  (the legs' field and sampler come from it)

    HAS_SIMSOPT = True
except ImportError:
    HAS_SIMSOPT = False

CFG = bc.load_config(BENCH_DIR / "upstream-cartesian.yaml")


class TestCoils(unittest.TestCase):
    def test_the_upstream_example_s_coils(self) -> None:
        coils = cart.Coils.from_config(CFG)
        self.assertEqual((coils.order, coils.points_per_period), (12, 20))
        self.assertEqual(coils.launch_s, 0.3)

    def test_misspelt_or_missing_keys_fail_loudly(self) -> None:
        section = dict(CFG["coils"])
        section["ppp"] = section.pop("points_per_period")
        for cfg in ({"coils": section}, {}):
            with self.subTest(cfg=cfg), self.assertRaisesRegex(ValueError, "exactly"):
                cart.Coils.from_config(cfg)


@unittest.skipUnless(HAS_SIMSOPT, "simsopt not installed")
class TestSample(unittest.TestCase):
    """The ensembles both Cartesian legs trace."""

    def setUp(self) -> None:
        from simsopt.geo import SurfaceRZFourier

        coils = cart.Coils.from_config(CFG)
        self.launch = SurfaceRZFourier.from_wout(
            str(BENCH_DIR / coils.wout_file), s=coils.launch_s
        )

    def test_same_seed_same_ensemble(self) -> None:
        a = cart.sample(self.launch, 50, 8, 1.0)
        b = cart.sample(self.launch, 50, 8, 1.0)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
        self.assertEqual((a[0].shape, a[1].shape), ((50, 3), (50,)))
        self.assertTrue(np.all(np.abs(a[1]) <= 1.0))

    def test_positions_lie_on_the_launch_surface(self) -> None:
        xyz, _ = cart.sample(self.launch, 50, 8, 1.0)
        grid = self.launch.gamma().reshape(-1, 3)
        nearest = np.min(np.linalg.norm(xyz[:, None, :] - grid[None], axis=2), axis=1)
        np.testing.assert_allclose(nearest, 0.0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
