"""Exercise the installed Python and C++ code without optional dependencies."""

import unittest
from importlib.metadata import version

import numpy as np

import firm3dpp
from firm3d.field.boozermagneticfield import BoozerAnalytic
from firm3d.field.tracing import trace_particles_boozer


class TestInstallation(unittest.TestCase):
    def test_installed_tracer(self):
        self.assertEqual(firm3dpp.__version__, version("firm3d"))
        field = BoozerAnalytic(etabar=0.1, B0=1, N=0, G0=1, psi0=1, iota0=0.4)
        points = np.array([[0.5, 0.0, 0.0]])
        field.set_points(points)
        np.testing.assert_allclose(field.modB(), [[1.1]])

        paths, _ = trace_particles_boozer(
            field, points, [1e6], tmax=1e-9, forget_exact_path=True
        )
        self.assertTrue(np.isfinite(paths[0]).all())
        np.testing.assert_allclose(paths[0][:, 0], [0, 1e-9])


if __name__ == "__main__":
    unittest.main()
