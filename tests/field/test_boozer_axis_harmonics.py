import unittest
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from firm3d.field.boozermagneticfield import BoozerRadialInterpolant

TEST_DIR = (Path(__file__).parent / ".." / "test_files").resolve()


class TestingZeroAxisHarmonics(unittest.TestCase):
    def test_axis_field(self):
        filename = str(TEST_DIR / "boozmn_LandremanPaul2021_QA_lowres.nc")
        field = BoozerRadialInterpolant(filename, 3, no_K=True)
        legacy = BoozerRadialInterpolant(
            filename, 3, no_K=True, zero_axis_harmonics=False
        )

        first, second = legacy.bx.bmnc_b.T[:2]
        np.testing.assert_allclose(legacy.bmnc_splines(0), 1.5 * first - 0.5 * second)
        theta = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        field.set_points(
            np.column_stack([np.zeros_like(theta), theta, np.full_like(theta, 0.3)])
        )
        values = field.modB()[:, 0]
        np.testing.assert_allclose(values, values[0], rtol=0, atol=1e-13)
        np.testing.assert_allclose(field.dmodBdtheta(), 0, atol=1e-13)

    def test_cubic_harmonics_and_derivatives(self):
        filename = str(TEST_DIR / "boozmn_LandremanSenguptaPlunk_section5p3.nc")
        field = BoozerRadialInterpolant(filename, 3, no_K=True)
        bx = field.bx
        s = np.array([0, bx.s_b[0] / 2, 0.37, 1.0])
        for data, value, derivative in [
            (bx.bmnc_b.T, field.bmnc_splines, field.dbmncds_splines),
            (bx.bmns_b.T, field.bmns_splines, field.dbmnsds_splines),
        ]:
            # Fit the input surfaces and axis directly, leaving s=1 for extrapolation.
            axis = np.where(bx.xm_b == 0, 1.5 * data[0] - 0.5 * data[1], 0.0)
            cubic = CubicSpline(np.r_[0, bx.s_b], np.vstack([axis, data]))
            np.testing.assert_allclose(value(bx.s_b), data, rtol=0, atol=1e-13)
            np.testing.assert_allclose(value(s), cubic(s), rtol=0, atol=1e-12)
            np.testing.assert_allclose(derivative(s), cubic(s, 1), rtol=0, atol=1e-10)
