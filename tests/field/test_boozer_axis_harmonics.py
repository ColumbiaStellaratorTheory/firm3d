"""Field-level checks for the optional axis endpoint correction."""

import pickle
import unittest
from pathlib import Path

import numpy as np
from scipy.interpolate import make_interp_spline

from firm3d.field.boozermagneticfield import BoozerRadialInterpolant

TEST_DIR = (Path(__file__).parent / ".." / "test_files").resolve()


def _check_axis_field_has_no_poloidal_dependence(fields):
    legacy, field = fields
    theta = np.linspace(0, 2 * np.pi, 65, endpoint=False)
    for zeta in [0.0, 0.3]:
        points = np.column_stack(
            [np.zeros_like(theta), theta, np.full_like(theta, zeta)]
        )
        field.set_points(points)
        values = field.modB()[:, 0]
        np.testing.assert_allclose(values, values[0], rtol=0, atol=1e-13)
        np.testing.assert_allclose(field.dmodBdtheta(), 0, atol=1e-13)

    for name in ["bmnc"] + (["bmns"] if field.asym else []):
        spline = getattr(field, name + "_splines")
        old_spline = getattr(legacy, name + "_splines")
        # Preserve all supplied surfaces, including QS filtering, and m=0
        # toroidal variation. Only the m>0 axis endpoint changes.
        np.testing.assert_allclose(
            spline(field.bx.s_b), old_spline(field.bx.s_b), atol=1e-13
        )
        samples = np.linspace(0, 1, 41)
        np.testing.assert_allclose(
            spline(samples)[:, field.xm_b == 0],
            old_spline(samples)[:, field.xm_b == 0],
            atol=1e-13,
        )
        np.testing.assert_allclose(spline(0)[field.xm_b > 0], 0, atol=1e-13)


def _check_radial_gradient_matches_field_on_both_sides_of_second_surface(fields):
    _, field = fields
    first, second = field.bx.s_b[:2]
    s = np.array([first * 0.01, first * 0.5, second * 0.999, second * 1.001, 0.2, 0.7])
    points = np.column_stack([s, np.full_like(s, 0.73), np.full_like(s, 0.31)])
    step = 1e-5 * s
    plus, minus = points.copy(), points.copy()
    plus[:, 0] += step
    minus[:, 0] -= step
    field.set_points(plus)
    b_plus = field.modB().copy()[:, 0]
    field.set_points(minus)
    b_minus = field.modB().copy()[:, 0]
    field.set_points(points)
    expected = (b_plus - b_minus) / (2 * step)
    np.testing.assert_allclose(field.dmodBds()[:, 0], expected, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(
        field.modB_derivs()[:, 0], expected, rtol=2e-5, atol=2e-6
    )


def _check_geometry_and_flux_profiles_are_unchanged(fields):
    legacy, field = fields
    s = np.linspace(0.001, 1, 19)
    names = [
        "rmnc",
        "zmns",
        "numns",
        "drmncds",
        "dzmnsds",
        "dnumnsds",
    ]
    if field.asym:
        names += ["rmns", "zmnc", "numnc", "drmnsds", "dzmncds", "dnumncds"]
    for name in names:
        np.testing.assert_array_equal(
            getattr(field, name + "_splines")(s),
            getattr(legacy, name + "_splines")(s),
        )
    for name in ["G", "I", "iota", "psip", "dGds", "dIds", "diotads"]:
        np.testing.assert_array_equal(
            getattr(field, name + "_spline")(s),
            getattr(legacy, name + "_spline")(s),
        )


def _check_default_preserves_linear_axis_extrapolation_and_derivative(fields):
    field, _ = fields
    s = np.linspace(0, 1, 53)
    for name in ["bmnc"] + (["bmns"] if field.asym else []):
        data = np.zeros((len(field.xm_b), field.bx.ns_b + 2))
        data[:, 1:-1] = getattr(field.bx, name + "_b")
        data[:, 0] = 1.5 * data[:, 1] - 0.5 * data[:, 2]
        data[:, -1] = 1.5 * data[:, -2] - 0.5 * data[:, -3]
        ds = field.bx.s_b[1] - field.bx.s_b[0]
        derivative = (data[:, 2:-1] - data[:, 1:-2]) / ds
        if field.enforce_qs:
            mask = field.helicity_M * field.xn_b != field.helicity_N * field.xm_b
            data[mask] = 0
            derivative[mask] = 0
        old = make_interp_spline(field.s_half_ext, data.T, k=field.order)
        full_grid = np.linspace(0, 1, field.bx.ns_b + 1)
        old_derivative = make_interp_spline(
            full_grid[1:-1], derivative.T, k=field.order
        )
        np.testing.assert_array_equal(getattr(field, name + "_splines")(s), old(s))
        np.testing.assert_array_equal(
            getattr(field, "d" + name + "ds_splines")(s), old_derivative(s)
        )


def _check_corrected_splines_can_be_broadcast_with_pickle(fields):
    _, field = fields
    for name in ["bmnc"] + (["bmns"] if field.asym else []):
        for attr in [name + "_splines", "d" + name + "ds_splines"]:
            spline = getattr(field, attr)
            restored = pickle.loads(pickle.dumps(spline))
            np.testing.assert_array_equal(restored([0, 0.01, 1]), spline([0, 0.01, 1]))


class TestingZeroAxisHarmonics(unittest.TestCase):
    def test_field_option(self):
        cases = [
            ("boozmn_LandremanPaul2021_QA_lowres.nc", {"enforce_vacuum": True}),
            ("boozmn_n3are_R7.75B5.7.nc", {}),
            ("boozmn_LandremanSenguptaPlunk_section5p3.nc", {}),
            (
                "boozmn_LandremanPaul2021_QA_lowres.nc",
                {"helicity_M": 1, "helicity_N": 0},
            ),
            (
                "boozmn_LandremanSenguptaPlunk_section5p3.nc",
                {"helicity_M": 1, "helicity_N": 0},
            ),
        ]
        checks = [
            _check_axis_field_has_no_poloidal_dependence,
            _check_radial_gradient_matches_field_on_both_sides_of_second_surface,
            _check_geometry_and_flux_profiles_are_unchanged,
            _check_default_preserves_linear_axis_extrapolation_and_derivative,
            _check_corrected_splines_can_be_broadcast_with_pickle,
        ]
        for filename, options in cases:
            args = (str(TEST_DIR / filename), 3)
            fields = (
                BoozerRadialInterpolant(*args, no_K=True, **options),
                BoozerRadialInterpolant(
                    *args, no_K=True, zero_axis_harmonics=True, **options
                ),
            )
            for check in checks:
                with self.subTest(
                    filename=filename, options=options, check=check.__name__
                ):
                    check(fields)

    def test_K_is_preserved(self):
        filename = str(TEST_DIR / "boozmn_LandremanPaul2021_QA_lowres.nc")
        legacy = BoozerRadialInterpolant(filename, 3)
        field = BoozerRadialInterpolant(filename, 3, zero_axis_harmonics=True)
        samples = np.linspace(0, 1, 41)
        np.testing.assert_array_equal(
            field.kmns_splines(samples), legacy.kmns_splines(samples)
        )

    def test_linear_and_quintic_interpolation(self):
        filename = str(TEST_DIR / "boozmn_LandremanPaul2021_QA_lowres.nc")
        for order in [1, 5]:
            with self.subTest(order=order):
                legacy = BoozerRadialInterpolant(filename, order, no_K=True)
                field = BoozerRadialInterpolant(
                    filename, order, no_K=True, zero_axis_harmonics=True
                )
                _check_axis_field_has_no_poloidal_dependence((legacy, field))
                _check_radial_gradient_matches_field_on_both_sides_of_second_surface(
                    (legacy, field)
                )

    def test_catapult_table_contains_corrected_axis_values(self):
        from firm3d.catapult.field import CatapultBoozerField

        filename = str(TEST_DIR / "boozmn_LandremanPaul2021_QA_lowres.nc")
        field = BoozerRadialInterpolant(
            filename, 3, enforce_vacuum=True, zero_axis_harmonics=True
        )
        table = CatapultBoozerField(field, 2, 2, 2)
        # The first window stores [s, theta, zeta] in C order. At s=0,
        # different poloidal angles must give the same B at fixed zeta.
        b_axis = table.quad_info[0, 0].reshape(4, 4, 4)[0]
        for row in b_axis:
            np.testing.assert_allclose(row, b_axis[0], atol=1e-13, rtol=0)
        np.testing.assert_allclose(table.quad_info[0, 2, :16], 0, atol=1e-13)
        self.assertTrue(np.isfinite(table.quad_info).all())
