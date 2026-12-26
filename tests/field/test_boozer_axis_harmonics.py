"""Checks of |B| on the magnetic axis and of the tables that follow it there."""

import pickle
import unittest
from pathlib import Path

import numpy as np
from scipy.interpolate import make_interp_spline

from firm3d.catapult.field import CatapultBoozerField
from firm3d.field.boozermagneticfield import (
    BoozerAnalytic,
    BoozerRadialInterpolant,
    BoozerSplineField,
    InterpolatedBoozerField,
)
from firm3d.field.tracing import trace_particles_boozer
from firm3d.util.constants import (
    ALPHA_PARTICLE_CHARGE,
    ALPHA_PARTICLE_MASS,
    FUSION_ALPHA_PARTICLE_ENERGY,
)

TEST_DIR = (Path(__file__).parent / ".." / "test_files").resolve()
FILENAME_VAC = str(TEST_DIR / "boozmn_LandremanPaul2021_QA_lowres.nc")
FILENAME_MHD = str(TEST_DIR / "boozmn_n3are_R7.75B5.7.nc")
FILENAME_ASYM = str(TEST_DIR / "boozmn_LandremanSenguptaPlunk_section5p3.nc")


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


def _check_switch_restores_linear_axis_extrapolation_and_derivative(fields):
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
            (FILENAME_VAC, {"enforce_vacuum": True}),
            (FILENAME_MHD, {}),
            (FILENAME_ASYM, {}),
            (FILENAME_VAC, {"helicity_M": 1, "helicity_N": 0}),
            (FILENAME_ASYM, {"helicity_M": 1, "helicity_N": 0}),
        ]
        checks = [
            _check_axis_field_has_no_poloidal_dependence,
            _check_radial_gradient_matches_field_on_both_sides_of_second_surface,
            _check_geometry_and_flux_profiles_are_unchanged,
            _check_switch_restores_linear_axis_extrapolation_and_derivative,
            _check_corrected_splines_can_be_broadcast_with_pickle,
        ]
        for filename, options in cases:
            args = (filename, 3)
            fields = (
                BoozerRadialInterpolant(
                    *args, no_K=True, zero_axis_harmonics=False, **options
                ),
                BoozerRadialInterpolant(*args, no_K=True, **options),
            )
            for check in checks:
                with self.subTest(
                    filename=filename, options=options, check=check.__name__
                ):
                    check(fields)

    def test_K_is_preserved(self):
        legacy = BoozerRadialInterpolant(FILENAME_VAC, 3, zero_axis_harmonics=False)
        field = BoozerRadialInterpolant(FILENAME_VAC, 3)
        samples = np.linspace(0, 1, 41)
        np.testing.assert_array_equal(
            field.kmns_splines(samples), legacy.kmns_splines(samples)
        )

    def test_linear_and_quintic_interpolation(self):
        for order in [1, 5]:
            with self.subTest(order=order):
                legacy = BoozerRadialInterpolant(
                    FILENAME_VAC, order, no_K=True, zero_axis_harmonics=False
                )
                field = BoozerRadialInterpolant(FILENAME_VAC, order, no_K=True)
                _check_axis_field_has_no_poloidal_dependence((legacy, field))
                _check_radial_gradient_matches_field_on_both_sides_of_second_surface(
                    (legacy, field)
                )

    def test_catapult_table_contains_corrected_axis_values(self):
        field = BoozerRadialInterpolant(FILENAME_VAC, 3, enforce_vacuum=True)
        table = CatapultBoozerField(field, 2, 2, 2)
        # The first window stores [s, theta, zeta] in C order. At s=0,
        # different poloidal angles must give the same B at fixed zeta.
        b_axis = table.quad_info[0, 0].reshape(4, 4, 4)[0]
        for row in b_axis:
            np.testing.assert_allclose(row, b_axis[0], atol=1e-13, rtol=0)
        np.testing.assert_allclose(table.quad_info[0, 2, :16], 0, atol=1e-13)
        self.assertTrue(np.isfinite(table.quad_info).all())


class TestingSplineFieldOnAxis(unittest.TestCase):
    """The same rule in BoozerSplineField, from which from_booz_xform starts."""

    @staticmethod
    def _points(s, n=40):
        rng = np.random.default_rng(0)
        angles = rng.uniform(0, 2 * np.pi, (n, 2))
        return np.column_stack((np.full(n, s), angles))

    def test_field(self):
        cases = [
            (FILENAME_VAC, {"enforce_vacuum": True}),
            (FILENAME_VAC, {"no_K": False}),
            (FILENAME_VAC, {"spline_deriv": False}),
            (FILENAME_ASYM, {"spline_deriv": False, "ntheta": 8, "nzeta": 8}),
        ]
        for filename, options in cases:
            with self.subTest(filename=filename, options=options):
                options = {"ntheta": 16, "nzeta": 16, **options}
                field = BoozerSplineField(filename, **options)
                legacy = BoozerSplineField(
                    filename, zero_axis_harmonics=False, **options
                )
                self._check_axis(field, legacy)
                self._check_surfaces_and_other_quantities(field, legacy)
                self._check_derivatives(field)

    def _check_axis(self, field, legacy):
        points = self._points(0.0)
        points[:, 2] = 0.3
        field.set_points(points)
        modB = field.modB()[:, 0].copy()
        # With stellarator symmetry, theta > pi is read at -zeta, where the spline
        # in zeta has another error.
        np.testing.assert_allclose(modB, modB[0], rtol=1e-6)
        np.testing.assert_allclose(field.dmodBdtheta(), 0, atol=1e-12)
        # The value on the axis is the mean of the extended field over theta.
        theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        points = np.column_stack((0 * theta, theta, 0 * theta + 0.3))
        legacy.set_points(points)
        extended = legacy.modB()[:, 0]
        self.assertGreater(np.ptp(extended), 1e-3 * modB[0])
        np.testing.assert_allclose(modB[0], extended.mean(), rtol=1e-5)

    def _check_surfaces_and_other_quantities(self, field, legacy):
        names = ["R", "Z", "nu", "G", "I", "iota"] + (["K"] * (not field.no_K))
        for s in field.s_half[[0, 1, 5, -1]]:
            points = self._points(s)
            for f in (field, legacy):
                f.set_points(points)
            np.testing.assert_allclose(field.modB(), legacy.modB(), rtol=1e-12)
            for name in names:
                np.testing.assert_array_equal(
                    getattr(field, name)(), getattr(legacy, name)()
                )

    def _check_derivatives(self, field):
        first, second = field.s_half[:2]
        for s in [0.01 * first, 0.5 * first, 0.999 * second, 1.001 * second, 0.4]:
            points = self._points(s)
            step = 1e-5 * s
            values = []
            for sign in (1, -1):
                shifted = points.copy()
                shifted[:, 0] += sign * step
                field.set_points(shifted)
                values.append(field.modB().copy())
            field.set_points(points)
            np.testing.assert_allclose(
                field.dmodBds(),
                (values[0] - values[1]) / (2 * step),
                rtol=2e-5,
                atol=2e-6,
            )

    def test_interpolated_field(self):
        theta = np.linspace(0, 2 * np.pi, 33)
        points = np.column_stack((0 * theta, theta, 0 * theta + 0.3))
        spread = []
        for options in ({}, {"zero_axis_harmonics": False}):
            field = InterpolatedBoozerField.from_booz_xform(
                FILENAME_VAC, ns=4, ntheta=16, nzeta=16, **options
            )
            field.set_points(points)
            modB = field.modB()
            spread.append(np.ptp(modB) / modB.mean())
        self.assertLess(spread[0], 1e-6)
        self.assertGreater(spread[1], 1e-3)


class TestingTablesNextToAxis(unittest.TestCase):
    """Tables whose radial grid is uniform in sqrt(s)."""

    def test_grid_is_uniform_in_sqrt_s(self):
        # |B| of this field is linear in sqrt(s), so a table with a grid that is
        # uniform in sqrt(s) has it to rounding with any number of cells.
        analytic = BoozerAnalytic(1.0, 5.0, 0, 40.0, 0.5, 0.4, Bbar=5.0)
        s = np.random.default_rng(0).uniform(0, 1, 50)
        for srange in [(0, 1, 1), (0.04, 0.81, 2)]:
            with self.subTest(srange=srange):
                field = InterpolatedBoozerField(
                    analytic, 1, srange=srange, ntheta_interp=1, nzeta_interp=1
                )
                self.assertEqual(field.s_range, srange)
                for theta in [0, np.pi]:
                    points = np.column_stack((s, 0 * s + theta, 0 * s))
                    for f in (field, analytic):
                        f.set_points(points)
                    np.testing.assert_allclose(
                        field.modB(), analytic.modB(), rtol=1e-11
                    )

    def test_points_outside_the_table(self):
        bri = BoozerRadialInterpolant(FILENAME_VAC, 3, enforce_vacuum=True)
        grid = {"ns_interp": 6, "ntheta_interp": 3, "nzeta_interp": 3}
        field = InterpolatedBoozerField(bri, 3, **grid)
        # an orbit solver may try s < 0
        points = np.array([[1e-3, 0.4, 0.2], [0.2, 2.0, 0.5]])
        mirrored = points * [-1, 1, 1]
        for name in ["modB", "modB_derivs", "G", "iota", "psip"]:
            field.set_points(points)
            expected = getattr(field, name)().copy()
            field.set_points(mirrored)
            np.testing.assert_array_equal(getattr(field, name)(), expected)
        field = InterpolatedBoozerField(bri, 3, extrapolate=False, **grid)
        for s in [-0.2, 1.5]:
            field.set_points(np.array([[s, 0.4, 0.2]]))
            with self.assertRaises(RuntimeError):
                field.modB()
        with self.assertRaises(ValueError):
            InterpolatedBoozerField(bri, 3, srange=(-0.1, 1, 6))

    def test_energy_is_conserved_next_to_axis(self):
        """
        Alphas that start at s = 2e-3 pass the axis at different angles, so their
        energy is conserved only if |B| has one value there and the tracer's
        gradient belongs to it.
        """
        bri = BoozerRadialInterpolant(FILENAME_MHD, 3, no_K=True)
        speed = np.sqrt(2 * FUSION_ALPHA_PARTICLE_ENERGY / ALPHA_PARTICLE_MASS)
        theta = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        points = np.column_stack((np.full(8, 2e-3), theta, 0.1 * theta))
        pitch = np.array([0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.05, -0.05])
        for field, tol in [(bri, 1e-6), (InterpolatedBoozerField(bri, 3), 2e-5)]:
            with self.subTest(field=type(field).__name__):
                res_tys, _ = trace_particles_boozer(
                    field,
                    points,
                    speed * pitch,
                    tmax=5e-5,
                    mass=ALPHA_PARTICLE_MASS,
                    charge=ALPHA_PARTICLE_CHARGE,
                    Ekin=FUSION_ALPHA_PARTICLE_ENERGY,
                    tol=1e-9,
                    dt_save=2e-7,
                )
                self.assertLess(min(path[:, 1].min() for path in res_tys), 1e-3)
                for path in res_tys:
                    field.set_points(path[:, 1:4])
                    modB = field.modB()[:, 0]
                    mu = (speed**2 - path[0, 4] ** 2) / (2 * modB[0])
                    energy = (path[:, 4] ** 2 / 2 + mu * modB) / (speed**2 / 2)
                    np.testing.assert_allclose(energy, 1, rtol=0, atol=tol)


if __name__ == "__main__":
    unittest.main()
