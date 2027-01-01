import unittest
from pathlib import Path

import numpy as np

from firm3d.catapult.field import CatapultBoozerField, CatapultPerturbedBoozerField
from firm3d.catapult.tracing import (
    save_trajectories_boozer_gpu,
    trace_particles_boozer_gpu,
    trace_particles_boozer_perturbed_gpu,
)
from firm3d.catapult.utils import (
    _cell_windows,
    _tensor_grid_points,
    boozer_interpolant,
    boozer_saw_interpolant,
)
from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
    ShearAlfvenWavesSuperposition,
)
from firm3d.field.tracing import trace_particles_boozer
from firm3d.saw.ae3d import AE3DEigenvector

TEST_DIR = (Path(__file__).parent / ".." / "test_files").resolve()
EXAMPLES_DIR = (Path(__file__).parent / ".." / ".." / "examples").resolve()
filename_vac = str(TEST_DIR / "boozmn_LandremanPaul2021_QA_lowres.nc")
filename_mhd = str(TEST_DIR / "boozmn_n3are_R7.75B5.7.nc")
filename_ae = str(EXAMPLES_DIR / "tracing_with_AE" / "ae.npy")

RESOLUTION = (2, 3, 4)


def get_saw(field):
    return ShearAlfvenWavesSuperposition.from_ae3d(
        eigenvector=AE3DEigenvector.load_from_numpy(filename=filename_ae),
        B0=field,
        max_dB_normal_by_B0=5e-3,
        minor_radius_meters=1.7,
    )


class TestCellLayout(unittest.TestCase):
    """
    The tables the GPU kernels read: the grid points the field is evaluated
    at, and the per-cell layout of the values.
    """

    def test_matches_loops(self):
        """
        The vectorized helpers reproduce, bit for bit, the loops they replace.
        """
        rng = np.random.default_rng(3)
        ncells = (2, 3, 4)
        shape = tuple(3 * n + 1 for n in ncells)
        grids = [np.sort(rng.uniform(size=n)) for n in shape]
        nx, ny, nz = shape

        points = np.empty((nx * ny * nz, 3))
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    points[ny * nz * i + nz * j + k] = [
                        grids[0][i],
                        grids[1][j],
                        grids[2][k],
                    ]
        np.testing.assert_array_equal(_tensor_grid_points(*grids), points)

        quad_info = rng.standard_normal((nx * ny * nz, 5))
        cx, cy, cz = ncells
        windows = np.empty((cx * cy * cz, 5, 64))
        for a in range(cx):
            for b in range(cy):
                for c in range(cz):
                    window = np.empty((64, 5))
                    for i in range(4):
                        for j in range(4):
                            for k in range(4):
                                window[16 * i + 4 * j + k] = quad_info[
                                    ny * nz * (3 * a + i) + nz * (3 * b + j) + 3 * c + k
                                ]
                    windows[a * cy * cz + b * cz + c] = window.T
        cells = _cell_windows(quad_info, shape)
        self.assertTrue(cells.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(cells, windows)

    def test_entries_are_field_values(self):
        """
        Each entry of a Boozer table is the field at the grid point its
        position in the table names.
        """
        field = BoozerRadialInterpolant(filename_vac, 3, enforce_vacuum=True)
        ns, ntheta, nzeta = RESOLUTION
        srange, trange, zrange, quad_info, _ = boozer_interpolant(
            field, field.nfp, ns, ntheta, nzeta, vacuum=True
        )
        grids = [np.linspace(*r) for r in (srange, trange, zrange)]
        rng = np.random.default_rng(5)
        for _ in range(20):
            a, b, c = (rng.integers(n) for n in RESOLUTION)
            i, j, k = rng.integers(4, size=3)
            point = [[grids[0][3 * a + i], grids[1][3 * b + j], grids[2][3 * c + k]]]
            field.set_points(np.array(point))
            expected = np.concatenate(
                [field.modB()[0], field.modB_derivs()[0], field.G()[0], field.iota()[0]]
            )
            entry = quad_info[a * ntheta * nzeta + b * nzeta + c, :, 16 * i + 4 * j + k]
            np.testing.assert_allclose(entry, expected, rtol=1e-12, atol=1e-12)


class TestCatapultBoozerField(unittest.TestCase):
    """
    Building the field objects needs no GPU, so these run in the CPU suite.
    """

    def setUp(self):
        self.field = BoozerRadialInterpolant(filename_vac, 3, enforce_vacuum=True)

    def test_matches_interpolant(self):
        cfield = CatapultBoozerField(self.field, *RESOLUTION)
        srange, trange, zrange, quad_info, maxJ = boozer_interpolant(
            self.field, self.field.nfp, *RESOLUTION, vacuum=True
        )
        self.assertEqual(cfield.srange, srange)
        self.assertEqual(cfield.trange, trange)
        self.assertEqual(cfield.zrange, zrange)
        np.testing.assert_array_equal(cfield.quad_info, quad_info)
        self.assertEqual(cfield.maxJ, maxJ)
        self.assertEqual(cfield.dtype, np.float64)
        self.assertEqual(cfield.precision, "double")
        self.assertTrue(cfield.vacuum)
        self.assertEqual(cfield.field_type, "vac")
        self.assertEqual(cfield.nfp, self.field.nfp)
        self.assertEqual(cfield.psi0, self.field.psi0)

    def test_matches_interpolated_boozer_field(self):
        """
        A table built directly from the BoozerRadialInterpolant matches one
        built from an InterpolatedBoozerField of the same resolution, whose
        interpolation nodes are the table points. The two differ only on the
        boundary of the grid, where the InterpolatedBoozerField evaluates the
        field 1e-13 inside the domain.
        """
        for field in (self.field, BoozerRadialInterpolant(filename_mhd, 3)):
            with self.subTest(field_type=field.field_type):
                ibf = InterpolatedBoozerField(
                    field,
                    3,
                    ns_interp=RESOLUTION[0],
                    ntheta_interp=RESOLUTION[1],
                    nzeta_interp=RESOLUTION[2],
                )
                direct = CatapultBoozerField(field, *RESOLUTION).quad_info
                interpolated = CatapultBoozerField(ibf, *RESOLUTION).quad_info
                difference = np.abs(direct - interpolated).max(axis=(0, 2))
                scale = np.abs(interpolated).max(axis=(0, 2))
                self.assertTrue(np.all(difference <= 1e-9 * scale))

    def test_consecutive_tables(self):
        """
        A second table built from the same field equals one built from a new
        field, so nothing cached for the first table is reused.
        """
        CatapultBoozerField(self.field, *RESOLUTION)
        second = CatapultBoozerField(self.field, 3, 4, 5)
        fresh = BoozerRadialInterpolant(filename_vac, 3, enforce_vacuum=True)
        np.testing.assert_array_equal(
            second.quad_info, CatapultBoozerField(fresh, 3, 4, 5).quad_info
        )

    def test_single_precision(self):
        double = CatapultBoozerField(self.field, *RESOLUTION)
        single = CatapultBoozerField(self.field, *RESOLUTION, precision="single")
        self.assertEqual(single.dtype, np.float32)
        self.assertEqual(single.precision, "single")
        np.testing.assert_array_equal(
            single.quad_info, double.quad_info.astype(np.float32)
        )
        self.assertEqual(
            CatapultBoozerField(self.field, *RESOLUTION, precision=np.float32).dtype,
            np.float32,
        )

    def test_finite_beta(self):
        field = BoozerRadialInterpolant(filename_mhd, 3)
        cfield = CatapultBoozerField(field, *RESOLUTION)
        self.assertFalse(cfield.vacuum)
        self.assertEqual(cfield.field_type, "")

    def test_rejects(self):
        with self.assertRaises(ValueError):
            CatapultBoozerField(self.field, *RESOLUTION, precision="half")
        # a perturbed field belongs to CatapultPerturbedBoozerField
        with self.assertRaises(TypeError):
            CatapultBoozerField(get_saw(self.field), *RESOLUTION)
        cfield = CatapultBoozerField(self.field, *RESOLUTION)
        stz = np.array([[0.5, 0.0, 0.0]])
        vpar = np.array([1e6])
        # the tracers take a tabulated field, not the field it was built from
        with self.assertRaises(TypeError):
            trace_particles_boozer_gpu(self.field, stz, vpar)
        # CATAPULT takes one kinetic energy for all particles
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(cfield, stz, vpar, Ekin=np.array([1e6]))


class TestCatapultPerturbedBoozerField(unittest.TestCase):
    def setUp(self):
        self.field = BoozerRadialInterpolant(filename_vac, 3, enforce_vacuum=True)
        self.saw = get_saw(self.field)

    def test_matches_interpolant(self):
        cfield = CatapultPerturbedBoozerField(self.saw, *RESOLUTION)
        srange, trange, zrange, quad_info, maxJ = boozer_saw_interpolant(
            self.field, self.field.nfp, *RESOLUTION
        )
        self.assertEqual(
            (cfield.srange, cfield.trange, cfield.zrange), (srange, trange, zrange)
        )
        np.testing.assert_array_equal(cfield.quad_info, quad_info)
        self.assertEqual(cfield.maxJ, maxJ)
        self.assertIs(cfield.B0, self.field)
        self.assertTrue(cfield.vacuum)
        self.assertEqual(cfield.psi0, self.field.psi0)
        self.assertEqual(cfield.saw_nharmonics, len(self.saw))
        self.assertEqual(cfield.saw_phihats.shape[1], len(self.saw))
        self.assertEqual(cfield.saw_omega, self.saw.get_wave(0).omega)

    def test_rejects(self):
        # an equilibrium belongs to CatapultBoozerField
        with self.assertRaises(TypeError):
            CatapultPerturbedBoozerField(self.field, *RESOLUTION)

    def test_single_precision(self):
        double = CatapultPerturbedBoozerField(self.saw, *RESOLUTION)
        single = CatapultPerturbedBoozerField(self.saw, *RESOLUTION, precision="single")
        self.assertEqual(single.dtype, np.float32)
        self.assertEqual(single.saw_phihats.dtype, np.float32)
        np.testing.assert_array_equal(
            single.quad_info, double.quad_info.astype(np.float32)
        )
        np.testing.assert_array_equal(
            single.saw_phihats, double.saw_phihats.astype(np.float32)
        )

    def test_refused_before_launch(self):
        # what the kernels cannot take is refused in Python, before any launch
        equilibrium = CatapultBoozerField(self.field, *RESOLUTION)
        perturbed = CatapultPerturbedBoozerField(self.saw, *RESOLUTION)
        stz = np.array([[0.5, 0.0, 0.0], [0.4, 1.0, 2.0]])
        vpar = np.array([1e6, -1e6])
        mus = np.array([1e6, 1e6])

        # each tracer and saver keeps to its kind of field, on both backends
        with self.assertRaises(TypeError):
            trace_particles_boozer_gpu(perturbed, stz, vpar)
        with self.assertRaises(TypeError):
            save_trajectories_boozer_gpu(
                perturbed, stz, vpar, 1e-6, 1e-7, 1.0, 1.0, 1e6, 1e-8
            )
        with self.assertRaises(TypeError):
            trace_particles_boozer_perturbed_gpu(equilibrium, stz, vpar, mus)
        with self.assertRaises(TypeError):
            trace_particles_boozer(self.saw, stz, vpar)

        # a per-particle array of the wrong length would be read past its
        # end by the kernel: one case per path that checks it
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz, vpar[:1], forget_exact_path=True
            )
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz[:, :2], vpar, forget_exact_path=True
            )
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz, vpar, tmax=np.ones(1), forget_exact_path=True
            )
        with self.assertRaises(ValueError):
            trace_particles_boozer_perturbed_gpu(perturbed, stz, vpar, mus[:1])

        # and anything non-finite, which would crash the kernel: one case per
        # check (a per-particle array, the positions, the speed)
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz, np.array([1e6, np.nan]), forget_exact_path=True
            )
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz * np.nan, vpar, forget_exact_path=True
            )
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz, vpar, Ekin=np.nan, forget_exact_path=True
            )

        # trajectories need one tmax for all particles, and cannot yet be
        # saved in a perturbed field
        with self.assertRaises(NotImplementedError):
            trace_particles_boozer_gpu(
                equilibrium, stz, vpar, tmax=np.array([1e-6, 2e-6])
            )
        with self.assertRaises(NotImplementedError):
            trace_particles_boozer_perturbed_gpu(
                perturbed, stz, vpar, mus, forget_exact_path=False
            )


if __name__ == "__main__":
    unittest.main()
