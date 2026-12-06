import functools
import mmap
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from firm3d.catapult import utils
from firm3d.catapult.field import CatapultBoozerField, CatapultPerturbedBoozerField
from firm3d.catapult.tracing import (
    save_trajectories_boozer_gpu,
    trace_particles_boozer_gpu,
    trace_particles_boozer_perturbed_gpu,
)
from firm3d.catapult.utils import boozer_interpolant, boozer_saw_interpolant
from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    BoozerSplineField,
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


@functools.cache
def finite_beta_field():
    """A finite-beta radial interpolant, built once for the tests that only
    tabulate it: building it takes about 17 s."""
    return BoozerRadialInterpolant(filename_mhd, 3)


def get_saw(field):
    return ShearAlfvenWavesSuperposition.from_ae3d(
        eigenvector=AE3DEigenvector.load_from_numpy(filename=filename_ae),
        B0=field,
        max_dB_normal_by_B0=5e-3,
        minor_radius_meters=1.7,
    )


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

    def test_table_spans_whole_pages(self):
        # the Metal backend reads a table laid out so in place, instead of
        # copying it to the GPU on every launch
        cfield = CatapultBoozerField(self.field, *RESOLUTION, precision="single")
        quad_pts, n = cfield.quad_pts, cfield.quad_info.size
        self.assertEqual(quad_pts.ctypes.data % mmap.PAGESIZE, 0)
        self.assertEqual(quad_pts.nbytes % mmap.PAGESIZE, 0)
        self.assertTrue(np.shares_memory(cfield.quad_info, quad_pts))
        np.testing.assert_array_equal(quad_pts[:n], cfield.quad_info.ravel())
        np.testing.assert_array_equal(quad_pts[n:], 0)

    def test_finite_beta(self):
        field = BoozerRadialInterpolant(filename_mhd, 3)
        cfield = CatapultBoozerField(field, *RESOLUTION)
        self.assertFalse(cfield.vacuum)
        self.assertEqual(cfield.field_type, "")

    def test_window_layout(self):
        # window w, the cell (cs, ct, cz) in C order, holds the grid point
        # (3 cs + i, 3 ct + j, 3 cz + k) in place 16 i + 4 j + k
        for field, vacuum, ncols in (
            (self.field, True, 6),
            (BoozerRadialInterpolant(filename_mhd, 3), False, 12),
        ):
            srange, trange, zrange, table, _ = boozer_interpolant(
                field, field.nfp, *RESOLUTION, vacuum=vacuum
            )
            self.assertEqual(table.shape, (int(np.prod(RESOLUTION)), ncols, 64))
            grids = [np.linspace(*r) for r in (srange, trange, zrange)]
            cells = np.ndindex(*RESOLUTION)
            places = np.indices((4, 4, 4)).reshape(3, 64).T
            for window, cell in enumerate(cells):
                index = 3 * np.array(cell) + places
                field.set_points(
                    np.column_stack([g[index[:, d]] for d, g in enumerate(grids)])
                )
                columns = [field.modB(), field.modB_derivs(), field.G()]
                if not vacuum:
                    columns += [field.dGds(), field.I(), field.dIds()]
                columns.append(field.iota())
                if not vacuum:
                    columns += [field.K(), field.K_derivs()]
                # evaluated at 64 points instead of the whole grid, the field
                # may sum its Fourier series another way: equal to rounding
                np.testing.assert_allclose(
                    table[window], np.hstack(columns).T, rtol=1e-12, atol=1e-12
                )

    def test_blocks(self):
        # the field is evaluated a block of grid points at a time; a field
        # that evaluates each point alone gives the same table in any blocks
        field = InterpolatedBoozerField(
            self.field, 3, ns_interp=8, ntheta_interp=8, nzeta_interp=8
        )
        whole = boozer_interpolant(field, field.nfp, *RESOLUTION, vacuum=True)
        npoints = np.prod([3 * n + 1 for n in RESOLUTION])
        with patch.object(utils, "_TABLE_BLOCK_POINTS", 100):
            self.assertGreater(npoints, 3 * utils._TABLE_BLOCK_POINTS)
            blocks = boozer_interpolant(field, field.nfp, *RESOLUTION, vacuum=True)
        self.assertEqual(blocks[:3], whole[:3])
        np.testing.assert_array_equal(blocks[3], whole[3])
        self.assertEqual(blocks[4], whole[4])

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

    def test_columns(self):
        # the columns modB to iota, laid out as in the equilibrium table of
        # the same field, then diotads
        field = finite_beta_field()
        saw = boozer_saw_interpolant(field, field.nfp, *RESOLUTION)
        equilibrium = boozer_interpolant(field, field.nfp, *RESOLUTION)
        self.assertEqual(saw[3].shape, (int(np.prod(RESOLUTION)), 10, 64))
        np.testing.assert_array_equal(saw[3][:, :9], equilibrium[3][:, :9])
        self.assertEqual(saw[4], equilibrium[4])
        # the first grid point is the first place of the first window
        field.set_points(np.zeros((1, 3)))
        self.assertEqual(saw[3][0, 9, 0], field.diotads()[0, 0])

    def test_blocks(self):
        # evaluated a block of grid points at a time, as the equilibrium
        # table is; a field that evaluates each point alone gives the same
        # table in any blocks
        field = InterpolatedBoozerField(
            self.field, 3, ns_interp=8, ntheta_interp=8, nzeta_interp=8
        )
        whole = boozer_saw_interpolant(field, field.nfp, *RESOLUTION)
        with patch.object(utils, "_TABLE_BLOCK_POINTS", 100):
            blocks = boozer_saw_interpolant(field, field.nfp, *RESOLUTION)
        self.assertEqual(blocks[:3], whole[:3])
        np.testing.assert_array_equal(blocks[3], whole[3])
        self.assertEqual(blocks[4], whole[4])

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


def threads(n):
    """Patches that let the tables evaluate their blocks in n threads, on a
    machine of any size, in blocks of 100 grid points: the RESOLUTION grid
    has 1820 of them, so 19 blocks."""
    return (
        patch.object(utils, "_TABLE_BLOCK_POINTS", 100),
        patch.object(utils, "_TABLE_MAX_THREADS", n),
        patch.object(utils.os, "cpu_count", return_value=n),
    )


class TestTableThreads(unittest.TestCase):
    """
    The blocks of a table are evaluated in threads, each on its own copy of
    the field, and give the table they give evaluated one after another.
    """

    @classmethod
    def setUpClass(cls):
        cls.fields = {
            "radial vacuum": BoozerRadialInterpolant(
                filename_vac, 3, enforce_vacuum=True
            ),
            "radial finite beta": finite_beta_field(),
            "spline": BoozerSplineField(filename_vac, ntheta=12, nzeta=12),
        }

    def build(self, build_table, field, nthreads):
        """build_table(field) in nthreads threads, and how many copies of the
        field evaluated it."""
        block_points, max_threads, cpus = threads(nthreads)
        copy = type(field)._evaluation_copy
        with (
            block_points,
            max_threads,
            cpus,
            patch.object(
                type(field), "_evaluation_copy", autospec=True, side_effect=copy
            ) as copies,
        ):
            return build_table(field), copies.call_count

    def assert_same_table(self, build_table):
        for name, field in self.fields.items():
            with self.subTest(name):
                serial, ncopies = self.build(build_table, field, 1)
                self.assertEqual(ncopies, 0)
                threaded, ncopies = self.build(build_table, field, 4)
                self.assertEqual(ncopies, 3)
                self.assertEqual(threaded[:3], serial[:3])
                np.testing.assert_array_equal(threaded[3], serial[3])
                self.assertEqual(threaded[4], serial[4])

    def test_equilibrium_table(self):
        self.assert_same_table(
            lambda field: boozer_interpolant(
                field, field.nfp, *RESOLUTION, vacuum=field.field_type == "vac"
            )
        )

    def test_saw_table(self):
        self.assert_same_table(
            lambda field: boozer_saw_interpolant(field, field.nfp, *RESOLUTION)
        )

    def test_evaluation_copy(self):
        # a copy evaluates as the field does, sharing its data but not its
        # points or evaluation workspaces
        stz = np.array([[0.5, 0.1, 0.2], [0.3, 2.0, 1.0], [0.9, 4.0, 0.5]])

        def quantities(field):
            return np.hstack((field.modB(), field.modB_derivs(), field.G()))

        for name, field in self.fields.items():
            with self.subTest(name):
                field.set_points(stz)
                expected = quantities(field)
                copy = field._evaluation_copy()
                self.assertIs(type(copy), type(field))
                copy.set_points(np.array([[0.2, 1.0, 1.0]]))
                np.testing.assert_array_equal(quantities(field), expected)
                copy.set_points(stz)
                np.testing.assert_array_equal(quantities(copy), expected)
        # the radial interpolant's summation buffers, which the field made
        # above, are made again by the copy
        radial = self.fields["radial vacuum"]
        self.assertIn("_compute_buffers", vars(radial))
        self.assertNotIn("_compute_buffers", vars(radial._evaluation_copy()))
        # each spline has its own workspace, on the same coefficients
        spline = self.fields["spline"]
        copy = spline._evaluation_copy()
        self.assertIsNot(copy.modB_spline, spline.modB_spline)
        self.assertTrue(
            np.shares_memory(
                copy.modB_spline.coefficients, spline.modB_spline.coefficients
            )
        )

    def test_serial_fallback(self):
        # fields that cannot be copied for a thread, or whose evaluation is
        # collective, and single blocks are evaluated in the calling thread
        radial = self.fields["radial vacuum"]
        interpolated = InterpolatedBoozerField(
            radial, 3, ns_interp=4, ntheta_interp=4, nzeta_interp=4
        )
        for name, field, nblocks, comm in (
            ("interpolated", interpolated, 5, None),
            ("communicator", radial, 5, object()),
            ("one block", radial, 1, None),
        ):
            with self.subTest(name):
                block_points, max_threads, cpus = threads(4)
                with (
                    block_points,
                    max_threads,
                    cpus,
                    patch.object(radial, "comm", comm),
                ):
                    seen = self.blocks_seen(field, nblocks)
                self.assertEqual(
                    seen,
                    [(field, b, threading.get_ident()) for b in range(nblocks)],
                )

    @staticmethod
    def blocks_seen(field, nblocks):
        """The (field, block, thread) of each call _for_each_block makes."""
        seen = []

        def evaluate(block_field, block):
            seen.append((block_field, block, threading.get_ident()))

        utils._for_each_block(field, nblocks, evaluate)
        return seen


if __name__ == "__main__":
    unittest.main()
