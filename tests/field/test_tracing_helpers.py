"""
Tests for the position initialization helpers in tracing_helpers, covering the
two behaviors changed by the seed/comm fix: seed=None must leave the caller's
global numpy RNG alone, and a seeded sample must be identical on every rank.
The rank assertions only have force under more than one rank, e.g.
mpirun -n 2 python -m pytest tests/field/test_tracing_helpers.py
"""

import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from firm3d.field import tracing_helpers
from firm3d.field.boozermagneticfield import BoozerAnalytic
from firm3d.field.tracing_helpers import (
    initialize_position_profile,
    initialize_position_uniform_surf,
)

try:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
except ImportError:
    comm = None

NPARTICLES = 32
MPI_WORKER = Path(__file__).with_name("tracing_helpers_mpi_worker.py")

# An analytic field keeps these tests about the sampling and communication
# structure: no equilibrium file to read and no interpolant to build.
FIELD = BoozerAnalytic(etabar=1.2, B0=1.0, N=0, G0=1.1, psi0=1.0, iota0=0.4)


def sample_profile(seed):
    return initialize_position_profile(
        FIELD,
        NPARTICLES,
        lambda s: (1 - s**5) ** 2,
        ns_max=5,
        ntheta_max=5,
        nzeta_max=5,
        comm=comm,
        seed=seed,
    )


def sample_surf(seed):
    return initialize_position_uniform_surf(
        FIELD, NPARTICLES, 0.3, ntheta_max=5, nzeta_max=5, comm=comm, seed=seed
    )


# initialize_position_uniform_vol delegates to initialize_position_profile, so
# these two cover both copies of the sampling loop.
SAMPLERS = (sample_profile, sample_surf)


class TracingHelpersTests(unittest.TestCase):
    def test_seed_is_reproducible(self):
        for sample in SAMPLERS:
            with self.subTest(sample.__name__):
                points = sample(0)
                self.assertEqual(points.shape, (NPARTICLES, 3))
                np.testing.assert_array_equal(points, sample(0))

    def test_none_seed_preserves_rng_state(self):
        """seed=None must not reseed the caller's global numpy RNG."""
        for sample in SAMPLERS:
            with self.subTest(sample.__name__):
                np.random.seed(12345)
                sample(None)
                expected = np.random.uniform(0, 1, 5)

                np.random.seed(12345)
                sample(None)
                np.testing.assert_array_equal(expected, np.random.uniform(0, 1, 5))

    @unittest.skipIf(comm is None, "mpi4py not available")
    def test_all_ranks_get_the_same_distinct_sample(self):
        """
        The sample is drawn once on rank 0 and broadcast, so every rank must
        hold the same array of nparticles distinct positions. A sample that
        repeats positions across ranks still has the expected shape, so the
        distinctness is asserted on directly.
        """
        for sample in SAMPLERS:
            with self.subTest(sample.__name__):
                points = sample(0)
                self.assertEqual(len(np.unique(points, axis=0)), NPARTICLES)
                for other in comm.allgather(points):
                    np.testing.assert_array_equal(points, other)


class SpyField(BoozerAnalytic):
    """FIELD's analytic field, recording how many points each evaluation set."""

    def __init__(self):
        super().__init__(etabar=1.2, B0=1.0, N=0, G0=1.1, psi0=1.0, iota0=0.4)
        self.set_sizes = []

    def set_points(self, points):
        self.set_sizes.append(len(points))
        return super().set_points(points)


def jacobian_at_once(field, points):
    """(G + iota I)/B^2 in a single evaluation, the reference for the chunks."""
    field.set_points(points)
    return ((field.G() + field.iota() * field.I()) / field.modB() ** 2)[:, 0]


class NormalizationGridTests(unittest.TestCase):
    """
    The 100^3 normalisation grid evaluated in one call pinned ~1.6 GB of a
    BoozerSplineField's workspace in every rank, so it is evaluated on rank
    0 alone, in chunks, which must not change a value or the sample.
    """

    def test_chunked_jacobian_is_bitwise_the_one_call_jacobian(self):
        points = np.random.default_rng(0).uniform(0.1, 1.0, (23, 3))
        with mock.patch.object(tracing_helpers, "_GRID_CHUNK", 5):
            chunked = tracing_helpers._jacobian(FIELD, points)
        np.testing.assert_array_equal(chunked, jacobian_at_once(FIELD, points))

    def test_sample_does_not_depend_on_the_chunk(self):
        with mock.patch.object(tracing_helpers, "_GRID_CHUNK", 7):
            chunked = sample_profile(0)
        np.testing.assert_array_equal(chunked, sample_profile(0))

    def test_only_rank_0_evaluates_the_grid_and_in_chunks(self):
        field = SpyField()
        with mock.patch.object(tracing_helpers, "_GRID_CHUNK", 7):
            initialize_position_profile(
                field,
                NPARTICLES,
                lambda s: 1.0,
                ns_max=5,
                ntheta_max=5,
                nzeta_max=5,
                comm=comm,
                seed=0,
            )
        # given a communicator, every rank first evaluates one point, so
        # that a quantity built on first use is built on all ranks together
        first = [1] if comm is not None else []
        sizes = field.set_sizes[len(first) :]
        self.assertEqual(field.set_sizes[: len(first)], first)
        if comm is not None and comm.rank != 0:
            self.assertEqual(sizes, [])
        else:
            # 125 grid points in chunks of 7, then one point per proposal
            self.assertEqual(sizes[:18], [7] * 17 + [6])
            self.assertEqual(set(sizes[18:]), {1})

    def test_a_failure_on_rank_0_is_raised_on_every_rank(self):
        def bad_profile(s):
            raise ZeroDivisionError("profile")

        with self.assertRaises(ZeroDivisionError):
            initialize_position_profile(
                FIELD,
                NPARTICLES,
                bad_profile,
                ns_max=5,
                ntheta_max=5,
                nzeta_max=5,
                comm=comm,
                seed=0,
            )


@unittest.skipIf(shutil.which("mpiexec") is None, "mpiexec not available")
@unittest.skipIf(comm is None, "mpi4py not available")
@unittest.skipIf(comm is not None and comm.size > 1, "already under mpiexec")
class RankZeroNormalizationUnderMpiexecTests(unittest.TestCase):
    """
    Rank 0 alone evaluating the normalisation grid must not hang the other
    ranks, nor leave them without its error: checked in
    tracing_helpers_mpi_worker.py on two ranks, whatever ranks run this test.
    """

    def test_two_ranks(self):
        env = {
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            # let Open MPI (4: OMPI_, 5: PRTE_) start more ranks than the
            # machine has cores, as on two-core CI runners; others ignore them
            "OMPI_MCA_rmaps_base_oversubscribe": "1",
            "PRTE_MCA_rmaps_default_mapping_policy": ":oversubscribe",
            # and start as root, as in a container; Open MPI refuses otherwise
            "OMPI_ALLOW_RUN_AS_ROOT": "1",
            "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
        }
        run = subprocess.run(
            ["mpiexec", "-n", "2", sys.executable, "-m", "mpi4py", MPI_WORKER],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,  # a hang in the sampler runs into this
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual(run.stdout.split().count("ok"), 2, run.stdout)


if __name__ == "__main__":
    unittest.main()
