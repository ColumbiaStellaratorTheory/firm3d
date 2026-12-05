"""
parallel_particle_map hands particles to MPI ranks one at a time: results must
come back in index order, failures must raise on every rank, and a tracer's
results must not depend on which rank traced which particle. The MPI checks
run in parallel_particle_map_worker.py under mpiexec with three ranks.
"""

import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from firm3d._core.util import parallel_particle_map

RANKS = 3
WORKER = Path(__file__).with_name("parallel_particle_map_worker.py")


class TestSerial(unittest.TestCase):
    def test_results_in_index_order(self):
        self.assertEqual(
            parallel_particle_map(None, 5, lambda i: i * i, "test"), [0, 1, 4, 9, 16]
        )

    def test_failure_raises_the_trace_exception(self):
        """Serially, as without MPI: an invalid argument stays a ValueError."""

        def trace_one(i: int) -> int:
            if i == 2:
                raise ValueError("bad particle")
            return i

        with self.assertRaisesRegex(ValueError, "bad particle"):
            parallel_particle_map(None, 5, trace_one, "test")


@unittest.skipIf(shutil.which("mpiexec") is None, "mpiexec not available")
class TestRanks(unittest.TestCase):
    def test_under_mpiexec(self):
        env = {
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            # let Open MPI (4: OMPI_, 5: PRTE_) start more ranks than the
            # machine has cores, as on two-core CI runners; others ignore them
            "OMPI_MCA_rmaps_base_oversubscribe": "1",
            "PRTE_MCA_rmaps_default_mapping_policy": ":oversubscribe",
        }
        run = subprocess.run(
            ["mpiexec", "-n", str(RANKS), sys.executable, "-m", "mpi4py", WORKER],
            capture_output=True,
            text=True,
            env=env,
            timeout=300,
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual(run.stdout.split().count("ok"), RANKS, run.stdout)


if __name__ == "__main__":
    unittest.main()
