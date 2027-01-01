"""
An interpolant built across MPI ranks can keep its per-cell values once per
memory domain of a node, in memory the ranks there share read-only, rather
than once per rank (about 0.5 GB per rank for a 64^3 Boozer field). It does so
only when asked, and must evaluate exactly as a serial build does. The MPI
checks run in interpolant_node_shared_worker.py under mpiexec with four ranks.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import firm3dpp as sopp
import numpy as np

RANKS = 4  # as the worker expects: two memory domains of two ranks
WORKER = Path(__file__).with_name("interpolant_node_shared_worker.py")


class TestSerial(unittest.TestCase):
    def test_a_serial_build_keeps_its_own_values(self):
        interp = sopp.RegularGridInterpolant3D(
            sopp.UniformInterpolationRule(2), (0, 1, 2), (0, 1, 2), (0, 1, 2), 1, True
        )
        interp.interpolate_batch(lambda x, y, z: list(np.add(x, y)))
        self.assertFalse(interp.is_node_shared())


@unittest.skipIf(shutil.which("mpiexec") is None, "mpiexec not available")
@unittest.skipIf(importlib.util.find_spec("mpi4py") is None, "mpi4py not available")
@unittest.skipIf(
    "comm_fortran"
    not in (sopp.RegularGridInterpolant3D.interpolate_batch.__doc__ or ""),
    "firm3d built without MPI",
)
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
            # and start as root, as in a container; Open MPI refuses otherwise
            "OMPI_ALLOW_RUN_AS_ROOT": "1",
            "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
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
