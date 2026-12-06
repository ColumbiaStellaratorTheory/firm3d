"""The Metal backend against upstream's CUDA run, in distribution (Metal only).

The Metal kernels (src/firm3dpp/metal_kernel.metal) are a port of the CUDA
ones (cuda_kernel.cu), kept as a separate copy, so the two can drift apart.
This traces the first particles of upstream's CUDA run of its vacuum example
on Metal, as the upstream-boozer-vacuum benchmark's Metal leg does, and holds
their loss fraction to the CUDA run's (cuda_reference.yaml), within the
scatter expected of two tracers that agree: the subset's sampling scatter
about the full run's fraction, plus the fates that roundoff flips. A fault
that moved losses by more than about 15% of themselves would fail it.

Particle-by-particle comparisons need the CUDA run's per-particle data, which
are not in the repository; docs/metal/cuda_parity.md says how to file a
reference for them.
"""

import math
import unittest
from pathlib import Path

import firm3dpp
from ruamel.yaml import YAML

from tooling import common as bc
from tooling import config
from tooling.legs import metal_loss

REFERENCE = YAML(typ="safe").load(
    (Path(__file__).parent / "cuda_reference.yaml").read_text()
)
HAS_METAL = getattr(firm3dpp, "gpu_backend", None) == "metal"


def loss_fraction_sigma(p: float, n: int, population: int, flips: float) -> float:
    """Standard deviation of a subset's loss fraction about a full run's.

    Parameters
    ----------
    p : float
        The full run's loss fraction, dimensionless.
    n : int
        Particles in the subset (the full run's first n).
    population : int
        Particles in the full run.
    flips : float
        Share of particles whose fate roundoff flips between two tracers
        that agree, each flip as likely either way, dimensionless.

    Returns
    -------
    float
        The standard deviation, dimensionless: a subset drawn without
        replacement, plus a net count of flips with variance flips * n.
    """
    sampling = p * (1 - p) * (1 / n - 1 / population)
    return math.sqrt(sampling + flips / n)


@unittest.skipUnless(HAS_METAL, "Metal backend not available")
class TestMetalLossesMatchCUDA(unittest.TestCase):
    cfg: dict
    lost_fraction: float
    n: int

    @classmethod
    def setUpClass(cls) -> None:
        typed = config.load(bc.config_path(REFERENCE["benchmark"]))
        cls.cfg = typed.raw
        cls.n = int(REFERENCE["metal"]["nparticles"])
        species = typed.particle
        tmax = typed.tracing.tmax_s
        bri, field = bc.build_field(typed)
        tracer = metal_loss.make_tracer(
            typed, bri, field, species, typed.tracing.tol("metal")
        )
        points, vpar = bc.sample_ensemble(field, cls.n, typed, species.velocity)
        res_tys = tracer(points, vpar, tmax)
        bc.snap_survivor_times_inplace(res_tys, tmax)
        cls.lost_fraction = bc.n_lost(res_tys, tmax) / cls.n

    def test_workload_is_the_cuda_runs(self) -> None:
        workload = REFERENCE["workload"]
        self.assertEqual(self.cfg["boozmn_file"], workload["boozmn_file"])
        self.assertEqual(bc.enforce_vacuum(self.cfg), workload["enforce_vacuum"])
        self.assertEqual(bc.gpu_table_from(self.cfg), workload["gpu_table_from"])
        self.assertEqual(
            self.cfg["interpolation"],
            {"resolution": workload["resolution"], "degree": workload["degree"]},
        )
        self.assertEqual(self.cfg["tracing"]["tmax_s"], workload["tmax_s"])
        self.assertEqual(bc.tracing_tol(self.cfg, "metal"), workload["tol"])
        self.assertEqual(self.cfg["seed"], workload["seed"])

    def test_loss_fraction(self) -> None:
        cuda = REFERENCE["cuda"]
        z = float(REFERENCE["metal"]["z"])
        for precision, p in cuda["lost_fraction"].items():
            with self.subTest(cuda=precision):
                sigma = loss_fraction_sigma(
                    p, self.n, int(cuda["nparticles"]), cuda["fate_disagreement"]
                )
                self.assertLess(
                    abs(self.lost_fraction - p),
                    z * sigma,
                    f"Metal lost {self.lost_fraction:.4%} of {self.n} particles, "
                    f"CUDA {precision} {p:.3%}: more than {z} sigma "
                    f"({sigma:.3%}) apart",
                )
