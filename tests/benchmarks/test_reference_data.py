"""A benchmark's particles are its reference run's (needs the reference data).

make_plots compares a benchmark's validation ensemble with the first n rows of
its reference run's file (reference_runs.py), which is only right if the
benchmark samples the same particles in the same order. This checks it for
every benchmark with a reference whose data are on this machine; elsewhere
the test skips, saying so. It builds each equilibrium and samples the full
validation ensemble (or, for upstream's global-seed sampling, its whole
population), a few seconds per benchmark.
"""

import unittest
from typing import Any

import numpy as np

import bench_common as bc
import reference_runs as refs
from tests.benchmarks import BENCH_DIR


def benchmark_config(benchmark: str) -> dict[str, Any]:
    """A benchmark's config, its equilibrium path made independent of the cwd."""
    cfg = bc.load_config(BENCH_DIR / f"{benchmark}.yaml")
    return {**cfg, "boozmn_file": str(BENCH_DIR / cfg["boozmn_file"])}


class TestBenchmarksSampleTheReferenceParticles(unittest.TestCase):
    def test_every_benchmark_with_reference_data(self) -> None:
        checked = 0
        for ref in refs.load_references():
            for benchmark in ref.particle_data:
                cfg = benchmark_config(benchmark)
                n = int(cfg["validation"]["nparticles"])
                data = refs.load_traces(ref, benchmark, n)
                if data is None:
                    continue
                with self.subTest(reference=ref.name, benchmark=benchmark):
                    _, field = bc.build_field(cfg)
                    velocity = bc.particle(cfg).velocity
                    points, vpar = bc.sample_ensemble(field, n, cfg, velocity)
                    np.testing.assert_array_equal(points, data.starts[:, :3])
                    # parallel speeds [m/s] agree to the last bit of the speed
                    # scale, not bitwise: the scaling to [-velocity, velocity]
                    # may round differently, an absolute difference of up to
                    # one unit in the last place of velocity
                    np.testing.assert_allclose(
                        vpar, data.starts[:, 3], rtol=0.0, atol=np.spacing(velocity)
                    )
                checked += 1
        if checked == 0:
            self.skipTest("no reference data on this machine (see references/)")


if __name__ == "__main__":
    unittest.main()
