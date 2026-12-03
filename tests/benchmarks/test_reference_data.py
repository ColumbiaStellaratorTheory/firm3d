"""A benchmark's particles are its reference run's (needs the reference data).

make_plots compares a benchmark's validation ensemble with the first n rows of
its reference run's file (tooling/analysis/reference_runs.py), which is only
right if the benchmark samples the same particles in the same order. This checks it for
every benchmark with a reference whose data are on this machine; elsewhere
the test skips, saying so. It builds each equilibrium and samples the full
validation ensemble (or, for upstream's global-seed sampling, its whole
population), a few seconds per benchmark.
"""

import unittest
from typing import Any

import numpy as np

from tooling import cartesian as cart
from tooling import common as bc
from tooling.analysis import reference_runs as refs
from firm3d.field.coordinates import boozer_to_cylindrical


def benchmark_config(benchmark: str) -> dict[str, Any]:
    """A benchmark's config (its input paths resolve from the repository root)."""
    return bc.load_config(bc.config_path(benchmark))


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
                    if data.coordinates == "cartesian":
                        # births in Boozer coordinates, mapped as the example
                        # (and the Cartesian leg) maps them: to rounding, as
                        # the two machines' maths libraries round trig apart
                        # (1e-15 m at most, near z = 0)
                        rphiz = boozer_to_cylindrical(field, points.copy())
                        np.testing.assert_allclose(
                            cart.cylindrical_to_cartesian(rphiz),
                            data.starts[:, :3],
                            rtol=1e-12,
                            atol=1e-12,  # [m]
                        )
                    else:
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
