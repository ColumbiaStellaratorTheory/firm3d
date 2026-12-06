import copy
import unittest

from tooling import common as bc
from tooling import config
from tooling import fingerprints as fp


def suite_config(benchmark: str) -> dict:
    """A suite benchmark's config, as YAML parses it."""
    return bc.load_config(bc.config_path(benchmark))


class TestSuiteConfigs(unittest.TestCase):
    def test_every_suite_config_loads(self) -> None:
        for benchmark in bc.suite_benchmarks():
            with self.subTest(benchmark=benchmark):
                cfg = config.load(bc.config_path(benchmark))
                self.assertEqual(cfg.raw, suite_config(benchmark))

    def test_fingerprints_hash_the_raw_config_unchanged(self) -> None:
        # filed runs stay current only if the fingerprint is the parsed one's
        for benchmark in bc.suite_benchmarks():
            with self.subTest(benchmark=benchmark):
                raw = suite_config(benchmark)
                before = fp.workload_fingerprints(raw)
                cfg = config.parse(raw)
                self.assertEqual(fp.workload_fingerprints(cfg.raw), before)

    def test_typed_values(self) -> None:
        cfg = config.load(bc.config_path("upstream-boozer-collisional-tight"))
        self.assertEqual(cfg.kind, "collisions")
        self.assertEqual(
            (cfg.tracing.tol("cpu"), cfg.tracing.tol("metal")), (1e-8, 1e-7)
        )
        self.assertEqual(cfg.tracing.rng_seed, 0)
        assert cfg.validation is not None and cfg.backgrounds is not None
        self.assertEqual(cfg.validation.nparticles, 10_000)
        self.assertEqual(len(cfg.backgrounds.species), 3)
        self.assertEqual(cfg.sampling.scheme, "global_seed")
        self.assertIsNone(cfg.coils)
        cons = config.load(bc.config_path("conservation-qh"))
        assert cons.conservation is not None
        self.assertEqual(cons.conservation.resolutions, (16, 32, 48, 64))
        self.assertIsNone(cons.validation)
        with self.assertRaisesRegex(ValueError, "no tracing tolerance"):
            cons.tracing.tol("cpu")


class TestMisspeltKeys(unittest.TestCase):
    """A misspelt key fails at load, naming it."""

    def setUp(self) -> None:
        self.raw = suite_config("upstream-cartesian")

    def test_unknown_top_level_key(self) -> None:
        raw = copy.deepcopy(self.raw)
        raw["glance_tilte"] = raw.pop("glance_title")
        with self.assertRaisesRegex(ValueError, "glance_tilte"):
            config.parse(raw)

    def test_key_of_another_kind(self) -> None:
        raw = copy.deepcopy(self.raw)
        raw["perturbation"] = {}
        with self.assertRaisesRegex(ValueError, "perturbation"):
            config.parse(raw)

    def test_missing_key(self) -> None:
        raw = copy.deepcopy(self.raw)
        del raw["seed"]
        with self.assertRaisesRegex(ValueError, r"needs the key\(s\) \['seed'\]"):
            config.parse(raw)

    def test_misspelt_section_key(self) -> None:
        raw = copy.deepcopy(self.raw)
        raw["validation"]["n_particles"] = raw["validation"].pop("nparticles")
        with self.assertRaisesRegex(ValueError, "validation section"):
            config.parse(raw)

    def test_misspelt_execution_key(self) -> None:
        raw = copy.deepcopy(self.raw)
        raw["execution"] = {"cpu_rank_memory": 1.0}
        with self.assertRaisesRegex(ValueError, "execution may hold only"):
            config.parse(raw)

    def test_misspelt_helicity_key(self) -> None:
        raw = suite_config("conservation-qh")
        raw["helicity"] = {"m": 1, "N": -4}
        with self.assertRaisesRegex(ValueError, "helicity"):
            config.parse(raw)

    def test_unknown_kind(self) -> None:
        raw = copy.deepcopy(self.raw)
        raw["kind"] = "cartesain"
        with self.assertRaisesRegex(ValueError, "cartesain"):
            config.parse(raw)


if __name__ == "__main__":
    unittest.main()
