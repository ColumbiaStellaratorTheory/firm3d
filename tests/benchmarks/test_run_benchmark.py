import dataclasses
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tooling import common as bc
from tooling import fingerprints as fp
from tooling import kinds
import run_benchmark as rb
from tests.benchmarks.support import machine_record


def config(name: str) -> dict:
    return bc.load_config(bc.config_path(name))


class TestCpuRanks(unittest.TestCase):
    def test_one_rank_per_core_without_a_memory_hint(self) -> None:
        self.assertEqual(rb.cpu_ranks({"cpu_cores": 10, "memory_gb": 8}, {}), 10)

    def test_memory_caps_the_ranks(self) -> None:
        cfg = {"execution": {"cpu_rank_memory_gb": 1.0}}
        hw = {"cpu_cores": 10, "memory_gb": 8}
        expected = int((8 - rb.MEMORY_RESERVE_GB) // 1.0)
        self.assertEqual(rb.cpu_ranks(hw, cfg), expected)

    def test_never_more_ranks_than_cores(self) -> None:
        cfg = {"execution": {"cpu_rank_memory_gb": 0.1}}
        self.assertEqual(rb.cpu_ranks({"cpu_cores": 10, "memory_gb": 128}, cfg), 10)

    def test_always_at_least_one_rank(self) -> None:
        cfg = {"execution": {"cpu_rank_memory_gb": 64.0}}
        self.assertEqual(rb.cpu_ranks({"cpu_cores": 10, "memory_gb": 8}, cfg), 1)

    def test_every_suite_config_gives_its_rank_memory(self) -> None:
        # the free-memory check needs it: without it a leg starts however
        # little memory is free
        for name in bc.suite_benchmarks():
            with self.subTest(name):
                self.assertGreater(config(name)["execution"]["cpu_rank_memory_gb"], 0.0)


class TestMemoryNeeded(unittest.TestCase):
    def test_ranks_need_and_margin(self) -> None:
        cfg = {"execution": {"cpu_rank_memory_gb": 2.0}}
        expected = 6 * 2.0 + rb.FREE_MEMORY_MARGIN_GB
        self.assertEqual(rb.memory_needed_gb(cfg, 6), expected)

    def test_nothing_without_a_memory_hint(self) -> None:
        self.assertEqual(rb.memory_needed_gb({}, 10), 0.0)


class TestMemoryShortage(unittest.TestCase):
    """run() skips a benchmark whose CPU ranks the free memory cannot hold."""

    # conservation-qh's need on a 16 GB M4: 5 ranks of 2 GB, 11 GB with the margin
    HW = machine_record(cpu_cores=10, memory_gb=16)
    CFG = {"execution": {"cpu_rank_memory_gb": 2.0}}

    def run_with_free(self, free_gb: float, results: Path) -> None:
        kind = kinds.kind({"kind": "loss"})
        with (
            mock.patch.object(rb, "RESULTS_DIR", results),
            mock.patch.object(rb, "fingerprints", return_value={}),
            mock.patch.object(rb, "software", return_value={}),
            mock.patch.object(rb.mach, "machine", return_value=self.HW),
            mock.patch.object(rb.mach, "free_memory_gb", return_value=free_gb),
            mock.patch.object(rb, "run_leg", side_effect=RuntimeError("leg")),
        ):
            rb.run("upstream-saw", self.CFG, kind, "tester", {})

    def test_skips_when_the_ranks_do_not_fit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(rb.MemoryShortageError) as shortage:
                self.run_with_free(10.5, Path(tmp))
            self.assertIn("on 5 ranks needs 11.0 GB", str(shortage.exception))
            self.assertIn("Close other apps", str(shortage.exception))
            self.assertEqual(list(Path(tmp).iterdir()), [])  # no run folder

    def test_runs_when_they_fit(self) -> None:
        # the CPU leg starts, on the machine's ranks
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(rb, "cpu_command", return_value=[]) as command,
            self.assertRaisesRegex(RuntimeError, "leg"),
        ):
            self.run_with_free(11.5, Path(tmp))
        self.assertEqual(command.call_args.args[1], 5)


class TestMain(unittest.TestCase):
    def run_main(self, allow_dirty: bool) -> tuple[mock.Mock, mock.Mock, str]:
        """main() on two benchmarks, the first skipped for want of memory:
        the run, sleep, and the message it exits with."""
        names = ["conservation-qh", "upstream-saw"]
        args = mock.Mock(
            all=False, benchmarks=names, tag="tester", allow_dirty=allow_dirty
        )
        plans = [(name, {}, None) for name in names]
        ran = mock.Mock(side_effect=[rb.MemoryShortageError("short"), True])
        with (
            mock.patch.object(rb, "parse_args", return_value=args),
            mock.patch.object(rb, "plan", side_effect=plans),
            mock.patch.object(rb, "preflight", return_value={}),
            mock.patch.object(rb, "checked_conditions", return_value={}),
            mock.patch.object(rb.time, "sleep") as sleep,
            mock.patch.object(rb, "run", ran),
            mock.patch("builtins.print"),
            self.assertRaises(SystemExit) as end,
        ):
            rb.main()
        return ran, sleep, str(end.exception.code)

    def test_a_skipped_benchmark_does_not_stop_the_others(self) -> None:
        ran, _, message = self.run_main(allow_dirty=False)
        self.assertEqual(
            [c.args[0] for c in ran.call_args_list], ["conservation-qh", "upstream-saw"]
        )
        self.assertIn("skipped, too little memory free: conservation-qh", message)
        self.assertIn("run_benchmark.py conservation-qh --tag tester", message)
        self.assertNotIn("--allow-dirty", message)
        self.assertNotIn("failed", message)

    def test_no_cooldown_after_a_skipped_benchmark(self) -> None:
        _, sleep, _ = self.run_main(allow_dirty=False)
        sleep.assert_not_called()

    def test_rerun_command_keeps_allow_dirty(self) -> None:
        _, _, message = self.run_main(allow_dirty=True)
        self.assertIn("--tag tester --allow-dirty", message)


class TestBuildProblem(unittest.TestCase):
    SOURCES = "a" * 64

    def problem(self, binary: bytes, built_sources: str | None) -> str | None:
        with tempfile.TemporaryDirectory() as tmp:
            built = Path(tmp) / "firm3dpp.so"
            built.write_bytes(binary)
            return rb.build_problem(str(built), built_sources, self.SOURCES)

    def test_current_build_passes(self) -> None:
        self.assertIsNone(self.problem(b"binary", self.SOURCES))

    def test_stale_build_is_refused(self) -> None:
        for built_sources in ("b" * 64, None):  # None: built before the hash
            problem = self.problem(b"binary", built_sources)
            self.assertIn("stale", problem or "", built_sources)

    def test_openmp_build_is_refused(self) -> None:
        # what a build linking Homebrew's libomp carries in its load commands
        binary = b"binary /opt/homebrew/opt/libomp/lib/libomp.dylib"
        self.assertIn("OpenMP", self.problem(binary, self.SOURCES) or "")

    def test_unlocated_build_is_refused(self) -> None:
        self.assertIsNotNone(rb.build_problem(None, self.SOURCES, self.SOURCES))


class TestCpuCommand(unittest.TestCase):
    def test_launches_through_mpi4py(self) -> None:
        cmd = rb.cpu_command(kinds.KINDS["loss"], 4, Path("c.yaml"), Path("o.json"))
        self.assertEqual(cmd[:3], ["mpiexec", "-n", "4"])
        # the leg runs as a module of the tooling package, under mpi4py
        self.assertEqual(
            cmd[-6:],
            ["-m", "mpi4py", "-m", "tooling.legs.cpu_loss", "c.yaml", "o.json"],
        )
        self.assertNotIn("-x", cmd)

    def test_passes_the_kinds_environment(self) -> None:
        cmd = rb.cpu_command(
            kinds.KINDS["conservation"], 4, Path("c.yaml"), Path("o.json")
        )
        for var in kinds.KINDS["conservation"].mpi_env:
            i = cmd.index(var)
            self.assertEqual(cmd[i - 1], "-x")


class TestFingerprints(unittest.TestCase):
    def test_key_order_does_not_matter(self) -> None:
        cfg = config("alpha-loss-wistell-a")
        reordered = dict(reversed(list(cfg.items())))
        self.assertEqual(
            rb.fingerprints(cfg)["config"], rb.fingerprints(reordered)["config"]
        )

    def test_execution_section_is_not_part_of_the_workload(self) -> None:
        cfg = config("conservation-qh")
        tuned = dict(cfg, execution={"cpu_rank_memory_gb": 4.0})
        self.assertEqual(
            rb.fingerprints(cfg)["config"], rb.fingerprints(tuned)["config"]
        )

    def test_workload_changes_change_the_fingerprint(self) -> None:
        cfg = config("conservation-qh")
        changed = dict(cfg, nparticles=cfg["nparticles"] + 1)
        self.assertNotEqual(
            rb.fingerprints(cfg)["config"], rb.fingerprints(changed)["config"]
        )

    def test_coil_field_fingerprints_both_input_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            coils, wout = Path(tmp) / "coils", Path(tmp) / "wout.nc"
            coils.write_text("coils")
            wout.write_text("wout")
            cfg = {"coils": {"coils_file": str(coils), "wout_file": str(wout)}}
            before = fp.equilibrium_sha256(cfg)
            wout.write_text("another equilibrium")
            self.assertNotEqual(fp.equilibrium_sha256(cfg), before)
            coils.write_text("other coils")
            self.assertNotEqual(fp.equilibrium_sha256(cfg), before)


class TestRequirements(unittest.TestCase):
    def test_coil_field_kinds_need_simsopt(self) -> None:
        for name in ("cartesian", "cartesian_collisions", "cartesian_trajectories"):
            self.assertIn("simsopt", kinds.KINDS[name].requires, name)
        self.assertEqual(kinds.KINDS["loss"].requires, ())

    def test_a_missing_package_is_named(self) -> None:
        kind = kinds.Kind("a.py", "b.py", kinds.loss_sanity, kinds.loss_summary)
        needy = dataclasses.replace(kind, requires=("numpy", "no_such_package_xyz"))
        self.assertEqual(rb.missing_packages(needy), ["no_such_package_xyz"])


class TestParseArgs(unittest.TestCase):
    def parse(self, *argv: str):
        with mock.patch("sys.argv", ["run_benchmark.py", *argv]):
            return rb.parse_args()

    def test_valid_tag(self) -> None:
        args = self.parse("conservation-qh", "--tag", "neil-d2")
        self.assertEqual(
            (args.benchmarks, args.all, args.tag, args.allow_dirty),
            (["conservation-qh"], False, "neil-d2", False),
        )

    def test_several_benchmarks_by_name(self) -> None:
        args = self.parse("upstream-saw", "upstream-saw-nok", "--tag", "n")
        self.assertEqual(args.benchmarks, ["upstream-saw", "upstream-saw-nok"])

    def test_all_benchmarks(self) -> None:
        args = self.parse("--all", "--tag", "n")
        self.assertEqual((args.benchmarks, args.all), ([], True))

    def test_names_or_all_but_not_both_nor_neither(self) -> None:
        for argv in (("--tag", "n"), ("upstream-saw", "--all", "--tag", "n")):
            with (
                self.subTest(argv=argv),
                self.assertRaises(SystemExit),
                mock.patch("sys.stderr"),
            ):
                self.parse(*argv)

    def test_tag_with_unsafe_characters_is_refused(self) -> None:
        for tag in ("../x", "a b", "-lead"):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                self.parse("conservation-qh", "--tag", tag)

    def test_tag_is_required(self) -> None:
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.parse("conservation-qh")


class TestPlan(unittest.TestCase):
    def test_a_suite_benchmark_is_planned(self) -> None:
        name, cfg, kind = rb.plan("upstream-saw")
        self.assertEqual((name, kind), ("upstream-saw", kinds.KINDS["loss"]))
        self.assertIn("perturbation", cfg)

    def test_an_unknown_benchmark_is_refused_with_the_suite(self) -> None:
        with self.assertRaisesRegex(SystemExit, "no benchmark 'nope'.*upstream-saw"):
            rb.plan("nope")

    def test_a_misspelt_key_fails_before_anything_runs(self) -> None:
        cfg = config("upstream-saw")
        cfg["sead"] = cfg.pop("seed")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(json.dumps(cfg))  # YAML reads JSON
            with (
                mock.patch.object(rb.bc, "config_path", return_value=path),
                self.assertRaisesRegex(ValueError, "sead"),
            ):
                rb.plan("upstream-saw")


# a crash report's text as macOS writes it: JSON, the assertion's quotes escaped
FAULT_REPORT = (
    '{"asi": {"libsystem_malloc.dylib": ["BUG IN LIBMALLOC: malloc assertion '
    '\\"err == VM_RECLAIM_SUCCESS\\" failed (xzone_segment.c:342)"]}}'
)


class TestAllocatorFault(unittest.TestCase):
    """A leg killed by macOS's allocator fault is run once more; nothing else is."""

    def report(self, folder: Path, name: str, text: str, mtime: float) -> None:
        path = folder / name
        path.write_text(text)
        os.utime(path, (mtime, mtime))

    def test_a_new_report_of_the_fault_is_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.report(folder, "python3.12-new.ips", FAULT_REPORT, 2000.0)
            self.assertTrue(rb.allocator_fault_since(1000.0, folder, wait_s=0))

    def test_old_reports_and_other_crashes_are_not(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.report(folder, "python3.12-old.ips", FAULT_REPORT, 500.0)
            self.report(folder, "python3.12-other.ips", '{"asi": {}}', 2000.0)
            self.report(folder, "Metal-new.ips", FAULT_REPORT, 2000.0)
            self.assertFalse(rb.allocator_fault_since(1000.0, folder, wait_s=0))

    def run_leg(self, outcomes: list[bool], fault: bool) -> tuple[dict, int]:
        """run_leg with the leg's runs succeeding or failing as outcomes say."""
        calls = iter(outcomes)

        def leg(cmd: list[str], **kwargs: object) -> None:
            if not next(calls):
                raise subprocess.CalledProcessError(133, cmd)

        with (
            mock.patch.object(rb.subprocess, "run", side_effect=leg) as run,
            mock.patch.object(rb, "allocator_fault_since", return_value=fault),
            mock.patch.object(rb.mach, "conditions", return_value={}),
        ):
            return rb.run_leg(["leg"]), run.call_count

    def test_a_leg_killed_by_the_fault_runs_again(self) -> None:
        leg, runs = self.run_leg([False, True], fault=True)
        self.assertEqual((leg["reruns"], runs), (1, 2))

    def test_a_clean_leg_runs_once_and_records_no_rerun(self) -> None:
        leg, runs = self.run_leg([True], fault=False)
        self.assertEqual(runs, 1)
        self.assertNotIn("reruns", leg)

    def test_any_other_failure_is_not_rerun(self) -> None:
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_leg([False, True], fault=False)

    def test_a_second_failure_is_not_rerun(self) -> None:
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_leg([False, False, True], fault=True)


if __name__ == "__main__":
    unittest.main()
