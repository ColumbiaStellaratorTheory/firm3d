import os
import sys
import unittest
from unittest import mock

from tooling import machine as mach
from tests.benchmarks.support import machine_record


class TestLabels(unittest.TestCase):
    def test_label_names_every_distinguishing_field(self) -> None:
        label = mach.label(machine_record())
        self.assertEqual(
            label,
            "MacBook Pro (Mac16,1) · Apple M4 · CPU 10 (4P+6E) · GPU 10-core "
            "· 16 GB · macOS 26.6.2",
        )

    def test_slug_is_filesystem_safe(self) -> None:
        slug = mach.slug(machine_record(chip="Apple M4 Pro", gpu_cores=20))
        self.assertEqual(slug, "Mac16-1_M4Pro-20gpu")
        self.assertNotIn(",", slug)
        self.assertNotIn(" ", slug)

    def test_hardware_key_ignores_macos(self) -> None:
        old = mach.hardware_key(machine_record(macos="26.6.2"))
        new = mach.hardware_key(machine_record(macos="26.7"))
        self.assertEqual(old, new)

    def test_hardware_key_tells_binned_chips_apart(self) -> None:
        a = mach.hardware_key(machine_record(chip="Apple M4 Pro", gpu_cores=16))
        b = mach.hardware_key(machine_record(chip="Apple M4 Pro", gpu_cores=20))
        self.assertNotEqual(a, b)


class TestProcessTimes(unittest.TestCase):
    def test_parses_every_ps_time_format(self) -> None:
        # macOS lets the minutes pass 59; hours and days lead when present
        times = mach.parse_ps_times("  1  76:55.57\n 42 1:02:03.50\n7 2-01:00:00.00\n")
        self.assertEqual(set(times), {1, 42, 7})
        self.assertAlmostEqual(times[1], 76 * 60 + 55.57)
        self.assertAlmostEqual(times[42], 3723.5)
        self.assertAlmostEqual(times[7], 2 * 86400 + 3600)

    def test_others_leave_out_the_job(self) -> None:
        before = {1: 10.0, 2: 5.0, 3: 1.0}
        after = {1: 12.0, 2: 9.0, 3: 0.2, 4: 0.5}
        # 1 used 2 s; 2 is the job's; 3's PID was reused (0.2 s, all new);
        # 4 started between the snapshots (0.5 s)
        self.assertAlmostEqual(mach.others_cpu_seconds(before, after, {2}), 2.7)


class TestStopwatch(unittest.TestCase):
    def test_without_a_job_it_only_times(self) -> None:
        with mach.Stopwatch(None) as clock:
            pass
        self.assertEqual(set(clock.timing), {"wall_s"})
        self.assertGreaterEqual(clock.wall_s, 0.0)

    def conditions(self, platform: str) -> dict:
        snapshots = iter([{1: 0.0, 9: 0.0}, {1: 2.0, 9: 50.0}])
        with (
            mock.patch.object(mach, "cpu_seconds_by_process", lambda: next(snapshots)),
            mock.patch.object(mach, "thermal_state", lambda: "fair"),
            mock.patch.object(mach.sys, "platform", platform),
            mock.patch.object(mach.time, "time", side_effect=[0.0, 0.0, 4.0, 4.0]),
            mach.Stopwatch({9}) as clock,
        ):
            pass
        return clock.timing

    def test_others_cores_over_the_span(self) -> None:
        # process 1 used 2 s of CPU over 4 s; 9 is the job's own
        self.assertEqual(
            self.conditions("darwin"),
            {"wall_s": 4.0, "others_cores": 0.5, "thermal_state": "fair"},
        )

    def test_thermal_state_only_on_macos(self) -> None:
        """The tooling's tests also run on Linux CI, which has no NSProcessInfo."""
        self.assertEqual(self.conditions("linux"), {"wall_s": 4.0, "others_cores": 0.5})


class TestFreeMemory(unittest.TestCase):
    def test_parses_memory_pressure(self) -> None:
        text = (
            "The system has 17179869184 (4194304 pages with a page size of 4096).\n"
            "System-wide memory free percentage: 75%\n"
        )
        self.assertEqual(mach.parse_free_percentage(text), 75)

    def test_rejects_other_output(self) -> None:
        with self.assertRaises(ValueError):
            mach.parse_free_percentage("memory_pressure: command failed\n")

    def test_free_share_of_the_machine(self) -> None:
        text = "System-wide memory free percentage: 25%\n"
        with mock.patch.object(mach, "_run", return_value=text):
            self.assertEqual(mach.free_memory_gb({"memory_gb": 16}), 4.0)


@unittest.skipUnless(sys.platform == "darwin", "reads macOS hardware and state")
class TestThisMac(unittest.TestCase):
    def test_process_times_include_this_process(self) -> None:
        self.assertIn(os.getpid(), mach.cpu_seconds_by_process())

    def test_machine_record_is_complete(self) -> None:
        record = mach.machine()
        self.assertEqual(set(record), set(machine_record()))
        self.assertEqual(
            record["cpu_cores"],
            record["cpu_performance_cores"] + record["cpu_efficiency_cores"],
        )
        self.assertGreater(record["gpu_cores"], 0)

    def test_free_memory(self) -> None:
        memory_gb = mach.machine()["memory_gb"]
        self.assertTrue(0 < mach.free_memory_gb({"memory_gb": memory_gb}) <= memory_gb)

    def test_conditions(self) -> None:
        now = mach.conditions()
        self.assertIn(now["thermal_state"], mach.THERMAL_STATES)
        self.assertIsInstance(now["low_power_mode"], bool)
        self.assertGreaterEqual(now["load_average"], 0.0)


if __name__ == "__main__":
    unittest.main()
