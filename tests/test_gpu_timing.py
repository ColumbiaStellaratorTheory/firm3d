"""Check GPU timing comparisons without a GPU or a Slurm allocation."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

COMPARE = Path(__file__).resolve().parents[1] / ".github/scripts/compare_gpu_timing.py"


class TestGPUTiming(unittest.TestCase):
    def test_new_benchmark_vs_missing_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, pr = Path(tmp) / "base", Path(tmp) / "pr"
            base.mkdir()
            pr.mkdir()
            existing, new = "existing.json", "new.json"
            for path in (base / existing, pr / existing, pr / new):
                path.write_text('{"times": {"tracing": 1.0}}')
            (pr / "benchmarks.txt").write_text(f"{existing}\n{new}\n")
            cmd = [sys.executable, COMPARE]
            for name in (existing, new):
                cmd.extend([base / name, pr / name, name])

            def compare():
                return subprocess.run(cmd, capture_output=True, text=True)

            (base / "benchmarks.txt").write_text(f"{existing}\n")
            result = compare()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("NO BASE", result.stdout)
            self.assertNotIn("Missing results", result.stdout)

            # The same files are incomplete when the base also ran this benchmark.
            (base / "benchmarks.txt").write_text(f"{existing}\n{new}\n")
            result = compare()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(str(base / new), result.stderr)
            self.assertIn("### existing.json", result.stdout)
