"""Tests of the benchmark tooling in benchmarks/ (fork-local).

The benchmark modules import one another as top-level modules (they run as
scripts from benchmarks/), so that directory is put on the import path here.

The fork's code targets Python 3.11+, and upstream's CI also runs 3.9 and
3.10, so the whole package skips there rather than failing to import.
"""

import sys
import unittest
from pathlib import Path

if sys.version_info < (3, 11):
    raise unittest.SkipTest("the benchmark tooling needs Python 3.11+")

BENCH_DIR = Path(__file__).resolve().parents[2] / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
