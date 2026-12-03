"""Fingerprints of a run's workload and code: SHA-256 hashes of their files.

A hash changes with any byte of what it covers, so equal hashes mean the same
files. A run records three: its config's (but for the execution section),
its input files' (the equilibrium, and a coil field's coils), and the Metal
sources' (the kernel and wrapper files). make_plots.py plots only the runs
whose workload fingerprints match the benchmark's config as it is now.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

from tooling.common import REPO_ROOT

# the files the Metal backend is built from, relative to the repository
METAL_SOURCES = ("src/firm3dpp/metal_kernel.metal", "src/firm3dpp/metal_wrapper.mm")


def workload_fingerprints(
    cfg: dict[str, Any], root: Path = REPO_ROOT
) -> dict[str, str]:
    """The fingerprints that define a run's workload: its config's and its
    input files' (equilibrium_sha256, paths relative to root).

    The config's ``execution`` section says how the legs run, not what they
    compute, so it is left out: tuning it keeps runs current.
    """
    workload = {k: v for k, v in cfg.items() if k != "execution"}
    canonical = json.dumps(workload, sort_keys=True).encode()
    return {
        "config": hashlib.sha256(canonical).hexdigest(),
        "equilibrium": equilibrium_sha256(cfg, root),
    }


def equilibrium_sha256(cfg: dict[str, Any], root: Path = REPO_ROOT) -> str:
    """SHA-256 of the field's input files: the boozmn file's own when it is
    the only one, otherwise that of every input file's digest together (a
    coil field's coils and VMEC files, after the boozmn file if any)."""
    files = [cfg["boozmn_file"]] if "boozmn_file" in cfg else []
    if "coils" in cfg:
        files += [cfg["coils"][k] for k in ("coils_file", "wout_file")]
    if len(files) == 1:
        return sha256_file(root / files[0])
    digests = [sha256_file(root / f) for f in files]
    return hashlib.sha256("".join(digests).encode()).hexdigest()


def metal_sources_sha256() -> str:
    """SHA-256 of the checkout's Metal sources, as the build embeds it."""
    return hashlib.sha256(
        b"".join((REPO_ROOT / p).read_bytes() for p in METAL_SOURCES)
    ).hexdigest()


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()
