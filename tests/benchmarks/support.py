"""Synthetic benchmark runs for the tooling tests: machines, traces, folders.

Builds run folders in the layout run_benchmark.py files (run.json, cpu.json,
metal.json, per-marker .npz), small enough for unit tests. Seeds and sizes
come from config.yaml; every trace of one benchmark follows the same
markers, as real runs do.
"""

import contextlib
import io
import json
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from ruamel.yaml import YAML

from tooling import common as bc
from tooling import survivor_fields as sf
from tooling.config import BenchmarkConfig
from tooling.analysis import collision_stats as cs
from tooling.analysis import survivors as sv

CONFIG = YAML(typ="safe").load((Path(__file__).parent / "config.yaml").read_text())
SEED = int(CONFIG["seed"])
N = int(CONFIG["nparticles"])
TMAX = float(CONFIG["tmax_s"])
N_CONSERVATION = int(CONFIG["conservation_nparticles"])

RESOLUTIONS = (16, 32)  # synthetic conservation grid
TOLERANCES = (1e-4, 1e-6, 1e-8)
# the synthetic alphas: birth speed V0, so v / v0 is v / V0
PARTICLE = {"mass_kg": 2.0, "charge_C": 1.0, "energy_J": 1.0}  # V0 = 1 m/s
# complete configs, as tooling.config parses them; the files they name are
# never read (make_plots reads a field only through survivor_fields, which
# run_make_plots stands in for)
LOSS_CONFIG = {
    "description": "synthetic alphas",
    "boozmn_file": "synthetic_boozmn.nc",
    "particle": PARTICLE,
    "seed": SEED,
    "interpolation": {"resolution": 16, "degree": 3},
    "tracing": {"tmax_s": 1e-3, "tol": 1e-6},
    "scaling_nparticles": [100, 1000],
    "validation": {"nparticles": N, "tmax_s": TMAX, "tmin_s": 1e-5},
}
COLLISION_CONFIG = {
    **LOSS_CONFIG,
    "kind": "collisions",
    "description": "synthetic collisional alphas",
    "tracing": {**LOSS_CONFIG["tracing"], "rng_seed": 0},
    "backgrounds": {
        "density_m3": 1e20,
        "temperature_eV": 1e4,
        "grid_points": 16,
        "species": [
            {
                "name": "electrons",
                "mass_kg": 9.1e-31,
                "charge_C": -1.6e-19,
                "density_fraction": 1.0,
            }
        ],
    },
}
CONSERVATION_CONFIG = {
    "kind": "conservation",
    "description": "synthetic QH markers",
    "boozmn_file": "synthetic_boozmn.nc",
    "helicity": {"m": 1, "n": -4},
    "particle": PARTICLE,
    "seed": SEED,
    "interpolation": {"degree": 3},
    "resolutions": list(RESOLUTIONS),
    "tolerances": list(TOLERANCES),
    "tracing": {"tmax_s": 1e-4, "dt_save_s": 1e-5},
    "nparticles": N_CONSERVATION,
}


def rng(offset: int = 0) -> np.random.Generator:
    """A generator seeded from config.yaml, offset for independent streams."""
    return np.random.default_rng(SEED + offset)


def machine_record(**overrides: Any) -> dict[str, Any]:
    """A machine record as machine.machine() returns it (base M4 defaults)."""
    record = {
        "model_name": "MacBook Pro",
        "model_identifier": "Mac16,1",
        "chip": "Apple M4",
        "cpu_cores": 10,
        "cpu_performance_cores": 4,
        "cpu_efficiency_cores": 6,
        "gpu_cores": 10,
        "memory_gb": 16,
        "macos": "26.6.2",
        "macos_build": "25G83",
    }
    record.update(overrides)
    return record


def final_states(
    n: int, tmax: float, lost_fraction: float, offset: int = 0
) -> np.ndarray:
    """(n, 5) float64 final states (t, s, theta, zeta, vpar).

    The first lost_fraction of the markers end before tmax; the rest survive
    and end on float32(tmax), as single-precision survivors do.
    """
    generator = rng(offset)
    states = generator.uniform(0.0, 1.0, (n, 5))
    states[:, 0] = np.float64(np.float32(tmax))
    n_lost = int(lost_fraction * n)
    states[:n_lost, 0] = generator.uniform(1e-5, 0.9 * tmax, n_lost)
    return states


def loss_results(states: np.ndarray, wall_scale: float) -> dict[str, Any]:
    """cpu.json / metal.json of a loss run with these validation final states."""
    lost = bc.lost_mask(states[:, 0], TMAX)
    times = np.logspace(-5, np.log10(TMAX), 50)
    fraction = [float(np.sum(states[lost, 0] < t)) / len(states) for t in times]
    return {
        "scaling": [
            {
                "nparticles": n,
                "tmax_s": 1e-3,
                "wall_s": wall_scale * n / 1000,
                "n_lost": n // 100,
            }
            for n in (100, 1000)
        ],
        "validation": {
            "nparticles": len(states),
            "tmax_s": TMAX,
            "wall_s": 20.0 * wall_scale,
            "n_lost": int(lost.sum()),
            "loss_times_s": times.tolist(),
            "loss_fraction": fraction,
        },
    }


def collisional_final_states(
    n: int, tmax: float, offset: int = 0, speed_shift: float = 0.0
) -> np.ndarray:
    """(n, 6) final states (t, s, theta, zeta, vpar, v) of collisional traces.

    Speeds slowed to about 0.95 of the birth speed (1 m/s, PARTICLE), with
    an independent kick per trace (offset) on a common start-dependent part
    (offset 0), plus speed_shift; isotropic pitch; two markers lost.
    """
    start = rng(0).uniform(0.9, 1.0, n)
    generator = rng(100 + offset)
    states = np.empty((n, 6))
    states[:, 0] = tmax
    states[:2, 0] = 0.5 * tmax
    states[:, 1] = generator.uniform(0.0, 1.0, n)
    states[:, 2:4] = generator.uniform(0.0, 2 * np.pi, (n, 2))
    states[:, 5] = start + generator.normal(0.0, 0.01, n) + speed_shift
    states[:, 4] = states[:, 5] * generator.uniform(-1.0, 1.0, n)
    return states


def collision_results(states: np.ndarray, wall_scale: float) -> dict[str, Any]:
    """cpu.json / metal.json of a collisional run with these final states."""
    results = loss_results(states, wall_scale)
    validation = results["validation"]
    del validation["loss_times_s"], validation["loss_fraction"]
    validation["moments"] = cs.moments(states, TMAX, 1.0)
    return results


def write_run(
    bench_dir: Path,
    name: str,
    *,
    created: str,
    tag: str,
    machine: dict[str, Any],
    config: dict[str, Any],
    cpu: dict[str, Any],
    metal: dict[str, Any],
    arrays: dict[str, dict[str, Any]],
    sanity: bool = True,
    fingerprints: dict[str, str] | None = None,
    mpi_ranks: int | None = None,
    suite_version: int | None = None,
) -> Path:
    """Write one run folder; arrays maps .npz file names to their arrays.

    The CPU leg uses one rank per core unless mpi_ranks caps it.
    """
    folder = bench_dir / name
    folder.mkdir(parents=True)
    (folder / "cpu.json").write_text(json.dumps(cpu))
    (folder / "metal.json").write_text(json.dumps(metal))
    for filename, data in arrays.items():
        np.savez_compressed(folder / filename, **data)
    record = {
        "suite_version": bc.SUITE_VERSION if suite_version is None else suite_version,
        "created": created,
        "tag": tag,
        "machine": machine,
        "mpi_ranks": machine["cpu_cores"] if mpi_ranks is None else mpi_ranks,
        "config": config,
        "fingerprints": fingerprints
        or {"config": "c0", "equilibrium": "e0", "metal_sources": "m0"},
        "sanity": {"passed": sanity, "checks": []},
    }
    (folder / "run.json").write_text(json.dumps(record))
    return folder


def write_loss_run(
    bench_dir: Path,
    name: str,
    *,
    created: str,
    tag: str = "neil",
    machine: dict[str, Any] | None = None,
    gpu_states: np.ndarray | None = None,
    sanity: bool = True,
    config: dict[str, Any] | None = None,
    fingerprints: dict[str, str] | None = None,
    cpu_wall_scale: float = 7.0,
    conditions: dict[str, Any] | None = None,
) -> Path:
    """A loss run: GPU final states default to the CPU's (identical traces).

    Its CPU timings are cpu_wall_scale times the GPU's; conditions (a
    Stopwatch's others_cores and thermal_state) go into every timed entry.
    """
    cpu_states = final_states(N, TMAX, float(CONFIG["lost_fraction"]))
    gpu = cpu_states if gpu_states is None else gpu_states
    cpu, metal = loss_results(cpu_states, cpu_wall_scale), loss_results(gpu, 1.0)
    for entry in (*cpu["scaling"], cpu["validation"], *metal["scaling"]):
        entry.update(conditions or {})
    metal["validation"].update(conditions or {})
    return write_run(
        bench_dir,
        name,
        created=created,
        tag=tag,
        machine=machine or machine_record(),
        config=LOSS_CONFIG if config is None else config,
        cpu=cpu,
        metal=metal,
        arrays={
            "cpu_final_states.npz": {"final_states": cpu_states},
            "metal_final_states.npz": {"final_states": gpu},
        },
        sanity=sanity,
        fingerprints=fingerprints,
    )


def write_collision_run(
    bench_dir: Path,
    name: str,
    *,
    created: str,
    tag: str = "neil",
    machine: dict[str, Any] | None = None,
    speed_shift: float = 0.0,
    config: dict[str, Any] | None = None,
) -> Path:
    """A collisional run whose GPU kicks differ from the CPU's, shifted by
    speed_shift (in birth speeds)."""
    cpu_states = collisional_final_states(N, TMAX, offset=1)
    gpu_states = collisional_final_states(N, TMAX, offset=2, speed_shift=speed_shift)
    return write_run(
        bench_dir,
        name,
        created=created,
        tag=tag,
        machine=machine or machine_record(),
        config=COLLISION_CONFIG if config is None else config,
        cpu=collision_results(cpu_states, wall_scale=7.0),
        metal=collision_results(gpu_states, wall_scale=1.0),
        arrays={
            "cpu_final_states.npz": {"final_states": cpu_states},
            "metal_final_states.npz": {"final_states": gpu_states},
        },
    )


def conservation_drift(floor: float, offset: int) -> np.ndarray:
    """(nresolutions, ntolerances, nparticles) drifts: tol-limited, then floored."""
    generator = rng(offset)
    medians = np.array(
        [[max(tol * 10.0, floor) for tol in TOLERANCES] for _ in RESOLUTIONS]
    )
    spread = generator.lognormal(
        0.0, 0.5, (len(RESOLUTIONS), len(TOLERANCES), N_CONSERVATION)
    )
    return (medians[:, :, None] * spread).astype(np.float32)


def conservation_results(
    drift: np.ndarray, wall_scale: float, build_s: float
) -> dict[str, Any]:
    """cpu.json / metal.json of a conservation run with these drifts."""
    cells = []
    for i, res in enumerate(RESOLUTIONS):
        for j, tol in enumerate(TOLERANCES):
            d = drift[i, j].astype(np.float64)
            cells.append(
                {
                    "resolution": res,
                    "tol": tol,
                    "field_build_s": build_s * res / 16,
                    "wall_s": wall_scale * (1.0 + j),
                    "n_lost": 3,
                    "drift": {
                        "p50": float(np.median(d)),
                        "p90": float(np.percentile(d, 90)),
                        "p99": float(np.percentile(d, 99)),
                        "max": float(d.max()),
                    },
                }
            )
    return {"cells": cells}


def write_conservation_run(
    bench_dir: Path,
    name: str,
    *,
    created: str,
    tag: str = "neil",
    machine: dict[str, Any] | None = None,
    gpu_offset: int = 1,
    mpi_ranks: int | None = None,
) -> Path:
    """A conservation run: the GPU floors at 2e-6, the CPU at 1e-8.

    gpu_offset seeds the GPU's drifts; two runs with the same offset hold
    bitwise identical GPU drifts, as two runs on one chip do.
    """
    cpu_drift = conservation_drift(floor=1e-8, offset=0)
    gpu_drift = conservation_drift(floor=2e-6, offset=gpu_offset)
    peta0 = rng(2).uniform(1e-19, 1e-18, N_CONSERVATION)
    return write_run(
        bench_dir,
        name,
        created=created,
        tag=tag,
        machine=machine or machine_record(),
        config=CONSERVATION_CONFIG,
        cpu=conservation_results(cpu_drift, wall_scale=4.0, build_s=1.0),
        metal=conservation_results(gpu_drift, wall_scale=1.0, build_s=2.0),
        arrays={
            "cpu_drift.npz": {"drift": cpu_drift, "peta0": peta0},
            "metal_drift.npz": {"drift": gpu_drift, "peta0": peta0},
        },
        mpi_ranks=mpi_ranks,
    )


def marker_page(*names: str) -> str:
    """A page holding only empty make_plots marker pairs, one per name."""
    return "".join(
        f"<!-- make_plots:{n} -->\n<!-- /make_plots:{n} -->\n" for n in names
    )


def run_make_plots(root: Path, names: list[str] | None = None) -> str:
    """make_plots.main over a benchmarks directory laid out under root.

    root holds results/ (the runs), README.md, and suite/<benchmark>/ (the
    pages and configs, see suite_file; make_plots writes the plots there); names are
    main's arguments (none: every benchmark). Returns what it warned
    (stderr); its printed tables are discarded.
    """
    import make_plots as mp  # matplotlib: only the plotting tests need it

    err = io.StringIO()
    with (
        mock.patch.object(mp, "RESULTS_DIR", root / "results"),
        mock.patch.object(mp, "BENCH_DIR", root),
        mock.patch.object(sf, "survivors", synthetic_survivors),
        contextlib.redirect_stderr(err),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        mp.main(names or [])
    return err.getvalue()


def synthetic_survivors(
    cfg: BenchmarkConfig, finals: list[np.ndarray], tmax: float
) -> list[sv.Survivors]:
    """Stand-in for survivor_fields.survivors, which rebuilds a benchmark's
    real field: the synthetic final states' s as the radial label, their
    v_par as the pitch (a birth speed of 1 m/s), and an energy error of
    their zeta, a uniform number in [0, 1), scaled to 1e-6."""
    return [
        sv.Survivors(
            confined=~bc.lost_mask(final[:, 0], tmax),
            radial=final[:, 1],
            pitch=final[:, 4],
            energy_error=SYNTHETIC_ENERGY_ERROR * final[:, 3],
        )
        for final in finals
    ]


SYNTHETIC_ENERGY_ERROR = 1e-6  # scale of synthetic_survivors' energy errors


def suite_file(root: Path, benchmark: str, name: str) -> Path:
    """A file of a test benchmark's folder of the suite under root (its
    README.md page, config.yaml or plots/), the folder made if need be."""
    path = root / "suite" / benchmark / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
