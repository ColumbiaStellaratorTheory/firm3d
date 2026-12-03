"""What differs between kinds of benchmark, for run_benchmark.py.

A benchmark's config names its kind (``kind:``); configs written before
kinds existed are loss benchmarks. Each kind has its own leg scripts, its
own run-time sanity check (a tripwire for a broken build or install, not a
physics comparison), and its own printed summary.

- loss: fusion-birth alphas, wall time vs ensemble size and the
  loss-fraction history (tooling/legs/cpu_loss.py, tooling/legs/metal_loss.py)
- conservation: p_eta drift in an exactly quasi-symmetric field over a grid
  of resolutions and tolerances (tooling/legs/cpu_conservation.py,
  tooling/legs/metal_conservation.py)
- collisions: fusion-birth alphas with Coulomb collisions, wall time vs
  ensemble size and the final-state distributions (tooling/legs/cpu_collisions.py,
  tooling/legs/metal_collisions.py)
- cartesian: alphas in a coil field traced in Cartesian coordinates, wall
  time vs ensemble size and the loss-fraction history, as the loss kind
  (tooling/legs/cpu_cartesian.py, tooling/legs/metal_cartesian.py)
- cartesian_collisions: the collisions kind's alphas traced with collisions
  in a coil field in Cartesian coordinates on Metal; the CPU leg traces them
  in Boozer coordinates, as no CPU tracer does Cartesian collisions
  (tooling/legs/cpu_collisions.py, tooling/legs/metal_cartesian_collisions.py)
- trajectories, cartesian_trajectories: the loss and cartesian kinds with
  every particle's state saved every tracing.dt_save_s, as upstream's
  trajectory examples do, the saving timed with the tracing
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

Results = dict[str, Any]

# Loss: CPU and GPU loss counts must agree within this many standard
# deviations of the difference of two independent Poisson counts. Both
# backends trace the same markers, so genuine disagreement is far smaller:
# the bound is loose on purpose, and only a broken build or install exceeds it.
SANITY_SIGMAS = 3.0
# Conservation: in cells whose tolerance float32 resolves (its machine epsilon
# is 1.2e-7), CPU and GPU median drifts must agree within this factor, either
# way. Both are integration-error dominated there and agree to well within 2x.
SANITY_MIN_TOL = 1e-6
SANITY_FACTOR = 10.0
# Collisions: CPU and GPU mean speeds at tmax must agree within this fraction
# of the birth speed. In upstream's 10 ms workload the alphas slow by about 4%
# of it; the two tracers' means differ by a few 1e-4 from sampling alone, and
# a kick that is missing or wrongly scaled moves the mean by percent.
SANITY_SPEED_SHIFT = 0.01


@dataclass(frozen=True)
class Kind:
    """The leg scripts, sanity check, and summary of one kind of benchmark,
    and the config sections its legs read."""

    cpu_script: str  # the CPU leg's module, run as python -m under mpiexec
    metal_script: str  # the Metal leg's module, run as python -m
    sanity_check: Callable[[Results, Results], Results]
    summary: Callable[[Results, Results], list[str]]
    # the plain config sections and their exact keys (tooling.common.check_sections)
    sections: Mapping[str, frozenset[str]] = field(default_factory=dict)
    # whether its config needs a backgrounds section (tooling.common.Backgrounds)
    needs_backgrounds: bool = False
    # whether its legs time the same workload, so that their ratio is a
    # speedup the pages may quote
    comparable_timing: bool = True
    # packages its legs import beyond firm3d's own (pyproject's benchmarks
    # extra), which run_benchmark.py checks before anything runs
    requires: tuple[str, ...] = ()
    # environment for the MPI ranks, passed as mpiexec -x NAME=VALUE
    mpi_env: tuple[str, ...] = ()


def kind_of(cfg: dict[str, Any]) -> str:
    """The config's kind; configs from before kinds existed are loss ones."""
    return cfg.get("kind", "loss")


def kind(cfg: dict[str, Any]) -> Kind:
    """The config's Kind.

    Raises
    ------
    ValueError
        If the config names a kind not in KINDS.
    """
    name = kind_of(cfg)
    if name not in KINDS:
        raise ValueError(f"kind {name!r} is not one of {', '.join(KINDS)}")
    return KINDS[name]


def loss_sanity(cpu: Results, metal: Results) -> Results:
    """Check CPU and GPU loss counts agree, workload by workload.

    Returns
    -------
    Results
        ``passed`` (bool) and the per-workload ``checks``.
    """
    pairs = [
        (f"{c['nparticles']} x {c['tmax_s']:g} s", c["n_lost"], g["n_lost"])
        for c, g in zip(cpu["scaling"], metal["scaling"], strict=True)
    ]
    v_cpu, v_gpu = cpu["validation"], metal["validation"]
    pairs.append(
        (
            f"{v_cpu['nparticles']} x {v_cpu['tmax_s']:g} s (validation)",
            v_cpu["n_lost"],
            v_gpu["n_lost"],
        )
    )
    checks = [
        {
            "workload": name,
            "n_lost_cpu": n_cpu,
            "n_lost_metal": n_gpu,
            "passed": abs(n_cpu - n_gpu) <= SANITY_SIGMAS * math.sqrt(n_cpu + n_gpu),
        }
        for name, n_cpu, n_gpu in pairs
    ]
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def loss_summary(cpu: Results, metal: Results) -> list[str]:
    """Wall times, speedups, and loss counts, one line per workload."""
    rows = [
        *zip(cpu["scaling"], metal["scaling"], strict=True),
        (cpu["validation"], metal["validation"]),
    ]
    lines = [f"{'workload':>24}  {'CPU [s]':>8}  {'GPU [s]':>8}  speedup  lost CPU/GPU"]
    for c, g in rows:
        workload = f"{c['nparticles']} x {c['tmax_s']:g} s"
        lines.append(
            f"{workload:>24}  {c['wall_s']:8.2f}  {g['wall_s']:8.2f}  "
            f"{c['wall_s'] / g['wall_s']:6.1f}x  {c['n_lost']:>5} / {g['n_lost']}"
        )
    return lines


def conservation_sanity(cpu: Results, metal: Results) -> Results:
    """Check CPU and GPU median drifts agree where float32 can resolve tol.

    Fails when no cell is at such a tolerance, since nothing is then
    compared; two zero drifts agree.

    Returns
    -------
    Results
        ``passed`` (bool) and the per-cell ``checks``.
    """
    checks = []
    for c, g in zip(cpu["cells"], metal["cells"], strict=True):
        if c["tol"] < SANITY_MIN_TOL:
            continue
        d_cpu, d_gpu = c["drift"]["p50"], g["drift"]["p50"]
        # two exact traces agree; an exact CPU against a drifting GPU does not
        exact = 1.0 if d_gpu == 0 else math.inf
        ratio = d_gpu / d_cpu if d_cpu > 0 else exact
        checks.append(
            {
                "workload": f"resolution {c['resolution']}, tol {c['tol']:g}",
                "median_drift_cpu": d_cpu,
                "median_drift_metal": d_gpu,
                "passed": 1 / SANITY_FACTOR <= ratio <= SANITY_FACTOR,
            }
        )
    if not checks:
        # nothing compared is no evidence of agreement
        checks.append(
            {"workload": f"no cell at tol >= {SANITY_MIN_TOL:g}", "passed": False}
        )
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def conservation_summary(cpu: Results, metal: Results) -> list[str]:
    """Wall times and median drifts, one line per (resolution, tolerance)."""
    lines = [
        f"{'resolution, tol':>18}  {'CPU [s]':>8}  {'GPU [s]':>8}  speedup  "
        "median drift CPU / GPU"
    ]
    for c, g in zip(cpu["cells"], metal["cells"], strict=True):
        cell = f"{c['resolution']}, {c['tol']:g}"
        lines.append(
            f"{cell:>18}  {c['wall_s']:8.2f}  {g['wall_s']:8.2f}  "
            f"{c['wall_s'] / g['wall_s']:6.1f}x  "
            f"{c['drift']['p50']:.2e} / {g['drift']['p50']:.2e}"
        )
    return lines


def collisions_sanity(cpu: Results, metal: Results) -> Results:
    """Check CPU and GPU loss counts, and mean speeds at tmax, agree.

    Returns
    -------
    Results
        ``passed`` (bool) and the ``checks``: the loss counts per workload
        (as loss_sanity), then the mean v / v0 of the validation ensemble.
    """
    checks = loss_sanity(cpu, metal)["checks"]
    v_cpu = cpu["validation"]["moments"]["v"]["mean"]
    v_gpu = metal["validation"]["moments"]["v"]["mean"]
    checks.append(
        {
            "workload": "mean v / v0 at tmax (validation)",
            "mean_speed_cpu": v_cpu,
            "mean_speed_metal": v_gpu,
            "passed": abs(v_gpu - v_cpu) <= SANITY_SPEED_SHIFT,
        }
    )
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def collisions_summary(cpu: Results, metal: Results) -> list[str]:
    """Wall times, speedups, and losses per workload, then the moments at tmax."""
    lines = loss_summary(cpu, metal)
    lines.append(f"{'at tmax, confined':>24}  {'CPU':>17}  {'GPU':>17}")
    m_cpu, m_gpu = cpu["validation"]["moments"], metal["validation"]["moments"]
    for key, name in (("v", "v / v0"), ("xi", "pitch"), ("s", "s")):
        c, g = m_cpu[key], m_gpu[key]
        lines.append(
            f"{name + ' mean ± std':>24}  {c['mean']:8.5f} ± {c['std']:.5f}  "
            f"{g['mean']:8.5f} ± {g['std']:.5f}"
        )
    return lines


# the sections of the fusion-birth kinds (loss and collisions)
ALPHA_SECTIONS = {
    "tracing": frozenset({"tmax_s", "tol"}),
    "validation": frozenset({"nparticles", "tmax_s", "tmin_s"}),
    "interpolation": frozenset({"degree", "resolution"}),
}

# a coil field's section (tooling.cartesian.Coils)
COIL_KEYS = frozenset(
    {
        "coils_file",
        "wout_file",
        "order",
        "points_per_period",
        "launch_s",
        "classifier_h",
        "classifier_p",
    }
)

# the tracing section of a kind that saves trajectories (tooling.common.save_options)
SAVING_TRACING = ALPHA_SECTIONS["tracing"] | {"dt_save_s"}

KINDS = {
    "loss": Kind(
        "tooling.legs.cpu_loss",
        "tooling.legs.metal_loss",
        loss_sanity,
        loss_summary,
        sections=ALPHA_SECTIONS,
    ),
    "conservation": Kind(
        "tooling.legs.cpu_conservation",
        "tooling.legs.metal_conservation",
        conservation_sanity,
        conservation_summary,
        sections={
            "tracing": frozenset({"tmax_s", "dt_save_s"}),
            "interpolation": frozenset({"degree"}),
        },
        # one maths thread per rank: the field builds otherwise oversubscribe
        # the cores, doubling build time and per-rank memory
        mpi_env=("VECLIB_MAXIMUM_THREADS=1", "OMP_NUM_THREADS=1"),
    ),
    "collisions": Kind(
        "tooling.legs.cpu_collisions",
        "tooling.legs.metal_collisions",
        collisions_sanity,
        collisions_summary,
        sections={
            **ALPHA_SECTIONS,
            "tracing": ALPHA_SECTIONS["tracing"] | {"rng_seed"},
        },
        needs_backgrounds=True,
    ),
    "cartesian": Kind(
        "tooling.legs.cpu_cartesian",
        "tooling.legs.metal_cartesian",
        loss_sanity,
        loss_summary,
        sections={**ALPHA_SECTIONS, "coils": COIL_KEYS},
        requires=("simsopt",),  # the coil field, the sampler, the CPU tracer
    ),
    "cartesian_collisions": Kind(
        "tooling.legs.cpu_collisions",
        "tooling.legs.metal_cartesian_collisions",
        collisions_sanity,
        collisions_summary,
        sections={
            **ALPHA_SECTIONS,
            "tracing": ALPHA_SECTIONS["tracing"] | {"rng_seed"},
            "coils": COIL_KEYS,
        },
        needs_backgrounds=True,
        comparable_timing=False,  # the CPU leg traces Boozer coordinates
        requires=("simsopt",),  # the coil field
    ),
    "trajectories": Kind(
        "tooling.legs.cpu_loss",
        "tooling.legs.metal_loss",
        loss_sanity,
        loss_summary,
        sections={**ALPHA_SECTIONS, "tracing": SAVING_TRACING},
    ),
    "cartesian_trajectories": Kind(
        "tooling.legs.cpu_cartesian",
        "tooling.legs.metal_cartesian",
        loss_sanity,
        loss_summary,
        sections={**ALPHA_SECTIONS, "tracing": SAVING_TRACING, "coils": COIL_KEYS},
        requires=("simsopt",),  # the coil field, the sampler, the CPU tracer
    ),
}
