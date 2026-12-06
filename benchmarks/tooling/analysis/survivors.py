"""Comparison of collisionless loss traces by their survivors' final states.

The marker-by-marker loss check (physics_check.py) compares nothing when
neither trace loses a marker, as in the Cartesian benchmarks, and little
when a handful are lost. Every marker still ends somewhere, though, and the
markers confined in both traces can be compared at tmax:

- **Radial label** at tmax: the flux label s (Boozer coordinates), or the
  depth inside the plasma boundary (Cartesian ones, the signed distance the
  loss criterion reads), which tells whether one trace drifts outward.
- **Pitch** v_par / v0 at tmax.
- **Energy error** (v_par^2 + 2 mu |B|) / v0^2 - 1 at tmax, mu the marker's
  magnetic moment at its start. A static field conserves the energy, so it
  measures the integrator, not the orbit: its median magnitude per trace,
  and the paired mean shift between traces, say which trace's integrator
  heats or cools the markers and by how much. Waves (the SAW benchmarks)
  exchange energy with the markers, and there it is not compared.

After 10 ms the orbits are chaotic, so the survivors' positions and pitches
decorrelate marker by marker between traces: those two are compared in
distribution (two-sample Kolmogorov-Smirnov and k-sample Anderson-Darling),
with the paired mean shift, which stays a valid if wider interval on the
difference of the means, as collision_stats does. The energy error is a
conserved quantity's drift, so its paired comparison is sharp.

Nothing is graded: the numbers say how far apart the traces are and how
unlikely chance alone makes that.
"""

from dataclasses import dataclass

import numpy as np

from tooling.analysis import collision_stats as cs


@dataclass(frozen=True)
class Survivors:
    """One trace's markers at the end of the trace, every marker included.

    confined is (n,) bool, the markers that reached tmax; radial, pitch and
    energy_error are (n,) float64, the latter None where the energy is not
    conserved (waves). Values of lost markers are not compared.
    """

    confined: np.ndarray
    radial: np.ndarray
    pitch: np.ndarray
    energy_error: np.ndarray | None


@dataclass(frozen=True)
class EnergyComparison:
    """The energy error of the markers confined in both traces a and b."""

    median_abs_a: float  # median |energy error| in a
    median_abs_b: float  # and in b
    variable: cs.VariableComparison  # the signed error, b against a


@dataclass(frozen=True)
class SurvivorComparison:
    """Two collisionless traces of one ensemble, compared at tmax."""

    n_paired: int  # markers confined in both traces
    radial: cs.VariableComparison
    pitch: cs.VariableComparison
    energy: EnergyComparison | None  # None where the energy is not conserved


def energy_error(
    vpar: np.ndarray, mod_b: np.ndarray, mu: np.ndarray, v0: float
) -> np.ndarray:
    """Relative energy error of guiding centres, (v_par^2 + 2 mu |B|) / v0^2 - 1.

    Parameters
    ----------
    vpar : np.ndarray
        (n,) parallel speeds at the end [m/s].
    mod_b : np.ndarray
        (n,) field strength at the end points [T].
    mu : np.ndarray
        (n,) magnetic moments per unit mass at the start [m^2 s^-2 T^-1],
        (v0^2 - v_par0^2) / (2 |B_0|).
    v0 : float
        Speed at the start [m/s].

    Returns
    -------
    np.ndarray
        (n,) energy error relative to the energy at the start, dimensionless.
    """
    return (vpar**2 + 2.0 * mu * mod_b) / v0**2 - 1.0


def compare(a: Survivors, b: Survivors) -> SurvivorComparison:
    """Compare two collisionless traces of the same markers at tmax.

    Parameters
    ----------
    a, b : Survivors
        The same ensemble's markers, in the same order, traced twice.

    Returns
    -------
    SurvivorComparison
        Over markers confined in both: radial label and pitch (paired mean
        shift, spread ratio, KS and AD), and the energy error (medians of
        its magnitude, and the same comparison) where both traces have it.

    Raises
    ------
    ValueError
        If the traces cover different numbers of markers, or fewer than two
        are confined in both.
    """
    if len(a.confined) != len(b.confined):
        raise ValueError(
            f"traces of different ensembles: {len(a.confined)} vs {len(b.confined)}"
        )
    both = a.confined & b.confined
    n = int(both.sum())
    if n < 2:
        raise ValueError(f"{n} markers confined in both traces")
    xa = {"radial": a.radial[both], "pitch": a.pitch[both]}
    xb = {"radial": b.radial[both], "pitch": b.pitch[both]}
    energy = None
    if a.energy_error is not None and b.energy_error is not None:
        xa["energy"], xb["energy"] = a.energy_error[both], b.energy_error[both]
    variables = cs.compare_variables(xa, xb)
    if "energy" in variables:
        energy = EnergyComparison(
            median_abs_a=float(np.median(np.abs(xa["energy"]))),
            median_abs_b=float(np.median(np.abs(xb["energy"]))),
            variable=variables["energy"],
        )
    return SurvivorComparison(
        n_paired=n, radial=variables["radial"], pitch=variables["pitch"], energy=energy
    )


def table(
    rows: list[tuple[str, str, str, SurvivorComparison]], radial_name: str
) -> str:
    """Markdown table of survivor comparisons, one row per pair of traces.

    Each row (machine, a's name, b's name, comparison) names the machine,
    which traces it compares (a against b), and the markers confined in
    both; the radial label's and the pitch's cells are
    collision_stats.describe's, the energy's describe_energy's.
    ``radial_name`` heads the radial label's column.
    """
    lines = [
        f"| Machine | Traces | Paired | {radial_name} | pitch | energy error |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for machine, a, b, c in rows:
        cells = " | ".join(
            [
                cs.describe(c.radial),
                cs.describe(c.pitch),
                describe_energy(c.energy, a, b),
            ]
        )
        lines.append(f"| {machine} | {a} vs {b} | {c.n_paired:,} | {cells} |")
    return "\n".join(lines)


def describe_energy(e: EnergyComparison | None, a: str, b: str) -> str:
    """One energy-error cell: each trace's median magnitude, and the paired
    shift of the signed error with its interval; a and b name the traces."""
    if e is None:
        return "not conserved (waves)"
    lo, hi = e.variable.mean_shift_ci
    return (
        f"median abs {e.median_abs_a:.1e} ({a}) / {e.median_abs_b:.1e} ({b}); "
        f"shift {e.variable.mean_shift:+.1e} ({lo:+.1e} to {hi:+.1e})"
    )


def glance(c: SurvivorComparison, radial_name: str) -> str:
    """The at-a-glance physics cell of a CPU-vs-GPU survivor comparison:
    the KS p-values of the radial label and pitch, and the energy error's
    medians, CPU then GPU."""
    text = (
        f"survivors at tmax: {radial_name} KS p {c.radial.ks_p:.2g}, "
        f"pitch KS p {c.pitch.ks_p:.2g}"
    )
    if c.energy is not None:
        text += (
            f"; energy error, median abs, CPU {c.energy.median_abs_a:.1e}, "
            f"GPU {c.energy.median_abs_b:.1e}"
        )
    return text
