"""Marker-by-marker physics comparison of benchmark traces.

The sanity check in run_benchmark.py compares loss *counts*, with a bound
loose enough that only a broken install fails it. Every trace of a benchmark
follows the same seeded markers, though, so two traces (CPU vs GPU on one
machine, or one machine's GPU vs another's) can be compared marker by
marker, which is far more sensitive:

- **Fate.** Markers lost in one trace but not the other (discordant pairs)
  are expected near the loss boundary, where orbits are chaotic and
  roundoff decides. Without a systematic difference they split evenly
  between the two directions; McNemar's exact test asks whether they do.
- **Loss time.** For markers lost in both traces, a Wilcoxon signed-rank
  test on log(t_b / t_a) asks whether one trace loses them systematically
  sooner.

Nothing is graded: the comparisons report their numbers, and the p-values
say how unlikely a split or shift that large would be by chance alone.
Symmetric scatter, however large, does not bias loss statistics; the number
of discordant markers is reported so that unusually noisy traces stay
visible.

Power is limited by how few markers are lost. In the alpha-loss-wistell-a
benchmark about 44 of 5,000 are, and a handful end differently between
CPU and GPU, so a GPU must lose some 35-40% more markers before the fate
test notices. What the data do support is given by a CONFIDENCE interval
on the relative change in the number of markers lost (b against a): exact
(Clopper-Pearson) on how the discordant markers split, conditional on
their number. Tighter claims need more lost markers: a larger ensemble or
a longer tmax.
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import binomtest, chi2, wilcoxon

from tooling.common import lost_mask

CONFIDENCE = 0.95  # of the interval on the relative change in losses


@dataclass(frozen=True)
class Comparison:
    """Marker-by-marker comparison of two traces, a and b, of one ensemble."""

    identical: bool  # final states bitwise equal
    only_a: int  # markers lost in a only
    only_b: int  # markers lost in b only
    n_both: int  # markers lost in both
    loss_change: float  # relative change in markers lost, b against a
    loss_change_ci: tuple[float, float]  # its CONFIDENCE interval
    time_ratio: float  # median loss-time ratio t_b / t_a, markers lost in both
    fate_p: float  # McNemar exact p-value; 1 without discordant markers
    time_p: float  # Wilcoxon signed-rank p-value; 1 without differing times

    @property
    def lost_none(self) -> bool:
        """Neither trace lost a marker, so there is no loss to compare."""
        return self.only_a + self.only_b + self.n_both == 0


@dataclass(frozen=True)
class MachineCheck:
    """All comparisons of one machine's traces.

    ``backends`` compares this machine's CPU (a) with its GPU (b); the
    ``*_vs_reference`` comparisons set the reference machine's trace as a
    and this machine's as b, and are None for the reference itself.
    """

    backends: Comparison
    gpu_vs_reference: Comparison | None
    cpu_vs_reference: Comparison | None

    @property
    def comparisons(self) -> list[Comparison]:
        return [
            c
            for c in (self.backends, self.gpu_vs_reference, self.cpu_vs_reference)
            if c is not None
        ]


def check_machines(
    traces: list[tuple[np.ndarray, np.ndarray]], tmax: float
) -> list[MachineCheck]:
    """Check every machine, the first serving as reference for the others.

    Parameters
    ----------
    traces : list[tuple[np.ndarray, np.ndarray]]
        Per machine, the (cpu, gpu) final states of the validation
        ensemble, each (nparticles, 5) float64 (t, s, theta, zeta, vpar).
    tmax : float
        Tracing time of the validation ensemble [s].

    Returns
    -------
    list[MachineCheck]
        One per machine, in the order given.
    """
    ref_cpu, ref_gpu = traces[0]
    return [
        MachineCheck(
            backends=compare(cpu, gpu, tmax),
            gpu_vs_reference=None if i == 0 else compare(ref_gpu, gpu, tmax),
            cpu_vs_reference=None if i == 0 else compare(ref_cpu, cpu, tmax),
        )
        for i, (cpu, gpu) in enumerate(traces)
    ]


def compare(a: np.ndarray, b: np.ndarray, tmax: float) -> Comparison:
    """Compare two traces of the same markers, marker by marker.

    Parameters
    ----------
    a, b : np.ndarray
        (nparticles, 5) float64 final states (t, s, theta, zeta, vpar) of
        the same ensemble, markers in the same order.
    tmax : float
        Tracing time [s].

    Returns
    -------
    Comparison
        Discordant fates, loss-time shift, and both tests' p-values.

    Raises
    ------
    ValueError
        If the traces cover different numbers of markers.
    """
    if a.shape != b.shape:
        raise ValueError(f"traces of different ensembles: {a.shape} vs {b.shape}")
    lost_a, lost_b = lost_mask(a[:, 0], tmax), lost_mask(b[:, 0], tmax)
    only_a = int(np.sum(lost_a & ~lost_b))
    only_b = int(np.sum(~lost_a & lost_b))
    both = lost_a & lost_b
    time_ratio, time_p = median_ratio(a[both, 0], b[both, 0])
    change, change_ci = loss_change(only_a, only_b, only_a + int(both.sum()))
    return Comparison(
        identical=bool(np.array_equal(a, b)),
        only_a=only_a,
        only_b=only_b,
        n_both=int(both.sum()),
        loss_change=change,
        loss_change_ci=change_ci,
        time_ratio=time_ratio if both.any() else 1.0,
        fate_p=binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0,
        time_p=time_p,
    )


def median_ratio(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Median of the paired ratios b / a, and the Wilcoxon signed-rank p of
    their logs against zero.

    Parameters
    ----------
    a, b : np.ndarray
        (n,) positive paired values.

    Returns
    -------
    tuple[float, float]
        The median ratio (NaN for no pairs), and p (1 when no pair differs:
        equal values carry no sign).
    """
    log_ratio = np.log(b / a)
    shifted = log_ratio[log_ratio != 0.0]
    p = 1.0
    if shifted.size:
        result = wilcoxon(shifted)
        # scipy's stubs do not declare the result's pvalue attribute
        p = float(result.pvalue)  # pyright: ignore[reportAttributeAccessIssue]
    ratio = float(np.exp(np.median(log_ratio))) if log_ratio.size else float("nan")
    return ratio, p


def loss_change(
    only_a: int, only_b: int, lost_a: int
) -> tuple[float, tuple[float, float]]:
    """Relative change in markers lost, b against a, with its interval.

    Only discordant markers change the count: b loses
    (only_b - only_a) / lost_a more, relatively. Conditional on there being
    n = only_a + only_b of them, only_b is binomial with an unknown share
    pi, and the change is n (2 pi - 1) / lost_a, so an exact interval on pi
    maps to one on the change.

    Parameters
    ----------
    only_a, only_b : int
        Markers lost in trace a only, and in trace b only.
    lost_a : int
        Markers lost in trace a.

    With no discordant markers that conditional interval collapses to a
    point, which the data do not support: discordant markers are rare
    events, and seeing none bounds their expected number only by the
    Poisson upper limit for zero counts (3.7 at 95%). The change, at most
    that many markers either way, is then bounded by it unconditionally.

    Returns
    -------
    tuple[float, tuple[float, float]]
        The relative change and its CONFIDENCE interval; zero, with the
        Poisson bound, when no marker's fate differs; NaN when trace a lost
        none.
    """
    discordant = only_a + only_b
    if discordant == 0:
        if lost_a == 0:
            return 0.0, (float("nan"), float("nan"))
        # Poisson upper limit on the mean for zero observed counts
        bound = float(chi2.ppf(0.5 + CONFIDENCE / 2, 2)) / 2 / lost_a
        return 0.0, (-bound, bound)
    if lost_a == 0:
        return float("nan"), (float("nan"), float("nan"))
    share = binomtest(only_b, discordant).proportion_ci(CONFIDENCE, method="exact")
    scale = discordant / lost_a
    return (only_b - only_a) / lost_a, (
        scale * (2 * share.low - 1),
        scale * (2 * share.high - 1),
    )


def table(labels: list[str], checks: list[MachineCheck]) -> str:
    """Markdown table of the marker-by-marker physics check.

    Each cell compares two traces of the validation ensemble: the markers
    whose fate differs (lost in the first only / the second only) with
    McNemar's p, the relative change in markers lost (second against
    first) with its CONFIDENCE interval, and the median loss-time ratio
    (second / first) of markers lost in both with the Wilcoxon signed-rank
    p.
    """
    rows = [
        "| Machine | CPU vs GPU | Reference GPU vs GPU | Reference CPU vs CPU |",
        "| --- | --- | --- | --- |",
    ]
    for label, check in zip(labels, checks, strict=True):
        cells = [
            "reference" if c is None else describe(c)
            for c in (check.backends, check.gpu_vs_reference, check.cpu_vs_reference)
        ]
        rows.append(f"| {label} | {' | '.join(cells)} |")
    return "\n".join(rows)


def describe(c: Comparison) -> str:
    """One physics-table cell: discordant fates and loss-time shift."""
    if c.identical:
        return "identical"
    if c.lost_none:
        return "no marker lost in either trace"
    fates = c.only_a + c.only_b
    if fates == 0:
        return f"fates agree; loss time ×{c.time_ratio:.3f}, p {c.time_p:.2g}"
    return (
        f"{fates} fates differ ({c.only_a} / {c.only_b}), p {c.fate_p:.2g}; "
        f"losses {c.loss_change:+.0%} ({CONFIDENCE:.0%} CI "
        f"{c.loss_change_ci[0]:+.0%} to {c.loss_change_ci[1]:+.0%}); "
        f"loss time ×{c.time_ratio:.3f}, p {c.time_p:.2g}"
    )
