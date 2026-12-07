"""Comparisons of FIRM3D's traces with an outside code's, on the same markers.

Pure functions on final states, (n, 5) float64 (t, s, theta, zeta, v_par)
with survivors' times at tmax, as the suite files them and as
tooling.outside.simple builds them from SIMPLE's output. A trace's markers
are the first n of the case's ensemble, so two traces of different sizes
are compared on the markers both followed. Markers an outside code did not
resolve (no physical fate) are left out of every comparison and counted.
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import ks_2samp

from tooling import common as bc
from tooling.analysis import physics_check as phys
from tooling.convergence import study as conv

AXIS_S = 0.01  # markers starting inside this s are the near-axis ones, dimensionless


@dataclass(frozen=True)
class Trace:
    """One code's trace of a case's first n markers."""

    label: str
    final: np.ndarray  # (n, 5) float64 final (t, s, theta, zeta, v_par)
    resolved: np.ndarray  # (n,) bool: a physical fate (lost, or traced to tmax)

    @property
    def n(self) -> int:
        return int(self.final.shape[0])

    def lost(self, tmax: float) -> np.ndarray:
        """(n,) bool: lost before tmax, of the resolved markers."""
        return bc.lost_mask(self.final[:, 0], tmax) & self.resolved


@dataclass(frozen=True)
class TraceSummary:
    """One trace's losses, with the exact interval on their fraction."""

    label: str
    n: int  # markers traced
    n_unresolved: int  # markers without a physical fate
    n_lost: int
    low: float  # Clopper-Pearson CONFIDENCE interval on n_lost / resolved
    high: float
    n_lost_near_axis: int  # lost markers that started at s < AXIS_S
    n_near_axis: int  # resolved markers that started at s < AXIS_S
    min_start_s_lost: float  # smallest starting s of a lost marker (NaN: none)


@dataclass(frozen=True)
class PairResult:
    """Trace b against trace a on the resolved markers both followed."""

    a: str
    b: str
    n: int  # markers compared
    n_excluded: int  # of the markers both followed, unresolved in either
    check: phys.Comparison  # fates marker by marker, change in losses
    ks_statistic: float  # two-sample KS on the loss times (NaN: too few losses)
    ks_p: float
    prompt: list[
        tuple[int, float, float]
    ]  # (marker, t_a, t_b) lost < prompt_s in either
    prompt_agree: int  # prompt losses lost before prompt_s in both


def summarise(trace: Trace, start_s: np.ndarray, tmax: float) -> TraceSummary:
    """A trace's losses, near the axis and in all.

    Parameters
    ----------
    trace : Trace
        The trace, of the first trace.n markers.
    start_s : np.ndarray
        (>= trace.n,) float64 starting s of the case's markers.
    tmax : float
        Tracing time [s].
    """
    lost = trace.lost(tmax)
    s0 = start_s[: trace.n]
    near = s0 < AXIS_S
    n_resolved = int(trace.resolved.sum())
    k = int(lost.sum())
    low, high = conv.clopper_pearson(k, n_resolved, phys.CONFIDENCE)
    return TraceSummary(
        label=trace.label,
        n=trace.n,
        n_unresolved=trace.n - n_resolved,
        n_lost=k,
        low=low,
        high=high,
        n_lost_near_axis=int((lost & near).sum()),
        n_near_axis=int((near & trace.resolved).sum()),
        min_start_s_lost=float(s0[lost].min()) if k else float("nan"),
    )


def compare_pair(a: Trace, b: Trace, tmax: float, prompt_s: float) -> PairResult:
    """Trace b against trace a, marker by marker and in distribution.

    Fates and the change in markers lost come from the suite's physics
    check; the loss-time distributions are compared by a two-sample
    Kolmogorov-Smirnov test, which needs no pairing; prompt losses (lost
    before prompt_s in either trace), where orbits have not yet
    decorrelated, are listed marker by marker.
    """
    n = min(a.n, b.n)
    keep = a.resolved[:n] & b.resolved[:n]
    fa, fb = a.final[:n][keep], b.final[:n][keep]
    index = np.flatnonzero(keep)
    lost_a, lost_b = bc.lost_mask(fa[:, 0], tmax), bc.lost_mask(fb[:, 0], tmax)
    ta, tb = fa[lost_a, 0], fb[lost_b, 0]
    if ta.size and tb.size:
        ks_stat, ks_p = (float(x) for x in np.asarray(ks_2samp(ta, tb)[:2]))
    else:
        ks_stat = ks_p = float("nan")
    early = (fa[:, 0] < prompt_s) | (fb[:, 0] < prompt_s)
    prompt = [
        (int(index[i]), float(fa[i, 0]), float(fb[i, 0])) for i in np.flatnonzero(early)
    ]
    agree = int(np.sum((fa[:, 0] < prompt_s) & (fb[:, 0] < prompt_s)))
    return PairResult(
        a=a.label,
        b=b.label,
        n=int(keep.sum()),
        n_excluded=int(n - keep.sum()),
        check=phys.compare(fa, fb, tmax),
        ks_statistic=ks_stat,
        ks_p=ks_p,
        prompt=prompt,
        prompt_agree=agree,
    )


def loss_curve(
    trace: Trace, times: np.ndarray, tmax: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loss fraction against time, with its exact interval at each time.

    Parameters
    ----------
    trace : Trace
        The trace.
    times : np.ndarray
        (m,) float64 times [s], at most tmax.
    tmax : float
        Tracing time [s].

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        (m,) fraction of the resolved markers lost by each time, and the
        lower and upper ends of its Clopper-Pearson interval.
    """
    t_lost = trace.final[trace.lost(tmax), 0]
    n = int(trace.resolved.sum())
    k = np.searchsorted(np.sort(t_lost), times, side="right")
    bounds = np.array([conv.clopper_pearson(int(ki), n, phys.CONFIDENCE) for ki in k])
    return k / n, bounds[:, 0], bounds[:, 1]


def field_check(b_outside: np.ndarray, b_firm3d: np.ndarray) -> dict[str, float]:
    """Relative difference of an outside code's |B| from FIRM3D's at the starts.

    Parameters
    ----------
    b_outside, b_firm3d : np.ndarray
        (n,) float64 |B| [T] at the same starts; NaN where the outside code
        gives none.

    Returns
    -------
    dict[str, float]
        Points compared, and the largest and rms relative difference.
    """
    ok = np.isfinite(b_outside)
    rel = b_outside[ok] / b_firm3d[ok] - 1.0
    return {
        "npoints": int(ok.sum()),
        "max_abs_rel": float(np.max(np.abs(rel))),
        "rms_rel": float(np.sqrt(np.mean(rel**2))),
    }
