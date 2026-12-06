"""Comparison of collisional traces by their final states.

Collisional traces draw from random generators, which differ between
tracers (mt19937_64 on the CPU, Philox streams on the GPUs), so two traces of
one ensemble agree only in distribution: particle by particle, the kicks
differ. Losses carry little signal either (a handful in 10,000 at 10 ms).
What the collisions do shows in three variables at tmax, over the particles
confined in both traces:

- the speed v / v0 (slowing down on the backgrounds, and energy diffusion),
- the pitch xi = v_par / v (pitch-angle scattering),
- the flux label s (collisional transport, small at 10 ms).

For each, between traces a and b:

- **Paired mean shift** (b - a) with its CONFIDENCE interval. Every trace
  starts from the same particles, and most of a variable's spread across the
  ensemble comes from where particles start (slowing differs from surface
  to surface), not from the kicks; differencing particle by particle removes
  that part, so the shift is resolved far more finely than by comparing
  means of independent samples. Normal interval on the mean difference: the
  ensemble is large.
- **Spread ratio**, the standard deviation of b over that of a.
- **Two-sample Kolmogorov-Smirnov** statistic D and p-value, sensitive to
  shifts in the bulk, and **k-sample Anderson-Darling** p-value, sensitive in
  the tails. These treat the samples as independent, which the shared starts
  make conservative.

Nothing is graded: the numbers say how far apart the traces are and how
unlikely chance alone makes that.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.stats import anderson_ksamp, ks_2samp, norm

from tooling.common import lost_mask

CONFIDENCE = 0.95  # of the interval on the paired mean shift
# final-state columns, as both leg scripts and upstream's CSV order them
T, S, VPAR, V = 0, 1, 4, 5
# the compared variables, in table order, with how the tables name them
VARIABLES = {"v": "v / v0", "xi": "pitch", "s": "s"}


@dataclass(frozen=True)
class VariableComparison:
    """One variable at tmax, compared between traces a and b."""

    mean_shift: float  # paired mean of b - a
    mean_shift_ci: tuple[float, float]  # its CONFIDENCE interval
    spread_ratio: float  # std of b over std of a
    ks_statistic: float  # two-sample Kolmogorov-Smirnov D
    ks_p: float
    ad_p: float  # k-sample Anderson-Darling, scipy's table: within [0.001, 0.25]


@dataclass(frozen=True)
class FinalStateComparison:
    """Two collisional traces of one ensemble, compared at tmax."""

    n_paired: int  # particles confined in both traces
    variables: dict[str, VariableComparison]  # by VARIABLES key


def final_variables(final: np.ndarray, v0: float) -> dict[str, np.ndarray]:
    """The compared variables of each particle at the end of its trace.

    Parameters
    ----------
    final : np.ndarray
        (nparticles, >= 6) final states (t, s, theta, zeta, v_par, v).
    v0 : float
        Birth speed [m/s].

    Returns
    -------
    dict[str, np.ndarray]
        By VARIABLES key, (nparticles,) each: v / v0, v_par / v, s.
    """
    return {
        "v": final[:, V] / v0,
        "xi": final[:, VPAR] / final[:, V],
        "s": final[:, S],
    }


def moments(final: np.ndarray, tmax: float, v0: float) -> dict[str, dict]:
    """Mean and standard deviation of each variable over confined particles.

    What a leg files in its results JSON, so that the run-time sanity check
    and summary need no final states.
    """
    confined = ~lost_mask(final[:, T], tmax)
    return {
        key: {"mean": float(np.mean(x[confined])), "std": float(np.std(x[confined]))}
        for key, x in final_variables(final, v0).items()
    }


def compare(
    a: np.ndarray, b: np.ndarray, tmax: float, v0: float
) -> FinalStateComparison:
    """Compare two collisional traces of the same particles at tmax.

    Parameters
    ----------
    a, b : np.ndarray
        (nparticles, >= 6) final states (t, s, theta, zeta, v_par, v) of the
        same ensemble, particles in the same order.
    tmax : float
        Tracing time [s].
    v0 : float
        Birth speed [m/s].

    Returns
    -------
    FinalStateComparison
        Per variable, over particles confined in both: paired mean shift,
        spread ratio, and the KS and Anderson-Darling tests.

    Raises
    ------
    ValueError
        If the traces cover different numbers of particles, or fewer than
        two are confined in both.
    """
    if len(a) != len(b):
        raise ValueError(f"traces of different ensembles: {len(a)} vs {len(b)}")
    both = ~lost_mask(a[:, T], tmax) & ~lost_mask(b[:, T], tmax)
    n = int(both.sum())
    if n < 2:
        raise ValueError(f"{n} particles confined in both traces")
    xa, xb = final_variables(a[both], v0), final_variables(b[both], v0)
    return FinalStateComparison(n_paired=n, variables=compare_variables(xa, xb))


def compare_variables(
    xa: dict[str, np.ndarray], xb: dict[str, np.ndarray]
) -> dict[str, VariableComparison]:
    """Compare paired samples of each variable between traces a and b.

    Parameters
    ----------
    xa, xb : dict[str, np.ndarray]
        By variable, (n,) values of the same n >= 2 particles in a and b.

    Returns
    -------
    dict[str, VariableComparison]
        By variable, in xa's order: paired mean shift with its CONFIDENCE
        interval, spread ratio, and the KS and Anderson-Darling tests.
    """
    z = float(norm.ppf(0.5 + CONFIDENCE / 2))
    variables = {}
    for key in xa:
        diff = xb[key] - xa[key]
        n = len(diff)
        shift = float(np.mean(diff))
        half = z * float(np.std(diff, ddof=1)) / np.sqrt(n)
        ks = ks_2samp(xa[key], xb[key])
        with warnings.catch_warnings():
            # scipy warns whenever the p-value is clipped to its table's range
            warnings.simplefilter("ignore", UserWarning)
            ad = anderson_ksamp([xa[key], xb[key]])
        variables[key] = VariableComparison(
            mean_shift=shift,
            mean_shift_ci=(shift - half, shift + half),
            spread_ratio=float(np.std(xb[key]) / np.std(xa[key])),
            # scipy's stubs do not declare the results' attributes
            ks_statistic=float(ks.statistic),  # pyright: ignore[reportAttributeAccessIssue]
            ks_p=float(ks.pvalue),  # pyright: ignore[reportAttributeAccessIssue]
            ad_p=float(ad.pvalue),  # pyright: ignore[reportAttributeAccessIssue]
        )
    return variables


def describe(c: VariableComparison) -> str:
    """One table cell: paired shift with interval, spread ratio, KS and AD."""
    lo, hi = c.mean_shift_ci
    return (
        f"shift {c.mean_shift:+.1e} ({lo:+.1e} to {hi:+.1e}); "
        f"spread ×{c.spread_ratio:.3f}; KS D {c.ks_statistic:.3f}, "
        f"p {c.ks_p:.2g}; AD p {ad_p_text(c.ad_p)}"
    )


def ad_p_text(p: float) -> str:
    """Anderson-Darling p-value as scipy's table resolves it."""
    if p <= 0.001:
        return "≤ 0.001"
    if p >= 0.25:
        return "≥ 0.25"
    return f"{p:.2g}"
