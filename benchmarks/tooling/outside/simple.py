"""SIMPLE's inputs and outputs, for tracing FIRM3D's markers with SIMPLE.

SIMPLE (itpplasma/SIMPLE) traces guiding centres from a Boozer chartmap,
a NetCDF file of Boozer-coordinate geometry and field written by its tool
``tools/booz_xform_to_boozer_chartmap.py`` from the same booz_xform file
FIRM3D reads. Its coordinates are then FIRM3D's: the chartmap keeps
booz_xform's (theta_B, zeta_B) and its flux sign (``torflux`` =
-phi_b(edge) / 2 pi, FIRM3D's psi0), and sets the cylindrical angle to
zeta_B + sum(pmns_b), which is FIRM3D's zeta - nu. So a FIRM3D marker
(s, theta, zeta, v_par) starts in SIMPLE (``startmode`` 2) as the row
(rho = sqrt(s), theta, zeta, v / v0 = 1, lambda = v_par / v).

Nothing here runs SIMPLE: tooling/outside/run.py writes its inputs and
reads its outputs, and the study's README gives the commands between.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# SIMPLE's constants (src/util.F90, CGS), which set the mass it traces: it
# takes the mass as n_d proton masses and the energy in eV
SIMPLE_PROTON_MASS_G = 1.67262192369e-24
SIMPLE_EV_ERG = 1.602176634e-12
KG_TO_G = 1.0e3
J_TO_ERG = 1.0e7
GAUSS_PER_TESLA = 1.0e4

# exit codes of orbit_exit_code.dat (docs/user-guide/outputs.rst)
EXIT_CONFINED = 0  # traced to trace_time
EXIT_LCFS = 1  # lost through s = 1
EXIT_NOT_TRACED = 3  # skipped by contr_pp or notrace_passing, counted confined
EXIT_CORE_FAILURE = 4  # recovery failed near the axis (s < 0.01), counted confined
EXIT_UNRESOLVED_MIN = 101  # 101-105: numerically unresolved, not a physical fate

START_COLUMNS = 5  # rho, theta, zeta, v / v0, v_par / v
END_COLUMNS = 5  # the same, at the end of the trace
TIMES_LOST_COLUMNS = 5 + END_COLUMNS  # index, t_loss, kappa, start radius, J_perp, end
EXIT_CODE_COLUMNS = 5  # index, code, t_loss, residual, time width


class SimpleOutputError(ValueError):
    """SIMPLE's output files do not describe the markers it was given."""


def mass_number(mass_kg: float) -> float:
    """SIMPLE's ``n_d``: the traced mass in its proton masses.

    Parameters
    ----------
    mass_kg : float
        Particle mass [kg].
    """
    return mass_kg * KG_TO_G / SIMPLE_PROTON_MASS_G


def energy_ev(energy_j: float) -> float:
    """SIMPLE's ``particle_energy_eV``: the kinetic energy in its eV.

    Parameters
    ----------
    energy_j : float
        Kinetic energy [J].
    """
    return energy_j * J_TO_ERG / SIMPLE_EV_ERG


def start_rows(points: np.ndarray, vpar: np.ndarray, speed: float) -> np.ndarray:
    """SIMPLE's ``start.dat`` rows for FIRM3D markers on a Boozer chartmap.

    Parameters
    ----------
    points : np.ndarray
        (n, 3) float64 FIRM3D starts (s, theta_B, zeta_B), angles [rad].
    vpar : np.ndarray
        (n,) float64 parallel speeds [m/s], signed along B.
    speed : float
        The markers' speed [m/s].

    Returns
    -------
    np.ndarray
        (n, 5) float64 rows (sqrt(s), theta_B, zeta_B, 1, v_par / v).

    Raises
    ------
    ValueError
        On mismatched shapes, s outside [0, 1], or |v_par| above the speed.
    """
    points = np.asarray(points, dtype=np.float64)
    vpar = np.asarray(vpar, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or vpar.shape != (points.shape[0],):
        raise ValueError(f"points {points.shape} and vpar {vpar.shape} do not pair up")
    s = points[:, 0]
    if np.any((s < 0.0) | (s > 1.0)):
        raise ValueError(f"starting s outside [0, 1]: {s[(s < 0.0) | (s > 1.0)][:5]}")
    pitch = vpar / speed
    if np.any(np.abs(pitch) > 1.0):
        raise ValueError(f"|v_par| above the speed {speed} m/s")
    return np.column_stack(
        (np.sqrt(s), points[:, 1], points[:, 2], np.ones_like(s), pitch)
    )


def vmec_start_rows(
    s: np.ndarray,
    theta: np.ndarray,
    phi: np.ndarray,
    vpar: np.ndarray,
    speed: float,
) -> np.ndarray:
    """SIMPLE's ``start.dat`` rows on a VMEC field: (s, theta_V, phi, 1, v_par / v).

    Parameters
    ----------
    s, theta, phi : np.ndarray
        (n,) float64 VMEC coordinates of the starts, angles [rad].
    vpar : np.ndarray
        (n,) float64 parallel speeds [m/s], signed along B.
    speed : float
        The markers' speed [m/s].

    Raises
    ------
    ValueError
        As start_rows.
    """
    rows = start_rows(np.column_stack((s, theta, phi)), vpar, speed)
    rows[:, 0] = s
    return rows


def write_start(path: Path, rows: np.ndarray) -> None:
    """Write ``start.dat``: one marker per line, at full float64 precision.

    Parameters
    ----------
    path : Path
        File to write.
    rows : np.ndarray
        (n, 5) float64 rows, as start_rows returns them.
    """
    np.savetxt(path, rows, fmt="%.17e")


def namelist(group: str, values: dict[str, Any]) -> str:
    """A Fortran namelist group with the given values, in the order given.

    Parameters
    ----------
    group : str
        Group name, such as ``config``.
    values : dict[str, Any]
        Key to value: bool, int, float or str.

    Raises
    ------
    TypeError
        On a value of another type.
    """
    lines = [f"&{group}"]
    lines += [f"{key} = {fortran_value(value)}" for key, value in values.items()]
    lines.append("/")
    return "\n".join(lines) + "\n"


def fortran_value(value: Any) -> str:
    """A namelist literal: double-precision reals, quoted strings.

    Raises
    ------
    TypeError
        On a value that is not a bool, int, float or str.
    """
    if isinstance(value, bool):  # before int: a bool is an int
        return ".true." if value else ".false."
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.17e}".replace("e", "d")
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    raise TypeError(f"no namelist literal for {value!r} ({type(value).__name__})")


@dataclass(frozen=True)
class SimpleResult:
    """SIMPLE's per-marker results, markers in start.dat's order.

    Times are in s; positions in the chartmap's (rho, theta_B, zeta_B).
    """

    exit_code: np.ndarray  # (n,) int
    t_loss: (
        np.ndarray
    )  # (n,) float64 loss time, trace_time if confined, NaN if unresolved
    trap_par: np.ndarray  # (n,) float64 trapping parameter kappa, dimensionless
    perp_inv: np.ndarray  # (n,) float64 J_perp = (v / v0)^2 (1 - lambda^2) / B [1/G]
    start_rho: np.ndarray  # (n,) float64 starting rho
    end: np.ndarray  # (n, 5) float64 final (rho, theta, zeta, v / v0, lambda)

    @property
    def n(self) -> int:
        return int(self.exit_code.shape[0])

    def lost(self) -> np.ndarray:
        """(n,) bool: lost through the last closed flux surface."""
        return self.exit_code == EXIT_LCFS

    def resolved(self) -> np.ndarray:
        """(n,) bool: a physical fate, lost or traced to the end.

        Markers SIMPLE did not trace, failed to trace near the axis (it
        counts both as confined), or could not resolve, are not: their
        fate is unknown, and the comparisons leave them out.
        """
        return (self.exit_code == EXIT_CONFINED) | (self.exit_code == EXIT_LCFS)

    def final_states(
        self, speed: float, trace_time: float, radius_is_rho: bool
    ) -> np.ndarray:
        """FIRM3D-style final states, for the suite's marker-by-marker check.

        Parameters
        ----------
        speed : float
            Birth speed v0 [m/s].
        trace_time : float
            The run's tracing time [s]; a confined marker's final time.
        radius_is_rho : bool
            Whether SIMPLE's radial coordinate is rho = sqrt(s) (a chartmap)
            rather than s (a VMEC field).

        Returns
        -------
        np.ndarray
            (n, 5) float64 (t, s, theta, zeta, v_par): t the loss time of a
            lost marker and trace_time otherwise (unresolved markers too:
            mask them with resolved()), s, v_par [m/s]; the angles SIMPLE's
            reference ones (Boozer on a chartmap, VMEC on a VMEC field).
        """
        t = np.where(self.lost(), self.t_loss, trace_time)
        radius, theta, zeta, v_rel, pitch = self.end.T
        s = radius**2 if radius_is_rho else radius
        return np.column_stack((t, s, theta, zeta, pitch * v_rel * speed))

    def b_start_tesla(self, start_pitch: np.ndarray) -> np.ndarray:
        """|B| at each start [T], as SIMPLE interpolated it, from J_perp.

        J_perp = (1 - lambda^2) / B at the birth speed, so B follows wherever
        lambda^2 is not 1. A check of SIMPLE's field against FIRM3D's at the
        markers' own starts.

        Parameters
        ----------
        start_pitch : np.ndarray
            (n,) float64 starting lambda = v_par / v, as start.dat gave it.

        Returns
        -------
        np.ndarray
            (n,) float64, NaN where J_perp is 0 (purely parallel starts).
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            b_gauss = np.where(
                self.perp_inv > 0.0, (1.0 - start_pitch**2) / self.perp_inv, np.nan
            )
        return b_gauss / GAUSS_PER_TESLA


def read_results(run_dir: Path, n: int) -> SimpleResult:
    """Read ``times_lost.dat`` and ``orbit_exit_code.dat`` of a SIMPLE run.

    Parameters
    ----------
    run_dir : Path
        The directory SIMPLE ran in.
    n : int
        Markers in its start.dat.

    Raises
    ------
    SimpleOutputError
        If either file has another number of rows or columns, or lists the
        markers out of order, or the two files disagree on a loss time.
    """
    times = np.loadtxt(run_dir / "times_lost.dat", ndmin=2)
    codes = np.loadtxt(run_dir / "orbit_exit_code.dat", ndmin=2)
    for name, table, ncol in (
        ("times_lost.dat", times, TIMES_LOST_COLUMNS),
        ("orbit_exit_code.dat", codes, EXIT_CODE_COLUMNS),
    ):
        if table.shape != (n, ncol):
            raise SimpleOutputError(
                f"{name}: shape {table.shape}, expected {(n, ncol)}"
            )
        if not np.array_equal(table[:, 0], np.arange(1, n + 1)):
            raise SimpleOutputError(f"{name}: markers not numbered 1..{n} in order")
    exit_code = codes[:, 1].astype(int)
    lost = exit_code == EXIT_LCFS
    if not np.array_equal(times[lost, 1], codes[lost, 2]):
        raise SimpleOutputError("the two files disagree on a loss time")
    return SimpleResult(
        exit_code=exit_code,
        t_loss=times[:, 1],
        trap_par=times[:, 2],
        start_rho=times[:, 3],
        perp_inv=times[:, 4],
        end=times[:, 5:],
    )
