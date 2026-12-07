"""ASCOT5's markers and end states, for tracing FIRM3D's markers with ASCOT5.

ASCOT5 traces guiding centres in cylindrical (R, phi, z) through a field
splined on a cylindrical grid, here built by a5py from the case's VMEC
``wout`` file. A FIRM3D marker starts at its (R, phi = zeta - nu, Z) with
pitch v_par / v (signed along B, as in FIRM3D), the benchmark's energy and
the pinned mass. ASCOT5 loses a marker when its rho = sqrt(s) exceeds
``ENDCOND_MAX_RHO`` = 1 (end condition ``rhomax``), which is FIRM3D's loss
at s = 1. Pure numpy: tooling/outside/ascot_driver.py, run with a5py's own
Python, writes and reads ASCOT5's files.
"""

from dataclasses import dataclass

import numpy as np

# ASCOT5's constants (src/consts.h, CODATA 2010): it converts the marker
# mass from amu and the energy from eV with these, so the study gives them in
# these units to land on the pinned kilograms and joules
ASCOT_AMU_KG = 1.660538921e-27
ASCOT_E_C = 1.602176565e-19

# end-condition bits (src/endcond.h)
ENDCOND_TLIM = 0x1  # reached the time limit: confined
ENDCOND_RHOMAX = 0x20  # crossed rho = ENDCOND_MAX_RHO: lost
A5PY_ENDCOND_SHIFT = 2  # a5py.ascot5io.state shifts the bits by this


@dataclass(frozen=True)
class AscotEnd:
    """ASCOT5's end states, markers in the case's order."""

    endcond: np.ndarray  # (n,) int end-condition bits; 0 for an aborted marker
    mileage: np.ndarray  # (n,) float64 time traced [s]
    rho: np.ndarray  # (n,) float64 final rho
    errormsg: np.ndarray  # (n,) int ASCOT5 error code, 0 unless the marker aborted

    def lost(self) -> np.ndarray:
        """(n,) bool: crossed rho = 1 (and did not abort)."""
        return ((self.endcond & ENDCOND_RHOMAX) != 0) & (self.errormsg == 0)

    def resolved(self) -> np.ndarray:
        """(n,) bool: a physical fate, lost or traced to the time limit.

        Aborted markers (ASCOT5's input errors near the axis, ascot5#248, or
        markers that left the field grid) have none, and are counted apart.
        """
        ok = self.errormsg == 0
        return ok & (self.lost() | ((self.endcond & ENDCOND_TLIM) != 0))

    def final_states(self, tmax: float) -> np.ndarray:
        """(n, 5) FIRM3D-style final states: the loss time of a lost marker,
        tmax otherwise; s = rho^2; the angles and v_par, which no comparison
        reads, as NaN."""
        t = np.where(self.lost(), self.mileage, tmax)
        nan = np.full_like(t, np.nan)
        return np.column_stack((t, self.rho**2, nan, nan, nan))


def gc_markers(
    r: np.ndarray,
    phi: np.ndarray,
    z: np.ndarray,
    vpar: np.ndarray,
    speed: float,
    mass_kg: float,
    charge_c: float,
    energy_j: float,
) -> dict[str, np.ndarray]:
    """a5py's ``gc`` marker arrays for FIRM3D's starts.

    Parameters
    ----------
    r, phi, z : np.ndarray
        (n,) float64 starts: R, z [m], phi [rad].
    vpar : np.ndarray
        (n,) float64 parallel speeds [m/s], signed along B.
    speed : float
        The markers' speed [m/s].
    mass_kg, charge_c, energy_j : float
        The particle: mass [kg], charge [C], kinetic energy [J].

    Returns
    -------
    dict[str, np.ndarray]
        ids (1..n), mass [amu], charge [e], r [m], phi [deg], z [m],
        energy [eV], pitch, zeta (gyro-angle, 0) [rad], anum, znum (the
        alpha: 4, 2), weight (1), time (0) [s].

    Raises
    ------
    ValueError
        If the charge is not a whole number of ASCOT5's elementary charges
        to 1e-6, or |v_par| exceeds the speed.
    """
    n = len(r)
    charge = charge_c / ASCOT_E_C
    if abs(charge - round(charge)) > 1e-6:
        raise ValueError(f"charge {charge_c} C is not a multiple of e")
    pitch = np.asarray(vpar, dtype=np.float64) / speed
    if np.any(np.abs(pitch) > 1.0):
        raise ValueError(f"|v_par| above the speed {speed} m/s")
    ones = np.ones(n)
    return {
        "ids": np.arange(1, n + 1),
        "mass": ones * mass_kg / ASCOT_AMU_KG,
        "charge": (ones * round(charge)).astype(np.int32),
        "r": np.asarray(r, dtype=np.float64),
        "phi": np.rad2deg(phi),
        "z": np.asarray(z, dtype=np.float64),
        "energy": ones * energy_j / ASCOT_E_C,
        "pitch": pitch,
        "zeta": np.zeros(n),
        "anum": (ones * 4).astype(np.int32),
        "znum": (ones * round(charge)).astype(np.int32),
        "weight": ones,
        "time": np.zeros(n),
    }


def read_end(arrays: dict[str, np.ndarray], n: int) -> AscotEnd:
    """End states from the driver's export, put in marker-id order.

    a5py's ``getstate("endcond")`` returns ASCOT5's end-condition bits
    shifted left by two (its own NONE and ABORTED flags take the low bits),
    so they are shifted back; an aborted marker has a nonzero ``errormsg``.

    Raises
    ------
    ValueError
        If the export does not hold markers 1..n exactly once each.
    """
    ids = np.asarray(arrays["ids"]).astype(int)
    order = np.argsort(ids)
    if not np.array_equal(ids[order], np.arange(1, n + 1)):
        raise ValueError(f"ASCOT5's end states are not those of markers 1..{n}")
    return AscotEnd(
        endcond=(np.asarray(arrays["endcond"]).astype(int) >> A5PY_ENDCOND_SHIFT)[
            order
        ],
        mileage=np.asarray(arrays["mileage"], dtype=np.float64)[order],
        rho=np.asarray(arrays["rho"], dtype=np.float64)[order],
        errormsg=np.asarray(arrays["errormsg"]).astype(int)[order],
    )
