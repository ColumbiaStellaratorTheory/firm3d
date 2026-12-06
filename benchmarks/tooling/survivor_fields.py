"""What the survivor comparison needs beyond a loss run's final states.

tooling.analysis.survivors compares collisionless traces at tmax by their
radial label, pitch and energy error. The filed final states, (t, s, theta,
zeta, v_par) in Boozer coordinates or (t, x, y, z, v_par) in Cartesian
ones, hold neither the field strength at the end points nor the markers'
magnetic moments, and a Cartesian file no radial label. All three come
from the benchmark's config, with no re-run: the field is rebuilt as the
legs build it, and the validation ensemble is redrawn from its seed as the
legs draw it, which gives each marker's start and so its magnetic moment.
Energy errors of order the tracing tolerance confirm that the redrawn
ensemble is the traced one: any other draw would show errors of order one.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from tooling import common as bc
from tooling import kinds
from tooling.analysis import survivors as sv

# kinds traced in Cartesian coordinates: no flux label in their final states
CARTESIAN_KINDS = frozenset({"cartesian", "cartesian_trajectories"})
T, VPAR = 0, 4  # final-state columns both layouts share
# how tables name the radial label, in full and in the at-a-glance cell
RADIAL_NAMES = {"boozer": "s", "cartesian": "depth inside boundary [m]"}
RADIAL_SHORT_NAMES = {"boozer": "s", "cartesian": "depth"}


def radial_name(cfg: dict[str, Any], short: bool = False) -> str:
    """How the survivor tables (short: the at-a-glance cell) name a
    benchmark's radial label."""
    names = RADIAL_SHORT_NAMES if short else RADIAL_NAMES
    return names[coordinates(cfg)]


def coordinates(cfg: dict[str, Any]) -> str:
    """The coordinates a loss benchmark traces in, "boozer" or "cartesian"."""
    return "cartesian" if kinds.kind_of(cfg) in CARTESIAN_KINDS else "boozer"


def survivors(
    cfg: dict[str, Any], finals: list[np.ndarray], tmax: float
) -> list[sv.Survivors]:
    """Each trace's markers at its end, as the survivor comparison reads them.

    Parameters
    ----------
    cfg : dict[str, Any]
        Parsed config of a collisionless loss benchmark.
    finals : list[np.ndarray]
        (n, 5) final states of traces of its validation ensemble, n its
        nparticles.
    tmax : float
        Validation tracing time [s].

    Returns
    -------
    list[sv.Survivors]
        One per trace, in order. The energy error is None with waves.
    """
    v0 = bc.particle(cfg).velocity
    if coordinates(cfg) == "cartesian":
        mu, at = cartesian_fields(cfg, v0)
    else:
        mu, at = boozer_fields(cfg, v0)
    result = []
    for final in finals:
        confined = ~bc.lost_mask(final[:, T], tmax)
        radial = np.full(len(final), np.nan)
        radial[confined], mod_b = at(final[confined])
        energy = None
        if mu is not None:
            energy = np.full(len(final), np.nan)
            energy[confined] = sv.energy_error(
                final[confined, VPAR], mod_b, mu[confined], v0
            )
        result.append(
            sv.Survivors(
                confined=confined,
                radial=radial,
                pitch=final[:, VPAR] / v0,
                energy_error=energy,
            )
        )
    return result


# what a coordinate system's builder returns: the markers' magnetic moments
# (None with waves) and, for (n, 5) final states, their radial labels and
# field strengths [T], (n,) each
EndPoints = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def cartesian_fields(cfg: dict[str, Any], v0: float) -> tuple[np.ndarray, EndPoints]:
    """Magnetic moments and the end-point evaluation in a coil field.

    The radial label is the boundary classifier's signed distance, positive
    inside the plasma: the depth below the boundary whose crossing is a loss.
    """
    from tooling import cartesian as cart  # simsopt: Cartesian kinds only

    field, classifier, launch = cart.build_field(cfg)
    n = int(cfg["validation"]["nparticles"])
    xyz, vpar = cart.sample(launch, n, int(cfg["seed"]), v0)
    field.set_points(xyz)
    mu = (v0**2 - vpar**2) / (2.0 * field.AbsB()[:, 0])

    def at(final: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points = np.ascontiguousarray(final[:, 1:4])
        field.set_points(points)
        mod_b = field.AbsB()[:, 0].copy()
        return classifier.evaluate_xyz(points)[:, 0], mod_b

    return mu, at


def boozer_fields(
    cfg: dict[str, Any], v0: float
) -> tuple[np.ndarray | None, EndPoints]:
    """Magnetic moments and the end-point evaluation in an equilibrium.

    The radial label is the flux label s of the final states. With waves
    the energy is not conserved, and the moments are None.
    """
    _bri, field = bc.build_field(cfg)  # the radial interpolant must stay alive
    mu = None
    if bc.Perturbation.from_config(cfg) is None:
        n = int(cfg["validation"]["nparticles"])
        points, vpar = bc.sample_ensemble(field, n, cfg, v0)
        mu = bc.magnetic_moments(field, points, vpar, v0)

    def at(final: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        field.set_points(np.ascontiguousarray(final[:, 1:4]))
        return final[:, 1], field.modB()[:, 0].copy()

    return mu, at
