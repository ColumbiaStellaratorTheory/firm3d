"""Shared pieces of the CPU and Metal Cartesian benchmarks.

The workload of upstream firm3d's examples/gpu_cartesian_tracing: the field of
a coil set (a makegrid file of the stellarator-symmetric half of a 40-coil
set) by Biot-Savart, interpolated in cylindrical coordinates, alphas launched
on a flux surface of a VMEC equilibrium, and lost when they cross its plasma
boundary. The CPU traces with simsopt's guiding-centre tracer, the GPU with
the Metal Cartesian kernel, both in the same interpolated field.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from tooling import kinds
from tooling.common import input_path

if TYPE_CHECKING:  # tooling.config parses the coils section with this module
    from tooling.config import BenchmarkConfig

# the coils section's keys, as the kind registry checks them
COIL_KEYS = kinds.COIL_KEYS


@dataclass(frozen=True)
class Coils:
    """A config's ``coils`` section: the field and the plasma it confines."""

    coils_file: str  # makegrid coils, relative to the benchmarks directory
    wout_file: str  # VMEC equilibrium: plasma boundary and launch surface
    order: int  # Fourier order of the coil curves, dimensionless
    points_per_period: int  # quadrature points per period of the curves
    launch_s: float  # normalised toroidal flux of the launch surface
    classifier_h: float  # grid spacing of the boundary classifier [m]
    classifier_p: int  # interpolation degree of the boundary classifier

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "Coils":
        """The config's coils.

        Raises
        ------
        ValueError
            If the section is missing or does not have exactly COIL_KEYS.
        """
        section = cfg.get("coils")
        if not isinstance(section, dict) or set(section) != COIL_KEYS:
            found = sorted(section) if isinstance(section, dict) else section
            raise ValueError(
                f"coils needs exactly the keys {sorted(COIL_KEYS)}, got {found!r}"
            )
        return cls(
            coils_file=str(section["coils_file"]),
            wout_file=str(section["wout_file"]),
            order=int(section["order"]),
            points_per_period=int(section["points_per_period"]),
            launch_s=float(section["launch_s"]),
            classifier_h=float(section["classifier_h"]),
            classifier_p=int(section["classifier_p"]),
        )


def build_field(cfg: "BenchmarkConfig") -> tuple[Any, Any, Any]:
    """The interpolated coil field, the boundary classifier, and the launch surface.

    As upstream's example builds them: the coils made stellarator symmetric
    (the file holds half the set), the field interpolated on a cylindrical
    grid of ``resolution`` radial points, twice that toroidally over one field
    period, and half that in z >= 0 (stellarator symmetry), spanning the
    plasma boundary.

    Returns
    -------
    tuple
        simsopt InterpolatedField, SurfaceClassifier, and SurfaceRZFourier.
    """
    from simsopt.field import (
        BiotSavart,
        InterpolatedField,
        SurfaceClassifier,
        coils_via_symmetries,
        load_coils_from_makegrid_file,
    )
    from simsopt.geo import SurfaceRZFourier

    coils = cfg.coil_set()
    degree = cfg.interpolation.degree
    res = cfg.resolution()
    surf = SurfaceRZFourier.from_wout(input_path(coils.wout_file))
    loaded = load_coils_from_makegrid_file(
        input_path(coils.coils_file),
        coils.order,
        ppp=coils.points_per_period,
        group_names=None,
    )
    curves = [c.curve for c in loaded]
    currents = [c.current for c in loaded]
    biot_savart = BiotSavart(coils_via_symmetries(curves, currents, 1, True))
    classifier = SurfaceClassifier(surf, h=coils.classifier_h, p=coils.classifier_p)
    gamma = surf.gamma()
    rs = np.linalg.norm(gamma[:, :, 0:2], axis=2)
    zs = gamma[:, :, 2]
    rrange = (np.min(rs), np.max(rs), res)
    phirange = (0, 2 * np.pi / surf.nfp, 2 * res)
    zrange = (0, np.max(zs), res // 2)
    field = InterpolatedField(
        biot_savart, degree, rrange, phirange, zrange, True, nfp=surf.nfp, stellsym=True
    )
    launch = SurfaceRZFourier.from_wout(input_path(coils.wout_file), s=coils.launch_s)
    return field, classifier, launch


def sample(
    launch: Any, nparticles: int, seed: int, velocity: float
) -> tuple[np.ndarray, np.ndarray]:
    """An ensemble on the launch surface, as upstream's example draws it.

    Positions from simsopt's draw_uniform_on_surface (quadrature points of
    the surface, by rejection on the area element), then parallel speeds
    uniform in [-velocity, velocity] [m/s], from numpy's global generator,
    seeded here so that both legs draw the same ensemble (the example does
    not seed it). Each ensemble is drawn afresh, not as a prefix of a larger
    one: the sampler sorts its points by grid index, so a prefix would sit
    on one part of the surface.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (nparticles, 3) Cartesian positions [m] and (nparticles,) parallel
        speeds [m/s], float64.
    """
    from simsopt.field.sampling import draw_uniform_on_surface

    np.random.seed(seed)
    xyz, _ = draw_uniform_on_surface(launch, nparticles, safetyfactor=10)
    vpar = np.random.uniform(-velocity, velocity, (nparticles,))
    return np.ascontiguousarray(xyz), vpar


# The flux label's construction, as upstream's gpu_cartesian_collisional_tracing
# builds it: s on a grid of Boozer points mapped through the equilibrium
# (n_s surfaces from LABEL_S_MIN to 1, LABEL_ANGLES poloidal angles, and
# LABEL_ANGLES toroidal ones per field period), answered at a point by its
# nearest mapped neighbour.
LABEL_S_POINTS = 48
LABEL_S_MIN = 0.02
LABEL_ANGLES = 48


def flux_label(bfield: Any, nfp: int | None) -> Callable[[np.ndarray], np.ndarray]:
    """The normalised toroidal flux at cylindrical points, from the equilibrium.

    Parameters
    ----------
    bfield : InterpolatedBoozerField
        The equilibrium the coil field approximates.
    nfp : int
        Its field periods.

    Returns
    -------
    Callable[[np.ndarray], np.ndarray]
        (n, 3) points (r [m], phi, z [m]) -> (n,) s, dimensionless.

    Raises
    ------
    ValueError
        If the equilibrium's field periods are unknown.
    """
    # cKDTree, as the example: scipy's stubs do not declare it
    from scipy.spatial import cKDTree  # pyright: ignore[reportAttributeAccessIssue]

    from firm3d.field.coordinates import boozer_to_cylindrical

    if nfp is None:
        raise ValueError("the equilibrium has no field-period count (nfp)")
    s = np.linspace(LABEL_S_MIN, 1.0, LABEL_S_POINTS)
    theta = np.linspace(0, 2 * np.pi, LABEL_ANGLES, endpoint=False)
    zeta = np.linspace(0, 2 * np.pi, nfp * LABEL_ANGLES, endpoint=False)
    stz = np.array(np.meshgrid(s, theta, zeta, indexing="ij")).reshape(3, -1).T
    tree = cKDTree(cylindrical_to_cartesian(boozer_to_cylindrical(bfield, stz)))
    s_samples = stz[:, 0]

    def label(points_rphiz: np.ndarray) -> np.ndarray:
        _, idx = tree.query(cylindrical_to_cartesian(np.asarray(points_rphiz)))
        return s_samples[idx]

    return label


def cylindrical_to_cartesian(rphiz: np.ndarray) -> np.ndarray:
    """(n, 3) (r, phi, z) -> (n, 3) (x, y, z), lengths in metres."""
    return np.column_stack(
        (
            rphiz[:, 0] * np.cos(rphiz[:, 1]),
            rphiz[:, 0] * np.sin(rphiz[:, 1]),
            rphiz[:, 2],
        )
    )


def cartesian_to_cylindrical(xyz: np.ndarray) -> np.ndarray:
    """(n, 3) (x, y, z) -> (n, 3) (r, phi, z), lengths in metres."""
    return np.column_stack(
        (np.hypot(xyz[:, 0], xyz[:, 1]), np.arctan2(xyz[:, 1], xyz[:, 0]), xyz[:, 2])
    )
