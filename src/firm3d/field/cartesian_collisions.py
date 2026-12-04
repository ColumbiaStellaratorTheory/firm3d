"""Collisional guiding-centre tracing on the CPU in Cartesian coordinates.

The CPU counterpart of
:func:`~firm3d.catapult.tracing.trace_particles_cartesian_with_collisions_gpu`:
alphas in a coil field, traced in Cartesian coordinates with the Monte Carlo
Coulomb collision kick of
:func:`~firm3d.field.collisions.trace_particles_boozer_with_collisions` after
every accepted step.

With collisions off it follows simsopt's guiding-centre tracer
(``simsopt.field.trace_particles`` with ``mode="gc_vac"``): the field is
interpolated on the same grid, by the same rule, from the same values as
simsopt's ``InterpolatedField``, the equations and step sizing are simsopt's,
and the default ``ode_solver="boost"`` is its dense-output Dormand-Prince
stepper. The two agree to rounding over the first steps, then part by the
integration error, as rounding flips the stepper's discrete step-size choices.
Where they differ by design:

- Off the interpolation grids firm3d's interpolant extrapolates from the
  nearest cell, as the CUDA and Metal kernels do; simsopt's (1.11.1) leaves
  its output untouched or reads a neighbouring cell. The field's grid ends at
  the plasma boundary, so the stages of a step that leaves the plasma reach
  off it, and a step ending more than 0.1 m outside stops here but may not in
  simsopt.
- A lost particle's last row is the end of the step that left the plasma;
  simsopt's is the state before it (the step's end is in its hits).
- A trace that reaches tmax is tested for loss at tmax; simsopt tests at the
  end of the step that passed tmax.

The C++ (``cartesian_field.h``) is ported from simsopt under its MIT licence;
see the notice there.
"""

import numpy as np

import firm3dpp as sopp

from .._core.types import RealArray
from .._core.util import parallel_loop_bounds
from ..util.constants import (
    ALPHA_PARTICLE_CHARGE,
    ALPHA_PARTICLE_MASS,
    FUSION_ALPHA_PARTICLE_ENERGY,
)
from .collisions import (
    ThermalBackground,
    _validate_coulomb_log,
    _validate_species_count,
)
from .tracing_helpers import _validate_parallel_speeds

__all__ = [
    "cartesian_collision_field",
    "classifier_levelset",
    "classifier_stopping_criterion",
    "trace_particles_cartesian_with_collisions",
]


def _interpolant(rule, ranges, value_size, values) -> sopp.RegularGridInterpolant3D:
    """A firm3d interpolant on (r, phi, z) ranges, filled from values(rs, phis, zs).

    Extrapolating out of bounds, as simsopt's InterpolatedField and
    SurfaceClassifier build theirs.
    """
    interp = sopp.RegularGridInterpolant3D(rule, *ranges, value_size, True)

    def fbatch(rs, phis, zs):
        rphiz = np.column_stack([rs, phis, zs])
        return list(np.asarray(values(rphiz), dtype=float).reshape(-1))

    interp.interpolate_batch(fbatch)
    return interp


def cartesian_collision_field(
    field, degree: int, nfp: int, stellsym: bool, flux_label=None
) -> sopp.CartesianCollisionField:
    r"""
    Tabulate a coil field for collisional tracing in Cartesian coordinates.

    Interpolates :math:`B` and :math:`\nabla|B|` in cylindrical components, and
    the flux label the collision kick reads the background profiles at, on
    ``field``'s own grid and by its own rule, from its values at the
    interpolation nodes: on that grid the tracer then sees simsopt's
    ``InterpolatedField``, which is checked at a few points around the torus.
    ``field``'s points are restored afterwards.

    Args:
        field: A simsopt ``InterpolatedField`` (with ``r_range``,
            ``phi_range`` and ``z_range``), built without ``skip``: the
            values of skipped cells are not defined.
        degree: The polynomial degree it was built with.
        nfp: Its number of field periods.
        stellsym: Whether it was built with stellarator symmetry.
        flux_label: Callable mapping an ``(N, 3)`` array of cylindrical
            points ``(r, phi, z)`` to the flux label :math:`s`, finite on
            the whole grid (as for
            :class:`~firm3d.catapult.field.CatapultCartesianField`); the
            collision kick reads the background profiles at it. ``None``
            builds a field for collisionless tracing only.

    Returns:
        The field, for :func:`trace_particles_cartesian_with_collisions`.

    Raises:
        ValueError: If the flux label is not finite on the grid, or the
            tabulated field departs from ``field`` (``degree``, ``nfp`` or
            ``stellsym`` not those it was built with).
    """
    rule = sopp.UniformInterpolationRule(degree)
    ranges = (field.r_range, field.phi_range, field.z_range)
    points = np.array(field.get_points_cyl())

    def at(quantity):
        def values(rphiz):
            field.set_points_cyl(np.ascontiguousarray(rphiz))
            return getattr(field, quantity)()

        return values

    def finite_label(label):
        def values(rphiz):
            s = np.asarray(label(rphiz), dtype=float).reshape(-1)
            if not np.all(np.isfinite(s)):
                raise ValueError(
                    "flux_label returned non-finite values on the interpolation grid"
                )
            return s

        return values

    try:
        tabulated = sopp.CartesianCollisionField(
            _interpolant(rule, ranges, 3, at("B_cyl")),
            _interpolant(rule, ranges, 3, at("GradAbsB_cyl")),
            None
            if flux_label is None
            else _interpolant(rule, ranges, 1, finite_label(flux_label)),
            int(nfp),
            bool(stellsym),
        )
        _check_against(tabulated, field, ranges, int(nfp))
    finally:
        if points.size:
            field.set_points_cyl(np.ascontiguousarray(points))
    return tabulated


# Points around the torus at which cartesian_collision_field checks its field,
# and the relative difference it allows: rounding (about 1e-12 measured),
# where a wrong degree, nfp or symmetry gives order 1.
CHECK_POINTS = 16
CHECK_RTOL = 1e-9


def _check_against(tabulated, field, ranges, nfp: int) -> None:
    """Raise unless ``tabulated`` gives ``field``'s B and grad|B| at points in
    every field period, above and below the midplane, inside its grid."""
    (rmin, rmax, _), _, (_, zmax, _) = ranges
    rng = np.random.default_rng(0)
    margin = 0.1  # of the grid's extent: away from its edges
    rs = rng.uniform(
        rmin + margin * (rmax - rmin), rmax - margin * (rmax - rmin), CHECK_POINTS
    )
    phis = rng.uniform(0, 2 * np.pi, CHECK_POINTS)
    zs = rng.uniform(-(1 - margin) * zmax, (1 - margin) * zmax, CHECK_POINTS)
    xyz = np.column_stack([rs * np.cos(phis), rs * np.sin(phis), zs])
    field.set_points(np.ascontiguousarray(xyz))
    B, G = field.B(), field.GradAbsB()
    for i, (x, y, z) in enumerate(xyz):
        b, g, _ = tabulated.evaluate(x, y, z)
        scale_b, scale_g = np.linalg.norm(B[i]), np.linalg.norm(G[i])
        if (
            np.max(np.abs(np.subtract(b, B[i]))) > CHECK_RTOL * scale_b
            or np.max(np.abs(np.subtract(g, G[i]))) > CHECK_RTOL * scale_g
        ):
            raise ValueError(
                f"the tabulated field departs from the InterpolatedField at "
                f"(x, y, z) = ({x:.3f}, {y:.3f}, {z:.3f}): check degree, "
                f"nfp ({nfp}) and stellsym against those it was built with"
            )


def classifier_levelset(classifier, h: float, p: int) -> sopp.RegularGridInterpolant3D:
    """
    A simsopt ``SurfaceClassifier``'s signed distance to the plasma boundary,
    as a firm3d interpolant over ``(r, phi, z)``.

    Rebuilds ``classifier.dist`` on the grid ``SurfaceClassifier(surface,
    p=p, h=h)`` builds and from its values at the nodes; positive inside the
    boundary.

    Args:
        classifier: A simsopt ``SurfaceClassifier``.
        h: The grid spacing it was built with [m].
        p: The interpolation degree it was built with.
    """
    (rmin, rmax), (zmin, zmax) = classifier.rrange, classifier.zrange
    # SurfaceClassifier.__init__'s grid
    nr = int((rmax - rmin) / h)
    nphi = int(2 * np.pi / h)
    nz = int((zmax - zmin) / h)
    ranges = ([rmin, rmax, nr], [0.0, 2 * np.pi, nphi], [zmin, zmax, nz])
    return _interpolant(
        sopp.UniformInterpolationRule(p),
        ranges,
        1,
        lambda rphiz: classifier.evaluate_rphiz(np.ascontiguousarray(rphiz)),
    )


def classifier_stopping_criterion(classifier, h: float, p: int):
    """
    Stop a Cartesian trace where it leaves the plasma, as simsopt does.

    simsopt's tracer stops on ``LevelsetStoppingCriterion(classifier.dist)``;
    this is the same criterion on :func:`classifier_levelset`.

    Args:
        classifier: A simsopt ``SurfaceClassifier``.
        h: The grid spacing it was built with [m].
        p: The interpolation degree it was built with.

    Returns:
        A ``firm3dpp.LevelsetStoppingCriterion``.
    """
    return sopp.LevelsetStoppingCriterion(classifier_levelset(classifier, h, p))


def trace_particles_cartesian_with_collisions(
    field: sopp.CartesianCollisionField,
    xyz_inits: RealArray,
    parallel_speeds: RealArray,
    backgrounds,
    tmax=1e-2,
    mass=ALPHA_PARTICLE_MASS,
    charge=ALPHA_PARTICLE_CHARGE,
    Ekin=FUSION_ALPHA_PARTICLE_ENERGY,
    tol=1e-9,
    abstol=None,
    reltol=None,
    comm=None,
    stopping_criteria=None,
    ode_solver="boost",
    DP_hmin=0.0,
    rng_seed=0,
    dt_save=None,
):
    r"""
    Trace guiding-centre particles in Cartesian coordinates with Monte Carlo
    Coulomb collisions with one or more Maxwellian background species.

    The orbit follows the vacuum guiding-centre equations in
    :math:`(x, y, z, v_\parallel)` at fixed :math:`\mu`, and the collision
    operator is applied as a kick to :math:`(v, \xi)` at each accepted step,
    by the code of
    :func:`~firm3d.field.collisions.trace_particles_boozer_with_collisions`
    (whose default solver is ``"dormand_prince"``; this one's is simsopt's,
    ``"boost"``), with the profiles read at the flux label ``field``
    tabulates.

    Args:
        field: A ``firm3dpp.CartesianCollisionField``, from
            :func:`cartesian_collision_field`.
        xyz_inits: ``(nparticles, 3)`` array of initial positions [m].
        parallel_speeds: ``(nparticles,)`` array of initial
            :math:`v_\parallel` [m/s].
        backgrounds: A :class:`~firm3d.field.collisions.ThermalBackground`
            or a list thereof; an empty list traces without collisions.
        tmax: Integration time [s].
        mass: Particle mass [kg].
        charge: Particle charge [C].
        Ekin: Initial kinetic energy [J], a scalar or ``(nparticles,)``.
        tol: Default tolerance when solver-specific tolerances are not set.
        abstol: Absolute tolerance of the adaptive step control.
        reltol: Relative tolerance of the adaptive step control.
        comm: MPI communicator; particles are distributed across ranks.
        stopping_criteria: List of stopping criteria, called with Cartesian
            :math:`(x, y, z)`; typically
            :func:`classifier_stopping_criterion`.
        ode_solver: ``"boost"`` (simsopt's stepper, the default) or
            ``"dormand_prince"``.
        DP_hmin: Minimum step of the ``"dormand_prince"`` solver [s].
        rng_seed: Seed of the per-particle Wiener process; particle ``i``
            uses ``rng_seed + i``, so that MPI runs are reproducible.
        dt_save: Interval [s] at which each trajectory's state is recorded
            between its start and end (the orbit's state then, before that
            step's kick), as ``trace_particles_boozer`` records it; ``None``
            keeps the start and end only.

    Returns:
        Tuple ``(res_tys, res_hits)``: per particle, its states as rows
        ``[t, x, y, z, v_par, v]`` (the start, every ``dt_save``, the end),
        and the stopping criteria it met, as rows
        ``[t, -1 - index, x, y, z, v_par, v]``.

    Raises:
        ValueError: If ``backgrounds`` are given and ``field`` was built
            without a flux label, or an argument is invalid.
        RuntimeError: If tracing failed for a particle (on any rank).
    """
    if stopping_criteria is None:
        stopping_criteria = []
    abstol = tol if abstol is None else abstol
    reltol = tol if reltol is None else reltol
    if ode_solver not in ("boost", "dormand_prince"):
        raise ValueError(
            f"collision tracing supports ode_solver 'boost' or 'dormand_prince', "
            f"got {ode_solver!r}"
        )
    if dt_save is not None and not dt_save > 0:
        raise ValueError(f"dt_save must be positive, got {dt_save!r}")
    if isinstance(backgrounds, ThermalBackground):
        backgrounds = [backgrounds]
    if backgrounds and not field.has_flux_label:
        raise ValueError(
            "collisions read the background profiles at a flux label: build the "
            "field with cartesian_collision_field(..., flux_label=...)"
        )
    cpp_backgrounds = []
    if backgrounds:
        _validate_species_count(backgrounds)
        cpp_backgrounds = [b._to_cpp() for b in backgrounds]
        _validate_coulomb_log(cpp_backgrounds, float(mass), float(charge))

    xyz_inits = np.asarray(xyz_inits, dtype=float)
    nparticles = xyz_inits.shape[0]
    if xyz_inits.shape != (nparticles, 3) or len(parallel_speeds) != nparticles:
        raise ValueError(
            "xyz_inits must be (nparticles, 3), with one parallel speed per particle"
        )
    Ekin = np.full(nparticles, Ekin, dtype=float) if np.isscalar(Ekin) else Ekin
    vtotal = np.sqrt(2.0 * np.asarray(Ekin, dtype=float) / mass)
    _validate_parallel_speeds(parallel_speeds, vtotal)

    res_tys, res_hits = [], []
    first, last = parallel_loop_bounds(comm, nparticles)
    failure, failure_exc = None, None
    for i in range(first, last):
        try:
            res_ty, res_hit = sopp.particle_guiding_center_cartesian_collision_tracing(
                field,
                xyz_inits[i, :].tolist(),
                float(mass),
                float(charge),
                float(vtotal[i]),
                float(parallel_speeds[i]),
                float(tmax),
                cpp_backgrounds,
                stopping_criteria=stopping_criteria,
                abstol=float(abstol),
                reltol=float(reltol),
                ode_solver=str(ode_solver),
                DP_hmin=float(DP_hmin),
                rng_seed=int(rng_seed) + i,
                dt_save=0.0 if dt_save is None else float(dt_save),
            )
        except Exception as exc:
            # recorded rather than raised, so that every rank reaches the
            # allgather below, as in trace_particles_boozer_with_collisions
            failure = f"particle {i}: {type(exc).__name__}: {exc}"
            failure_exc = exc
            break
        res_tys.append(np.asarray(res_ty))
        res_hits.append(np.asarray(res_hit))

    if comm is not None:
        failures = comm.allgather(failure)
        failed = [(r, m) for r, m in enumerate(failures) if m is not None]
        if failed:
            rank, msg = failed[0]
            raise RuntimeError(
                f"collision tracing failed on {len(failed)} of {comm.size} "
                f"rank(s); first failure on rank {rank} -- {msg}"
            ) from failure_exc  # this rank's own failure, if it had one
        res_tys = [i for o in comm.allgather(res_tys) for i in o]
        res_hits = [i for o in comm.allgather(res_hits) for i in o]
    elif failure is not None:
        raise RuntimeError(f"collision tracing failed on {failure}") from failure_exc
    return res_tys, res_hits
