import pickle
from typing import Any

import numpy as np

from .boozermagneticfield import BoozerRadialInterpolant

__all__ = [
    "initialize_position_uniform_surf",
    "initialize_position_profile",
    "initialize_position_uniform_vol",
    "initialize_velocity_uniform",
]


def initialize_position_uniform_surf(
    field, nparticles, s, ntheta_max=100, nzeta_max=100, comm=None, seed=None
):
    r"""
    Initialize particle positions on a given magnetic surface, s, uniformly
    with respect to the volume element in Boozer coordinates

    Args:
        field : The :class:`BoozerMagneticField` instance
        nparticles : Number of particles to initialize
        s: Normalized toroidal flux for surface to initialize particles.
        ns_max : Number of points in s direction for Jacobian computation
        ntheta_max : Number of points in theta direction for Jacobian computation
        nzeta_max : Number of points in zeta direction for Jacobian computation
        comm : MPI communicator (default: None). Sampling is performed on rank
            0 and the result is broadcast, so the returned positions do not
            depend on the number of ranks.
        seed: Random seed for reproducibility (default: None, in which case the
            global numpy RNG is left untouched)

    Returns:
        points: A numpy array of shape (nparticles, 3) containing the
            initialized particle positions in Boozer coordinates (s, theta, zeta).
    """
    nfp = field.nfp
    if seed is not None:
        np.random.seed(seed)
    # Compute max value of Jacobian on a grid for normalization
    theta_grid = np.linspace(0, 2 * np.pi, ntheta_max, endpoint=False)
    zeta_grid = np.linspace(0, 2 * np.pi / nfp, nzeta_max, endpoint=False)
    [zeta_grid, theta_grid] = np.meshgrid(zeta_grid, theta_grid)
    points = np.zeros((len(theta_grid.flatten()), 3))
    points[:, 0] = s
    points[:, 1] = theta_grid.flatten()
    points[:, 2] = zeta_grid.flatten()

    field.set_points(points)
    G = field.G()
    iota = field.iota()
    I = field.I()
    modB = field.modB()
    J = (G + iota * I) / (modB**2)

    J_vals = J.flatten()
    if np.all(J_vals > 0):
        sign = 1
    elif np.all(J_vals < 0):
        sign = -1
    else:
        raise ValueError(
            "Jacobian J = (G + iota*I)/B^2 changes sign across the surface. "
            "Cannot form a valid probability distribution for rejection sampling."
        )
    J_max = np.max(J_vals * sign)

    # Sample on rank 0 only and broadcast the result.
    root = comm.rank == 0 if comm is not None else True

    stz_init = None
    if root:
        theta_init = []
        zeta_init = []
        s_init = []
        points = np.zeros((1, 3))

        for _i in range(nparticles):
            while True:
                rand1 = np.random.uniform(0, 1, None)
                theta = np.random.uniform(0, 2 * np.pi, None)
                zeta = np.random.uniform(0, 2 * np.pi / nfp, None)
                points[:, 0] = s
                points[:, 1] = theta
                points[:, 2] = zeta
                field.set_points(points)
                J = (field.G()[0, 0] + field.iota()[0, 0] * field.I()[0, 0]) / (
                    field.modB()[0, 0] ** 2
                )

                # Normalize the Jacobian
                prob_norm = J * sign / J_max

                if rand1 <= prob_norm:
                    s_init.append(s)
                    theta_init.append(theta)
                    zeta_init.append(zeta)
                    break

        stz_init = np.zeros((nparticles, 3))
        stz_init[:, 0] = np.asarray(s_init)
        stz_init[:, 1] = np.asarray(theta_init)
        stz_init[:, 2] = np.asarray(zeta_init)

    if comm is not None:
        stz_init = comm.bcast(stz_init, root=0)

    return stz_init


def initialize_position_profile(
    field,
    nparticles,
    profile,
    ns_max=100,
    ntheta_max=100,
    nzeta_max=100,
    comm=None,
    seed=None,
):
    r"""
    Initialize particle positions from probability density function
    :math:`p(s)` define by a profile function of the normalized flux,
    :math:`s`. Typically, this is used for sampling from the fusion birth
    distribution,

    .. math::
        p(s) = n_D(s) n_T(s) \langle \sigma v \rangle(s)

    where :math:`n_D(s)` and :math:`n_T(s)` are the deuterium and tritium
    density profiles, respectively, and :math:`\langle \sigma v \rangle(s)`
    is the cross section profile.

    See Bader, A., et al. "Modeling of energetic particle transport in optimized
    stellarators." Nuclear Fusion 61.11 (2021): 116060.

    Note that :math:`p(s)` need not be normalized: normalization is performed
    internally by computing the maximum value of the probabiliy on the grid
    provided by `ns_max`.

    Args:
        field : The :class:`BoozerMagneticField` instance
        nparticles : Number of particles to initialize
        profile: A function that takes a single argument (the normalized flux
            `s`) and returns the probability profile value at that point.
        ns_max : Number of points in s direction for Jacobian computation
        ntheta_max : Number of points in theta direction for Jacobian computation
        nzeta_max : Number of points in zeta direction for Jacobian computation
        comm : MPI communicator (default: None). Sampling is performed on rank
            0 and the result is broadcast, so the returned positions do not
            depend on the number of ranks.
        seed: Random seed for reproducibility (default: None, in which case the
            global numpy RNG is left untouched)

    Returns:
        points: A numpy array of shape (nparticles, 3) containing the
            initialized particle positions in Boozer coordinates (s, theta, zeta).
    """
    if not callable(profile):
        raise ValueError(
            "The profile must be a callable function that takes a single "
            "argument (s) and returns a value."
        )

    if seed is not None:
        np.random.seed(seed)
    nfp = field.nfp

    # Sample on rank 0 only and broadcast the result. Only rank 0 needs the
    # normalisation, so only it evaluates the field on the grid, unless that
    # evaluation is collective; an error there is raised on every rank, as
    # when every rank evaluated it.
    root = comm.rank == 0 if comm is not None else True
    if comm is not None:
        _build_jacobian_quantities(field)
    outcome: Any = None  # (sign, prob_max), or the error, from rank 0
    error = None  # this rank's own error, raised here with its traceback
    if root or _evaluates_collectively(field):
        try:
            outcome = _profile_normalization(
                field, profile, ns_max, ntheta_max, nzeta_max
            )
        except Exception as e:  # raised below, on every rank
            error = e
            outcome = _sendable(e)
    if comm is not None:
        outcome = comm.bcast(outcome, root=0)
    if error is not None:
        raise error
    if isinstance(outcome, Exception):
        raise outcome
    sign, prob_max = outcome

    stz_init = None
    if root:
        theta_init = []
        zeta_init = []
        s_init = []
        points = np.zeros((1, 3))

        for _i in range(nparticles):
            while True:
                rand1 = np.random.uniform(0, 1, None)
                s = np.random.uniform(0, 1.0, None)
                theta = np.random.uniform(0, 2 * np.pi, None)
                zeta = np.random.uniform(0, 2 * np.pi / nfp, None)
                points[:, 0] = s
                points[:, 1] = theta
                points[:, 2] = zeta
                field.set_points(points)
                J = (field.G()[0, 0] + field.iota()[0, 0] * field.I()[0, 0]) / (
                    field.modB()[0, 0] ** 2
                )

                # Normalize the probability
                prob_norm = J * sign * profile(s) / prob_max

                if rand1 <= prob_norm:
                    s_init.append(s)
                    theta_init.append(theta)
                    zeta_init.append(zeta)
                    break

        stz_init = np.zeros((nparticles, 3))
        stz_init[:, 0] = np.asarray(s_init)
        stz_init[:, 1] = np.asarray(theta_init)
        stz_init[:, 2] = np.asarray(zeta_init)

    if comm is not None:
        stz_init = comm.bcast(stz_init, root=0)

    return stz_init


# Points per field evaluation on a normalisation grid. A BoozerSplineField
# keeps the evaluation workspace of its largest call for good (ndsplines
# sizes it per point), so the default 100^3 grid in one call held ~1.6 GB
# per process for the rest of the run; in chunks of 10^4 it holds ~60 MB,
# and every point's value is bitwise the same.
_GRID_CHUNK = 10_000


def _jacobian(field, points):
    r"""
    The Boozer Jacobian :math:`J = (G + \iota I)/B^2` at ``points``
    (shape (n, 3)), evaluated _GRID_CHUNK points at a time. Returns shape (n,).
    """
    J = np.empty(len(points))
    for first in range(0, len(points), _GRID_CHUNK):
        chunk = slice(first, first + _GRID_CHUNK)
        field.set_points(np.ascontiguousarray(points[chunk]))
        G = field.G()
        iota = field.iota()
        I = field.I()
        modB = field.modB()
        J[chunk] = ((G + iota * I) / (modB**2))[:, 0]
    return J


def _evaluates_collectively(field):
    """
    Whether evaluating ``field`` at several points is a collective MPI
    operation, which every rank of its communicator must join: a
    :class:`BoozerRadialInterpolant` built with a communicator sums each
    rank's share of the Fourier modes with ``Allreduce``. (At a single point,
    as in the rejection loop, it sums them all on the calling rank.)
    """
    return (
        isinstance(field, BoozerRadialInterpolant)
        and field.comm is not None
        and field.comm.size > 1
    )


def _build_jacobian_quantities(field):
    r"""
    Evaluate the quantities of the Jacobian, G, :math:`\iota`, I and
    :math:`|B|`, at one point on every rank, before rank 0 alone evaluates
    them on the normalisation grid. An :class:`InterpolatedBoozerField` built
    with a communicator builds a quantity it was not asked to initialise (I,
    for a vacuum field) on first use, across all ranks; were that first use on
    rank 0 alone, it would wait for ranks that wait in the broadcast.
    """
    field.set_points(np.array([[0.5, 0.0, 0.0]]))
    field.G()
    field.iota()
    field.I()
    field.modB()


def _sendable(error):
    """
    ``error`` if it survives pickling, so that ``comm.bcast`` can carry it to
    the other ranks; otherwise a RuntimeError naming it, as an error that
    fails to pickle would fail rank 0 in the broadcast and leave the other
    ranks waiting there.
    """
    try:
        pickle.loads(pickle.dumps(error))
    except (pickle.PicklingError, TypeError, AttributeError):
        return RuntimeError(
            f"normalising the profile failed on rank 0: {type(error).__name__}: {error}"
        )
    return error


def _profile_normalization(field, profile, ns_max, ntheta_max, nzeta_max):
    r"""
    The sign of the Jacobian and the maximum of :math:`|J| p(s)` on an
    (ns_max, ntheta_max, nzeta_max) grid, which normalise the rejection
    sampling of :func:`initialize_position_profile`.

    Raises:
        ValueError: if the Jacobian changes sign on the grid.
    """
    nfp = field.nfp
    s_grid = np.linspace(0, 1, ns_max)
    theta_grid = np.linspace(0, 2 * np.pi, ntheta_max, endpoint=False)
    zeta_grid = np.linspace(0, 2 * np.pi / nfp, nzeta_max, endpoint=False)
    [zeta_grid, theta_grid, s_grid] = np.meshgrid(zeta_grid, theta_grid, s_grid)
    points = np.zeros((len(theta_grid.flatten()), 3))
    points[:, 0] = s_grid.flatten()
    points[:, 1] = theta_grid.flatten()
    points[:, 2] = zeta_grid.flatten()
    J_vals = _jacobian(field, points)

    # The Jacobian must be single-signed over the domain for rejection sampling
    # to work correctly.  Some equilibria have J < 0 everywhere; flip the sign
    # so the probability weight is always positive.
    if np.all(J_vals > 0):
        sign = 1
    elif np.all(J_vals < 0):
        sign = -1
    else:
        raise ValueError(
            "Jacobian J = (G + iota*I)/B^2 changes sign across the domain. "
            "Cannot form a valid probability distribution for rejection sampling."
        )

    # Compute normalized profile values on the grid
    profile_values = np.array([profile(s) for s in s_grid.flatten()])
    prob_max = np.max(
        J_vals * sign * profile_values
    )  # Normalize by the maximum value of J * profile
    return sign, prob_max


def initialize_position_uniform_vol(
    field,
    nparticles,
    ns_max=100,
    ntheta_max=100,
    nzeta_max=100,
    comm=None,
    seed=None,
):
    r"""
    Initialize particle positions uniformly in the plasma volume with respect
    to the volume element in Boozer coordinates.

    Args:
        field : The :class:`BoozerMagneticField` instance
        nparticles : Number of particles to initialize
        ns_max : Number of points in s direction for Jacobian computation
        ntheta_max : Number of points in theta direction for Jacobian computation
        nzeta_max : Number of points in zeta direction for Jacobian computation
        comm : MPI communicator (default: None). Sampling is performed on rank
            0 and the result is broadcast, so the returned positions do not
            depend on the number of ranks.
        seed: Random seed for reproducibility (default: None, in which case the
            global numpy RNG is left untouched)

    Returns:
        points: A numpy array of shape (nparticles, 3) containing the
            initialized particle positions in Boozer coordinates (s, theta, zeta).
    """
    return initialize_position_profile(
        field,
        nparticles,
        lambda s: 1.0,
        ns_max=ns_max,
        ntheta_max=ntheta_max,
        nzeta_max=nzeta_max,
        comm=comm,
        seed=seed,
    )


def initialize_velocity_uniform(v0, nParticles, comm=None, seed=None):
    r"""
    Initialize parallel velocities uniformly distributed in the range [-v0, v0].
    Args:
        v0: Total speed. Drawing the parallel velocity uniformly in
            [-v0, v0] at fixed energy gives an isotropic pitch angle.
        nParticles: Number of particles to initialize.
        comm: MPI communicator (default: None).
        seed: Random seed for reproducibility (default: None, uses random seed
            from numpy).

    Returns:
        vpar_init: A numpy array of shape (nParticles,) containing the
            initialized parallel velocities.
    """

    verbose = comm.rank == 0 if comm is not None else True
    if seed is not None:
        np.random.seed(seed)

    # Initialize uniformly distributed parallel velocities
    vpar_init = np.random.uniform(-v0, v0, (nParticles,)) if verbose else None
    if comm is not None:
        vpar_init = comm.bcast(vpar_init, root=0)

    return vpar_init


def _validate_parallel_speeds(parallel_speeds, vtotal):
    r"""
    Raise if ``vtotal`` is not finite and positive, since it sets the velocity
    and time normalization, or if any :math:`|v_\parallel|` exceeds it by more
    than rounding, which would make :math:`\mu = (v^2 - v_\parallel^2)/(2|B|)`
    negative.  ``vtotal`` may be a scalar or a per-particle array; the "not"
    forms also reject NaN.  The C++ tracers clamp :math:`|v_\parallel|` to
    ``vtotal``.
    """
    vtotal = np.asarray(vtotal, dtype=float)
    if not np.all(np.isfinite(vtotal) & (vtotal > 0.0)):
        raise ValueError("vtotal must be finite and positive")
    parallel_speeds = np.asarray(parallel_speeds)
    eps = np.finfo(np.result_type(parallel_speeds, np.float32)).eps
    if not np.all(np.abs(parallel_speeds) <= vtotal * (1 + 4 * eps)):
        raise ValueError(
            "|parallel_speeds| must not exceed vtotal, else mu is negative"
        )
