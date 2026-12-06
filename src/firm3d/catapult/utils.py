__all__ = []


import os
import queue
from concurrent.futures import ThreadPoolExecutor

import firm3dpp
import numpy as np

from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    BoozerSplineField,
)

__all__ = ["boozer_interpolant", "cartesian_interpolant"]

# grid points boozer_interpolant evaluates the field at in one go: every grid
# of up to 16^3 cells ((3 * 16 + 1)^3 points) in a single block
_TABLE_BLOCK_POINTS = 2**17

# the most threads that evaluate a table's blocks at once; each holds one
# block's workspace, about 0.2 GB for a BoozerSplineField
_TABLE_MAX_THREADS = 8

# The field types whose blocks are evaluated in threads, each thread on its
# own copy of the field (_evaluation_copy), which shares the field's data.
# Their evaluation is mostly numpy and ndsplines work that runs without the
# GIL. Threads rather than processes: the Metal backend runs in this
# process, which macOS cannot safely fork once Metal is initialised, and the
# fields do not pickle, so spawned processes would each rebuild the field
# (8 s for the conservation benchmark's spline field) and hold a copy of it.
# Other fields (InterpolatedBoozerField evaluates in C++ under the GIL), and
# fields with a communicator, whose evaluation is collective, are evaluated a
# block after another, as are all fields on a single CPU.
_THREADED_FIELDS = (BoozerRadialInterpolant, BoozerSplineField)


def on_metal():
    """Whether firm3dpp was built for the Metal backend (Apple GPUs), whose
    kernels lack some of CUDA's features (docs/metal/)."""
    return getattr(firm3dpp, "gpu_backend", None) == "metal"


def boozer_interpolant(field, nfp, ns, ntheta, nzeta, vacuum=False, dtype=np.float64):
    r"""
    Set up a Boozer vacuum interpolant for tracing.

    Args:
        field: BoozerMagneticField object
        nfp: Integer, number of field periods in the device
        n_meta_grid_pts: Integer, number of cells in s, theta, zeta
            to use for interpolation

    Returns:
        srange : (s_start, s_end, number of grid points in s for interpolation)
        trange : same as srange, but for theta
        zrange : same as srange, but for zeta
        cell_quad_pts : The interpolant data. Each row is a point in the grid,
            data is stored in columns modB, dmodBds, dmodBdtheta, dmodBdzeta, G, iota
        maximum observed J at grid points, useful for rejection sampling

    The field is left evaluated at one of the blocks of grid points; set its
    points again before evaluating it.
    """
    return _boozer_table(
        field,
        nfp,
        (ns, ntheta, nzeta),
        lambda block_field: _boozer_quantities(block_field, vacuum),
        6 if vacuum else 12,
        dtype,
    )


def _boozer_table(field, nfp, cells, quantities, ncols, dtype):
    """
    The table of boozer_interpolant and boozer_saw_interpolant, on a grid of
    cells = (ns, ntheta, nzeta) cells: quantities(field), which returns the
    ncols table columns at the field's points and J there, evaluated on the
    grid points and laid out for the kernels in dtype. Returns the grid
    ranges, the table and the largest J.
    """
    ns, ntheta, nzeta = cells
    srange = (0, 1.0, 3 * ns + 1)
    trange = (0, np.pi, 3 * ntheta + 1)
    zrange = (0, 2 * np.pi / nfp, 3 * nzeta + 1)

    s_grid = np.linspace(srange[0], srange[1], srange[2])
    theta_grid = np.linspace(trange[0], trange[1], trange[2])
    zeta_grid = np.linspace(zrange[0], zrange[1], zrange[2])
    shape = (srange[2], trange[2], zrange[2])
    npoints = int(np.prod(shape))

    # The field is evaluated a block of grid points at a time: evaluated at
    # all (3n+1)^3 at once, the field's cached quantities took about 13 GB
    # at n = 64. A BoozerRadialInterpolant picks its summation by the point
    # set, so a grid it gives in several blocks can differ from one it gives
    # whole in the last bit; grids of one block are evaluated as before.
    # The blocks are the same however many threads evaluate them, and so is
    # the table.
    quad_info = np.empty((npoints, ncols))
    starts = range(0, npoints, _TABLE_BLOCK_POINTS)
    maxJ = np.empty(len(starts))

    def evaluate(block_field, block):
        rows = slice(starts[block], min(starts[block] + _TABLE_BLOCK_POINTS, npoints))
        i, j, k = np.unravel_index(np.arange(rows.start, rows.stop), shape)
        block_field.set_points(
            np.column_stack((s_grid[i], theta_grid[j], zeta_grid[k]))
        )
        quad_info[rows], J = quantities(block_field)
        maxJ[block] = np.max(J)

    _for_each_block(field, len(starts), evaluate)

    # reorder for device memory accesses: window w, the cell (cell_s,
    # cell_t, cell_z) in C order, holds its 4x4x4 grid points, the point
    # (3 cell_s + i, 3 cell_t + j, 3 cell_z + k) in place 16 i + 4 j + k,
    # as columns: cell_quad_pts[w, column, place]
    corners = np.ravel_multi_index(
        np.meshgrid(
            3 * np.arange(ns),
            3 * np.arange(ntheta),
            3 * np.arange(nzeta),
            indexing="ij",
        ),
        shape,
    ).ravel()
    offsets = np.ravel_multi_index(np.indices((4, 4, 4)), shape).ravel()
    windows = corners[:, None] + offsets[None, :]
    cell_quad_pts = np.empty((windows.shape[0], ncols, 64), dtype=dtype)
    for column in range(ncols):
        cell_quad_pts[:, column, :] = quad_info[:, column].astype(dtype)[windows]
    return srange, trange, zrange, cell_quad_pts, np.max(maxJ)


def _for_each_block(field, nblocks, evaluate):
    """
    Call evaluate(block_field, block) for every block in range(nblocks),
    where block_field is the field or a copy of it, which evaluates one block
    at a time: in threads, one copy each, for the fields that can be copied
    so (_THREADED_FIELDS), and otherwise one block after another.
    """
    nthreads = min(nblocks, _TABLE_MAX_THREADS, os.cpu_count() or 1)
    if (
        nthreads < 2
        or type(field) not in _THREADED_FIELDS
        or getattr(field, "comm", None) is not None
    ):
        for block in range(nblocks):
            evaluate(field, block)
        return

    idle = queue.SimpleQueue()
    idle.put(field)
    for _ in range(nthreads - 1):
        idle.put(field._evaluation_copy())

    def run(block):
        # as many fields as threads, so one is always idle
        block_field = idle.get()
        try:
            evaluate(block_field, block)
        finally:
            idle.put(block_field)

    with ThreadPoolExecutor(nthreads) as pool:
        # list() raises the first exception a block raised
        list(pool.map(run, range(nblocks)))


def _boozer_quantities(field, vacuum):
    """
    The table's columns at the field's points, as an (n, 6) array in the
    vacuum approximation and (n, 12) otherwise, and J = (G + iota I) / modB^2,
    for rejection sampling.
    """
    G = field.G()
    I = field.I()
    iota = field.iota()
    modB = field.modB()
    modB_derivs = field.modB_derivs()

    if vacuum:
        # Vacuum approximation: G=const, I=0, K=0
        quad_info = np.hstack((modB, modB_derivs, G, iota))

    else:
        # Full guiding center equations: include I and K
        dGds = field.dGds()
        dIds = field.dIds()
        if field.field_type == "nok":
            # A no-K field has no K to evaluate. The full equations with K
            # and its derivatives zero are exactly the no-K equations
            # (GuidingCenterNoKBoozerRHS on the CPU), so tabulate zeros.
            K = np.zeros_like(G)
            K_derivs = np.zeros((G.shape[0], 2))
        else:
            K = field.K()
            K_derivs = field.K_derivs()
        quad_info = np.hstack((modB, modB_derivs, G, dGds, I, dIds, iota, K, K_derivs))

    return quad_info, (G + iota * I) / (modB**2)


def boozer_saw_interpolant(field, nfp, ns, ntheta, nzeta, dtype=np.float64):
    r"""
    Set up a Boozer vacuum interpolant for tracing.

    Args:
        field: BoozerMagneticField object
        nfp: Integer, number of field periods in the device
        n_meta_grid_pts: Integer, number of cells in s, theta, zeta
            to use for interpolation

    Returns:
        srange : (s_start, s_end, number of grid points in s for interpolation)
        trange : same as srange, but for theta
        zrange : same as srange, but for zeta
        cell_quad_pts : The interpolant data. Each row is a point in the grid,
            data is stored in columns
            modB, dmodBds, dmodBdtheta, dmodBdzeta, G, dGds, I, dIds, iota, diotads
        maximum observed J at grid points, useful for rejection sampling

    The field is evaluated a block of grid points at a time, as in
    boozer_interpolant, and left evaluated at one of the blocks; set its
    points again before evaluating it.
    """
    return _boozer_table(field, nfp, (ns, ntheta, nzeta), _saw_quantities, 10, dtype)


def _saw_quantities(field):
    """
    The perturbed kernels' table columns at the field's points, as an
    (n, 10) array, and J = (G + iota I) / modB^2, for rejection sampling.
    """
    G = field.G()
    iota = field.iota()
    modB = field.modB()
    modB_derivs = field.modB_derivs()
    dGds = field.dGds()
    I = field.I()
    dIds = field.dIds()
    diotads = field.diotads()
    quad_info = np.hstack((modB, modB_derivs, G, dGds, I, dIds, iota, diotads))
    return quad_info, (G + iota * I) / (modB**2)


def cartesian_interpolant(field, surface_classifier, flux_label=None, dtype=np.float64):
    r"""
    Set up a Cartesian (cylindrical) interpolant for GPU tracing.

    Args:
        field: InterpolatedField object (simsopt) defined in cylindrical
            coordinates with ``r_range``, ``phi_range``, and ``z_range``
            attributes.
        surface_classifier: SurfaceClassifier object used to evaluate the
            signed distance to the plasma boundary at each grid point.
        flux_label: Optional callable mapping an ``(N, 3)`` array of
            cylindrical points ``(r, phi, z)`` to ``N`` values of the flux
            label ``s`` that thermal profiles are parametrized by.  Required
            for collisional tracing; the values are appended as an extra
            interpolant column.  The callable must return finite values on
            the whole grid box, including outside the last closed flux
            surface.

    Returns:
        r_range : (r_start, r_end, number of grid points in r)
        phi_range : (phi_start, phi_end, number of grid points in phi)
        z_range : (z_start, z_end, number of grid points in z)
        cell_quad_pts : Interpolant data reordered for GPU access. Shape is
            ``(n_cells * 64, n_features)`` where columns contain the magnetic
            field, gradient of |B|, the signed distance function, and, when
            ``flux_label`` is given, the flux label values at the spline
            quadrature nodes for each cell.
    """

    r_range = (field.r_range[0], field.r_range[1], 3 * field.r_range[2] + 1)
    phi_range = (field.phi_range[0], field.phi_range[1], 3 * field.phi_range[2] + 1)
    z_range = (field.z_range[0], field.z_range[1], 3 * field.z_range[2] + 1)

    r_grid = np.linspace(r_range[0], r_range[1], r_range[2])
    phi_grid = np.linspace(phi_range[0], phi_range[1], phi_range[2])
    z_grid = np.linspace(z_range[0], z_range[1], z_range[2])

    quad_pts = np.empty((r_range[2] * phi_range[2] * z_range[2], 3))
    for i in range(r_range[2]):
        for j in range(phi_range[2]):
            for k in range(z_range[2]):
                quad_pts[phi_range[2] * z_range[2] * i + z_range[2] * j + k, :] = [
                    r_grid[i],
                    phi_grid[j],
                    z_grid[k],
                ]

    field.set_points_cyl(quad_pts)

    # Quantities to interpolate
    B = field.B_cyl()
    GradAbsB = field.GradAbsB_cyl()

    signed_dist_vals = surface_classifier.evaluate_rphiz(quad_pts)

    if flux_label is None:
        quad_info = np.hstack((B, GradAbsB, signed_dist_vals))
    else:
        s_vals = np.asarray(flux_label(quad_pts), dtype=float).reshape(-1)
        if s_vals.shape[0] != quad_pts.shape[0]:
            raise ValueError(
                f"flux_label returned {s_vals.shape[0]} values for "
                f"{quad_pts.shape[0]} grid points"
            )
        if not np.all(np.isfinite(s_vals)):
            raise ValueError(
                "flux_label returned non-finite values on the interpolation "
                "grid; extend it smoothly beyond the last closed flux surface "
                "(values above 1 are clamped by the profile lookup)"
            )
        quad_info = np.hstack((B, GradAbsB, signed_dist_vals, s_vals[:, None]))

    # reorder for device memory accesses
    # print("reordering interpolant data form device accesses")
    cell_quad_pts = np.empty(
        (
            field.r_range[2] * field.z_range[2] * field.phi_range[2] * 64,
            quad_info.shape[1],
        )
    )

    r_ncells = int((r_range[2] - 1) / 3)
    phi_ncells = int((phi_range[2] - 1) / 3)
    z_ncells = int((z_range[2] - 1) / 3)
    n_windows = r_ncells * phi_ncells * z_ncells

    cell_quad_pts = np.empty((n_windows, quad_info.shape[1], 64))
    for cell_r in range(r_ncells):
        for cell_phi in range(phi_ncells):
            for cell_z in range(z_ncells):
                window_id = (
                    cell_r * phi_ncells * z_ncells + cell_phi * z_ncells + cell_z
                )

                # iterate over spline locations for this cell
                window = np.empty((64, quad_info.shape[1]))
                for i in range(4):
                    for j in range(4):
                        for k in range(4):
                            row_idx = 16 * i + 4 * j + k
                            window[row_idx, :] = quad_info[
                                phi_range[2] * z_range[2] * (3 * cell_r + i)
                                + z_range[2] * (3 * cell_phi + j)
                                + 3 * cell_z
                                + k,
                                :,
                            ]

                # tranpose each window independently
                cell_quad_pts[window_id, :, :] = window.T

    cell_quad_pts = np.ascontiguousarray(cell_quad_pts)

    return r_range, phi_range, z_range, cell_quad_pts.astype(dtype)
