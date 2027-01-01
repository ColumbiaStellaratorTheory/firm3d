__all__ = []


import numpy as np

__all__ = ["boozer_interpolant", "cartesian_interpolant"]


def _tensor_grid_points(x_grid, y_grid, z_grid):
    r"""
    The points of the tensor-product grid ``x_grid`` x ``y_grid`` x
    ``z_grid``, one per row, with the last coordinate varying fastest.

    Args:
        x_grid, y_grid, z_grid: 1d arrays of grid values.

    Returns:
        A ``(len(x_grid) * len(y_grid) * len(z_grid), 3)`` array whose row
        ``len(y_grid) * len(z_grid) * i + len(z_grid) * j + k`` is
        ``(x_grid[i], y_grid[j], z_grid[k])``.
    """
    grids = np.meshgrid(x_grid, y_grid, z_grid, indexing="ij")
    return np.stack(grids, axis=-1).reshape(-1, 3)


def _cell_windows(quad_info, grid_shape):
    r"""
    Gather, for each interpolation cell, the :math:`4^3` grid values that its
    cubic interpolant is built from, in the layout the GPU kernels read.

    The grid has ``3 * ncells + 1`` points in each coordinate, and cell
    ``(a, b, c)`` spans the points ``3a..3a+3``, ``3b..3b+3`` and
    ``3c..3c+3``, so neighbouring cells share their boundary points.

    Args:
        quad_info: ``(npoints, nquantities)`` array of the tabulated
            quantities at the points of :func:`_tensor_grid_points`.
        grid_shape: ``(nx, ny, nz)``, the number of grid points in each
            coordinate.

    Returns:
        A contiguous ``(ncells, nquantities, 64)`` array. Cell ``(a, b, c)``
        is row ``a * ny_cells * nz_cells + b * nz_cells + c``, and its entry
        ``16 * i + 4 * j + k`` is the value at grid point
        ``(3a + i, 3b + j, 3c + k)``.
    """
    nquantities = quad_info.shape[1]
    values = quad_info.reshape(*grid_shape, nquantities)
    # windows[a, b, c, q, i, j, k] = values[a + i, b + j, c + k, q]; keep the
    # windows that start on a cell corner.
    windows = np.lib.stride_tricks.sliding_window_view(
        values, (4, 4, 4), axis=(0, 1, 2)
    )[::3, ::3, ::3]
    ncells = windows.shape[0] * windows.shape[1] * windows.shape[2]
    return np.ascontiguousarray(windows.reshape(ncells, nquantities, 64))


def boozer_interpolant(field, nfp, ns, ntheta, nzeta, vacuum=False, dtype=np.float64):
    r"""
    Set up a Boozer interpolant for tracing.

    The field is evaluated on a grid of ``3 * n + 1`` points in each of
    :math:`s \in [0, 1]`, :math:`\theta \in [0, \pi]` and
    :math:`\zeta \in [0, 2\pi/n_{fp}]`, and the values are grouped by
    interpolation cell (see :func:`_cell_windows`).

    Args:
        field: BoozerMagneticField object. Passing a
            :class:`BoozerRadialInterpolant` directly is faster than passing an
            :class:`InterpolatedBoozerField` built from it.
        nfp: Integer, number of field periods in the device
        ns, ntheta, nzeta: Integers, number of interpolation cells in s,
            theta and zeta
        vacuum: If True, tabulate only the quantities the vacuum guiding
            center equations need.
        dtype: dtype of the returned table.

    Returns:
        srange : (s_start, s_end, number of grid points in s for interpolation)
        trange : same as srange, but for theta
        zrange : same as srange, but for zeta
        cell_quad_pts : The interpolant data, of shape ``(ncells, nquantities,
            64)``: for each cell, the values at its :math:`4^3` grid points of
            modB, dmodBds, dmodBdtheta, dmodBdzeta, G, iota if ``vacuum``, and
            otherwise of modB, dmodBds, dmodBdtheta, dmodBdzeta, G, dGds, I,
            dIds, iota, K, dKdtheta, dKdzeta
        maximum observed J at grid points, useful for rejection sampling
    """
    srange = (0, 1.0, 3 * ns + 1)
    trange = (0, np.pi, 3 * ntheta + 1)
    zrange = (0, 2 * np.pi / nfp, 3 * nzeta + 1)

    s_grid = np.linspace(srange[0], srange[1], srange[2])
    theta_grid = np.linspace(trange[0], trange[1], trange[2])
    zeta_grid = np.linspace(zrange[0], zrange[1], zrange[2])

    quad_pts = _tensor_grid_points(s_grid, theta_grid, zeta_grid)

    field.set_points(quad_pts)

    # Quantities to interpolate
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
        K = field.K()
        K_derivs = field.K_derivs()
        quad_info = np.hstack((modB, modB_derivs, G, dGds, I, dIds, iota, K, K_derivs))

    # calculate max J for sampling
    J = (G + iota * I) / (modB**2)

    # reorder for device memory accesses
    cell_quad_pts = _cell_windows(quad_info, (srange[2], trange[2], zrange[2]))
    return srange, trange, zrange, cell_quad_pts.astype(dtype), np.max(J)


def boozer_saw_interpolant(field, nfp, ns, ntheta, nzeta, dtype=np.float64):
    r"""
    Set up the interpolant of the equilibrium under shear Alfven waves for
    tracing.

    The grid and the layout of the table are those of
    :func:`boozer_interpolant`.

    Args:
        field: BoozerMagneticField object, the equilibrium
        nfp: Integer, number of field periods in the device
        ns, ntheta, nzeta: Integers, number of interpolation cells in s,
            theta and zeta
        dtype: dtype of the returned table.

    Returns:
        srange : (s_start, s_end, number of grid points in s for interpolation)
        trange : same as srange, but for theta
        zrange : same as srange, but for zeta
        cell_quad_pts : The interpolant data, of shape ``(ncells, nquantities,
            64)``: for each cell, the values at its :math:`4^3` grid points of
            modB, dmodBds, dmodBdtheta, dmodBdzeta, G, dGds, I, dIds, iota,
            diotads
        maximum observed J at grid points, useful for rejection sampling
    """

    srange = (0, 1.0, 3 * ns + 1)
    trange = (0, np.pi, 3 * ntheta + 1)
    zrange = (0, 2 * np.pi / nfp, 3 * nzeta + 1)

    s_grid = np.linspace(srange[0], srange[1], srange[2])
    theta_grid = np.linspace(trange[0], trange[1], trange[2])
    zeta_grid = np.linspace(zrange[0], zrange[1], zrange[2])

    quad_pts = _tensor_grid_points(s_grid, theta_grid, zeta_grid)

    field.set_points(quad_pts)

    # Quantities to interpolate
    G = field.G()
    iota = field.iota()
    modB = field.modB()
    modB_derivs = field.modB_derivs()
    dGds = field.dGds()
    I = field.I()
    dIds = field.dIds()
    diotads = field.diotads()
    quad_info = np.hstack((modB, modB_derivs, G, dGds, I, dIds, iota, diotads))

    # calculate max J for sampling
    I = field.I()
    J = (G + iota * I) / (modB**2)

    # reorder for device memory accesses
    cell_quad_pts = _cell_windows(quad_info, (srange[2], trange[2], zrange[2]))
    return srange, trange, zrange, cell_quad_pts.astype(dtype), np.max(J)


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
            ``(n_cells, n_features, 64)`` where the features are the magnetic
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

    quad_pts = _tensor_grid_points(r_grid, phi_grid, z_grid)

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
    cell_quad_pts = _cell_windows(quad_info, (r_range[2], phi_range[2], z_range[2]))

    return r_range, phi_range, z_range, cell_quad_pts.astype(dtype)
