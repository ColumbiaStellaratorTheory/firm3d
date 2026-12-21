__all__ = []


import numpy as np

__all__ = ["boozer_interpolant", "cartesian_interpolant"]

def reorder_into_cells(quad_info, srange, trange, zrange):
    r"""
    Take interpolant data at points and reorder it so that interpolant cells
    are contiguous

    Args:
        quad_info: interpolant data on a grid
        srange : (s_start, s_end, number of grid points in s for interpolation)
        trange : same as srange, but for theta
        zrange : same as srange, but for zeta
    
    Returns:
        reordered interpolant data with each cell contiguous in memory
    """
       # reorder for device memory acceesses
    # print("reordering interpolant data from device accesses")
    s_ncells = int((srange[2] - 1) / 3)
    t_ncells = int((trange[2] - 1) / 3)
    z_ncells = int((zrange[2] - 1) / 3)

    n_windows = s_ncells * t_ncells * z_ncells

    cell_quad_pts = np.empty((n_windows, quad_info.shape[1], 64))

    for cell_s in range(s_ncells):
        for cell_t in range(t_ncells):
            for cell_z in range(z_ncells):
                window_id = cell_s * t_ncells * z_ncells + cell_t * z_ncells + cell_z

                # iterate over spline locations for this cell
                window = np.empty((64, quad_info.shape[1]))
                for i in range(4):
                    for j in range(4):
                        for k in range(4):
                            row_idx = 16 * i + 4 * j + k
                            window[row_idx, :] = quad_info[
                                trange[2] * zrange[2] * (3 * cell_s + i)
                                + zrange[2] * (3 * cell_t + j)
                                + 3 * cell_z
                                + k,
                                :,
                            ]

                # tranpose each window independently
                cell_quad_pts[window_id, :, :] = window.T
    return cell_quad_pts

def flux_data(quad_info, srange, trange, zrange, idx):
    r"""
    Take interpolant data at grid points and reorder it so that interpolant cells
    are contiguous. This takes a full 3d grid and creates a 1d grid

    Args:
        quad_info: interpolant data on a grid
        srange : (s_start, s_end, number of grid points in s for interpolation)
        trange : same as srange, but for theta
        zrange : same as srange, but for zeta
        idx : column id where the flux functions begin
    
    Returns:
        reordered interpolant data with each cell contiguous in memory
        data comes from theta=0, zeta=0
    """
    nt = trange[2]
    nz = zrange[2]
    s_ncells = (srange[2] - 1) // 3
    n_flux = quad_info.shape[1] - idx

    cell_flux = np.empty((s_ncells, n_flux, 4))
    for cell_s in range(s_ncells):
        for i in range(4):
            point = (3 * cell_s + i) * nt * nz    # grid point (s, theta_0, zeta_0)
            cell_flux[cell_s, :, i] = quad_info[point, idx:]
    return cell_flux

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
        interp_data : The interpolant data for 3d interpolants. Each row is a point in the grid,
            data is stored in columns e.g. modB, dmodBds, dmodBdtheta, dmodBdzeta
        maximum observed J at grid points, useful for rejection sampling
    """
    srange = (0, 1.0, 3 * ns + 1)
    trange = (0, np.pi, 3 * ntheta + 1)
    zrange = (0, 2 * np.pi / nfp, 3 * nzeta + 1)

    s_grid = np.linspace(srange[0], srange[1], srange[2])
    theta_grid = np.linspace(trange[0], trange[1], trange[2])
    zeta_grid = np.linspace(zrange[0], zrange[1], zrange[2])

    quad_pts = np.empty((srange[2] * trange[2] * zrange[2], 3))
    for i in range(srange[2]):
        for j in range(trange[2]):
            for k in range(zrange[2]):
                quad_pts[trange[2] * zrange[2] * i + zrange[2] * j + k, :] = [
                    s_grid[i],
                    theta_grid[j],
                    zeta_grid[k],
                ]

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
        quad_info = np.hstack((modB, modB_derivs, K, K_derivs, G, dGds, I, dIds, iota))

    # calculate max J for sampling
    J = (G + iota * I) / (modB**2)

    n3d = 4 if vacuum else 7
    interp_data_3d = reorder_into_cells(quad_info[:, :n3d], srange, trange, zrange)
    interp_data_1d = flux_data(quad_info, srange, trange, zrange, idx=n3d)

    # create one array with all interpolant data
    interp_data = np.concatenate((interp_data_3d.ravel(), interp_data_1d.ravel()))
    interp_data = np.ascontiguousarray(interp_data).astype(dtype)
    return srange, trange, zrange, interp_data, np.max(J)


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
    """

    srange = (0, 1.0, 3 * ns + 1)
    trange = (0, np.pi, 3 * ntheta + 1)
    zrange = (0, 2 * np.pi / nfp, 3 * nzeta + 1)

    s_grid = np.linspace(srange[0], srange[1], srange[2])
    theta_grid = np.linspace(trange[0], trange[1], trange[2])
    zeta_grid = np.linspace(zrange[0], zrange[1], zrange[2])

    quad_pts = np.empty((srange[2] * trange[2] * zrange[2], 3))
    for i in range(srange[2]):
        for j in range(trange[2]):
            for k in range(zrange[2]):
                quad_pts[trange[2] * zrange[2] * i + zrange[2] * j + k, :] = [
                    s_grid[i],
                    theta_grid[j],
                    zeta_grid[k],
                ]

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

    n3d = 4 
    interp_data_3d = reorder_into_cells(quad_info[:, :n3d], srange, trange, zrange)
    interp_data_1d = flux_data(quad_info, srange, trange, zrange, idx=n3d)

    # create one array with all interpolant data
    interp_data = np.concatenate((interp_data_3d.ravel(), interp_data_1d.ravel()))


    interp_data = np.ascontiguousarray(interp_data).astype(dtype)
    return srange, trange, zrange, interp_data, np.max(J)


def cartesian_interpolant(
    field, surface_classifier, flux_label=None, dtype=np.float64, tracing_model="gc"
):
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

    GradAbsB = None
    if tracing_model == "gc":
        GradAbsB = field.GradAbsB_cyl()

    signed_dist_vals = surface_classifier.evaluate_rphiz(quad_pts)

    if flux_label is None:
        if tracing_model == "gc":
            quad_info = np.hstack((B, GradAbsB, signed_dist_vals))
        elif tracing_model == "fo":
            quad_info = np.hstack((B, signed_dist_vals))
    else:
        print(flux_label is None)
        print(flux_label)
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
