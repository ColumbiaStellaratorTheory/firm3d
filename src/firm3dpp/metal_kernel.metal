// Metal compute kernels for CATAPULT guiding-center tracing on Apple GPUs.
//
// This is a single-precision port of the Boozer-coordinate (equilibrium and
// shear-Alfven-wave) and vacuum Cartesian kernels in cuda_kernel.cu (the
// kernels named *_boozer serve all of them).
// The numerics (tricubic Lagrange interpolation, adaptive
// Dormand-Prince 5 stepping, stellarator-symmetry handling) follow the CUDA
// implementation line for line; differences are structural:
//
//  - A CUDA block of 32 threads / 8 particles is one Metal threadgroup, which
//    on Apple GPUs is exactly one 32-lane SIMD-group, so warp shuffles and
//    ballots map onto simd_shuffle_down / simd_ballot.
//  - macOS bounds how long a command buffer may run, so the persistent CUDA
//    trace loop becomes a bounded loop (params.max_steps per dispatch) with
//    the particle state held in device buffers between dispatches. Particles
//    keep a fixed threadgroup slot instead of workstealing, which also keeps
//    each particle's first-same-as-last derivative slot valid across
//    dispatches.
//  - CUDA __constant__ symbols become the TraceParams argument buffer, and
//    the vacuum/finite-beta RHS choice is a uniform runtime switch
//    (params.rhs_id) instead of a template parameter.
//
// Only float arithmetic is used: Apple GPUs have no FP64. The host refuses
// double-precision calls with an informative error.

#include <metal_stdlib>

using namespace metal;

constant int THREADS_PER_BLOCK = 32;
constant int PARTICLES_PER_BLOCK = 8;

// rhs_id values; must match RhsId in metal_wrapper.mm
constant int RHS_BOOZER_VACUUM = 0; // 6 interpolants
constant int RHS_BOOZER = 1;        // 12 interpolants
// 7 interpolants: B and grad|B| in cylindrical components, then the signed
// distance to the boundary (positive inside)
constant int RHS_CARTESIAN_VACUUM = 2;
// shear Alfven waves on a vacuum and on a no-K equilibrium; both read the 10
// interpolants modB, dmodB/ds, dmodB/dtheta, dmodB/dzeta, G, dG/ds, I, dI/ds,
// iota, diota/ds
constant int RHS_BOOZER_VACUUM_SAW = 3;
constant int RHS_BOOZER_NOK_SAW = 4;
constant int MAX_INTERPOLANTS = 12;
// the guiding-center state is (x1, x2, zeta, vpar) in Boozer coordinates,
// (x, y, z, vpar) in Cartesian ones
constant int N_DERIV_OUTPUTS = 4;

// Must match the struct of the same name in metal_wrapper.mm (all 4-byte members).
struct TraceParams {
    float grid_ranges[12]; // per coordinate: start, end, n_pts, 1/grid_size
    float mass;
    float charge;
    float atol;
    float rtol;
    float v_total;
    float psi0;
    float inv_psi0_charge;
    int n_x2;   // interpolation cells in x2
    int n_x3;   // interpolation cells in x3
    int nparticles;
    int rhs_id;
    int max_steps;       // DP5 steps per dispatch in the trace kernel
    int rescale_abstol;  // bool: rescale atol for the vpar component
    // shear Alfven waves (SAW rhs_ids only)
    float inv_psi0;       // 1/psi0, computed in double on the host as in CUDA
    float saw_srange[4];  // radial grid of the wave profiles: start, end, n_pts, spacing
    float saw_omega;      // the waves' angular frequency [rad/s]
    int saw_nharmonics;
};

// position weights for Dormand-Prince 5 timesteps
constant float dp5_wgts[7][7] = {
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {1.0/5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {3.0/40.0, 9.0/40.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {44.0/45.0, -56.0/15.0, 32.0/9.0, 0.0, 0.0, 0.0, 0.0},
    {19372.0/6561.0, -25360.0/2187.0, 64448.0/6561.0, -212.0/729.0, 0.0, 0.0, 0.0},
    {9017.0/3168.0, -355.0/33.0, 46732.0/5247.0, 49.0/176.0, -5103.0/18656.0, 0.0, 0.0},
    {35.0/384.0, 0.0, 500.0/1113.0, 125.0/192.0, -2187.0/6784.0, 11.0/84.0, 0.0}
};
constant float dp5_t_wgts[7] = {
    0.0, 1.0/5.0, 3.0/10.0, 4.0/5.0, 8.0/9.0, 1.0, 1.0
};
// error estimation weights for Dormand-Prince 5 timesteps
constant float bhat_wgts[7] = {
    71.0/57600.0, 0.0, -71.0/16695.0, 71.0/1920.0,
    -17253.0/339200.0, 22.0/525.0, -1.0/40.0
};

inline bool is_saw(int rhs_id) {
    return rhs_id == RHS_BOOZER_VACUUM_SAW || rhs_id == RHS_BOOZER_NOK_SAW;
}

inline int n_interpolants(int rhs_id) {
    if (rhs_id == RHS_BOOZER_VACUUM) {
        return 6;
    }
    if (is_saw(rhs_id)) {
        return 10;
    }
    return rhs_id == RHS_CARTESIAN_VACUUM ? 7 : 12;
}

// Flux functions among a Boozer table's interpolants: G and iota (vacuum);
// G, dG/ds, I, dI/ds and iota (general); those and diota/ds (SAW). They
// always occupy slots 4 .. 4 + n_flux_functions - 1, after |B| and its three
// derivatives. A flux function takes the same value at every theta and zeta,
// so its tricubic interpolant equals the cubic in s alone through the values
// of the cell at theta = zeta = 0; interpolate reads them there, which keeps
// the cache footprint to the other interpolants plus one cell per s. The
// wrapper checks the table before every launch (check_flux_functions).
inline int n_flux_functions(int rhs_id) {
    if (rhs_id == RHS_BOOZER_VACUUM) {
        return 2;
    }
    if (is_saw(rhs_id)) {
        return 6;
    }
    return rhs_id == RHS_BOOZER ? 5 : 0;
}

// Table slot of the zz-th interpolant that varies over the flux surface.
inline int surface_slot(int rhs_id, int zz) {
    return zz < 4 ? zz : zz + n_flux_functions(rhs_id);
}

// Number of threads in this SIMD-group (== threadgroup) for which pred holds;
// the Metal equivalent of CUDA __syncthreads_count for a 32-thread block.
inline uint tg_count(bool pred) {
    simd_vote v = simd_ballot(pred);
    return popcount((simd_vote::vote_t)v & 0xFFFFFFFFul);
}

// Tricubic interpolation of the n table components at each particle's
// precomputed cell and shape-function values; a port of
// cuda_kernel.cu::interpolate. Eight threads cooperate per particle and
// reduce with SIMD shuffles. Flux functions are interpolated in s alone
// (see n_flux_functions).
inline void interpolate(int n,
                        threadgroup float* out,
                        device const float* data,
                        threadgroup const int* cell_index_start,
                        threadgroup const float* shape_fun_vals,
                        threadgroup const bool* is_valid,
                        constant TraceParams& P,
                        uint tid) {
    const int n_flux = n_flux_functions(P.rhs_id);
    const int n_surface = n - n_flux;
    for (int p = tid / 8; p < PARTICLES_PER_BLOCK; p += THREADS_PER_BLOCK / 8) {
        const int i = cell_index_start[3*p];
        const int j = cell_index_start[3*p + 1];
        const int k = cell_index_start[3*p + 2];

        // constant third dimension index for the thread
        const int kk = tid % 4;
        // second dimension index for the thread, 0 -> 2 and 1 -> 3
        const int jj = (tid / 4) % 2;

        const int base_offset = 64*n*(i*P.n_x2*P.n_x3 + j*P.n_x3 + k) + 4*jj + kk;

        const float shape_jk1 = shape_fun_vals[(8 + kk)*PARTICLES_PER_BLOCK + p]
                              * shape_fun_vals[(4 + jj)*PARTICLES_PER_BLOCK + p];
        const float shape_jk2 = shape_fun_vals[(8 + kk)*PARTICLES_PER_BLOCK + p]
                              * shape_fun_vals[(4 + jj + 2)*PARTICLES_PER_BLOCK + p];

        const bool p_valid = is_valid[p];

        for (int z = 0; z < n_surface; ++z) {
            const int zz = surface_slot(P.rhs_id, z);
            float local_val = 0.0f;
            if (p_valid) {
                for (int ii = 0; ii < 4; ++ii) {
                    int base = base_offset + 16*ii;
                    const float shape_i = shape_fun_vals[ii*PARTICLES_PER_BLOCK + p];
                    local_val += shape_i * (shape_jk1 * data[base + 64*zz] +
                                            shape_jk2 * data[base + 8 + 64*zz]);
                }
            }
            // reduction across the 8 threads of this particle
            for (int offset = 4; offset > 0; offset /= 2) {
                local_val += simd_shuffle_down(local_val, offset);
            }
            if (tid % 8 == 0 && p_valid) {
                out[PARTICLES_PER_BLOCK*zz + p] = local_val;
            }
        }
    }

    // flux functions: one thread per (particle, function), the cubic in s
    // through nodes (ii, 0, 0) of cell (i, 0, 0)
    for (int task = tid; task < PARTICLES_PER_BLOCK*n_flux; task += THREADS_PER_BLOCK) {
        const int p = task % PARTICLES_PER_BLOCK;
        const int zz = 4 + task / PARTICLES_PER_BLOCK;
        if (!is_valid[p]) {
            continue;
        }
        const int i = cell_index_start[3*p];
        const int base = 64*n*(i*P.n_x2*P.n_x3) + 64*zz;
        float val = 0.0f;
        for (int ii = 0; ii < 4; ++ii) {
            val += shape_fun_vals[ii*PARTICLES_PER_BLOCK + p] * data[base + 16*ii];
        }
        out[PARTICLES_PER_BLOCK*zz + p] = val;
    }
}

// Guiding-center RHS in a vacuum Boozer field; pointers are pre-offset by the
// particle index, as in cuda_kernel.cu::rhs_GC_BoozerVacuum.
inline void rhs_boozer_vacuum(int deriv_id,
                              device float* derivs,
                              threadgroup const float* x_temp,
                              threadgroup const float* block_interpolants,
                              threadgroup const bool* symmetry_exploited,
                              threadgroup const float* mu,
                              constant TraceParams& P) {
    float x1 = x_temp[1*PARTICLES_PER_BLOCK];
    float x2 = x_temp[2*PARTICLES_PER_BLOCK];

    float inv_s = 1.0f / sqrt(x1*x1 + x2*x2);
    float v_par = x_temp[4*PARTICLES_PER_BLOCK];

    float modB = block_interpolants[0*PARTICLES_PER_BLOCK];
    float dmodBds = block_interpolants[1*PARTICLES_PER_BLOCK];
    float dmodBdtheta = block_interpolants[2*PARTICLES_PER_BLOCK];
    float dmodBdzeta = block_interpolants[3*PARTICLES_PER_BLOCK];
    float G = block_interpolants[4*PARTICLES_PER_BLOCK];
    float iota = block_interpolants[5*PARTICLES_PER_BLOCK];
    float mu_val = mu[0];

    float modB_inv_G = modB / G;

    float sign = symmetry_exploited[0] ? -1.0f : 1.0f;
    dmodBdtheta *= sign;
    dmodBdzeta *= sign;

    float fak1 = P.mass*v_par*v_par/modB + P.mass*mu_val;
    float sdot = -dmodBdtheta*(fak1 * P.inv_psi0_charge);
    float tdot = dmodBds*(fak1 * P.inv_psi0_charge) + iota*(v_par*modB_inv_G);

    derivs[(4*deriv_id + 0)*PARTICLES_PER_BLOCK] = sdot*x1*inv_s - x2*tdot;
    derivs[(4*deriv_id + 1)*PARTICLES_PER_BLOCK] = sdot*x2*inv_s + x1*tdot;
    derivs[(4*deriv_id + 2)*PARTICLES_PER_BLOCK] = v_par*modB_inv_G;
    derivs[(4*deriv_id + 3)*PARTICLES_PER_BLOCK] = -(iota*dmodBdtheta + dmodBdzeta)*mu_val*modB_inv_G;
}

// General guiding-center RHS (K != 0); a port of cuda_kernel.cu::rhs_GC_Boozer.
inline void rhs_boozer_general(int deriv_id,
                               device float* derivs,
                               threadgroup const float* x_temp,
                               threadgroup const float* block_interpolants,
                               threadgroup const bool* symmetry_exploited,
                               threadgroup const float* mu,
                               constant TraceParams& P) {
    float x1 = x_temp[1*PARTICLES_PER_BLOCK];
    float x2 = x_temp[2*PARTICLES_PER_BLOCK];

    float s = sqrt(x1*x1 + x2*x2);
    float theta = atan2(x2, x1);
    float v_par = x_temp[4*PARTICLES_PER_BLOCK];

    float modB = block_interpolants[0*PARTICLES_PER_BLOCK];
    float dmodBdpsi = block_interpolants[1*PARTICLES_PER_BLOCK] / P.psi0;
    float dmodBdtheta = block_interpolants[2*PARTICLES_PER_BLOCK];
    float dmodBdzeta = block_interpolants[3*PARTICLES_PER_BLOCK];
    float G = block_interpolants[4*PARTICLES_PER_BLOCK];
    float dGdpsi = block_interpolants[5*PARTICLES_PER_BLOCK] / P.psi0;
    float I = block_interpolants[6*PARTICLES_PER_BLOCK];
    float dIdpsi = block_interpolants[7*PARTICLES_PER_BLOCK] / P.psi0;
    float iota = block_interpolants[8*PARTICLES_PER_BLOCK];
    float K = block_interpolants[9*PARTICLES_PER_BLOCK];
    float dKdtheta = block_interpolants[10*PARTICLES_PER_BLOCK];
    float dKdzeta = block_interpolants[11*PARTICLES_PER_BLOCK];

    float mu_val = mu[0];

    if (symmetry_exploited[0]) {
        dmodBdtheta *= -1.0f;
        dmodBdzeta *= -1.0f;
        K *= -1.0f;
    }

    // General guiding center equations (mode='gc'); see rhs_GC_Boozer.
    float C = -P.mass * v_par * dKdzeta / modB - P.charge * iota + P.mass * v_par * dGdpsi / modB;
    float F = -P.mass * v_par * dKdtheta / modB + P.charge + P.mass * v_par * dIdpsi / modB;
    float D = (F * G - C * I) / iota;

    float fak1 = P.mass * v_par * v_par / modB + P.mass * mu_val;

    float sdot = (I * dmodBdzeta - G * dmodBdtheta) * fak1 / (iota * D * P.psi0);
    float tdot = ((G * dmodBdpsi - K * dmodBdzeta) * fak1 - C * v_par * modB) / (iota * D);
    float zetadot = (F * v_par * modB - (dmodBdpsi * I - dmodBdtheta * K) * fak1) / (iota * D);
    float vpardot = (C * dmodBdtheta - F * dmodBdzeta) * mu_val * modB / (iota * D);

    derivs[(4*deriv_id + 0)*PARTICLES_PER_BLOCK] = sdot*cos(theta) - s*sin(theta)*tdot;
    derivs[(4*deriv_id + 1)*PARTICLES_PER_BLOCK] = sdot*sin(theta) + s*cos(theta)*tdot;
    derivs[(4*deriv_id + 2)*PARTICLES_PER_BLOCK] = zetadot;
    derivs[(4*deriv_id + 3)*PARTICLES_PER_BLOCK] = vpardot;
}

// Guiding-center RHS in a vacuum field tabulated in cylindrical components,
// for the state (x, y, z, vpar); a port of cuda_kernel.cu::rhs_GC_CartesianVacuum.
inline void rhs_cartesian_vacuum(int deriv_id,
                                 device float* derivs,
                                 threadgroup const float* x_temp,
                                 threadgroup const float* block_interpolants,
                                 threadgroup const bool* symmetry_exploited,
                                 threadgroup const float* mu,
                                 constant TraceParams& P) {
    float x = x_temp[1*PARTICLES_PER_BLOCK];
    float y = x_temp[2*PARTICLES_PER_BLOCK];
    float v_par = x_temp[4*PARTICLES_PER_BLOCK];

    float B_r = block_interpolants[0*PARTICLES_PER_BLOCK];
    float B_phi = block_interpolants[1*PARTICLES_PER_BLOCK];
    float B_z = block_interpolants[2*PARTICLES_PER_BLOCK];
    float GradAbsB_r = block_interpolants[3*PARTICLES_PER_BLOCK];
    float GradAbsB_phi = block_interpolants[4*PARTICLES_PER_BLOCK];
    float GradAbsB_z = block_interpolants[5*PARTICLES_PER_BLOCK];

    // stellarator symmetry: B_r and the (phi, z) derivatives of |B| are odd
    float sign = symmetry_exploited[0] ? -1.0f : 1.0f;
    B_r *= sign;
    GradAbsB_phi *= sign;
    GradAbsB_z *= sign;

    float inv_r = 1.0f / sqrt(x*x + y*y);
    float cos_phi = x*inv_r;
    float sin_phi = y*inv_r;
    float B_x = cos_phi*B_r - sin_phi*B_phi;
    float B_y = sin_phi*B_r + cos_phi*B_phi;
    float GradAbsB_x = cos_phi*GradAbsB_r - sin_phi*GradAbsB_phi;
    float GradAbsB_y = sin_phi*GradAbsB_r + cos_phi*GradAbsB_phi;

    float AbsB = sqrt(B_x*B_x + B_y*B_y + B_z*B_z);
    float half_v_perp2 = mu[0]*AbsB;
    float fak1 = v_par/AbsB;
    float fak2 = (P.mass/(P.charge*pow(AbsB, 3.0f)))*(half_v_perp2 + v_par*v_par);

    derivs[(4*deriv_id + 0)*PARTICLES_PER_BLOCK] =
        fak1*B_x + fak2*(B_y*GradAbsB_z - B_z*GradAbsB_y);
    derivs[(4*deriv_id + 1)*PARTICLES_PER_BLOCK] =
        fak1*B_y + fak2*(B_z*GradAbsB_x - B_x*GradAbsB_z);
    derivs[(4*deriv_id + 2)*PARTICLES_PER_BLOCK] =
        fak1*B_z + fak2*(B_x*GradAbsB_y - B_y*GradAbsB_x);
    derivs[(4*deriv_id + 3)*PARTICLES_PER_BLOCK] =
        -mu[0]*(B_x*GradAbsB_x + B_y*GradAbsB_y + B_z*GradAbsB_z)/AbsB;
}

// The wave data buffer of the SAW kernels: the harmonics' poloidal mode
// numbers m, then their toroidal mode numbers n (both exact small integers
// stored as float), then the radial profiles phihat, row-major (n_pts rows
// of saw_nharmonics), as cuda_kernel.cu's saw_m, saw_n and saw_phihats.
inline int saw_m(device const float* saw, int i) { return (int)saw[i]; }
inline int saw_n(device const float* saw, int i, int nh) { return (int)saw[nh + i]; }
inline float saw_phihat(device const float* saw, int offset, int i, int nh) {
    return saw[2*nh + offset + i];
}

// The radial bracket of s in the wave profiles' uniform grid, as upstream's
// saw_radial_stencil (PR #105) computes it to match the CPU's Phihat: linear
// between knots, both endpoints included; below the grid's start or above
// its end the profiles hold their end value with zero slope (offset ==
// offset_next). False only for a degenerate grid, which carries no wave.
// CUDA brackets in double; Apple GPUs have none, so this is float.
inline bool saw_radial_stencil(float s, constant TraceParams& P,
                               thread int& offset, thread int& offset_next,
                               thread float& s_diff, thread float& interval) {
    const float s_min = P.saw_srange[0];
    const float s_max = P.saw_srange[1];
    const int ns = (int)P.saw_srange[2];
    const float ds = P.saw_srange[3];
    const int nh = P.saw_nharmonics;
    offset = 0;
    offset_next = 0;
    s_diff = 0.0f;
    interval = 0.0f;
    if (!isfinite(s) || ns < 2 || !(ds > 0.0f)) {
        return false;
    }
    if (s < s_min) {
        return true;
    }
    if (s > s_max) {
        offset = (ns - 1)*nh;
        offset_next = offset;
        return true;
    }
    // interior, both endpoints included: align against the knots themselves
    // so that a point on a knot selects the interval it starts
    const float s_index = (s - s_min) / ds;
    int i = (s_index >= (float)(ns - 2)) ? (ns - 2) : max(0, (int)s_index);
    if (i < ns - 2 && s >= s_min + (float)(i + 1)*ds) {
        ++i;
    } else if (i > 0 && s < s_min + (float)i*ds) {
        --i;
    }
    const float s_left = s_min + (float)i*ds;
    const float s_right = (i + 1 == ns - 1) ? s_max : s_min + (float)(i + 1)*ds;
    offset = i*nh;
    offset_next = (i + 1)*nh;
    s_diff = s - s_left;
    interval = s_right - s_left;
    return true;
}

// The radial slope of harmonic i's profile in its bracket (zero outside the grid).
inline float saw_slope(float left, float right, int offset, int offset_next,
                       float interval) {
    return (offset == offset_next || !(interval > 0.0f)) ? 0.0f
                                                         : (right - left) / interval;
}

// Guiding-center RHS in a vacuum Boozer field with shear Alfven waves; a port
// of cuda_kernel.cu::rhs_GC_BoozerVacuumSAW. Called by all 32 threads: four
// per particle share its harmonics and reduce with SIMD shuffles, as in CUDA.
// Pointers are the block's, not offset by particle.
inline void rhs_boozer_vacuum_saw(int deriv_id,
                                  device float* derivs,
                                  threadgroup const float* x_temp,
                                  threadgroup const float* block_interpolants,
                                  threadgroup const bool* symmetry_exploited,
                                  threadgroup const float* mu,
                                  threadgroup const bool* is_valid,
                                  device const float* saw,
                                  constant TraceParams& P,
                                  uint tid) {
    const int lane = tid % 4;
    const int nh = P.saw_nharmonics;

    for (int p = tid / 4; p < PARTICLES_PER_BLOCK; p += THREADS_PER_BLOCK / 4) {
        const bool valid = is_valid[p];
        float time = x_temp[p];
        float x1 = x_temp[1*PARTICLES_PER_BLOCK + p];
        float x2 = x_temp[2*PARTICLES_PER_BLOCK + p];

        float s = sqrt(x1*x1 + x2*x2);
        float inv_s = 1.0f / s;
        float cos_theta = x1*inv_s;
        float sin_theta = x2*inv_s;
        float theta = atan2(x2, x1);

        float zeta = x_temp[3*PARTICLES_PER_BLOCK + p];
        float v_par = x_temp[4*PARTICLES_PER_BLOCK + p];

        float modB = block_interpolants[0*PARTICLES_PER_BLOCK + p];
        float dmodBdpsi = block_interpolants[1*PARTICLES_PER_BLOCK + p] * P.inv_psi0;
        float dmodBdtheta = block_interpolants[2*PARTICLES_PER_BLOCK + p];
        float dmodBdzeta = block_interpolants[3*PARTICLES_PER_BLOCK + p];
        float G = block_interpolants[4*PARTICLES_PER_BLOCK + p];
        float iota = block_interpolants[8*PARTICLES_PER_BLOCK + p];
        float diotadpsi = block_interpolants[9*PARTICLES_PER_BLOCK + p] * P.inv_psi0;
        float mu_val = mu[p];

        float sign = symmetry_exploited[p] ? -1.0f : 1.0f;
        dmodBdtheta *= sign;
        dmodBdzeta *= sign;

        float dphidpsi = 0.0f;
        float dphidtheta = 0.0f;
        float dphidzeta = 0.0f;
        float dalphadpsi_G = 0.0f;
        float dalphadtheta_G = 0.0f;
        float alphadot_G = 0.0f;

        int offset, offset_next;
        float s_diff, interval;
        if (valid && saw_radial_stencil(s, P, offset, offset_next, s_diff, interval)) {
            for (int i = lane; i < nh; i += 4) {
                float left_phihat = saw_phihat(saw, offset, i, nh);
                float right_phihat = saw_phihat(saw, offset_next, i, nh);
                float s_slope = saw_slope(left_phihat, right_phihat, offset, offset_next,
                                          interval);
                int m = saw_m(saw, i);
                int n = saw_n(saw, i, nh);

                float iota_mn = iota*m - n;
                float dalpha_fac_dpsi = diotadpsi*m;

                float pt_cos;
                float pt_sin = sincos(m*theta - n*zeta + P.saw_omega*time, pt_cos);

                float phihat_i = left_phihat + s_slope*s_diff;
                float phi_i = phihat_i*pt_sin;
                float dphidpsi_i = s_slope*pt_sin*P.inv_psi0;
                float dphidtheta_i = phihat_i*pt_cos*m;
                float dphidzeta_i = -phihat_i*pt_cos*n;

                float alphadot_i = -phihat_i*pt_cos*iota_mn;
                float dalphadpsi_i = -dphidpsi_i*iota_mn - phi_i*dalpha_fac_dpsi;
                float dalphadtheta_i = -dphidtheta_i*iota_mn;

                dphidpsi += dphidpsi_i;
                dphidtheta += dphidtheta_i;
                dphidzeta += dphidzeta_i;
                alphadot_G += alphadot_i;
                dalphadpsi_G += dalphadpsi_i;
                dalphadtheta_G += dalphadtheta_i;
            }
        }
        float inv_omega = 1.0f / P.saw_omega;
        dalphadtheta_G *= inv_omega;
        dalphadpsi_G *= inv_omega;

        // reduce across the 4 threads of the particle (every lane takes part)
        for (ushort offset_r = 2; offset_r > 0; offset_r /= 2) {
            dphidpsi += simd_shuffle_down(dphidpsi, offset_r);
            dphidtheta += simd_shuffle_down(dphidtheta, offset_r);
            dphidzeta += simd_shuffle_down(dphidzeta, offset_r);
            alphadot_G += simd_shuffle_down(alphadot_G, offset_r);
            dalphadpsi_G += simd_shuffle_down(dalphadpsi_G, offset_r);
            dalphadtheta_G += simd_shuffle_down(dalphadtheta_G, offset_r);
        }

        if (lane == 0 && valid) {
            float vpar_over_modB = v_par / modB;
            float vpar_modB_over_G = v_par*modB / G;
            float fak1_over_q = P.mass*(v_par*vpar_over_modB + mu_val) / P.charge;

            float iota_minus_dalphadpsi_G = iota - dalphadpsi_G;

            float sdot = (-dmodBdtheta*fak1_over_q + dalphadtheta_G*vpar_modB_over_G
                          - dphidtheta) * P.inv_psi0;
            float tdot = dmodBdpsi*fak1_over_q + iota_minus_dalphadpsi_G*vpar_modB_over_G
                       + dphidpsi;

            derivs[(4*deriv_id + 0)*PARTICLES_PER_BLOCK + p] = sdot*cos_theta - x2*tdot;
            derivs[(4*deriv_id + 1)*PARTICLES_PER_BLOCK + p] = sdot*sin_theta + x1*tdot;
            derivs[(4*deriv_id + 2)*PARTICLES_PER_BLOCK + p] = vpar_modB_over_G;
            derivs[(4*deriv_id + 3)*PARTICLES_PER_BLOCK + p] =
                -modB/(G*P.mass) * (P.mass*mu_val*(dmodBdzeta + dalphadtheta_G*dmodBdpsi
                                                   + dmodBdtheta*iota_minus_dalphadpsi_G)
                                    + P.charge*(alphadot_G + dalphadtheta_G*dphidpsi
                                                + iota_minus_dalphadpsi_G*dphidtheta
                                                + dphidzeta))
                + vpar_over_modB*(dmodBdtheta*dphidpsi - dmodBdpsi*dphidtheta);
        }
    }
}

// Guiding-center RHS in a no-K Boozer field with shear Alfven waves; a port of
// cuda_kernel.cu::rhs_GC_BoozerNoKSAW, threaded as rhs_boozer_vacuum_saw.
inline void rhs_boozer_nok_saw(int deriv_id,
                               device float* derivs,
                               threadgroup const float* x_temp,
                               threadgroup const float* block_interpolants,
                               threadgroup const bool* symmetry_exploited,
                               threadgroup const float* mu,
                               threadgroup const bool* is_valid,
                               device const float* saw,
                               constant TraceParams& P,
                               uint tid) {
    const int lane = tid % 4;
    const int nh = P.saw_nharmonics;

    for (int p = tid / 4; p < PARTICLES_PER_BLOCK; p += THREADS_PER_BLOCK / 4) {
        const bool valid = is_valid[p];
        float time = x_temp[p];
        float x1 = x_temp[1*PARTICLES_PER_BLOCK + p];
        float x2 = x_temp[2*PARTICLES_PER_BLOCK + p];

        float s = sqrt(x1*x1 + x2*x2);
        float inv_s = 1.0f / s;
        float theta = atan2(x2, x1);
        float cos_theta = x1*inv_s;
        float sin_theta = x2*inv_s;
        float zeta = x_temp[3*PARTICLES_PER_BLOCK + p];
        float v_par = x_temp[4*PARTICLES_PER_BLOCK + p];

        float modB = block_interpolants[0*PARTICLES_PER_BLOCK + p];
        float dmodBdpsi = block_interpolants[1*PARTICLES_PER_BLOCK + p] * P.inv_psi0;
        float dmodBdtheta = block_interpolants[2*PARTICLES_PER_BLOCK + p];
        float dmodBdzeta = block_interpolants[3*PARTICLES_PER_BLOCK + p];
        float G = block_interpolants[4*PARTICLES_PER_BLOCK + p];
        float dGdpsi = block_interpolants[5*PARTICLES_PER_BLOCK + p] * P.inv_psi0;
        float I = block_interpolants[6*PARTICLES_PER_BLOCK + p];
        float dIdpsi = block_interpolants[7*PARTICLES_PER_BLOCK + p] * P.inv_psi0;
        float iota = block_interpolants[8*PARTICLES_PER_BLOCK + p];
        float diotadpsi = block_interpolants[9*PARTICLES_PER_BLOCK + p] * P.inv_psi0;
        float mu_val = mu[p];

        float sign = symmetry_exploited[p] ? -1.0f : 1.0f;
        dmodBdtheta *= sign;
        dmodBdzeta *= sign;

        float dphidpsi = 0.0f;
        float dphidtheta = 0.0f;
        float dphidzeta = 0.0f;
        float alpha = 0.0f;
        float dalphadpsi = 0.0f;
        float dalphadtheta = 0.0f;
        float dalphadzeta = 0.0f;
        float alphadot = 0.0f;

        float G_iotaI = G + iota*I;
        float inv_G_iotaI = 1.0f / G_iotaI;
        float dG_iotaI_dpsi = dGdpsi + diotadpsi*I + iota*dIdpsi;
        float inv_omega = 1.0f / P.saw_omega;
        float inv_GiotaI_saw_omega = inv_G_iotaI*inv_omega;

        int offset, offset_next;
        float s_diff, interval;
        if (valid && saw_radial_stencil(s, P, offset, offset_next, s_diff, interval)) {
            for (int i = lane; i < nh; i += 4) {
                float left_phihat = saw_phihat(saw, offset, i, nh);
                float right_phihat = saw_phihat(saw, offset_next, i, nh);
                float s_slope = saw_slope(left_phihat, right_phihat, offset, offset_next,
                                          interval);
                int m = saw_m(saw, i);
                int n = saw_n(saw, i, nh);

                float iota_mn = iota*m - n;
                float alpha_fac = iota_mn*inv_GiotaI_saw_omega;
                float dalpha_fac_dpsi = diotadpsi*m*inv_GiotaI_saw_omega
                                      - alpha_fac*inv_G_iotaI*dG_iotaI_dpsi;

                float pt_cos;
                float pt_sin = sincos(m*theta - n*zeta + P.saw_omega*time, pt_cos);

                float phihat_i = left_phihat + s_slope*s_diff;
                float phihat_sin = phihat_i*pt_sin;
                float phihat_cos = phihat_i*pt_cos;

                float dphidpsi_i = s_slope*pt_sin*P.inv_psi0;
                float dphidtheta_i = phihat_cos*m;
                float dphidzeta_i = -phihat_cos*n;

                float alpha_i = -phihat_sin*alpha_fac;
                float alphadot_i = -phihat_cos*iota_mn;
                float dalphadpsi_i = -dphidpsi_i*alpha_fac - phihat_sin*dalpha_fac_dpsi;
                float dalphadtheta_i = -dphidtheta_i*alpha_fac;
                float dalphadzeta_i = -dphidzeta_i*alpha_fac;

                dphidpsi += dphidpsi_i;
                dphidtheta += dphidtheta_i;
                dphidzeta += dphidzeta_i;
                alpha += alpha_i;
                alphadot += alphadot_i;
                dalphadpsi += dalphadpsi_i;
                dalphadtheta += dalphadtheta_i;
                dalphadzeta += dalphadzeta_i;
            }
            alphadot *= inv_G_iotaI;
        }

        // reduce across the 4 threads of the particle (every lane takes part)
        for (ushort offset_r = 2; offset_r > 0; offset_r /= 2) {
            dphidpsi += simd_shuffle_down(dphidpsi, offset_r);
            dphidtheta += simd_shuffle_down(dphidtheta, offset_r);
            dphidzeta += simd_shuffle_down(dphidzeta, offset_r);
            alpha += simd_shuffle_down(alpha, offset_r);
            alphadot += simd_shuffle_down(alphadot, offset_r);
            dalphadpsi += simd_shuffle_down(dalphadpsi, offset_r);
            dalphadtheta += simd_shuffle_down(dalphadtheta, offset_r);
            dalphadzeta += simd_shuffle_down(dalphadzeta, offset_r);
        }

        if (lane == 0 && valid) {
            float vpar_over_modB = v_par / modB;
            float fak1 = P.mass*(v_par*vpar_over_modB + mu_val);
            float iota_minus_alpha_dGdpsi = iota - alpha*dGdpsi;
            float alpha_dIdpsi = alpha*dIdpsi;

            float denom = 1.0f / (P.charge*(G + I*iota_minus_alpha_dGdpsi + alpha*G*dIdpsi)
                                  + P.mass*vpar_over_modB*(-dGdpsi*I + G*dIdpsi));

            float sdot = (-G*dphidtheta*P.charge + I*dphidzeta*P.charge
                          + modB*P.charge*v_par*(dalphadtheta*G - dalphadzeta*I)
                          + (-dmodBdtheta*G + dmodBdzeta*I)*fak1) * P.inv_psi0*denom;
            float tdot = (G*P.charge*dphidpsi
                          + modB*P.charge*v_par*(-dalphadpsi*G + iota_minus_alpha_dGdpsi)
                          - dGdpsi*P.mass*v_par*v_par + dmodBdpsi*G*fak1) * denom;

            derivs[(4*deriv_id + 0)*PARTICLES_PER_BLOCK + p] = sdot*cos_theta - x2*tdot;
            derivs[(4*deriv_id + 1)*PARTICLES_PER_BLOCK + p] = sdot*sin_theta + x1*tdot;

            float one_dalphadpsiI_alphadIdpsi = 1.0f + dalphadpsi*I + alpha_dIdpsi;
            derivs[(4*deriv_id + 2)*PARTICLES_PER_BLOCK + p] =
                (-I*(dmodBdpsi*P.mass*mu_val + dphidpsi*P.charge)
                 + modB*P.charge*v_par*one_dalphadpsiI_alphadIdpsi
                 + P.mass*v_par*vpar_over_modB*(modB*dIdpsi - dmodBdpsi*I)) * denom;
            derivs[(4*deriv_id + 3)*PARTICLES_PER_BLOCK + p] =
                (modB*P.charge/P.mass * (-P.mass*mu_val*(dmodBdzeta*one_dalphadpsiI_alphadIdpsi
                                         + dmodBdpsi*(dalphadtheta*G - dalphadzeta*I)
                                         + dmodBdtheta*(iota_minus_alpha_dGdpsi - dalphadpsi*G))
                                        - P.charge*(alphadot*(G + I*iota_minus_alpha_dGdpsi
                                                              + G*alpha_dIdpsi)
                                                    + (dalphadtheta*G - dalphadzeta*I)*dphidpsi
                                                    + (iota_minus_alpha_dGdpsi - dalphadpsi*G)*dphidtheta
                                                    + one_dalphadpsiI_alphadIdpsi*dphidzeta))
                 + P.charge*vpar_over_modB*((dmodBdtheta*G - dmodBdzeta*I)*dphidpsi
                                            + dmodBdpsi*(I*dphidzeta - G*dphidtheta))
                 + v_par*(P.mass*mu_val*(dmodBdtheta*dGdpsi - dmodBdzeta*dIdpsi)
                          + P.charge*(alphadot*(dGdpsi*I - G*dIdpsi) + dGdpsi*dphidtheta
                                      - dIdpsi*dphidzeta))) * denom;
        }
    }
}

// Interpolate the field at the precomputed cells and evaluate the RHS; a port
// of cuda_kernel.cu::calc_derivs with block_interpolants hoisted to the kernel.
inline void calc_derivs(int deriv_id,
                        device float* derivs,
                        device const float* quadpts_arr,
                        threadgroup const float* x_temp,
                        threadgroup const bool* symmetry_exploited,
                        threadgroup const int* cell_index_start,
                        threadgroup const float* shape_fun_vals,
                        threadgroup const float* mu,
                        threadgroup const bool* is_valid,
                        threadgroup float* block_interpolants,
                        device const float* saw,
                        constant TraceParams& P,
                        uint tid) {
    int n = n_interpolants(P.rhs_id);
    interpolate(n, block_interpolants, quadpts_arr, cell_index_start, shape_fun_vals,
                is_valid, P, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (P.rhs_id == RHS_BOOZER_VACUUM_SAW) { // uniform: every thread takes part
        rhs_boozer_vacuum_saw(deriv_id, derivs, x_temp, block_interpolants,
                              symmetry_exploited, mu, is_valid, saw, P, tid);
    } else if (P.rhs_id == RHS_BOOZER_NOK_SAW) {
        rhs_boozer_nok_saw(deriv_id, derivs, x_temp, block_interpolants,
                           symmetry_exploited, mu, is_valid, saw, P, tid);
    } else if (tid < (uint)PARTICLES_PER_BLOCK && is_valid[tid]) {
        if (P.rhs_id == RHS_BOOZER_VACUUM) {
            rhs_boozer_vacuum(deriv_id, derivs + tid, x_temp + tid,
                              block_interpolants + tid, symmetry_exploited + tid,
                              mu + tid, P);
        } else if (P.rhs_id == RHS_CARTESIAN_VACUUM) {
            rhs_cartesian_vacuum(deriv_id, derivs + tid, x_temp + tid,
                                 block_interpolants + tid, symmetry_exploited + tid,
                                 mu + tid, P);
        } else {
            rhs_boozer_general(deriv_id, derivs + tid, x_temp + tid,
                               block_interpolants + tid, symmetry_exploited + tid,
                               mu + tid, P);
        }
    }
}

// Map a particle position onto the interpolation grid, exploiting field
// periodicity and stellarator symmetry; port of map_to_grid_boozer.
inline void map_to_grid_boozer(threadgroup float* interp_pt,
                               threadgroup float* x_temp,
                               threadgroup bool* symmetry_exploited,
                               constant TraceParams& P,
                               uint tid) {
    float x1 = x_temp[1*PARTICLES_PER_BLOCK + tid];
    float x2 = x_temp[2*PARTICLES_PER_BLOCK + tid];
    float s = sqrt(x1*x1 + x2*x2);
    interp_pt[tid] = s;
    symmetry_exploited[tid] = x2 < 0.0f;

    // periodicity in the B-field with sin(theta) unchanged: atan2 in [-pi, pi]
    float t = atan2(fabs(x2), x1);
    interp_pt[PARTICLES_PER_BLOCK + tid] = t;

    float z = x_temp[3*PARTICLES_PER_BLOCK + tid]; // zeta
    float period = P.grid_ranges[9];
    z = fmod(z, period);
    z += period*(z < 0.0f);

    if (symmetry_exploited[tid]) {
        z = period - z;
    }
    interp_pt[2*PARTICLES_PER_BLOCK + tid] = z;
}

// Map a Cartesian position onto the cylindrical grid, exploiting field
// periodicity and stellarator symmetry; port of map_to_grid_cartesian.
inline void map_to_grid_cartesian(threadgroup float* interp_pt,
                                  threadgroup float* x_temp,
                                  threadgroup bool* symmetry_exploited,
                                  constant TraceParams& P,
                                  uint tid) {
    float x = x_temp[1*PARTICLES_PER_BLOCK + tid];
    float y = x_temp[2*PARTICLES_PER_BLOCK + tid];
    float z = x_temp[3*PARTICLES_PER_BLOCK + tid];

    float r = sqrt(x*x + y*y);
    float phi = atan2(y, x);

    // restrict phi to [0, 2pi / nfp]
    float period = P.grid_ranges[5];
    phi = fmod(phi, period);
    phi += period*(phi < 0.0f);

    // exploit stellarator symmetry: the grid covers z >= 0 only
    symmetry_exploited[tid] = z < 0.0f;
    if (symmetry_exploited[tid]) {
        z = -z;
        phi = 2.0f*M_PI_F - phi;
        phi = fmod(phi, period);
        phi += period*(phi < 0.0f);
    }

    interp_pt[tid] = r;
    interp_pt[PARTICLES_PER_BLOCK + tid] = phi;
    interp_pt[2*PARTICLES_PER_BLOCK + tid] = z;
}

// Build the DP5 stage state, map it to the grid, and precompute per-coordinate
// shape functions and cell indices; a port of cuda_kernel.cu::build_state with
// the interp_pt scratch hoisted to the kernel.
inline void build_state(int deriv_id,
                        threadgroup float* x_temp,
                        threadgroup bool* symmetry_exploited,
                        threadgroup int* cell_index_start,
                        threadgroup float* shape_fun_vals,
                        threadgroup const float* state,
                        device const float* derivs,
                        threadgroup const float* t,
                        threadgroup const float* dt,
                        threadgroup const bool* is_valid,
                        threadgroup float* interp_pt,
                        constant TraceParams& P,
                        uint tid) {
    if (tid < (uint)PARTICLES_PER_BLOCK && is_valid[tid]) {
        x_temp[tid] = t[tid] + dp5_t_wgts[deriv_id]*dt[tid];
    }

    for (uint idx = tid; idx < 4*PARTICLES_PER_BLOCK; idx += PARTICLES_PER_BLOCK) {
        int particle_id = idx % PARTICLES_PER_BLOCK;
        int state_var = idx / PARTICLES_PER_BLOCK;

        float val = state[state_var*PARTICLES_PER_BLOCK + particle_id];
        float dt_particle = dt[particle_id];
        for (int j = 0; j < deriv_id; ++j) {
            val += dt_particle * dp5_wgts[deriv_id][j]
                 * derivs[(N_DERIV_OUTPUTS*j + state_var)*PARTICLES_PER_BLOCK + particle_id];
        }
        x_temp[(state_var + 1)*PARTICLES_PER_BLOCK + particle_id] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < (uint)PARTICLES_PER_BLOCK && is_valid[tid]) {
        if (P.rhs_id == RHS_CARTESIAN_VACUUM) {
            map_to_grid_cartesian(interp_pt, x_temp, symmetry_exploited, P, tid);
        } else {
            map_to_grid_boozer(interp_pt, x_temp, symmetry_exploited, P, tid);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int particle_id = tid % PARTICLES_PER_BLOCK;
    if (tid < 3*PARTICLES_PER_BLOCK && is_valid[particle_id]) {
        int coord_id = tid / PARTICLES_PER_BLOCK;

        float value = interp_pt[tid];
        float inv_grid_size = P.grid_ranges[coord_id*4 + 3];
        float min_bound = P.grid_ranges[coord_id*4 + 0];

        float raw_offset = (value - min_bound) * inv_grid_size;
        int index = 3*((int)raw_offset / 3);
        index = min(index, (int)P.grid_ranges[coord_id*4 + 2] - 4);
        index = max(index, 0);

        float value_rel = raw_offset - (float)index;

        float x_minus_1 = value_rel - 1.0f;
        float x_minus_2 = value_rel - 2.0f;
        float x_minus_3 = value_rel - 3.0f;

        const float one_sixth = 1.0f/6.0f;
        const float one_half = 0.5f;

        float prod23 = x_minus_2 * x_minus_3;
        float prodx1 = value_rel * x_minus_1;
        int base_idx = (coord_id*4)*PARTICLES_PER_BLOCK + particle_id;

        shape_fun_vals[base_idx + 0] = -one_sixth * x_minus_1 * prod23;
        shape_fun_vals[base_idx + 1*PARTICLES_PER_BLOCK] = one_half * value_rel * prod23;
        shape_fun_vals[base_idx + 2*PARTICLES_PER_BLOCK] = -one_half * prodx1 * x_minus_3;
        shape_fun_vals[base_idx + 3*PARTICLES_PER_BLOCK] = one_sixth * prodx1 * x_minus_2;

        cell_index_start[3*particle_id + coord_id] = index/3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// One DP5 stage: build the stage state and evaluate the RHS there.
inline void dp5_one_step(int deriv_id,
                         threadgroup float* x_temp,
                         device float* derivs,
                         device const float* quadpts_arr,
                         threadgroup int* cell_index_start,
                         threadgroup float* shape_fun_vals,
                         threadgroup const float* t,
                         threadgroup const float* dt,
                         threadgroup bool* symmetry_exploited,
                         threadgroup const float* state,
                         threadgroup const float* mu,
                         threadgroup const bool* is_valid,
                         threadgroup float* interp_pt,
                         threadgroup float* block_interpolants,
                         device const float* saw,
                         constant TraceParams& P,
                         uint tid) {
    build_state(deriv_id, x_temp, symmetry_exploited, cell_index_start, shape_fun_vals,
                state, derivs, t, dt, is_valid, interp_pt, P, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    calc_derivs(deriv_id, derivs, quadpts_arr, x_temp, symmetry_exploited,
                cell_index_start, shape_fun_vals, mu, is_valid, block_interpolants, saw,
                P, tid);
    // derivs is device memory, written by one thread per particle and read by
    // the four threads of its state variables in the next stage and in
    // adjust_time; a threadgroup-only fence would not order it (CUDA's
    // __syncthreads orders global memory too)
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

// Maximum allowable timestep: at most a quarter revolution per step.
inline void max_stepsize_boozer(threadgroup float* dtmax,
                                threadgroup const float* interpolants,
                                constant TraceParams& P,
                                uint tid) {
    float modB = interpolants[PARTICLES_PER_BLOCK*0 + tid];
    float G = interpolants[PARTICLES_PER_BLOCK*4 + tid];
    // |G|: its sign is an equilibrium convention, but this bound is a time.
    // A negative dtmax seeds a negative dt in setup, and the step loop then
    // runs backwards and never reaches tmax.
    dtmax[tid] = (fabs(G) / modB)*0.5f*M_PI_F / P.v_total;
}

// The same bound for a Cartesian position: a quarter turn at its major radius.
inline void max_stepsize_cartesian(threadgroup float* dtmax,
                                   threadgroup const float* x_temp,
                                   constant TraceParams& P,
                                   uint tid) {
    float x = x_temp[1*PARTICLES_PER_BLOCK + tid];
    float y = x_temp[2*PARTICLES_PER_BLOCK + tid];
    float r = sqrt(x*x + y*y);
    dtmax[tid] = r*0.5f*M_PI_F / P.v_total;
}

// |B| from the cylindrical components at a Cartesian position, as
// cuda_kernel.cu::setup_particle computes it.
inline float modB_cartesian(threadgroup const float* interpolants,
                            threadgroup const float* x_temp,
                            uint tid) {
    float phi = atan2(x_temp[2*PARTICLES_PER_BLOCK + tid],
                      x_temp[1*PARTICLES_PER_BLOCK + tid]);
    float B_r = interpolants[0*PARTICLES_PER_BLOCK + tid];
    float B_phi = interpolants[1*PARTICLES_PER_BLOCK + tid];
    float B_z = interpolants[2*PARTICLES_PER_BLOCK + tid];
    float B_x = cos(phi)*B_r - sin(phi)*B_phi;
    float B_y = sin(phi)*B_r + cos(phi)*B_phi;
    return sqrt(B_x*B_x + B_y*B_y + B_z*B_z);
}

inline void check_has_left_boozer(threadgroup bool* has_left,
                                  threadgroup const float* state,
                                  uint tid) {
    float x1 = state[0*PARTICLES_PER_BLOCK + tid];
    float x2 = state[1*PARTICLES_PER_BLOCK + tid];
    float s = sqrt(x1*x1 + x2*x2);
    has_left[tid] = s >= 1.0f;
}

// Lost once the signed distance to the boundary turns negative. Evaluated
// after the last DP5 stage, whose point is the accepted new state, so the
// stage's interpolants still hold the distance there (cuda_kernel.cu reads the
// same value from that stage's derivative outputs).
inline void check_has_left_cartesian(threadgroup bool* has_left,
                                     threadgroup const float* interpolants,
                                     uint tid) {
    has_left[tid] = interpolants[6*PARTICLES_PER_BLOCK + tid] < 0.0f;
}

// Error estimation, step acceptance and step-size control; a port of
// cuda_kernel.cu::adjust_time.
inline void adjust_time(threadgroup float* t,
                        threadgroup float* dt,
                        threadgroup const float* tmax,
                        threadgroup float* state,
                        device float* derivs,
                        threadgroup const float* x_temp,
                        threadgroup bool* has_left,
                        threadgroup const float* dtmax,
                        threadgroup const bool* is_valid,
                        threadgroup const float* block_interpolants,
                        constant TraceParams& P,
                        uint tid) {
    const int p = tid % PARTICLES_PER_BLOCK;        // particle
    const int state_id = tid / PARTICLES_PER_BLOCK; // state variable

    const bool active = is_valid[p] && !(has_left[p] || t[p] >= tmax[p]);
    const float dt_p = dt[p];

    float error_elt = 0.0f;
    if (active) {
        const float state_i = state[state_id*PARTICLES_PER_BLOCK + p];
        const float deriv_i = derivs[(N_DERIV_OUTPUTS*0 + state_id)*PARTICLES_PER_BLOCK + p];
        error_elt = bhat_wgts[0]*deriv_i;
        for (int j = 2; j < 7; ++j) {
            error_elt += bhat_wgts[j]*derivs[(N_DERIV_OUTPUTS*j + state_id)*PARTICLES_PER_BLOCK + p];
        }
        error_elt *= dt_p;
        const float atol_i = (P.rescale_abstol != 0) && (state_id == 3)
                           ? P.atol * P.v_total : P.atol;
        error_elt = fabs(error_elt) / (atol_i + P.rtol*(fabs(state_i) + dt_p*fabs(deriv_i)));
    }

    // maximum error across the 4 state variables of each particle
    error_elt = max(error_elt, simd_shuffle_down(error_elt, 16));
    error_elt = max(error_elt, simd_shuffle_down(error_elt, 8));

    const float max_err = simd_shuffle(error_elt, (ushort)p);
    const bool accept = active && (max_err <= 1.0f);
    if (accept) {
        float new_val = x_temp[(state_id + 1)*PARTICLES_PER_BLOCK + p];
        // wrap Boozer zeta to [0, 2pi] to avoid large values (Cartesian z stays)
        if (state_id == 2 && P.rhs_id != RHS_CARTESIAN_VACUUM) {
            new_val = fmod(new_val, 2.0f*M_PI_F);
            new_val += 2.0f*M_PI_F*(new_val < 0.0f);
        }
        state[state_id*PARTICLES_PER_BLOCK + p] = new_val;

        // first-same-as-last: stage 6 derivative becomes stage 0 of the next step
        derivs[(N_DERIV_OUTPUTS*0 + state_id)*PARTICLES_PER_BLOCK + p] =
            derivs[(N_DERIV_OUTPUTS*6 + state_id)*PARTICLES_PER_BLOCK + p];
    }
    if (active && state_id == 0) { // one thread per particle
        float dt_new = dt_p*0.9f;
        float exponent = 0.0f;
        if (max_err > 1.0f) {
            exponent = -1.0f/3.0f;
        }
        if (max_err < 0.5f) {
            exponent = -1.0f/5.0f;
        }
        dt_new *= pow(max_err, exponent);
        dt_new = max(dt_new, 0.2f * dt_p);
        dt_new = min(dt_new, 5.0f * dt_p);

        if (accept) {
            if (0.5f < max_err) {
                dt_new = dt_p;
            }
            t[p] += dt_p;
        }
        dt_new = min(dt_new, dtmax[p]);
        dt[p] = dt_new;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (accept && state_id == 0) {
        if (P.rhs_id == RHS_CARTESIAN_VACUUM) {
            check_has_left_cartesian(has_left, block_interpolants, tid);
        } else {
            check_has_left_boozer(has_left, state, tid);
        }
    }
}

// Compute mu, dtmax, and the initial dt where the host passed the -1 sentinel;
// a port of setup_particle/setup_kernel for Boozer and Cartesian coordinates.
kernel void setup_boozer(device const float* state_g [[buffer(0)]],
                         device const float* quadpts_arr [[buffer(1)]],
                         device float* mu_g [[buffer(2)]],
                         device float* dt_g [[buffer(3)]],
                         device float* dtmax_g [[buffer(4)]],
                         device const float* t_g [[buffer(5)]],
                         device float* derivs_g [[buffer(6)]],
                         constant TraceParams& P [[buffer(7)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint bid [[threadgroup_position_in_grid]]) {
    uint idx = tid + bid*PARTICLES_PER_BLOCK;

    threadgroup float x_temp[5*PARTICLES_PER_BLOCK];
    threadgroup bool symmetry_exploited[PARTICLES_PER_BLOCK];
    threadgroup int cell_index_start[3*PARTICLES_PER_BLOCK];
    threadgroup float shape_fun_vals[12*PARTICLES_PER_BLOCK];
    threadgroup float state[4*PARTICLES_PER_BLOCK];
    threadgroup float interp_pt[3*PARTICLES_PER_BLOCK];
    threadgroup float block_interpolants[MAX_INTERPOLANTS*PARTICLES_PER_BLOCK];
    threadgroup bool is_valid_arr[PARTICLES_PER_BLOCK];
    threadgroup float block_t[PARTICLES_PER_BLOCK];
    threadgroup float block_dt[PARTICLES_PER_BLOCK];
    threadgroup float block_dtmax[PARTICLES_PER_BLOCK];
    threadgroup float block_mu[PARTICLES_PER_BLOCK];

    device float* block_derivs = derivs_g + bid*PARTICLES_PER_BLOCK*7*N_DERIV_OUTPUTS;

    bool is_valid = idx < (uint)P.nparticles && tid < (uint)PARTICLES_PER_BLOCK;
    if (tid < (uint)PARTICLES_PER_BLOCK) {
        is_valid_arr[tid] = is_valid;
    }
    if (is_valid) {
        for (int i = 0; i < 4; ++i) {
            state[i*PARTICLES_PER_BLOCK + tid] = state_g[4*idx + i];
        }
        block_t[tid] = t_g[idx];
        block_dt[tid] = dt_g[idx];
        block_mu[tid] = mu_g[idx];
        symmetry_exploited[tid] = false;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    build_state(0, x_temp, symmetry_exploited, cell_index_start, shape_fun_vals,
                state, block_derivs, block_t, block_dt, is_valid_arr, interp_pt, P, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int n = n_interpolants(P.rhs_id);
    interpolate(n, block_interpolants, quadpts_arr, cell_index_start, shape_fun_vals,
                is_valid_arr, P, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_valid) {
        float v_par = state[3*PARTICLES_PER_BLOCK + tid];
        // rounding can put |v_par| an ulp or so above v_total; clamp so mu >= 0
        float v_perp2 = fmax(P.v_total*P.v_total - v_par*v_par, 0.0f);
        float modB = P.rhs_id == RHS_CARTESIAN_VACUUM
                   ? modB_cartesian(block_interpolants, x_temp, tid)
                   : block_interpolants[0*PARTICLES_PER_BLOCK + tid];

        if (block_mu[tid] == -1.0f) { // sentinel: mu needs to be computed
            block_mu[tid] = v_perp2 / (2.0f*modB);
        }

        if (P.rhs_id == RHS_CARTESIAN_VACUUM) {
            max_stepsize_cartesian(block_dtmax, x_temp, P, tid);
        } else {
            max_stepsize_boozer(block_dtmax, block_interpolants, P, tid);
        }

        if (block_dt[tid] == -1.0f) { // sentinel: dt needs to be computed
            block_dt[tid] = 1e-3f*block_dtmax[tid];
        }

        mu_g[idx] = block_mu[tid];
        dt_g[idx] = block_dt[tid];
        dtmax_g[idx] = block_dtmax[tid];
    }
}

// Advance particles by up to P.max_steps accepted-or-rejected DP5 steps; the
// bounded, fixed-assignment port of cuda_kernel.cu::particle_trace_kernel.
// All per-particle state lives in device buffers so the host can redispatch
// until every particle reaches tmax or leaves the plasma.
kernel void trace_boozer(device float* state_g [[buffer(0)]],
                         device const float* quadpts_arr [[buffer(1)]],
                         device float* derivs_g [[buffer(2)]],
                         device const float* mu_g [[buffer(3)]],
                         device const float* tmax_g [[buffer(4)]],
                         device float* t_g [[buffer(5)]],
                         device float* dt_g [[buffer(6)]],
                         device const float* dtmax_g [[buffer(7)]],
                         device uchar* has_left_g [[buffer(8)]],
                         constant TraceParams& P [[buffer(9)]],
                         device const float* saw [[buffer(10)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint bid [[threadgroup_position_in_grid]]) {
    uint idx = tid + bid*PARTICLES_PER_BLOCK;

    threadgroup float x_temp[5*PARTICLES_PER_BLOCK];
    threadgroup bool symmetry_exploited[PARTICLES_PER_BLOCK];
    threadgroup int cell_index_start[3*PARTICLES_PER_BLOCK];
    threadgroup float shape_fun_vals[12*PARTICLES_PER_BLOCK];
    threadgroup float state[4*PARTICLES_PER_BLOCK];
    threadgroup float interp_pt[3*PARTICLES_PER_BLOCK];
    threadgroup float block_interpolants[MAX_INTERPOLANTS*PARTICLES_PER_BLOCK];
    threadgroup bool is_valid_arr[PARTICLES_PER_BLOCK];
    threadgroup bool has_left[PARTICLES_PER_BLOCK];
    threadgroup bool is_active[PARTICLES_PER_BLOCK];
    threadgroup bool needs_stage0[PARTICLES_PER_BLOCK];
    threadgroup float block_t[PARTICLES_PER_BLOCK];
    threadgroup float block_dt[PARTICLES_PER_BLOCK];
    threadgroup float block_tmax[PARTICLES_PER_BLOCK];
    threadgroup float block_dtmax[PARTICLES_PER_BLOCK];
    threadgroup float block_mu[PARTICLES_PER_BLOCK];

    device float* block_derivs = derivs_g + bid*PARTICLES_PER_BLOCK*7*N_DERIV_OUTPUTS;

    bool is_valid = idx < (uint)P.nparticles && tid < (uint)PARTICLES_PER_BLOCK;
    if (tid < (uint)PARTICLES_PER_BLOCK) {
        is_valid_arr[tid] = is_valid;
    }
    if (is_valid) {
        for (int i = 0; i < 4; ++i) {
            state[i*PARTICLES_PER_BLOCK + tid] = state_g[4*idx + i];
        }
        block_t[tid] = t_g[idx];
        block_dt[tid] = dt_g[idx];
        block_tmax[tid] = tmax_g[idx];
        block_dtmax[tid] = dtmax_g[idx];
        block_mu[tid] = mu_g[idx];
        has_left[tid] = has_left_g[idx] != 0;
        symmetry_exploited[tid] = false;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int step = 0;
    while (step < P.max_steps &&
           tg_count(is_valid_arr[tid % PARTICLES_PER_BLOCK] &&
                    !(block_t[tid % PARTICLES_PER_BLOCK] >= block_tmax[tid % PARTICLES_PER_BLOCK] ||
                      has_left[tid % PARTICLES_PER_BLOCK])) > 0) {
        ++step;

        // particles that reached tmax or left the plasma sit out the stages,
        // so they stop loading the table while the rest of their block steps
        // on (CUDA instead hands their slot a new particle). Particles at
        // t = 0 have no stage-0 derivative yet; afterwards the
        // first-same-as-last slot written by adjust_time persists, including
        // across dispatches, because derivs_g is indexed by the fixed slot
        if (tid < (uint)PARTICLES_PER_BLOCK) {
            is_active[tid] = is_valid_arr[tid] &&
                             !(block_t[tid] >= block_tmax[tid] || has_left[tid]);
            needs_stage0[tid] = is_active[tid] && (block_t[tid] == 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tg_count(needs_stage0[tid % PARTICLES_PER_BLOCK]) > 0) {
            dp5_one_step(0, x_temp, block_derivs, quadpts_arr, cell_index_start,
                         shape_fun_vals, block_t, block_dt, symmetry_exploited, state,
                         block_mu, needs_stage0, interp_pt, block_interpolants, saw, P,
                         tid);
        }
        for (int stage = 1; stage < 7; ++stage) {
            dp5_one_step(stage, x_temp, block_derivs, quadpts_arr, cell_index_start,
                         shape_fun_vals, block_t, block_dt, symmetry_exploited, state,
                         block_mu, is_active, interp_pt, block_interpolants, saw, P, tid);
        }
        adjust_time(block_t, block_dt, block_tmax, state, block_derivs, x_temp,
                    has_left, block_dtmax, is_valid_arr, block_interpolants, P, tid);
        // orders adjust_time's reads of derivs, and its first-same-as-last
        // copy, before the next step's writes by other threads
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    if (is_valid) {
        for (int i = 0; i < 4; ++i) {
            state_g[4*idx + i] = state[i*PARTICLES_PER_BLOCK + tid];
        }
        t_g[idx] = block_t[tid];
        dt_g[idx] = block_dt[tid];
        has_left_g[idx] = has_left[tid] ? 1 : 0;
    }
}

// Evaluate the interpolated field components at given points; a port of
// test_gpu_interpolation_kernel, with the stellarator-symmetry correction of
// account_for_symmetry_rhs applied to the output.
kernel void test_interp_boozer(device const float* quadpts_arr [[buffer(0)]],
                               device const float* loc [[buffer(1)]],
                               device float* out [[buffer(2)]],
                               constant TraceParams& P [[buffer(3)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint bid [[threadgroup_position_in_grid]]) {
    uint idx = tid + bid*PARTICLES_PER_BLOCK;

    threadgroup float x_temp[5*PARTICLES_PER_BLOCK];
    threadgroup bool symmetry_exploited[PARTICLES_PER_BLOCK];
    threadgroup int cell_index_start[3*PARTICLES_PER_BLOCK];
    threadgroup float shape_fun_vals[12*PARTICLES_PER_BLOCK];
    threadgroup float state[4*PARTICLES_PER_BLOCK];
    threadgroup float interp_pt[3*PARTICLES_PER_BLOCK];
    threadgroup float block_interpolants[MAX_INTERPOLANTS*PARTICLES_PER_BLOCK];
    threadgroup bool is_valid_arr[PARTICLES_PER_BLOCK];
    threadgroup float block_t[PARTICLES_PER_BLOCK];
    threadgroup float block_dt[PARTICLES_PER_BLOCK];

    int n = n_interpolants(P.rhs_id);

    bool is_valid = idx < (uint)P.nparticles && tid < (uint)PARTICLES_PER_BLOCK;
    if (tid < (uint)PARTICLES_PER_BLOCK) {
        is_valid_arr[tid] = is_valid;
    }
    if (is_valid) {
        block_dt[tid] = 1e-3f; // needed for build_state
        block_t[tid] = 0.0f;
        symmetry_exploited[tid] = false;
        for (int i = 0; i < 3; ++i) {
            state[i*PARTICLES_PER_BLOCK + tid] = loc[3*idx + i];
        }
        state[3*PARTICLES_PER_BLOCK + tid] = 0.0f; // dummy vpar
        for (int i = 0; i < n; ++i) {
            block_interpolants[i*PARTICLES_PER_BLOCK + tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // stage 0 never reads the derivative buffer, so quadpts_arr is a safe dummy
    build_state(0, x_temp, symmetry_exploited, cell_index_start, shape_fun_vals,
                state, quadpts_arr, block_t, block_dt, is_valid_arr, interp_pt, P, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    interpolate(n, block_interpolants, quadpts_arr, cell_index_start, shape_fun_vals,
                is_valid_arr, P, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_valid) {
        device float* out_arr = out + idx*n;
        for (int i = 0; i < n; ++i) {
            out_arr[i] = block_interpolants[i*PARTICLES_PER_BLOCK + tid];
        }
        if (symmetry_exploited[tid] && P.rhs_id == RHS_CARTESIAN_VACUUM) {
            out_arr[0] *= -1.0f; // B_r
            out_arr[4] *= -1.0f; // d|B|/dphi
            out_arr[5] *= -1.0f; // d|B|/dz
        } else if (symmetry_exploited[tid]) {
            out_arr[2] *= -1.0f; // d|B|/dtheta
            out_arr[3] *= -1.0f; // d|B|/dzeta
            if (P.rhs_id == RHS_BOOZER && n >= 12) {
                out_arr[9] *= -1.0f; // K
            }
        }
    }
}

// Evaluate the guiding-center RHS at given phase-space points (after
// setup_boozer has computed mu); a port of test_gpu_derivs_kernel.
kernel void test_derivs_boozer(device const float* quadpts_arr [[buffer(0)]],
                               device const float* state_g [[buffer(1)]],
                               device const float* t_g [[buffer(2)]],
                               device float* out [[buffer(3)]],
                               device float* derivs_g [[buffer(4)]],
                               device const float* mu_g [[buffer(5)]],
                               device const float* dt_g [[buffer(6)]],
                               constant TraceParams& P [[buffer(7)]],
                               device const float* saw [[buffer(8)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint bid [[threadgroup_position_in_grid]]) {
    uint idx = tid + bid*PARTICLES_PER_BLOCK;

    threadgroup float x_temp[5*PARTICLES_PER_BLOCK];
    threadgroup bool symmetry_exploited[PARTICLES_PER_BLOCK];
    threadgroup int cell_index_start[3*PARTICLES_PER_BLOCK];
    threadgroup float shape_fun_vals[12*PARTICLES_PER_BLOCK];
    threadgroup float state[4*PARTICLES_PER_BLOCK];
    threadgroup float interp_pt[3*PARTICLES_PER_BLOCK];
    threadgroup float block_interpolants[MAX_INTERPOLANTS*PARTICLES_PER_BLOCK];
    threadgroup bool is_valid_arr[PARTICLES_PER_BLOCK];
    threadgroup float block_t[PARTICLES_PER_BLOCK];
    threadgroup float block_dt[PARTICLES_PER_BLOCK];
    threadgroup float block_mu[PARTICLES_PER_BLOCK];

    device float* block_derivs = derivs_g + bid*PARTICLES_PER_BLOCK*7*N_DERIV_OUTPUTS;

    bool is_valid = idx < (uint)P.nparticles && tid < (uint)PARTICLES_PER_BLOCK;
    if (tid < (uint)PARTICLES_PER_BLOCK) {
        is_valid_arr[tid] = is_valid;
    }
    if (is_valid) {
        for (int i = 0; i < 4; ++i) {
            state[i*PARTICLES_PER_BLOCK + tid] = state_g[4*idx + i];
        }
        block_t[tid] = t_g[idx];
        block_dt[tid] = dt_g[idx];
        block_mu[tid] = mu_g[idx];
        symmetry_exploited[tid] = false;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    build_state(0, x_temp, symmetry_exploited, cell_index_start, shape_fun_vals,
                state, block_derivs, block_t, block_dt, is_valid_arr, interp_pt, P, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    calc_derivs(0, block_derivs, quadpts_arr, x_temp, symmetry_exploited,
                cell_index_start, shape_fun_vals, block_mu, is_valid_arr,
                block_interpolants, saw, P, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_valid) {
        for (int i = 0; i < 4; ++i) {
            out[4*idx + i] = block_derivs[i*PARTICLES_PER_BLOCK + tid];
        }
    }
}
