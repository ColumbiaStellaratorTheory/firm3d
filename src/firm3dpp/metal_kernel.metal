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
//    the particle state held in device buffers between dispatches. Instead
//    of workstealing, the host regroups the particles still tracing into
//    full threadgroups between dispatches, and each particle's
//    first-same-as-last derivative moves with it.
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
// a trace dispatch's slot that traces no particle; must match NO_PARTICLE in
// metal_wrapper.mm
constant uint NO_PARTICLE = 0xFFFFFFFFu;
// build_state and adjust_time give each thread one state variable of one
// particle
static_assert(THREADS_PER_BLOCK == N_DERIV_OUTPUTS*PARTICLES_PER_BLOCK,
              "one thread per state variable and particle");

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
    // Coulomb collisions (equilibrium Boozer rhs_ids only): the number of
    // background species in the coll buffer, 0 for a collisionless trace,
    // and the Philox key, the 64-bit seed with its low word first
    int coll_n_species;
    uint coll_seed[2];
    // the trace kernel's first block when the host dispatches the blocks in
    // groups (each dispatch's threadgroups then count from 0); 0 otherwise
    int block_offset;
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

// The interpolants of a trace's table: a collisional Cartesian table adds the
// flux label, which the kick reads the background profiles at (slot 7), as
// CUDA's collisional Cartesian layout does.
inline int n_table_interpolants(constant TraceParams& P) {
    const bool label = P.rhs_id == RHS_CARTESIAN_VACUUM && P.coll_n_species > 0;
    return n_interpolants(P.rhs_id) + (label ? 1 : 0);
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
    int n = n_table_interpolants(P);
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
//
// Each thread builds one state variable of one particle, the element tid of
// state, whose compensation term (see adjust_time) it holds in state_lo; 0
// where there is none. Unlike CUDA, which adds the stage's terms onto the
// state one at a time, the stage's increment is summed first and reaches the
// float32 state in one rounding. Returns that increment less state_lo: at the
// last stage, the 5th-order step adjust_time accepts.
inline float build_state(int deriv_id,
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
                         float state_lo,
                         constant TraceParams& P,
                         uint tid) {
    if (tid < (uint)PARTICLES_PER_BLOCK && is_valid[tid]) {
        x_temp[tid] = t[tid] + dp5_t_wgts[deriv_id]*dt[tid];
    }

    const int particle_id = tid % PARTICLES_PER_BLOCK;
    const int state_var = tid / PARTICLES_PER_BLOCK;
    const float dt_particle = dt[particle_id];
    float increment = 0.0f;
    for (int j = 0; j < deriv_id; ++j) {
        increment += dt_particle * dp5_wgts[deriv_id][j]
                   * derivs[(N_DERIV_OUTPUTS*j + state_var)*PARTICLES_PER_BLOCK + particle_id];
    }
    const float step = increment - state_lo;
    x_temp[(state_var + 1)*PARTICLES_PER_BLOCK + particle_id] = state[tid] + step;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < (uint)PARTICLES_PER_BLOCK && is_valid[tid]) {
        if (P.rhs_id == RHS_CARTESIAN_VACUUM) {
            map_to_grid_cartesian(interp_pt, x_temp, symmetry_exploited, P, tid);
        } else {
            map_to_grid_boozer(interp_pt, x_temp, symmetry_exploited, P, tid);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
    return step;
}

// One DP5 stage: build the stage state and evaluate the RHS there. Returns
// build_state's step.
inline float dp5_one_step(int deriv_id,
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
                          float state_lo,
                          constant TraceParams& P,
                          uint tid) {
    const float step = build_state(deriv_id, x_temp, symmetry_exploited, cell_index_start,
                                   shape_fun_vals, state, derivs, t, dt, is_valid,
                                   interp_pt, state_lo, P, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    calc_derivs(deriv_id, derivs, quadpts_arr, x_temp, symmetry_exploited,
                cell_index_start, shape_fun_vals, mu, is_valid, block_interpolants, saw,
                P, tid);
    // derivs is device memory, written by one thread per particle and read by
    // the four threads of its state variables in the next stage and in
    // adjust_time; a threadgroup-only fence would not order it (CUDA's
    // __syncthreads orders global memory too)
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    return step;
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

// ---------------------------------------------------------------------------
// Coulomb collisions: a float32 port of collisions.h and of the kick in
// cuda_kernel.cu (collision_kick), applied to (v, xi) after every accepted
// orbit step. docs/metal/collisions.md gives the design and the measurement
// behind the two places this departs from a literal port:
//
//  - every SI constant combination that would under- or overflow float32
//    (q^4 is about 1e-75) is precomputed per species in double on the host
//    and arrives rounded once, in the coll buffer;
//  - each Milstein increment is summed before it is added to v and xi. Added
//    term by term, the nearly constant drag K h meets a float32 v that lies
//    on its own grid, and rounds the same way every step.
//
// Random numbers come from Philox4x32-10 (Salmon et al., SC'11), one stream
// per particle keyed on the seed, with the particle index and a per-particle
// draw counter as the counter. The counter lives in device memory between
// dispatches, so a split trace draws what an unsplit one would. The streams
// are not curand's: CUDA and Metal draw different numbers, and agree only
// statistically, as any two runs of a chaotic orbit would.
// ---------------------------------------------------------------------------

// The trace kernel is specialised on this when the host builds its pipelines,
// as cuda_kernel.cu instantiates separate collisional kernels: the
// collisionless pipeline compiles with the kick and its bookkeeping
// eliminated, so it keeps its registers, and therefore its occupancy. The
// host traces collisions (P.coll_n_species > 0) on the collisional one only.
constant bool COLLISIONAL [[function_constant(0)]];

constant int COLL_MAX_SPECIES = 8;           // collisions.h
constant float COLL_CUTOFF = 0.1f;           // collisions.h: v_cutoff / sqrt(T_min / m_a)
constant float COLL_SUBSTEP_SAFETY = 0.05f;  // collisions.h
constant int COLL_MAX_SUBSTEPS = 10000;      // collisions.h
// Bound on the kick's sub-step loop. Each pass re-sizes the remaining window,
// as solve_sde does, and the last pass (n = 1) takes all of it; this only
// stops a runaway, by taking the rest in one sub-step.
constant int COLL_MAX_SUBSTEP_PASSES = 4*COLL_MAX_SUBSTEPS;

// The coll buffer: COLL_HEADER floats per species, then each species' profile
// samples (n [m^-3], T [J]) interleaved. Must match pack_backgrounds in
// metal_wrapper.mm.
constant int COLL_HEADER = 9;
constant int COLL_GAMMA = 0;     // q_a^2 q_b^2 / (4 pi eps0^2 m_a^2) [m^6 s^-4]
constant int COLL_DEBYE = 1;     // q_b^2 / eps0 [C^2 m / F]
constant int COLL_TWO_OVER_MB = 2; // 2 / m_b [1/kg]
constant int COLL_BCL = 3;       // |q_a q_b| / (4 pi eps0 m_r) [m^3 s^-2]
constant int COLL_BQM = 4;       // hbar / (2 m_r) [m^2/s]
constant int COLL_S_MIN = 5;     // profile grid start
constant int COLL_DS = 6;        // profile grid spacing
constant int COLL_N_POINTS = 7;  // profile samples (exact in float32)
constant int COLL_OFFSET = 8;    // index of the first sample in the buffer

struct CollCoefficients {
    float D_par;      // m^2/s^3
    float dD_par_dv;  // m/s^2
    float nu_D;       // 1/s
    float K;          // m/s^2
    float v_cutoff;   // m/s
};

// One Philox4x32-10 block: 10 rounds of the bijection on ctr, with the key
// bumped by the Weyl constants between rounds.
inline uint4 philox4x32_10(uint4 ctr, uint2 key) {
    const uint M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    const uint W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (int round = 0; round < 10; ++round) {
        if (round > 0) {
            key.x += W0;
            key.y += W1;
        }
        const uint hi0 = mulhi(M0, ctr.x), lo0 = M0*ctr.x;
        const uint hi1 = mulhi(M1, ctr.z), lo1 = M1*ctr.z;
        ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    }
    return ctr;
}

// Draw number `draw` of particle `stream`'s pair of standard normals: Box-Muller
// on the block's first two words, with u1 in (0, 1] so the log is finite.
inline float2 normal_pair(uint draw, uint stream, constant TraceParams& P) {
    const uint4 r = philox4x32_10(uint4(draw, 0u, stream, 0u),
                                  uint2(P.coll_seed[0], P.coll_seed[1]));
    const float u1 = (float)((r.x >> 8) + 1u) * 0x1p-24f;
    const float u2 = (float)(r.y >> 8) * 0x1p-24f;
    const float radius = sqrt(-2.0f*log(u1));
    const float angle = 2.0f*M_PI_F*u2;
    return float2(radius*cos(angle), radius*sin(angle));
}

// erf(x) and the Chandrasekhar function G(x) = (erf x - x erf' x) / (2 x^2)
// with G'(x) = erf' x - 2 G / x, for x >= 0. Below x = 1 both come from their
// Taylor series, which spares G the cancellation of erf x against x erf' x
// (a factor 40 at x = 0.2, the alphas' speed against thermal electrons).
// Above it, erf = 1 - erfc with the Chebyshev erfc of Numerical Recipes
// (relative error below 1.2e-7), and G from its definition, where the
// cancellation is at most a factor 2. erf is accurate to 2e-7, G to 3e-7.
inline void chandrasekhar(float x, thread float& erf_x, thread float& G,
                          thread float& Gp) {
    const float two_over_sqrt_pi = 1.1283791670955126f;
    const float y = x*x;
    const float two_exp = two_over_sqrt_pi*exp(-y);
    if (x == 0.0f) {
        erf_x = 0.0f;
        G = 0.0f;
        Gp = two_over_sqrt_pi / 3.0f;
        return;
    }
    if (x < 1.0f) {
        // erf x = (2/sqrt(pi)) x sum_n (-1)^n y^n / (n! (2n + 1)), n = 0 .. 10
        float e = 1.31225329638028058e-08f;
        e = e*y - 1.45038522231504685e-07f;
        e = e*y + 1.45891690009337058e-06f;
        e = e*y - 1.32275132275132281e-05f;
        e = e*y + 1.06837606837606838e-04f;
        e = e*y - 7.57575757575757575e-04f;
        e = e*y + 4.62962962962962937e-03f;
        e = e*y - 2.38095238095238082e-02f;
        e = e*y + 1.00000000000000006e-01f;
        e = e*y - 3.33333333333333315e-01f;
        e = e*y + 1.00000000000000000e+00f;
        // G = (2/sqrt(pi)) x sum_n (-1)^(n+1) n y^(n-1) / (n! (2n + 1)), n = 1 .. 12
        float g = -1.00208433541766882e-09f;
        g = g*y + 1.19814431408634308e-08f;
        g = g*y - 1.31225329638028058e-07f;
        g = g*y + 1.30534670008354224e-06f;
        g = g*y - 1.16713352007469646e-05f;
        g = g*y + 9.25925925925925880e-05f;
        g = g*y - 6.41025641025641025e-04f;
        g = g*y + 3.78787878787878798e-03f;
        g = g*y - 1.85185185185185175e-02f;
        g = g*y + 7.14285714285714246e-02f;
        g = g*y - 2.00000000000000011e-01f;
        g = g*y + 3.33333333333333315e-01f;
        erf_x = two_over_sqrt_pi*x*e;
        G = two_over_sqrt_pi*x*g;
    } else {
        // erfc x = t exp(-x^2 + P(t)), t = 1 / (1 + x/2)
        const float t = 1.0f / (1.0f + 0.5f*x);
        float p = 0.17087277f;
        p = p*t - 0.82215223f;
        p = p*t + 1.48851587f;
        p = p*t - 1.13520398f;
        p = p*t + 0.27886807f;
        p = p*t - 0.18628806f;
        p = p*t + 0.09678418f;
        p = p*t + 0.37409196f;
        p = p*t + 1.00002368f;
        p = p*t - 1.26551223f;
        erf_x = 1.0f - t*exp(-y + p);
        G = (erf_x - x*two_exp) / (2.0f*y);
    }
    Gp = two_exp - 2.0f*G / x;
}

// Collision coefficients of a test particle (mass P.mass, charge in the
// species constants) of speed v at flux label s, summed over the species in
// coll; a port of compute_collision_coefficients_core. Returns false where
// the model is undefined (a Coulomb logarithm <= 0); then out is unset.
inline bool collision_coefficients(float v, float s, device const float* coll,
                                   constant TraceParams& P,
                                   thread CollCoefficients& out) {
    float n_b[COLL_MAX_SPECIES];
    float T_b[COLL_MAX_SPECIES];
    float inv_lD_sq = 0.0f;
    float T_min = INFINITY;
    for (int ib = 0; ib < P.coll_n_species; ++ib) {
        device const float* h = coll + COLL_HEADER*ib;
        const int n_pts = (int)h[COLL_N_POINTS];
        const float lo = h[COLL_S_MIN];
        const float ds = h[COLL_DS];
        const float hi = lo + (n_pts - 1)*ds;
        const float sc = clamp(s, lo, hi);
        const int i = clamp((int)((sc - lo) / ds), 0, n_pts - 2);
        const float w = (sc - (lo + i*ds)) / ds;
        device const float* nT = coll + (int)h[COLL_OFFSET] + 2*i;
        n_b[ib] = nT[0]*(1.0f - w) + nT[2]*w;
        T_b[ib] = nT[1]*(1.0f - w) + nT[3]*w;
        if (n_b[ib] > 0.0f && T_b[ib] > 0.0f) {
            inv_lD_sq += n_b[ib]*h[COLL_DEBYE] / T_b[ib];
            T_min = min(T_min, T_b[ib]);
        }
    }
    const float lambda_D = inv_lD_sq > 0.0f ? 1.0f / sqrt(inv_lD_sq) : 0.0f;

    out.D_par = 0.0f;
    out.dD_par_dv = 0.0f;
    out.nu_D = 0.0f;
    out.K = 0.0f;
    out.v_cutoff = T_min < INFINITY ? COLL_CUTOFF*sqrt(T_min / P.mass) : 0.0f;
    for (int ib = 0; ib < P.coll_n_species; ++ib) {
        if (!(n_b[ib] > 0.0f && T_b[ib] > 0.0f)) {
            continue;
        }
        device const float* h = coll + COLL_HEADER*ib;
        const float v_th_sq = h[COLL_TWO_OVER_MB]*T_b[ib];
        const float v_th = sqrt(v_th_sq);
        const float x = v / v_th;
        const float v_eff_sq = v*v + v_th_sq;
        const float bcl = h[COLL_BCL] / v_eff_sq;
        const float bqm = h[COLL_BQM] / sqrt(v_eff_sq);
        const float lnL = log(lambda_D / max(bcl, bqm));
        if (!(lnL > 0.0f)) {
            return false;
        }
        float erf_x, G, Gp;
        chandrasekhar(x, erf_x, G, Gp);
        const float gamma = n_b[ib]*lnL*h[COLL_GAMMA];
        const float D_par_b = gamma*G / v;
        const float dD_par_dv_b = gamma*(Gp / v_th - G / v) / v;
        out.D_par += D_par_b;
        out.dD_par_dv += dD_par_dv_b;
        out.nu_D += gamma*(erf_x - G) / (v*v*v);
        // drag Q = -gamma G m_a / T_b, then K = Q + dD_par/dv + 2 D_par / v
        out.K += -gamma*G*P.mass / T_b[ib] + dD_par_dv_b + 2.0f*D_par_b / v;
    }
    return true;
}

// Sub-steps the kick over a window h needs; a port of collision_substeps.
inline int collision_substeps(float v, thread const CollCoefficients& c, float h) {
    if (!(h > 0.0f) || !(v > 0.0f)) {
        return 1;
    }
    const float max_drift = max(c.nu_D*h, fabs(c.K)*h / v);
    const float n_for_drift = max_drift / COLL_SUBSTEP_SAFETY;
    const float variance = 2.0f*c.D_par*h;
    const float spread = variance > 0.0f ? sqrt(variance) / v : 0.0f;
    const float n_for_diffusion = (spread / COLL_SUBSTEP_SAFETY)*(spread / COLL_SUBSTEP_SAFETY);
    const float n = clamp(max(n_for_drift, n_for_diffusion), 1.0f,
                          (float)COLL_MAX_SUBSTEPS);
    return (int)ceil(n);
}

// Sub-steps per second of window the kick needs at speed v: collision_substeps'
// count before it is rounded and clamped is this times h. Reported to the
// host with the slowing-down rate |K| / v, from which it predicts each
// dispatch's cost; neither changes anything traced.
inline float collision_substep_rate(float v, thread const CollCoefficients& c) {
    if (!(v > 0.0f)) {
        return 0.0f;
    }
    const float drift = max(c.nu_D, fabs(c.K) / v) / COLL_SUBSTEP_SAFETY;
    const float diffusion = 2.0f*c.D_par / (v*v) / (COLL_SUBSTEP_SAFETY*COLL_SUBSTEP_SAFETY);
    return max(drift, diffusion);
}

// One Milstein step of (v, xi) over h; a port of milstein_collision_step
// with each increment summed before it is added (see the section comment).
inline void milstein_step(thread float& v, thread float& xi,
                          thread const CollCoefficients& c, float h, float dW_v,
                          float dW_xi) {
    const float g_v = sqrt(2.0f*c.D_par);
    const float g_xi = sqrt(c.nu_D*(1.0f - xi)*(1.0f + xi));
    const float dv = c.K*h + g_v*dW_v + 0.5f*c.dD_par_dv*(dW_v*dW_v - h);
    const float dxi = -xi*c.nu_D*h + g_xi*dW_xi - 0.5f*xi*c.nu_D*(dW_xi*dW_xi - h);
    v += dv;
    xi += dxi;
    // reflect v off the thermal cutoff and mirror xi at +-1, as ASCOT5 does
    if (v < c.v_cutoff) {
        v = 2.0f*c.v_cutoff - v;
    }
    if (xi > 1.0f) {
        xi = 2.0f - xi;
    } else if (xi < -1.0f) {
        xi = -2.0f - xi;
    }
    xi = clamp(xi, -1.0f, 1.0f);
}

// The kick over an accepted orbit step of h at flux label s: sub-cycled as
// solve_sde does, each sub-step re-sized from the coefficients at the updated
// speed. Draws one normal pair per sub-step from stream `stream`, advancing
// draw. Leaves (v, xi) unchanged where the model is undefined. Sets rates to
// collision_substep_rate and |K| / v at the kick's start (0 where the model
// is undefined).
inline void collision_kick(thread float& v, thread float& xi, float s, float h,
                           thread uint& draw, uint stream,
                           device const float* coll, constant TraceParams& P,
                           thread float2& rates) {
    CollCoefficients c;
    rates = float2(0.0f);
    if (!collision_coefficients(v, s, coll, P, c)) {
        return;
    }
    rates = float2(collision_substep_rate(v, c), v > 0.0f ? fabs(c.K) / v : 0.0f);
    float t_left = h;
    for (int pass = 0; pass < COLL_MAX_SUBSTEP_PASSES; ++pass) {
        const int n = pass == COLL_MAX_SUBSTEP_PASSES - 1
                    ? 1 : collision_substeps(v, c, t_left);
        const float h_sub = n == 1 ? t_left : t_left / (float)n;
        const float sqrt_h = sqrt(h_sub);
        const float2 z = normal_pair(draw, stream, P);
        ++draw;
        milstein_step(v, xi, c, h_sub, z.x*sqrt_h, z.y*sqrt_h);
        if (n == 1) {
            break;
        }
        t_left -= h_sub;
        if (!collision_coefficients(v, s, coll, P, c)) {
            break;
        }
    }
}

// Error estimation, step acceptance and step-size control; a port of
// cuda_kernel.cu::adjust_time. step is the last stage's build_state step, and
// state_lo the thread's compensation term, which an accepted step updates;
// particle is the thread's slot's (its Philox stream) where tid < 8.
inline void adjust_time(threadgroup float* t,
                        threadgroup float* t_lo,
                        threadgroup float* dt,
                        threadgroup const float* tmax,
                        threadgroup float* state,
                        device float* derivs,
                        threadgroup const float* x_temp,
                        threadgroup bool* has_left,
                        threadgroup const float* dtmax,
                        threadgroup const bool* is_valid,
                        threadgroup const float* block_interpolants,
                        threadgroup float* mu,
                        threadgroup uint* rng_draws,
                        threadgroup float* v_tot,
                        threadgroup float2* coll_rate,
                        device const float* coll,
                        uint particle,
                        float step,
                        thread float& state_lo,
                        constant TraceParams& P,
                        uint tid) {
    const int p = tid % PARTICLES_PER_BLOCK;        // particle
    const bool collisional = COLLISIONAL;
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
        // the last stage's state is state + step, the 5th-order solution
        float new_val = x_temp[(state_id + 1)*PARTICLES_PER_BLOCK + p];
        // Compensated (Kahan) sum, as for the clock: state_lo carries the
        // rounding of each step onto the state into the next, so it does
        // not accumulate (it set the float32 conservation floor, see
        // docs/metal/profiling-2026-12.md, section 8). A kick rebuilds v_par
        // from (v, xi), rounding afresh, so v_par then has none. The zeta
        // wrap below rounds once a turn, uncompensated.
        const float old_val = state[state_id*PARTICLES_PER_BLOCK + p];
        state_lo = collisional && state_id == 3 ? 0.0f : (new_val - old_val) - step;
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
            // a collisional step sized to land on tmax (below) lands there
            // exactly, whatever the rounding of t + dt
            if (collisional && dt_p >= tmax[p] - t[p]) {
                t[p] = tmax[p];
                t_lo[p] = 0.0f;
            } else {
                // compensated (Kahan) sum: t_lo carries the rounding error of
                // each t + dt into the next, which a float32 clock would
                // otherwise accumulate (up to ~0.4% of 10 ms at dt ~ 3e-8 s)
                const float y = dt_p - t_lo[p];
                const float t_new = t[p] + y;
                t_lo[p] = (t_new - t[p]) - y;
                t[p] = t_new;
            }
        }
        dt_new = min(dt_new, dtmax[p]);
        // Collisional traces land exactly on tmax, as solve_sde and the CUDA
        // kernel do, so the kick never covers time past it
        if (collisional && t[p] < tmax[p]) {
            dt_new = min(dt_new, tmax[p] - t[p]);
        }
        // A non-finite error (a NaN or infinite RHS) would otherwise shrink
        // dt forever without advancing t: mark the particle with a NaN step,
        // which the host reports as an error after this dispatch
        dt[p] = isfinite(max_err) ? dt_new : NAN;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (collisional && accept && state_id == 0) {
        // the last stage's point (x_temp) is the accepted state, so its
        // interpolants hold |B| there: slot 0 of every Boozer table, the
        // norm of slots 0-2 of a Cartesian one. The flux label the profiles
        // are read at is the Boozer state's radius, or a Cartesian table's
        // slot 7.
        const bool cartesian = P.rhs_id == RHS_CARTESIAN_VACUUM;
        const float B = cartesian
                      ? modB_cartesian(block_interpolants, x_temp, p)
                      : block_interpolants[0*PARTICLES_PER_BLOCK + p];
        const float v_par = state[3*PARTICLES_PER_BLOCK + p];
        float v = sqrt(v_par*v_par + 2.0f*mu[p]*B);
        float xi = v_par / v;
        const float x1 = state[0*PARTICLES_PER_BLOCK + p];
        const float x2 = state[1*PARTICLES_PER_BLOCK + p];
        const float s = cartesian ? block_interpolants[7*PARTICLES_PER_BLOCK + p]
                                  : sqrt(x1*x1 + x2*x2);
        uint draw = rng_draws[p];
        float2 rates;
        collision_kick(v, xi, s, dt_p, draw, particle, coll, P, rates);
        rng_draws[p] = draw;
        coll_rate[p] = rates;
        state[3*PARTICLES_PER_BLOCK + p] = v*xi;
        mu[p] = v*v*(1.0f - xi)*(1.0f + xi) / (2.0f*B);
        v_tot[p] = v;
    }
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
                state, block_derivs, block_t, block_dt, is_valid_arr, interp_pt, 0.0f, P, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int n = n_table_interpolants(P);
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
// until every particle reaches tmax or leaves the plasma. A collisional trace
// (P.coll_n_species > 0) also kicks (v, xi) after each accepted step, which
// changes mu and the speed; it carries each particle's Philox draw count and
// speed in rng_draws_g and v_tot_g. A collisionless one never touches them.
// state_lo_g holds the state's compensation terms (adjust_time), laid out as
// state_g.
//
// The host regroups the particles still tracing into the first slots between
// dispatches (slots_g, NO_PARTICLE-padded), so that finished ones stop
// holding SIMD lanes; a particle's trajectory depends on nothing of its
// slot's. Its first-same-as-last derivative therefore moves with it, through
// fsal_g, laid out as state_g; derivs_g is scratch of the slots.
kernel void trace_boozer(device float* state_g [[buffer(0)]],
                         device const float* quadpts_arr [[buffer(1)]],
                         device float* derivs_g [[buffer(2)]],
                         device float* mu_g [[buffer(3)]],
                         device const float* tmax_g [[buffer(4)]],
                         device float* t_g [[buffer(5)]],
                         device float* dt_g [[buffer(6)]],
                         device const float* dtmax_g [[buffer(7)]],
                         device uchar* has_left_g [[buffer(8)]],
                         constant TraceParams& P [[buffer(9)]],
                         device const float* saw [[buffer(10)]],
                         device const float* coll [[buffer(11)]],
                         device uint* rng_draws_g [[buffer(12)]],
                         device float* v_tot_g [[buffer(13)]],
                         device float* t_lo_g [[buffer(14)]],
                         device float2* coll_rate_g [[buffer(15)]],
                         device float* state_lo_g [[buffer(16)]],
                         device const uint* slots_g [[buffer(17)]],
                         device float* fsal_g [[buffer(18)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint group_bid [[threadgroup_position_in_grid]]) {
    // the block among all the trace's, whichever group of them this dispatch
    // covers: its slots and derivative scratch follow it
    const uint bid = group_bid + (uint)P.block_offset;
    // the particle in the slot of this thread's particle index tid % 8, which
    // also holds the state variable tid / 8 of it (build_state)
    const uint particle = slots_g[bid*PARTICLES_PER_BLOCK + tid % PARTICLES_PER_BLOCK];
    const uint idx = particle;
    const bool collisional = COLLISIONAL;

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
    threadgroup float block_t_lo[PARTICLES_PER_BLOCK];
    threadgroup float block_dt[PARTICLES_PER_BLOCK];
    threadgroup float block_tmax[PARTICLES_PER_BLOCK];
    threadgroup float block_dtmax[PARTICLES_PER_BLOCK];
    threadgroup float block_mu[PARTICLES_PER_BLOCK];
    threadgroup uint rng_draws[PARTICLES_PER_BLOCK];
    threadgroup float v_tot[PARTICLES_PER_BLOCK];
    threadgroup float2 coll_rate[PARTICLES_PER_BLOCK];

    device float* block_derivs = derivs_g + bid*PARTICLES_PER_BLOCK*7*N_DERIV_OUTPUTS;

    const bool is_valid = particle != NO_PARTICLE && tid < (uint)PARTICLES_PER_BLOCK;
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
        block_t_lo[tid] = t_lo_g[idx];
        symmetry_exploited[tid] = false;
        for (int i = 0; i < 4; ++i) {
            block_derivs[i*PARTICLES_PER_BLOCK + tid] = fsal_g[4*idx + i];
        }
        if (collisional) {
            rng_draws[tid] = rng_draws_g[idx];
            v_tot[tid] = v_tot_g[idx];
            coll_rate[tid] = coll_rate_g[idx];
            // setup_boozer sized the first step from the orbit alone, so it
            // can reach past tmax; adjust_time bounds every later one
            if (block_t[tid] < block_tmax[tid]) {
                block_dt[tid] = min(block_dt[tid], block_tmax[tid] - block_t[tid]);
            }
        }
    }
    // each thread's state variable (build_state) and its compensation term
    const uint lo_idx = 4*particle + tid / PARTICLES_PER_BLOCK;
    const bool lo_valid = particle != NO_PARTICLE;
    float state_lo = lo_valid ? state_lo_g[lo_idx] : 0.0f;
    // the stage-0 derivatives just loaded are read by other threads
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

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
        // first-same-as-last slot written by adjust_time persists, and across
        // dispatches through fsal_g
        if (tid < (uint)PARTICLES_PER_BLOCK) {
            is_active[tid] = is_valid_arr[tid] &&
                             !(block_t[tid] >= block_tmax[tid] || has_left[tid]);
            // a kick changes v_par and mu after the last stage's derivative
            // became the next step's first, so collisional traces always
            // evaluate stage 0 afresh (as the CUDA collisional kernels do)
            needs_stage0[tid] = is_active[tid] && (block_t[tid] == 0.0f || collisional);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tg_count(needs_stage0[tid % PARTICLES_PER_BLOCK]) > 0) {
            dp5_one_step(0, x_temp, block_derivs, quadpts_arr, cell_index_start,
                         shape_fun_vals, block_t, block_dt, symmetry_exploited, state,
                         block_mu, needs_stage0, interp_pt, block_interpolants, saw,
                         state_lo, P, tid);
        }
        float solution_step = 0.0f;  // the last stage's: the 5th-order solution's
        for (int stage = 1; stage < 7; ++stage) {
            solution_step = dp5_one_step(stage, x_temp, block_derivs, quadpts_arr,
                                         cell_index_start, shape_fun_vals, block_t, block_dt,
                                         symmetry_exploited, state, block_mu, is_active,
                                         interp_pt, block_interpolants, saw, state_lo, P,
                                         tid);
        }
        adjust_time(block_t, block_t_lo, block_dt, block_tmax, state, block_derivs, x_temp,
                    has_left, block_dtmax, is_valid_arr, block_interpolants, block_mu,
                    rng_draws, v_tot, coll_rate, coll, particle, solution_step,
                    state_lo, P, tid);
        // orders adjust_time's reads of derivs, and its first-same-as-last
        // copy, before the next step's writes by other threads
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    if (lo_valid) {
        state_lo_g[lo_idx] = state_lo;
    }
    if (is_valid) {
        for (int i = 0; i < 4; ++i) {
            state_g[4*idx + i] = state[i*PARTICLES_PER_BLOCK + tid];
        }
        t_g[idx] = block_t[tid];
        t_lo_g[idx] = block_t_lo[tid];
        for (int i = 0; i < 4; ++i) {
            fsal_g[4*idx + i] = block_derivs[i*PARTICLES_PER_BLOCK + tid];
        }
        dt_g[idx] = block_dt[tid];
        has_left_g[idx] = has_left[tid] ? 1 : 0;
        if (collisional) {
            mu_g[idx] = block_mu[tid];
            rng_draws_g[idx] = rng_draws[tid];
            v_tot_g[idx] = v_tot[tid];
            coll_rate_g[idx] = coll_rate[tid];
        }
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

    int n = n_table_interpolants(P);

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
                state, quadpts_arr, block_t, block_dt, is_valid_arr, interp_pt, 0.0f, P, tid);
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
                state, block_derivs, block_t, block_dt, is_valid_arr, interp_pt, 0.0f, P, tid);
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

// The collision building blocks, one item per thread, for the tests; mode
// selects which (must match CollTestMode in metal_wrapper.mm):
//   0 Philox4x32-10: in_u (ctr.x, ctr.y, ctr.z, ctr.w, key.x, key.y) -> out_u 4 words
//   1 chandrasekhar: in_f x -> out_f (erf x, G, G')
//   2 coefficients:  in_f (v, s) -> out_f (D_par, dD_par/dv, nu_D, K, v_cutoff, ok)
//   3 kick:          in_f (v, xi, s, h, n_kicks) -> out_f (v, xi), out_u draws;
//                    stream = item index, draws counted from 0
//   4 normals:       in_u (stream, draw) -> out_f the pair that draw yields
kernel void test_collisions(device const float* in_f [[buffer(0)]],
                            device const uint* in_u [[buffer(1)]],
                            device float* out_f [[buffer(2)]],
                            device uint* out_u [[buffer(3)]],
                            device const float* coll [[buffer(4)]],
                            constant TraceParams& P [[buffer(5)]],
                            constant int& mode [[buffer(6)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= (uint)P.nparticles) {
        return;
    }
    if (mode == 0) {
        device const uint* a = in_u + 6*gid;
        const uint4 r = philox4x32_10(uint4(a[0], a[1], a[2], a[3]), uint2(a[4], a[5]));
        for (int i = 0; i < 4; ++i) {
            out_u[4*gid + i] = r[i];
        }
    } else if (mode == 1) {
        float erf_x, G, Gp;
        chandrasekhar(in_f[gid], erf_x, G, Gp);
        out_f[3*gid + 0] = erf_x;
        out_f[3*gid + 1] = G;
        out_f[3*gid + 2] = Gp;
    } else if (mode == 2) {
        CollCoefficients c;
        const bool ok = collision_coefficients(in_f[2*gid], in_f[2*gid + 1], coll, P, c);
        out_f[6*gid + 0] = ok ? c.D_par : 0.0f;
        out_f[6*gid + 1] = ok ? c.dD_par_dv : 0.0f;
        out_f[6*gid + 2] = ok ? c.nu_D : 0.0f;
        out_f[6*gid + 3] = ok ? c.K : 0.0f;
        out_f[6*gid + 4] = ok ? c.v_cutoff : 0.0f;
        out_f[6*gid + 5] = ok ? 1.0f : 0.0f;
    } else if (mode == 3) {
        device const float* a = in_f + 5*gid;
        float v = a[0], xi = a[1];
        uint draw = 0;
        for (int k = 0; k < (int)a[4]; ++k) {
            float2 rates;  // the trace kernel's report, unused here
            collision_kick(v, xi, a[2], a[3], draw, gid, coll, P, rates);
        }
        out_f[2*gid + 0] = v;
        out_f[2*gid + 1] = xi;
        out_u[gid] = draw;
    } else if (mode == 4) {
        const float2 z = normal_pair(in_u[2*gid + 1], in_u[2*gid], P);
        out_f[2*gid + 0] = z.x;
        out_f[2*gid + 1] = z.y;
    }
}
