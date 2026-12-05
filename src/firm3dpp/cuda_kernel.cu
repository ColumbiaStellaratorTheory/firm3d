#include <cuda_runtime.h>
#include "tracing.h"
#include <math.h>
using std::shared_ptr;
using std::vector;
namespace py = pybind11;
#include "collisions.h"
#include <curand_kernel.h>
#include <algorithm>
#include <type_traits>

#define THREADS_PER_BLOCK 32
#define PARTICLES_PER_BLOCK 8
#define FULL_MASK 0xffffffff

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
   if (code != cudaSuccess)
   {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}

// enum used for templating
// https://stackoverflow.com/questions/9116267/how-can-i-use-an-enumeration-as-a-template-parameter
// The *Coll ids are the collisional counterparts of GC_CartesianVacuum,
// GC_BoozerVacuum and GC_Boozer: same equations of motion, but the rhs also
// hands the step controller what the collision kick needs (|B| always, and
// the flux label in Cartesian coordinates, where the state does not carry
// it). They are separate ids rather than a runtime flag so the collisionless
// kernels keep their deriv and interpolant counts, and their occupancy.

enum class RHS {GC_CartesianVacuum, GC_BoozerVacuum, GC_Boozer, GC_BoozerVacuumSAW, GC_BoozerNoKSAW, FO_Cartesian};

enum class CoordSys {Cartesian, Boozer};


template<RHS id>
__host__ __device__ constexpr CoordSys map_rhs_to_coord(){
    if constexpr(id == RHS::GC_BoozerVacuum || id == RHS::GC_Boozer || id == RHS::GC_BoozerVacuumSAW || id == RHS::GC_BoozerNoKSAW){
        return CoordSys::Boozer;
    } else if constexpr (id == RHS::GC_CartesianVacuum || id == RHS::FO_Cartesian) {
        return CoordSys::Cartesian;
    }
}

template<RHS id, bool coll>
__host__ __device__ constexpr int map_rhs_to_n_interpolants(){
    if constexpr(id == RHS::GC_CartesianVacuum){
        return 7 + (coll ? 1 : 0); // add a column for the flux label
    } else if constexpr(id == RHS::GC_BoozerVacuum){
        return 6;
    } else if constexpr(id == RHS::GC_Boozer){
        return 12;
    } else if constexpr(id == RHS::GC_BoozerVacuumSAW || id == RHS::GC_BoozerNoKSAW){
        return 10;
    } else if constexpr(id == RHS::FO_Cartesian){
        return 4;
    }
}

// each rhs needs a different number of outputs.
// GC rhs need 4 derivative components, Cartesian tracing needs to track the signed distance fn to boundary
// The collisional rhs additionally carry |B| at the evaluation point, and in
// Cartesian coordinates the flux label, which the kick reads from the last
// stage rather than interpolating a second time.
template<RHS id, bool coll>
__host__ __device__ constexpr int map_rhs_to_n_deriv_outputs(){
    if constexpr(id == RHS::GC_BoozerVacuum || id == RHS::GC_Boozer || id == RHS::GC_BoozerVacuumSAW || id == RHS::GC_BoozerNoKSAW){
        return 4 + (coll ? 1 : 0);
    } else if constexpr(id == RHS::GC_CartesianVacuum){
        return 5 + (coll ? 2 : 0);
    } else if constexpr(id == RHS::FO_Cartesian){
        return 7;
    }
}


// guiding center has 4 state elements, full orbit has 6
template<RHS id>
__host__ __device__ constexpr int map_rhs_to_n_state_elts(){
    if constexpr(id == RHS::FO_Cartesian){
        return 6;
    } else {
        return 4;
    }
}

// this is a helper function to convert python arrays to C++ arrays
template <typename T>
__host__ T* create_array(py::array_t<T> x){
    py::buffer_info buf = x.request();
    T* arr = static_cast<T*>(buf.ptr);
    return arr;
}

// helper for static shared arrays
template<typename T, int N, int tag>
__device__ __forceinline__ T* block_scratch(){
    __shared__ T buf[N];
    return buf;
}

/* below are declarations of data that are stored in the constant memory cache on the GPU
 * they are referenced like global variables and need to be set here, or copied to before the kernel is launched
 * accesses to constant memory are serialized and broadcasted across a warp
 * used when data doesn't change for the lifetime of the program and all threads use the same value
 */

// position weights for Dormand-Prince 5 timesteps
__constant__ double dp5_wgts[7][7] = {
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {1.0/5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    {3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0},
    {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0, 0.0},
    {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0, 0.0},
    {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0,-5103.0 / 18656.0, 0.0, 0.0},
    {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0}
};
// position weights for Dormand-Prince 5 timesteps
__constant__ double dp5_t_wgts[7] = {
    0.0, 1.0/5.0, 3.0/10.0, 4.0/5.0, 8.0/9.0, 1.0, 1.0
};

// error estimation weights for Dormand-Prince 5 timesteps
__constant__ double bhat_wgts[7] = {
    71.0/57600.0, 0.0, -71.0/16695.0, 71.0/1920.0,
    -17253.0/339200.0, 22.0/525.0, -1.0/40.0
};

// each RHS has an associated 3 dimensional coordinates system (x1, x2, x3)
// grid information for all 3 dimensions of the interpolant start, end, n_pts, 1/grid_size
__constant__ double grid_ranges_d[12];

// store the particle's mass, charge, absolute and relative tolerances for timestepping
__constant__ double mass_d, charge_d, atol_d, rtol_d;
__constant__ int n_x2_d, n_x3_d, n_x23_d; // stores the number of interpolant cells in x2 and x3 direction, along with their product
__constant__ int nparticles_d; // number of particles being traced
__constant__ double v_total_d; // initial velocity

__constant__ double psi0_d; // used for Boozer RHS only
__constant__ double inv_psi0_d; // used for Boozer RHS only, precompute 1 / psi0_d
__constant__ double inv_psi0_charge_d; // used for Boozer RHS only, precompute 1 / (charge_d * psi0_d)
__constant__ double saw_srange_d[4]; // used for SAW RHS only

__constant__ bool rescale_abstol_var_d = true;
__constant__ bool is_test_d = false;

// the thermal backgrounds the collision kick reads, and the base RNG seed.
// coll_n_backgrounds_d is 0 unless a collisional launch uploaded profiles,
// which disables the kick even in a collisional kernel.
__constant__ ThermalBackgroundView coll_backgrounds_d[COLL_MAX_SPECIES];
__constant__ int coll_n_backgrounds_d = 0;
__constant__ unsigned long long coll_seed_d = 0;

__constant__ int coll_n_pts_d[COLL_MAX_SPECIES];
__constant__ double coll_s_min_d[COLL_MAX_SPECIES];
__constant__ double coll_s_max_d[COLL_MAX_SPECIES];
__constant__ double coll_mass_d[COLL_MAX_SPECIES];
__constant__ double coll_charge_d[COLL_MAX_SPECIES];

// global counter for workstealing
__device__ int next_particle_d;

// interpolate performs tricubic interpolation in the r, phi, z coordinates
// which we assume is on a regular grid
// the name of these coordinates only reflects the original cylindircal coordinates
// this function works in general
//
// the n interpolant elements are written to out in order
// interpolant data is stored in data in 64 interpolation pt windows
// with n contiguous entries at each point
//
// shape values are precomputed in build_state and here we are computing the needed inner product
// cell_index_start stores the grid index for interpolation in the r, phi, z coordinates
// r_shape, phi_shape, z_shape store shape function elements
// nphi and nz indicate how many grid pts there are in phi and z directions
//
template <typename T, int n, int n_actual=n> __device__ void interpolate(T*  out, const T* __restrict__ data, const int* __restrict__ cell_index_start,
    const T* __restrict__ shape_fun_vals, const bool* __restrict__ is_valid){

    // map T to the vector type to reduce load instructions
    using T2 = typename std::conditional<std::is_same<T, double>::value, double2, float2>::type;

    const int g  = threadIdx.x % 8; // [0,1,...,7, 0,1,...,7] 8 threads per particle
    const int jj = g / 2;          //  [0,0,1,1,2,2,3,3] 

    // each thread gets k0 = 0 or 2 and is responsible for k0 and k0+1 so its data is 2 contiguous values
    const int k0 = 2 * (g % 2);    //  [0,2,0,2,0,2,0,2]  

    // 8 threads per particles, iterate over particles in the block
    for(int p=threadIdx.x / 8; p<PARTICLES_PER_BLOCK; p+= THREADS_PER_BLOCK/8){
        // cell_ids from build_state
        const int i = cell_index_start[3*p];
        const int j = cell_index_start[3*p + 1];
        const int k = cell_index_start[3*p + 2];

        const int base_offset = 64*n*(i*n_x2_d*n_x3_d + j*n_x3_d + k) + 4*jj + k0;

        // read the j,k shape values for this particle and thread
        const T shape_j = shape_fun_vals[(4 + jj)*PARTICLES_PER_BLOCK + p];
        const T shape_jk1 = shape_fun_vals[(8 + k0)*PARTICLES_PER_BLOCK + p] * shape_j;
        const T shape_jk2 = shape_fun_vals[(8 + k0 + 1)*PARTICLES_PER_BLOCK + p] * shape_j;

        // if the particle is invalid, do nothing
        const bool p_valid = is_valid[p];
        
        // iterate over the number of interpolants
        for(int zz=0; zz<n_actual; ++zz){
            T local_val = 0.0; //local accumulator
            if(p_valid){ // only perform useful interpolation
                // this thread is responsible for 8 elements of the 64 element inner product
                // for fixed jj above, kk = k0 and k0+1, and ii 0 through 3
                for(int ii=0; ii<4; ++ii) {
                    const T shape_i = shape_fun_vals[ii*PARTICLES_PER_BLOCK + p];
                    // now read the values for k0 and k0+1 simulataneously
                    // they live at 
                    //  64*n*(i*n_x2_d * n_x3_d + j*n_x3_d + k) + 16*ii + 4*jj + k0  + 64*zz
                    //  64*n*(i*n_x2_d * n_x3_d + j*n_x3_d + k) + 16*ii + 4*jj + k0 + 1  + 64*zz
                    //  they are contiguous
                    const T2 c = *reinterpret_cast<const T2*>(data + base_offset + 16*ii + 64*zz);
                    local_val += shape_i * (shape_jk1 * c.x + shape_jk2 * c.y);
                }
            }

            // warp reduction down to 4 elements (one per particle)
            for (int offset = 4; offset > 0; offset /= 2) {
                local_val += __shfl_down_sync(FULL_MASK, local_val, offset);
            }
            // one thread per particle writes the result, used by calc_derivs
            if(threadIdx.x % 8 == 0 && p_valid){
                out[PARTICLES_PER_BLOCK*zz + p] = local_val;
            }
        }
    }
}

template<typename T>
__forceinline__ __host__ __device__ void gc_cartesian_vacuum_xdot(T B_x, T B_y, T B_z, T GradAbsB_x, T GradAbsB_y, T GradAbsB_z, T AbsB, T mu, T x, T y, T z, T v_par, 
    T* __restrict__ x_dot, T* __restrict__ y_dot, T* __restrict__ z_dot, T* __restrict__ v_par_dot, T charge=T(charge_d), T mass=T(mass_d)){

    T half_v_perp2 = mu*AbsB;
    T fak1 = (v_par/AbsB); 
    T fak2 = (T(mass)/(T(charge)*pow(AbsB, 3)))*(half_v_perp2 + v_par*v_par);

    T BcrossGradAbsB_elt = B_y*GradAbsB_z - B_z*GradAbsB_y;
    x_dot[0] = fak1*B_x + fak2*BcrossGradAbsB_elt;
    BcrossGradAbsB_elt = B_z*GradAbsB_x - B_x*GradAbsB_z;
    y_dot[0] = fak1*B_y + fak2*BcrossGradAbsB_elt;
    BcrossGradAbsB_elt = B_x*GradAbsB_y - B_y*GradAbsB_x;
    z_dot[0] = fak1*B_z + fak2*BcrossGradAbsB_elt;
    v_par_dot[0] = -mu*(B_x*GradAbsB_x + B_y*GradAbsB_y + B_z*GradAbsB_z)/AbsB;
}

// calc_derivs implementation for guiding center cartesian vacuum tracing
// id selects the collisionless or the collisional instantiation, which differ
// only in the deriv stride and in the two extra columns the kick reads.
template <typename T, RHS id, bool coll>
__device__ void rhs_GC_CartesianVacuum(T* __restrict__ derivs, const T* __restrict__ x_temp, const T* __restrict__ block_interpolants, const bool* __restrict__ symmetry_exploited, const T* __restrict__ mu){
    constexpr int nout = map_rhs_to_n_deriv_outputs<id, coll>();

    T x = x_temp[1*PARTICLES_PER_BLOCK];
    T y = x_temp[2*PARTICLES_PER_BLOCK];
    T z = x_temp[3*PARTICLES_PER_BLOCK];
    T v_par = x_temp[4*PARTICLES_PER_BLOCK];

    T B_r = block_interpolants[0*PARTICLES_PER_BLOCK];
    T B_phi = block_interpolants[1*PARTICLES_PER_BLOCK];
    T B_z = block_interpolants[2*PARTICLES_PER_BLOCK];
    T GradAbsB_r = block_interpolants[3*PARTICLES_PER_BLOCK];
    T GradAbsB_phi = block_interpolants[4*PARTICLES_PER_BLOCK];
    T GradAbsB_z = block_interpolants[5*PARTICLES_PER_BLOCK];

    T sign = symmetry_exploited[0] ? (T)-1.0 : (T)1.0;
    B_r *= sign;
    GradAbsB_phi *= sign;
    GradAbsB_z *= sign;

    T inv_r = rhypot(x, y);
    T cos_phi = x*inv_r;
    T sin_phi = y*inv_r;
    T B_x = cos_phi * B_r - sin_phi * B_phi;
    T B_y = sin_phi * B_r + cos_phi * B_phi;
    T GradAbsB_x = cos_phi * GradAbsB_r - sin_phi * GradAbsB_phi;
    T GradAbsB_y = sin_phi * GradAbsB_r + cos_phi * GradAbsB_phi;

    T AbsB = sqrt(B_x*B_x + B_y*B_y + B_z*B_z);
    gc_cartesian_vacuum_xdot<T>(B_x, B_y, B_z, GradAbsB_x, GradAbsB_y, GradAbsB_z, AbsB, mu[0], x, y, z, v_par,
        &derivs[0*PARTICLES_PER_BLOCK], &derivs[1*PARTICLES_PER_BLOCK], &derivs[2*PARTICLES_PER_BLOCK], &derivs[3*PARTICLES_PER_BLOCK]);
    derivs[4*PARTICLES_PER_BLOCK] = block_interpolants[6*PARTICLES_PER_BLOCK]; // boundary dist fn

    // if collisions are turned on, write out AbsB and the flux label interpolant
    if constexpr (coll){
        derivs[5*PARTICLES_PER_BLOCK] = AbsB;
        derivs[6*PARTICLES_PER_BLOCK] = block_interpolants[7*PARTICLES_PER_BLOCK]; // flux label
    }

}

template<typename T>
__forceinline__ __host__ __device__ void gc_boozer_vacuum_xdot(T modB, T dmodBds, T dmodBdtheta, T dmodBdzeta, T G, T iota, T mu, T x1, T x2, T v_par,
                                                T* __restrict__ x1_dot, T* __restrict__ x2_dot, T* __restrict__ zeta_dot, T* __restrict__ v_par_dot,
                                                T mass=T(mass_d), T inv_psi0_charge=T(inv_psi0_charge_d)){
    T inv_s = rhypot(x1, x2);

    T modB_inv_G = modB / G;

    T fak1 = mass*(v_par*v_par/modB + mu) * inv_psi0_charge_d;
    T sdot = -dmodBdtheta*fak1;
    T zetadot = v_par*modB_inv_G;
    T tdot = dmodBds*fak1 + iota*zetadot;

    x1_dot[0] = sdot*x1*inv_s - x2*tdot;
    x2_dot[0] = sdot*x2*inv_s + x1*tdot;
    zeta_dot[0] = zetadot;
    v_par_dot[0] = -(iota*dmodBdtheta + dmodBdzeta)*mu*modB_inv_G;
}


// calc_derivs implementation for guiding center boozer vacuum tracing
template <typename T, RHS id, bool coll>
__device__ void rhs_GC_BoozerVacuum(T* __restrict__ derivs, const T* __restrict__ x_temp, const T* __restrict__ block_interpolants, const bool* __restrict__ symmetry_exploited, const T* __restrict__ mu){
    constexpr int nout = map_rhs_to_n_deriv_outputs<id, coll>();

    T x1 = x_temp[1*PARTICLES_PER_BLOCK];
    T x2 = x_temp[2*PARTICLES_PER_BLOCK];

    T inv_s = rhypot(x1, x2);
    T v_par = x_temp[4*PARTICLES_PER_BLOCK];

    T modB = block_interpolants[0*PARTICLES_PER_BLOCK];
    T dmodBds = block_interpolants[1*PARTICLES_PER_BLOCK];
    T dmodBdtheta = block_interpolants[2*PARTICLES_PER_BLOCK];
    T dmodBdzeta = block_interpolants[3*PARTICLES_PER_BLOCK];
    T G = block_interpolants[4*PARTICLES_PER_BLOCK];
    T iota = block_interpolants[5*PARTICLES_PER_BLOCK];
    T mu_val = mu[0];

    T sign = symmetry_exploited[0] ? (T)-1.0 : (T)1.0;
    dmodBdtheta *= sign;
    dmodBdzeta *= sign;

    gc_boozer_vacuum_xdot<T>(modB, dmodBds, dmodBdtheta, dmodBdzeta, G, iota,
        mu_val, x1, x2, v_par,
        &derivs[0*PARTICLES_PER_BLOCK], &derivs[1*PARTICLES_PER_BLOCK], &derivs[2*PARTICLES_PER_BLOCK], &derivs[3*PARTICLES_PER_BLOCK]);

    // if collisions are turned on, write out the magnetic field magnitude
    if constexpr (coll){
        derivs[4*PARTICLES_PER_BLOCK] = modB;
    }

}

template<typename T>
__forceinline__ __host__ __device__ void gc_boozer_xdot(T modB, T dmodBdpsi, T dmodBdtheta, T dmodBdzeta, T G, T dGdpsi, T I, T dIdpsi, T iota, T K, T dKdtheta, T dKdzeta,
                                            T mu, T x1, T x2, T v_par,
                                            T* __restrict__ x1_dot, T* __restrict__ x2_dot, T* __restrict__ zeta_dot, T* __restrict__ v_par_dot,
                                            T mass=T(mass_d), T charge=T(charge_d), T inv_psi0=T(inv_psi0_d), T inv_psi0_charge=T(inv_psi0_charge_d)){

    // General guiding center equations (mode='gc')
    // C = - m v|| K,zeta /|B| - q iota + m v|| G' / |B|
    // F = - m v|| K,theta /|B| + q + m v|| I' / |B|
    // D = (F G - C I) / iota

    T mass_vpar_modB = mass * v_par / modB;

    T C = mass_vpar_modB * (-dKdzeta  + dGdpsi) - charge * iota;
    T F = mass_vpar_modB * (-dKdtheta + dIdpsi) + charge ;
    T inv_D_iota = 1 / (F * G - C * I);

    T fak1 = mass_vpar_modB * v_par + mass * mu;

    // sdot = (I |B|,zeta - G |B|,theta) m (v||^2/|B| + mu) / (iota D psi0)
    T sdot = (I * dmodBdzeta - G * dmodBdtheta) * fak1 * inv_D_iota * inv_psi0_d;

    // tdot = ((G |B|,psi - K |B|,zeta) m (v||^2/|B| + mu) - C v|| |B|) / (iota D)
    T tdot = ((G * dmodBdpsi - K * dmodBdzeta) * fak1 - C * v_par * modB) * inv_D_iota;

    // zetadot = (F v|| |B| - (|B|,psi I - |B|,theta K) m (v||^2/|B| + mu)) / (iota D)
    T zetadot = (F * v_par * modB - (dmodBdpsi * I - dmodBdtheta * K) * fak1) * inv_D_iota;

    // v||dot = (C |B|,theta - F |B|,zeta) mu |B| / (iota D)
    T vpardot = (C * dmodBdtheta - F * dmodBdzeta) * mu * modB * inv_D_iota;

    T inv_s = rhypot(x1, x2);
    x1_dot[0] = sdot*x1*inv_s - x2*tdot;
    x2_dot[0] = sdot*x2*inv_s + x1*tdot;
    zeta_dot[0] = zetadot;
    v_par_dot[0] = vpardot;
}


// calc_derivs implementation for general guiding center Boozer tracing (with K != 0)
// The equations in this function match those for the CPU tracing at
// tracing.cpp::GuidingCenterBoozerRHS
template<typename T, RHS id, bool coll>
__device__ void rhs_GC_Boozer(T* __restrict__ derivs, const T* __restrict__ x_temp, const T* __restrict__ block_interpolants, const bool* __restrict__ symmetry_exploited, const T* __restrict__ mu){
    constexpr int nout = map_rhs_to_n_deriv_outputs<id, coll>();

    T x1 = x_temp[1*PARTICLES_PER_BLOCK];
    T x2 = x_temp[2*PARTICLES_PER_BLOCK];

    T inv_s = rhypot(x1, x2);
    T zeta = x_temp[3*PARTICLES_PER_BLOCK];
    T v_par = x_temp[4*PARTICLES_PER_BLOCK];

    T modB = block_interpolants[0*PARTICLES_PER_BLOCK];
    T dmodBdpsi = block_interpolants[1*PARTICLES_PER_BLOCK] * T(inv_psi0_d);
    T dmodBdtheta = block_interpolants[2*PARTICLES_PER_BLOCK];
    T dmodBdzeta = block_interpolants[3*PARTICLES_PER_BLOCK];
    T G = block_interpolants[4*PARTICLES_PER_BLOCK];
    T dGdpsi = block_interpolants[5*PARTICLES_PER_BLOCK] * T(inv_psi0_d);
    T I = block_interpolants[6*PARTICLES_PER_BLOCK];
    T dIdpsi = block_interpolants[7*PARTICLES_PER_BLOCK] * T(inv_psi0_d);
    T iota = block_interpolants[8*PARTICLES_PER_BLOCK];
    T K = block_interpolants[9*PARTICLES_PER_BLOCK];
    T dKdtheta = block_interpolants[10*PARTICLES_PER_BLOCK];
    T dKdzeta = block_interpolants[11*PARTICLES_PER_BLOCK];

    T mu_val = mu[0];

    T sign = symmetry_exploited[0] ? (T)-1.0 : (T)1.0;
    dmodBdtheta *= sign;
    dmodBdzeta *= sign;
    K *= sign;

    gc_boozer_xdot<T>(modB, dmodBdpsi, dmodBdtheta, dmodBdzeta, G, dGdpsi, I, dIdpsi, iota, K, dKdtheta, dKdzeta,
        mu_val, x1, x2, v_par,
        &derivs[0*PARTICLES_PER_BLOCK], &derivs[1*PARTICLES_PER_BLOCK], &derivs[2*PARTICLES_PER_BLOCK], &derivs[3*PARTICLES_PER_BLOCK]);

    // if collisions are turned on, write out the magnitude of the magnetic field
    if constexpr (coll){
        derivs[4*PARTICLES_PER_BLOCK] = modB;
    }
};

template<typename T>
__forceinline__ __device__ __host__ void gc_boozer_vacuum_saw_xdot(T modB, T dmodBdpsi, T dmodBdtheta, T dmodBdzeta, T G, T dGdpsi, T I, T dIdpsi, T iota,
    T mu, T x1, T x2, T v_par, T saw_dphidpsi, T saw_dphidtheta, T saw_dphidzeta, T saw_alphadot_G, T saw_dalphadpsi_G, T saw_dalphadtheta_G,
    T* __restrict__ x1_dot, T* __restrict__ x2_dot, T* __restrict__ zeta_dot, T* __restrict__ v_par_dot,
    T mass=T(mass_d), T charge=T(charge_d), T inv_psi0=T(inv_psi0_d), T inv_psi0_charge=T(inv_psi0_charge_d)){

    T s = hypot(x1, x2);
    T inv_s = rhypot(x1, x2);
    T cos_theta = x1 * inv_s;
    T sin_theta = x2 * inv_s;
    
    T vpar_over_modB = v_par / modB;
    T vpar_modB_over_G = v_par*modB / G;
    T fak1_over_q = mass * (v_par*vpar_over_modB + mu) / charge;

    T iota_minus_dalphadpsi_G = iota - saw_dalphadpsi_G;

    T sdot = (-dmodBdtheta*fak1_over_q + saw_dalphadtheta_G*vpar_modB_over_G - saw_dphidtheta) * inv_psi0;
    T tdot = (dmodBdpsi*fak1_over_q) + iota_minus_dalphadpsi_G*vpar_modB_over_G + saw_dphidpsi;

    x1_dot[0] = sdot*cos_theta - (x2 * tdot);
    x2_dot[0] = sdot*sin_theta + (x1 * tdot);
    zeta_dot[0] = vpar_modB_over_G;
    v_par_dot[0] = -modB/(G*mass) * (mass*mu*(dmodBdzeta + saw_dalphadtheta_G*dmodBdpsi \
                + dmodBdtheta*iota_minus_dalphadpsi_G) + charge*(saw_alphadot_G \
                + saw_dalphadtheta_G*saw_dphidpsi + iota_minus_dalphadpsi_G*saw_dphidtheta + saw_dphidzeta)) \
                + vpar_over_modB * (dmodBdtheta*saw_dphidpsi - dmodBdpsi*saw_dphidtheta);
}


// calc_derivs implementation for guiding center boozer vacuum tracing with Shear Alfven Waves
template <typename T, RHS id, bool coll>
__device__ void rhs_GC_BoozerVacuumSAW(T* __restrict__ derivs, const T* __restrict__ x_temp, const T* __restrict__ block_interpolants, const bool* __restrict__ symmetry_exploited, const T* __restrict__ mu,
                                         T saw_omega, int* saw_m, int* saw_n, T* saw_phihats, int saw_nharmonics, const bool* __restrict__ is_valid){
    constexpr int nout = map_rhs_to_n_deriv_outputs<id, coll>();
    const int tid = threadIdx.x % 4; // [0,3]

    for(int p=threadIdx.x / 4; p<PARTICLES_PER_BLOCK; p+= THREADS_PER_BLOCK/4){
        T time = x_temp[p];
        T x1 = x_temp[1*PARTICLES_PER_BLOCK + p];
        T x2 = x_temp[2*PARTICLES_PER_BLOCK + p];

        T s = hypot(x1, x2);
        T inv_s = rhypot(x1, x2);
        T cos_theta = x1 * inv_s;
        T sin_theta = x2 * inv_s;
        T theta = atan2(x2, x1);

        T zeta = x_temp[3*PARTICLES_PER_BLOCK+p];
        T v_par = x_temp[4*PARTICLES_PER_BLOCK+p];

        T modB = block_interpolants[0*PARTICLES_PER_BLOCK+p];
        T dmodBdpsi = block_interpolants[1*PARTICLES_PER_BLOCK+p] * T(inv_psi0_d);
        T dmodBdtheta = block_interpolants[2*PARTICLES_PER_BLOCK+p];
        T dmodBdzeta = block_interpolants[3*PARTICLES_PER_BLOCK+p];
        T G = block_interpolants[4*PARTICLES_PER_BLOCK+p];
        T dGdpsi = block_interpolants[5*PARTICLES_PER_BLOCK+p] * T(inv_psi0_d);
        T I = block_interpolants[6*PARTICLES_PER_BLOCK+p];
        T dIdpsi = block_interpolants[7*PARTICLES_PER_BLOCK+p] * T(inv_psi0_d);
        T iota = block_interpolants[8*PARTICLES_PER_BLOCK+p];
        T diotadpsi = block_interpolants[9*PARTICLES_PER_BLOCK+p] * T(inv_psi0_d);
        T mu_val = mu[p];

        T sign = symmetry_exploited[p] ? (T)-1.0 : (T)1.0;
        dmodBdtheta *= sign;
        dmodBdzeta *= sign;

        // accumulate over harmonics
        int s_index = (s - saw_srange_d[0]) / (saw_srange_d[3]);
        s_index = min(s_index, (int)saw_srange_d[2]-1);
        T s_diff = s - s_index*saw_srange_d[3];

        // rhs values from SAW
        T dphidpsi = 0.0;
        T dphidtheta = 0.0;
        T dphidzeta = 0.0;

        T dalphadpsi_G = 0.0;
        T dalphadtheta_G = 0.0;
        T alphadot_G = 0.0;

        int phihat_offset_next = min(s_index+1, (int)saw_srange_d[2]-1)*saw_nharmonics;
        int phihat_offset = s_index*saw_nharmonics;

        if (is_valid[p]){
            for(int i=tid; i<saw_nharmonics; i+=4){
                T left_phihat = saw_phihats[phihat_offset + i];
                T right_phihat = saw_phihats[phihat_offset_next + i];
                T s_slope = (right_phihat - left_phihat) / saw_srange_d[3];

                int m = saw_m[i];
                int n = saw_n[i];

                T iota_mn = iota * m - n;
                T dalpha_fac_dpsi = diotadpsi * m;

                // compute cos and sin at once
                T pt_cos, pt_sin;
                sincos(m*theta - n*zeta + saw_omega*time, &pt_sin, &pt_cos);

                T phihat_i = left_phihat + s_slope*(s_diff);
                T phi_i = phihat_i * pt_sin;
                T dphidpsi_i = s_slope * pt_sin * T(inv_psi0_d);
                T dphidtheta_i = phihat_i * pt_cos * m;
                T dphidzeta_i = -phihat_i * pt_cos * n;

                T alphadot_i = -phihat_i * pt_cos * iota_mn;
                T dalphadpsi_i = -dphidpsi_i * iota_mn - phi_i*dalpha_fac_dpsi;
                T dalphadtheta_i = -dphidtheta_i * iota_mn;

                dphidpsi += dphidpsi_i;
                dphidtheta += dphidtheta_i;
                dphidzeta += dphidzeta_i;

                alphadot_G += alphadot_i;
                dalphadpsi_G += dalphadpsi_i;
                dalphadtheta_G += dalphadtheta_i;
            }
        }
        T inv_omega = 1 / saw_omega;
        dalphadtheta_G *= inv_omega;
        dalphadpsi_G *= inv_omega;

        // we have now accumulated the contributions from all harmonics
        // reduce across the 4 threads working together on the same particle
        for (int offset = 2; offset > 0; offset /= 2) {
            dphidpsi += __shfl_down_sync(FULL_MASK, dphidpsi, offset);
            dphidtheta += __shfl_down_sync(FULL_MASK, dphidtheta, offset);
            dphidzeta += __shfl_down_sync(FULL_MASK, dphidzeta, offset);
            alphadot_G += __shfl_down_sync(FULL_MASK, alphadot_G, offset);
            dalphadpsi_G += __shfl_down_sync(FULL_MASK, dalphadpsi_G, offset);
            dalphadtheta_G += __shfl_down_sync(FULL_MASK, dalphadtheta_G, offset);
        }

        if(tid == 0 && is_valid[p]){

            gc_boozer_vacuum_saw_xdot<T>(modB, dmodBdpsi, dmodBdtheta, dmodBdzeta, G, dGdpsi, I, dIdpsi, iota,
                mu_val, x1, x2, v_par, dphidpsi, dphidtheta, dphidzeta, alphadot_G, dalphadpsi_G, dalphadtheta_G,
                &derivs[0*PARTICLES_PER_BLOCK + p], &derivs[1*PARTICLES_PER_BLOCK + p], &derivs[2*PARTICLES_PER_BLOCK + p], &derivs[3*PARTICLES_PER_BLOCK + p]);

            // if collisions are turned on, write out the magnitude of the magnetic field
            if constexpr (coll){
                derivs[4*PARTICLES_PER_BLOCK + p] = modB;
            }
        }

    }
};

template<typename T>
__forceinline__ __host__ __device__ void gc_boozer_nok_saw_xdot(T modB, T dmodBdpsi, T dmodBdtheta, T dmodBdzeta, T G, T dGdpsi, T I, T dIdpsi, T iota,
    T mu, T x1, T x2, T v_par, T saw_dphidpsi, T saw_dphidtheta, T saw_dphidzeta, T saw_alpha, T saw_alphadot, T saw_dalphadpsi, T saw_dalphadtheta, T saw_dalphadzeta,
    T* __restrict__ x1_dot, T* __restrict__ x2_dot, T* __restrict__ zeta_dot, T* __restrict__ v_par_dot,
    T mass=T(mass_d), T charge=T(charge_d), T inv_psi0=T(inv_psi0_d), T inv_psi0_charge=T(inv_psi0_charge_d)){
    T s = hypot(x1, x2);
    T inv_s = rhypot(x1, x2);
    T cos_theta = x1 * inv_s;
    T sin_theta = x2 * inv_s;

    T vpar_over_modB = v_par / modB;
    T fak1 = mass*(v_par*vpar_over_modB + mu);
    T iota_minus_alpha_dGdpsi = iota - saw_alpha*dGdpsi;
    T alpha_dIdpsi = saw_alpha*dIdpsi;

    T denom = 1 / (charge*(G + I*iota_minus_alpha_dGdpsi + saw_alpha*G*dIdpsi)
            + mass*vpar_over_modB * (-dGdpsi*I + G*dIdpsi));

    T sdot = (-G*saw_dphidtheta*charge + I*saw_dphidzeta*charge + modB*charge*v_par*(saw_dalphadtheta*G-saw_dalphadzeta*I) + (-dmodBdtheta*G + dmodBdzeta*I)*fak1)*T(inv_psi0_d)*denom;
    T tdot = (G*charge*saw_dphidpsi + modB*charge*v_par*(-saw_dalphadpsi*G + iota_minus_alpha_dGdpsi) - dGdpsi*mass*v_par*v_par \
                    + dmodBdpsi*G*fak1)*denom;

    x1_dot[0] = sdot*cos_theta - x2*tdot;
    x2_dot[0] = sdot*sin_theta + x1*tdot;

    T one_dalphadpsiI_alphadIdpsi = 1 + saw_dalphadpsi*I + alpha_dIdpsi;
    zeta_dot[0] = (-I*(dmodBdpsi*mass*mu + saw_dphidpsi*charge) + modB*charge*v_par*one_dalphadpsiI_alphadIdpsi \
                    + mass*v_par*vpar_over_modB * (modB*dIdpsi - dmodBdpsi*I))*denom;
    v_par_dot[0] = (modB*charge/mass * ( -mass*mu * (dmodBdzeta*one_dalphadpsiI_alphadIdpsi \
                    + dmodBdpsi*(saw_dalphadtheta*G - saw_dalphadzeta*I) + dmodBdtheta*(iota_minus_alpha_dGdpsi - saw_dalphadpsi*G)) \
                    - charge*(saw_alphadot*(G + I*iota_minus_alpha_dGdpsi + G*saw_alpha*dIdpsi) \
                    + (saw_dalphadtheta*G - saw_dalphadzeta*I)*saw_dphidpsi \
                    + (iota_minus_alpha_dGdpsi - saw_dalphadpsi*G)*saw_dphidtheta \
                    + one_dalphadpsiI_alphadIdpsi*saw_dphidzeta)) \
                    + charge*vpar_over_modB * ((dmodBdtheta*G - dmodBdzeta*I)*saw_dphidpsi \
                    + dmodBdpsi*(I*saw_dphidzeta - G*saw_dphidtheta)) \
                    + v_par*(mass*mu*(dmodBdtheta*dGdpsi - dmodBdzeta*dIdpsi) \
                    + charge*(saw_alphadot*(dGdpsi*I-G*dIdpsi) + dGdpsi*saw_dphidtheta - dIdpsi*saw_dphidzeta)))*denom;
}


// calc_derivs implementation for guiding center boozer NoK tracing with Shear Alfven Waves
template <typename T, RHS id, bool coll>
__device__ void rhs_GC_BoozerNoKSAW(T* __restrict__ derivs, const T* __restrict__ x_temp, const T* __restrict__ block_interpolants, const bool* __restrict__ symmetry_exploited, const T* __restrict__ mu,
                                     T saw_omega, int* saw_m, int* saw_n, T* saw_phihats, int saw_nharmonics, const bool* __restrict__ is_valid){
    constexpr int nout = map_rhs_to_n_deriv_outputs<id, coll>();
    const int tid = threadIdx.x % 4; // [0,3]

    for(int p=threadIdx.x / 4; p<PARTICLES_PER_BLOCK; p+= THREADS_PER_BLOCK/4){
        T time = x_temp[p];
        T x1 = x_temp[1*PARTICLES_PER_BLOCK+p];
        T x2 = x_temp[2*PARTICLES_PER_BLOCK+p];

        T s = hypot(x1, x2);
        T inv_s = 1 / s;
        T theta = atan2(x2, x1);
        T cos_theta = x1 * inv_s;
        T sin_theta = x2 * inv_s;
        T zeta = x_temp[3*PARTICLES_PER_BLOCK+p];
        T v_par = x_temp[4*PARTICLES_PER_BLOCK+p];

        T modB = block_interpolants[0*PARTICLES_PER_BLOCK+p];
        T dmodBdpsi = block_interpolants[1*PARTICLES_PER_BLOCK+p] * T(inv_psi0_d);
        T dmodBdtheta = block_interpolants[2*PARTICLES_PER_BLOCK+p];
        T dmodBdzeta = block_interpolants[3*PARTICLES_PER_BLOCK+p];
        T G = block_interpolants[4*PARTICLES_PER_BLOCK+p];
        T dGdpsi = block_interpolants[5*PARTICLES_PER_BLOCK+p] * T(inv_psi0_d);
        T I = block_interpolants[6*PARTICLES_PER_BLOCK+p];
        T dIdpsi = block_interpolants[7*PARTICLES_PER_BLOCK+p] * T(inv_psi0_d);
        T iota = block_interpolants[8*PARTICLES_PER_BLOCK+p];
        T diotadpsi = block_interpolants[9*PARTICLES_PER_BLOCK+p] * T(inv_psi0_d);
        T mu_val = mu[p];

        T sign = symmetry_exploited[p] ? (T)-1.0 : (T)1.0;
        dmodBdtheta *= sign;
        dmodBdzeta *= sign;

        // accumulate over harmonics
        int s_index = (s - saw_srange_d[0]) / (saw_srange_d[3]);
        s_index = min(s_index, (int)saw_srange_d[2]-1);
        T s_diff = s - s_index*saw_srange_d[3];

        // rhs values from SAW
        T dphidpsi = 0.0;
        T dphidtheta = 0.0;
        T dphidzeta = 0.0;

        T alpha = 0.0;
        T dalphadpsi = 0.0;
        T dalphadtheta = 0.0;
        T dalphadzeta = 0.0;
        T alphadot = 0.0;

        int phihat_offset_next = min(s_index+1, (int)saw_srange_d[2]-1)*saw_nharmonics;
        int phihat_offset = s_index*saw_nharmonics;

        T G_iotaI = G + iota*I;
        T inv_G_iotaI = 1 / G_iotaI;
        T dG_iotaI_dpsi = dGdpsi + diotadpsi*I + iota*dIdpsi;
        T inv_omega = 1 / saw_omega;

        T inv_GiotaI_saw_omega = inv_G_iotaI * inv_omega;

        if (is_valid[p]){
            for(int i=tid; i<saw_nharmonics; i+=4){
                T left_phihat = saw_phihats[phihat_offset + i];
                T right_phihat = saw_phihats[phihat_offset_next + i];
                T s_slope = (right_phihat - left_phihat) / saw_srange_d[3];

                int m = saw_m[i];
                int n = saw_n[i];

                T iota_mn = iota * m - n;
                T alpha_fac = iota_mn * inv_GiotaI_saw_omega;
                T dalpha_fac_dpsi = diotadpsi * m * inv_GiotaI_saw_omega - alpha_fac * inv_G_iotaI * dG_iotaI_dpsi;

                // compute cos and sin at once
                T pt_cos, pt_sin;
                sincos(m*theta - n*zeta + saw_omega*time, &pt_sin, &pt_cos);

                T phihat_i = left_phihat + s_slope*(s_diff);
                T phihat_sin = phihat_i * pt_sin;
                T phihat_cos = phihat_i * pt_cos;

                T dphidpsi_i = s_slope * pt_sin * T(inv_psi0_d);
                T dphidtheta_i = phihat_cos * m;
                T dphidzeta_i = -phihat_cos * n;

                T alpha_i = -phihat_sin*alpha_fac;
                T alphadot_i = -phihat_cos * iota_mn;
                T dalphadpsi_i = -dphidpsi_i * alpha_fac - phihat_sin*dalpha_fac_dpsi;

                T dalphadtheta_i = -dphidtheta_i * alpha_fac;
                T dalphadzeta_i = -dphidzeta_i * alpha_fac;

                dphidpsi += dphidpsi_i;
                dphidtheta +=  dphidtheta_i;
                dphidzeta += dphidzeta_i;

                alpha += alpha_i;
                alphadot += alphadot_i;
                dalphadpsi += dalphadpsi_i;
                dalphadtheta += dalphadtheta_i;
                dalphadzeta += dalphadzeta_i;
            }

            alphadot *= inv_G_iotaI;
        }
        // we have now accumulated the contributions from all harmonics
        // reduce across the 4 threads working together on the same particle
        for (int offset = 2; offset > 0; offset /= 2) {
                dphidpsi += __shfl_down_sync(FULL_MASK, dphidpsi, offset);
                dphidtheta += __shfl_down_sync(FULL_MASK, dphidtheta, offset);
                dphidzeta += __shfl_down_sync(FULL_MASK, dphidzeta, offset);
                alpha += __shfl_down_sync(FULL_MASK, alpha, offset);
                alphadot += __shfl_down_sync(FULL_MASK, alphadot, offset);
                dalphadpsi += __shfl_down_sync(FULL_MASK, dalphadpsi, offset);
                dalphadtheta += __shfl_down_sync(FULL_MASK, dalphadtheta, offset);
                dalphadzeta += __shfl_down_sync(FULL_MASK, dalphadzeta, offset);
        }

        if(tid == 0 && is_valid[p]){
            gc_boozer_nok_saw_xdot<T>(modB, dmodBdpsi, dmodBdtheta, dmodBdzeta, G, dGdpsi, I, dIdpsi, iota,
                mu_val, x1, x2, v_par, dphidpsi, dphidtheta, dphidzeta, alpha, alphadot, dalphadpsi, dalphadtheta,  dalphadzeta,
                &derivs[0*PARTICLES_PER_BLOCK+p], &derivs[1*PARTICLES_PER_BLOCK+p], &derivs[2*PARTICLES_PER_BLOCK+p], &derivs[3*PARTICLES_PER_BLOCK+p]);

            // if collisions are turned on, write out the magnitude of the magnetic field
            if constexpr (coll){
                derivs[4*PARTICLES_PER_BLOCK+p] = modB;
            }
        }
    }
};



template<typename T>
__forceinline__ __host__ __device__ void fo_cartesian_xdot(T x1, T x2, T x3, T v1, T v2, T v3, T B_r, T B_phi, T B_z,
    T* __restrict__ x1_dot, T* __restrict__ x2_dot, T* __restrict__ x3_dot,
    T* __restrict__ v1_dot, T* __restrict__ v2_dot, T* __restrict__ v3_dot,
    T mass=T(mass_d), T charge=T(charge_d)){

    // copy velocity to position derivs
    x1_dot[0] = v1;
    x2_dot[0] = v2;
    x3_dot[0] = v3;

    // compute velocity derivs
    T inv_r = rhypot(x1, x2);
    T cos_phi = x1*inv_r;
    T sin_phi = x2*inv_r;
    T B_x = cos_phi * B_r - sin_phi * B_phi;
    T B_y = sin_phi * B_r + cos_phi * B_phi;

    T charge_over_mass = charge / mass;
    v1_dot[0] = charge_over_mass * (v2*B_z - v3*B_y);
    v2_dot[0] = charge_over_mass * (v3*B_x - v1*B_z);
    v3_dot[0] = charge_over_mass * (v1*B_y - v2*B_x);
}



template <typename T, RHS id, bool coll>
__device__ void rhs_FO_Cartesian(T* __restrict__ derivs, const T* __restrict__ x_temp, const T* __restrict__ block_interpolants, const bool* __restrict__ symmetry_exploited, const T* __restrict__ mu){
    constexpr int nout = map_rhs_to_n_deriv_outputs<RHS::FO_Cartesian, false>();

    T x1 = x_temp[1*PARTICLES_PER_BLOCK];
    T x2 = x_temp[2*PARTICLES_PER_BLOCK];
    T x3 = x_temp[3*PARTICLES_PER_BLOCK];

    T v1 = x_temp[4*PARTICLES_PER_BLOCK];
    T v2 = x_temp[5*PARTICLES_PER_BLOCK];
    T v3 = x_temp[6*PARTICLES_PER_BLOCK];

    T B_r = block_interpolants[0*PARTICLES_PER_BLOCK];
    T B_phi = block_interpolants[1*PARTICLES_PER_BLOCK];
    T B_z = block_interpolants[2*PARTICLES_PER_BLOCK];

    T sign = symmetry_exploited[0] ? (T)-1.0 : (T)1.0;
    B_r *= sign;

    fo_cartesian_xdot<T>(x1, x2, x3, v1, v2, v3, B_r, B_phi, B_z,
        &derivs[0*PARTICLES_PER_BLOCK], &derivs[1*PARTICLES_PER_BLOCK], &derivs[2*PARTICLES_PER_BLOCK],
        &derivs[3*PARTICLES_PER_BLOCK], &derivs[4*PARTICLES_PER_BLOCK], &derivs[5*PARTICLES_PER_BLOCK]);

    derivs[6*PARTICLES_PER_BLOCK] = block_interpolants[3*PARTICLES_PER_BLOCK]; // boundary dist fn

};

// calc_derivs computes the derivatives at points for which the corresponding
// i,j,k indices and shape functions have been precomputed
// the results are stored in the appropriate region of derivs
//
// this function is templated across rhs options
template<typename T, RHS id, bool coll, typename... Args>
__device__ void calc_derivs(int deriv_id, T* __restrict__ derivs, const T* __restrict__ quadpts_arr, const T* __restrict__ x_temp, const bool* __restrict__ symmetry_exploited,
                                const int* __restrict__ cell_index_start, const T* __restrict__ shape_fun_vals, const T* __restrict__ mu, const bool* __restrict__ is_valid,
                                // optional parameters for SAW cases
                                T saw_omega = 0, int* saw_m = nullptr, int* saw_n = nullptr,
                                T* saw_phihats = nullptr, int saw_nharmonics = 0){


    constexpr int n = map_rhs_to_n_interpolants<id, coll>();
    constexpr int n_deriv_elts = map_rhs_to_n_deriv_outputs<id, coll>();
    T* output = derivs + n_deriv_elts*deriv_id*PARTICLES_PER_BLOCK;

    T* block_interpolants = block_scratch<T, n*PARTICLES_PER_BLOCK, 1>();
    constexpr int n_drop = (map_rhs_to_coord<id>() == CoordSys::Cartesian) ? 1 + coll : 0;
    if (n_drop > 0 && deriv_id < 6) {
        interpolate<T, n, n - n_drop>(block_interpolants, quadpts_arr, cell_index_start, shape_fun_vals, is_valid);
    } else {
        interpolate<T, n>(block_interpolants, quadpts_arr, cell_index_start, shape_fun_vals, is_valid);
    }
    __syncthreads();

    if(threadIdx.x < PARTICLES_PER_BLOCK && is_valid[threadIdx.x]){
        if constexpr (id == RHS::GC_CartesianVacuum){
            rhs_GC_CartesianVacuum<T, id, coll>(output, x_temp, block_interpolants + threadIdx.x, symmetry_exploited, mu);
        } else if constexpr(id == RHS::GC_BoozerVacuum){
            rhs_GC_BoozerVacuum<T, id, coll>(output, x_temp, block_interpolants + threadIdx.x, symmetry_exploited, mu);
        } else if constexpr(id == RHS::GC_Boozer){
            rhs_GC_Boozer<T, id, coll>(output, x_temp, block_interpolants + threadIdx.x, symmetry_exploited, mu);
        } else if constexpr(id == RHS::FO_Cartesian){
            rhs_FO_Cartesian<T, id, coll>(output, x_temp, block_interpolants + threadIdx.x, symmetry_exploited, mu);
        }
    }

    // if a SAW is present, there is more to cooperate on
    if constexpr(id == RHS::GC_BoozerVacuumSAW){
        rhs_GC_BoozerVacuumSAW<T, id, coll>(output-threadIdx.x, x_temp-threadIdx.x, block_interpolants, symmetry_exploited-threadIdx.x, mu-threadIdx.x,
            saw_omega, saw_m, saw_n, saw_phihats, saw_nharmonics, is_valid);
        __syncthreads();
    } else if constexpr(id == RHS::GC_BoozerNoKSAW){
        rhs_GC_BoozerNoKSAW<T, id, coll>(output-threadIdx.x, x_temp-threadIdx.x, block_interpolants, symmetry_exploited-threadIdx.x, mu-threadIdx.x,
            saw_omega, saw_m, saw_n, saw_phihats, saw_nharmonics, is_valid);
        __syncthreads();
    }
};




// map to grid takes a particle location and maps it to the interpolation grid
// this is where stellarator symmetry is exploited
// and points outside of the magnetic field are mapped to the nearest cell
//
// this function is templated across rhs implementations but it's possible
// that this should be considered to be the implementation for a coordinate
// system independent of rhs
//
// interp_pt stores where the interpolant should be evaluated (in the grid)
// xyz stores the particle's current location via the x_temp array in shared
//  memory.
// symmetry_exploited is a bool indicating whether stellarator symmetry was exploited
// there's an option for optional parameters

// map_to_grid implementation for Cartesian tracing
template <typename T>
__device__ void map_to_grid_cartesian(T* interp_pt, T* x_temp, bool* symmetry_exploited){
    T x = x_temp[1*PARTICLES_PER_BLOCK + threadIdx.x];
    T y = x_temp[2*PARTICLES_PER_BLOCK + threadIdx.x];
    T z = x_temp[3*PARTICLES_PER_BLOCK + threadIdx.x];

    // convert to cylindrical coordinates for interpolation
    T r = sqrt(x*x + y*y);
    T phi = atan2(y, x);

    // restrict phi to [0, 2pi / nfp]
    T period = grid_ranges_d[5];
    phi = fmod(phi, period);
    phi += period*(phi < 0);

    // exploit stellarator symmetry
    symmetry_exploited[threadIdx.x] = z < 0;
    if(symmetry_exploited[threadIdx.x]){
        z = -z;
        phi = 2*M_PI - phi;
        phi = fmod(phi, period);
        phi += period*(phi < 0);
    }

    interp_pt[threadIdx.x] = r;
    interp_pt[PARTICLES_PER_BLOCK + threadIdx.x] = phi;
    interp_pt[2*PARTICLES_PER_BLOCK + threadIdx.x] = z;
}

// map_to_grid implementation for Boozer tracing
template <typename T>
__device__ void map_to_grid_boozer(T* interp_pt, T* x_temp, bool* symmetry_exploited){

    T x1 = x_temp[1*PARTICLES_PER_BLOCK + threadIdx.x];
    T x2 = x_temp[2*PARTICLES_PER_BLOCK + threadIdx.x];
    T s = hypot(x1, x2);
    interp_pt[threadIdx.x] = s;
    symmetry_exploited[threadIdx.x] = x2 < 0;

    // we want to exploit periodicity in the B-field, but leave sin(theta) unchanged
    // compute the following without fmod atan2 in [-pi, pi]
    // T t = fmod(theta, T(2*M_PI));
    // t += 2*M_PI*(t < 0);
    T t = atan2(fabs(x2), x1);
    interp_pt[PARTICLES_PER_BLOCK + threadIdx.x] = t;


    T z = x_temp[3*PARTICLES_PER_BLOCK + threadIdx.x]; // zeta
    // we can modify z because it's only used to access the B-field location
    T period = grid_ranges_d[9];
    z = fmod(z, period);
    z += period*(z < 0);

    // exploit stellarator symmetry
    if(symmetry_exploited[threadIdx.x]){
        z = period - z;

    }
    interp_pt[2*PARTICLES_PER_BLOCK + threadIdx.x] = z;
}


template<typename T, CoordSys coord>
__device__ void map_to_grid(T* interp_pt, T* xyz, bool* symmetry_exploited){
    if constexpr (coord == CoordSys::Cartesian){
        map_to_grid_cartesian(interp_pt, xyz, symmetry_exploited);
    } else if constexpr (coord == CoordSys::Boozer){
        map_to_grid_boozer(interp_pt, xyz, symmetry_exploited);
    }
};


// from new deriv location, compute shape values for interpolation
template<typename T, RHS id>
__device__ void compute_shape_fns(T* x_temp, bool* symmetry_exploited, int* cell_index_start,
                                    T* shape_fun_vals, const bool* __restrict__ is_valid){
    
    // one thread per particle maps the position to the interpolant grid.
    T* interp_pt = block_scratch<T, 3*PARTICLES_PER_BLOCK, 0>();

    if(threadIdx.x < PARTICLES_PER_BLOCK && is_valid[threadIdx.x]){
        constexpr CoordSys coord = map_rhs_to_coord<id>();
        map_to_grid<T, coord>(interp_pt, x_temp, symmetry_exploited);
    }
    __syncthreads();

    // threads map each coordinate for each particle and compute its shape functions.
    int particle_id = threadIdx.x % PARTICLES_PER_BLOCK;
    if(threadIdx.x < 3*PARTICLES_PER_BLOCK && is_valid[particle_id]){ // assumes 32 threads per block, 8 particles per block (3*8 = 24 < 32)
        int coord_id = threadIdx.x / PARTICLES_PER_BLOCK;

        T value = interp_pt[threadIdx.x];
        T inv_grid_size = grid_ranges_d[coord_id*4 + 3];
        T min_bound = grid_ranges_d[coord_id*4 + 0];

        T raw_offset = (value - min_bound) * inv_grid_size;
        int index = 3*((int) raw_offset / 3);
        index = min(index, (int)grid_ranges_d[coord_id*4 + 2]-4);
        index = max(index, 0);

        T value_rel = raw_offset - (T) index;

        // compute 4 shape values for this coordinate and particle
        T x_minus_1 = value_rel - (T)1.0;
        T x_minus_2 = value_rel - (T)2.0;
        T x_minus_3 = value_rel - (T)3.0;

        constexpr T one_sixth = (T) (1.0/6.0);
        constexpr T one_half = (T) 0.5;

        // compute shared terms for shape functions
        T prod23 = x_minus_2 * x_minus_3;
        T prodx1 = value_rel * x_minus_1;
        int base_idx = (coord_id*4)*PARTICLES_PER_BLOCK + particle_id;

        shape_fun_vals[base_idx + 0] = - one_sixth * x_minus_1 * prod23;
        shape_fun_vals[base_idx + 1*PARTICLES_PER_BLOCK] = one_half * value_rel * prod23;
        shape_fun_vals[base_idx + 2*PARTICLES_PER_BLOCK] = -one_half * prodx1 * x_minus_3;
        shape_fun_vals[base_idx + 3*PARTICLES_PER_BLOCK] = one_sixth * prodx1 * x_minus_2;

        cell_index_start[3*particle_id + coord_id] = index/3;
    }
    __syncthreads();
}


// build_state is part of the DP5 implementation
template <typename T, RHS id, bool coll, int deriv_id>
__device__ void build_state(T* x_temp, const T* __restrict__ state, const T* __restrict__ derivs,
                            const T* __restrict__ t, const T* __restrict__ dt, const bool* is_valid){

    // store time
    if(threadIdx.x < PARTICLES_PER_BLOCK && is_valid[threadIdx.x]){
        x_temp[threadIdx.x] = t[threadIdx.x] + T(dp5_t_wgts[deriv_id])*dt[threadIdx.x];
    }

    // store current location in x_temp
    constexpr int n_state_elts = map_rhs_to_n_state_elts<id>();
    for (int idx=threadIdx.x; idx<n_state_elts*PARTICLES_PER_BLOCK; idx+=THREADS_PER_BLOCK) {
        int particle_id = idx % PARTICLES_PER_BLOCK;
        int state_var = idx / PARTICLES_PER_BLOCK;

        T acc = state[state_var*PARTICLES_PER_BLOCK + particle_id];
        T dt_particle = dt[particle_id];
        constexpr int n_deriv_entries = map_rhs_to_n_deriv_outputs<id, coll>();
        for(int j=0; j<deriv_id; ++j){
            acc += dt_particle * T(dp5_wgts[deriv_id][j]) * derivs[(n_deriv_entries*j+state_var)*PARTICLES_PER_BLOCK + particle_id];
        }
        x_temp[(state_var+1)*PARTICLES_PER_BLOCK + particle_id] = acc;
    }
    __syncthreads();

};


template<typename T>
__device__ void max_stepsize_cartesian(T* dtmax, T* loc){
    T x = loc[1*PARTICLES_PER_BLOCK + threadIdx.x];
    T y = loc[2*PARTICLES_PER_BLOCK + threadIdx.x];
    T z = loc[3*PARTICLES_PER_BLOCK + threadIdx.x];
    T v_par = loc[4*PARTICLES_PER_BLOCK + threadIdx.x];

    T r = sqrt(x*x + y*y);
    dtmax[threadIdx.x] = r*0.5*T(M_PI) / T(v_total_d);
}


template<typename T>
__device__ void max_stepsize_boozer(T* dtmax, T* interpolants){
    T modB = interpolants[PARTICLES_PER_BLOCK*0 + threadIdx.x];
    T G = interpolants[PARTICLES_PER_BLOCK*4 + threadIdx.x];
    // |G|: its sign is an equilibrium convention, but this bound is a time.
    // A negative dtmax seeds a negative dt in setup_particle, and the step
    // loop then runs backwards and never reaches tmax.
    dtmax[threadIdx.x] = (fabs(G) / modB)*0.5*T(M_PI) / T(v_total_d);
}

// calculate maximum allowable timestep to allow at most a quarter of a revolution per step
template<typename T, CoordSys coord>
__device__ void calc_max_timestep_size(T* dtmax, T* loc, T* interpolants){
    if constexpr (coord == CoordSys::Cartesian){
        max_stepsize_cartesian(dtmax, loc);
    } else if constexpr (coord == CoordSys::Boozer){
        max_stepsize_boozer(dtmax, interpolants);
    } else{
        printf("max timestep size calculation not implemented for this coordinate system\n");
    }
};



// set up particles for tracing
// use the derivatives function to calculate mu, max step size
// store these values for the remainder of tracing
template<typename T, RHS id, bool coll, typename... Args>
__device__ void setup_particle(T* mu, T* t, T* dt, T* dtmax, T* x_temp, bool* symmetry_exploited, int* cell_index_start,
                            const T* __restrict__ quad_pts, T* shape_fun_vals, T* state, T* derivs,
                            bool* is_valid, Args... args){

    if(threadIdx.x < PARTICLES_PER_BLOCK && is_valid[threadIdx.x]){
        // t[threadIdx.x] = 0.0;
        symmetry_exploited[threadIdx.x] = false;
    }
    build_state<T, id, coll, 0>(x_temp, state, derivs, t, dt, is_valid);
    __syncthreads();
    compute_shape_fns<T, id>(x_temp, symmetry_exploited, cell_index_start, shape_fun_vals, is_valid);

    __syncthreads();
    constexpr int n = map_rhs_to_n_interpolants<id, coll>();
    __shared__ T block_interpolants[n*PARTICLES_PER_BLOCK];
    interpolate<T, n>(block_interpolants, quad_pts, cell_index_start, shape_fun_vals, is_valid);
    __syncthreads();

    if(threadIdx.x < PARTICLES_PER_BLOCK && is_valid[threadIdx.x]){
        T v_par = state[3*PARTICLES_PER_BLOCK + threadIdx.x];
        T v_perp2 = fmax(T(v_total_d)*T(v_total_d) - v_par*v_par, T(0));

        T modB;
        constexpr CoordSys coord = map_rhs_to_coord<id>();
        if constexpr(coord == CoordSys::Boozer){
           modB = block_interpolants[0*PARTICLES_PER_BLOCK + threadIdx.x];
        } else if constexpr(coord == CoordSys::Cartesian){

            T x = x_temp[1*PARTICLES_PER_BLOCK+threadIdx.x];
            T y = x_temp[2*PARTICLES_PER_BLOCK+threadIdx.x];
            T phi = atan2(y, x);

            T B_r = block_interpolants[0*PARTICLES_PER_BLOCK + threadIdx.x];
            T B_phi = block_interpolants[1*PARTICLES_PER_BLOCK + threadIdx.x];
            T B_z = block_interpolants[2*PARTICLES_PER_BLOCK + threadIdx.x];

            T B_x = cos(phi) * B_r - sin(phi) * B_phi;
            T B_y = sin(phi) * B_r + cos(phi) * B_phi;

            modB = sqrt(B_x*B_x + B_y*B_y + B_z*B_z);

        }
        if(mu[threadIdx.x] == -1.0){ // dummy value from python when mu needs to be computed
            mu[threadIdx.x] = v_perp2 / (2*modB);
        }

        calc_max_timestep_size<T, coord>(dtmax, x_temp, block_interpolants);

        if(dt[threadIdx.x] == -1.0){ // dummy value from python when dt needs to be computed
            dt[threadIdx.x] = 1e-3*dtmax[threadIdx.x];
        }
    }
}

// a kernel to calculate dt, dtmax, t, mu in global memory
template<typename T, RHS id, bool coll, typename... Args>
__global__ void setup_kernel(T* init_pos, const T* __restrict__ quadpts_arr, T* mu, T* dt, T* dtmax,
                                T* t, T* derivs, int nparticles, Args... args){

    constexpr int n_state_elts = map_rhs_to_n_state_elts<id>();
    int idx = threadIdx.x + blockIdx.x*PARTICLES_PER_BLOCK;
    __shared__ T x_temp[(n_state_elts+1)*PARTICLES_PER_BLOCK];
    T* block_derivs = derivs + 7*map_rhs_to_n_deriv_outputs<id, coll>()*blockIdx.x*PARTICLES_PER_BLOCK;
    __shared__ bool symmetry_exploited[PARTICLES_PER_BLOCK];
    __shared__ int cell_index_start[3*PARTICLES_PER_BLOCK];
    __shared__ T shape_fun_vals[12*PARTICLES_PER_BLOCK];

    __shared__ T state[n_state_elts*PARTICLES_PER_BLOCK];

    T* block_dt = dt + blockIdx.x*PARTICLES_PER_BLOCK;
    T* block_t = t + blockIdx.x*PARTICLES_PER_BLOCK;
    T* block_mu = mu + blockIdx.x*PARTICLES_PER_BLOCK;
    T* block_dtmax = dtmax + blockIdx.x*PARTICLES_PER_BLOCK;

    bool is_valid = idx < nparticles && threadIdx.x < PARTICLES_PER_BLOCK;
    __shared__ bool is_valid_arr[PARTICLES_PER_BLOCK];
    if(threadIdx.x < PARTICLES_PER_BLOCK){
        is_valid_arr[threadIdx.x] = is_valid;
    }
    if(is_valid){
        for(int i=0; i<n_state_elts; ++i){
            state[i*PARTICLES_PER_BLOCK + threadIdx.x] = init_pos[n_state_elts*idx + i];
        }
    }
    __syncthreads();

    setup_particle<T, id, coll>(block_mu, block_t, block_dt, block_dtmax, x_temp, symmetry_exploited, cell_index_start,
                            quadpts_arr, shape_fun_vals, state, block_derivs, is_valid_arr, args...);


}

template<typename T, RHS id, bool coll>
__device__ void check_has_left_cartesian(bool* has_left, const T* __restrict__ state, const T* __restrict__ derivs){
    constexpr int n_deriv_outputs = map_rhs_to_n_deriv_outputs<id, coll>();
    constexpr int sdf_slot = 6*n_deriv_outputs + n_deriv_outputs-1 - (coll ? 2 : 0);
    has_left[threadIdx.x] = derivs[sdf_slot*PARTICLES_PER_BLOCK + threadIdx.x] < 0; // boundary dist fn at new location
}

template<typename T>
__device__ void check_has_left_boozer(bool* has_left, const T* __restrict__ state, const T* __restrict__ derivs){
    T x1 = state[0*PARTICLES_PER_BLOCK + threadIdx.x];
    T x2 = state[1*PARTICLES_PER_BLOCK + threadIdx.x];
    T s = hypot(x1, x2);

    has_left[threadIdx.x] = s >= 1;
}


// determine whether a particle has been lost or not
// in cartesian coordinates, we check the signed distance function
// in boozer coordinates we check for s >= 1
template<typename T, RHS id, bool coll>
__device__ void check_has_left(bool* has_left, const T* __restrict__ state, const T* __restrict__ derivs){
    constexpr CoordSys coord = map_rhs_to_coord<id>();
    if constexpr (coord == CoordSys::Cartesian){
        check_has_left_cartesian<T, id, coll>(has_left, state, derivs);
    } else if constexpr (coord == CoordSys::Boozer){
        check_has_left_boozer<T>(has_left, state, derivs);
    } else{
        printf("default check_has_left not implemented\n");
    }
};



// ---------------------------------------------------------------------------
// Collision kick, applied to (v, xi) after an accepted orbit step.
//
// It runs in the one thread per particle that adjust_time gives state_id 0,
// on the state the step just wrote: v_par from state, |B| and, in Cartesian
// coordinates, the flux label from the last DP5 stage, which is evaluated at
// the step endpoint.
//
// The kick is always computed in double, whatever precision the orbit is
// traced in: the coefficients span many orders of magnitude in v and the
// CPU tracer evaluates them in double as well.
// ---------------------------------------------------------------------------
template<typename T, RHS id>
__device__ void collision_kick(T* state, T* mu, const T* __restrict__ derivs,
                               double dt_taken, double s_flux,
                               curandStatePhilox4_32_10_t* rng,
                               T* v_out)
{
    if (coll_n_backgrounds_d <= 0) return;

    const int p = threadIdx.x;
    constexpr int nout = map_rhs_to_n_deriv_outputs<id, true>();
    constexpr int modB_slot = map_rhs_to_n_deriv_outputs<id, false>(); // first element added for collisions

    double v_par = (double)state[3*PARTICLES_PER_BLOCK + p];
    double B     = (double)derivs[(nout*6 + modB_slot)*PARTICLES_PER_BLOCK + p];

    double v = sqrt(v_par*v_par + 2.0 * (double)mu[p] * B);
    double xi = v_par / v;

    CollisionCoefficients c;
    if (compute_collision_coefficients_core(v, s_flux, mass_d, charge_d,
                                            coll_backgrounds_d, coll_n_backgrounds_d, &c)
        != COLL_OK) {
        // ln_Lambda <= 0: the model is undefined here.
        return;
    }

    // Sub-cycle exactly as solve_sde does: one sub-step at a time, re-sized
    // from the refreshed coefficients, so sub-steps shrink as the particle
    // slows into faster collision rates.
    double t_left = dt_taken;
    while (t_left > 0.0) {
        double h_sub  = t_left / collision_substeps(v, c, t_left);
        double sqrt_h = sqrt(h_sub);
        double2 normal_pair = curand_normal2_double(rng);
        double dW_v  = normal_pair.x * sqrt_h;
        double dW_xi = normal_pair.y * sqrt_h;
        milstein_collision_step(v, xi, c, h_sub, dW_v, dW_xi);
        t_left -= h_sub;
        if (t_left <= 0.0) break;
        if (compute_collision_coefficients_core(v, s_flux, mass_d, charge_d,
                                                coll_backgrounds_d, coll_n_backgrounds_d, &c)
            != COLL_OK) break;
    }

    state[3*PARTICLES_PER_BLOCK + p] = (T)(v * xi);
    mu[p] = (T)(v * v * (1.0 - xi*xi) / (2.0 * B));
    v_out[p] = (T)v;
}

// this function estimates error, accepts/rejects the proposed step
// and adjust the step size
template<typename T, RHS id, bool coll>
__device__ void adjust_time(T* __restrict__ t, T* __restrict__ dt, double* __restrict__ tmax, T* __restrict__ state, T* __restrict__ derivs, const T* __restrict__ x_temp,
                            bool* __restrict__ has_left, const T* __restrict__ dtmax, const bool* __restrict__ is_valid,
                            T* mu = nullptr, curandStatePhilox4_32_10_t* rng = nullptr, T* v_out = nullptr){
    constexpr int n_state_elts = map_rhs_to_n_state_elts<id>();

    // identify a particle and state index
    const int p = threadIdx.x % PARTICLES_PER_BLOCK;   // particle
    const int state_id = threadIdx.x / PARTICLES_PER_BLOCK; // state variable

    const bool active = is_valid[p] && !(has_left[p] || t[p] >= tmax[p]);
    const T dt_p = dt[p];

    // Compute  error
    // https://live.boost.org/doc/libs/1_82_0/libs/numeric/odeint/doc/html/boost_numeric_odeint/odeint_in_detail/steppers.html
    // resolve typo in boost docs: https://numerical.recipes/book.html
    T error_elt = 0.0;
    if(active){
        for(int j=state_id; j<n_state_elts; j+=4){
            const T state_i = state[j*PARTICLES_PER_BLOCK + p];
            constexpr int n_deriv_entries = map_rhs_to_n_deriv_outputs<id, coll>();
            const T deriv_i = derivs[(n_deriv_entries*0 + j)*PARTICLES_PER_BLOCK + p];
            T err_j = T(bhat_wgts[0])*deriv_i;
            for(int k=2; k<7; ++k){
                err_j += T(bhat_wgts[k])*derivs[(n_deriv_entries*k + j)*PARTICLES_PER_BLOCK + p];
            }
            err_j *= dt_p;
            const T atol_i = (rescale_abstol_var_d) && (j >= 3) ?  atol_d * T(v_total_d) : atol_d;
            err_j = fabs(err_j) / (atol_i + rtol_d*(fabs(state_i) + dt_p*fabs(deriv_i)));
            error_elt = max(error_elt, err_j);
        }
    }

    // reduction to find the maximum error across all state variables for this particle
    error_elt = max(error_elt, __shfl_down_sync(FULL_MASK, error_elt, 16));
    error_elt = max(error_elt, __shfl_down_sync(FULL_MASK, error_elt, 8));

    // thread i holds max value for particle i
    const T max_err = __shfl_sync(FULL_MASK, error_elt, p); // each thread reads from thread p
    const bool accept = active && (max_err <= 1.0);
    if(accept){
        for(int j=state_id; j<n_state_elts; j+=4){
            state[j*PARTICLES_PER_BLOCK + p] = x_temp[(j+1)*PARTICLES_PER_BLOCK + p];
            constexpr int n_deriv_outputs = map_rhs_to_n_deriv_outputs<id, coll>();
            // copy derivatives to the first slot for the next step
            derivs[(n_deriv_outputs*0 + j)*PARTICLES_PER_BLOCK + p] = derivs[(n_deriv_outputs*6 + j)*PARTICLES_PER_BLOCK + p];
        }

        // if accepting a state in Boozer coordinates, wrap zeta to [0, 2pi] to avoid numerical issues with large values of zeta
        if constexpr (map_rhs_to_coord<id>() == CoordSys::Boozer){
            if (state_id == 2) { // zeta
                T period = T(grid_ranges_d[9]);
                state[state_id*PARTICLES_PER_BLOCK + p] = fmod(state[state_id*PARTICLES_PER_BLOCK + p], T(2*M_PI));
                state[state_id*PARTICLES_PER_BLOCK + p] += T(2*M_PI)*(state[state_id*PARTICLES_PER_BLOCK + p] < 0);
            }
        }
    }

    if(active && state_id == 0){ // now one thread per particle
        T dt_new = dt_p*0.9;
        T exponent = 0.0;
        if(max_err > 1.0){
            exponent = -1.0/3.0;
        }
        if(max_err < 0.5) {
            exponent = -1.0/5.0;
        }
        dt_new *= pow(max_err, exponent);
        dt_new = max(dt_new, T(0.2) * dt_p);
        dt_new = min(dt_new, T(5.0) * dt_p);

        if(accept){
            if(0.5 < max_err){
                dt_new = dt_p;
            }
            t[p] += dt_p;
        }
        dt_new = min(dt_new, dtmax[p]);
        // Collisional kernels land exactly on tmax, as solve_sde does, so the
        // kick window never extends past it and the two tracers can be
        // compared at the same time. The collisionless kernels keep master's
        // overshoot of up to one step, which their callers allow for.
        if constexpr (coll){
            if(t[p] < tmax[p]){
                dt_new = min(dt_new, T(tmax[p] - t[p]));
            }
        }
        dt[p] = dt_new;
    }
    __syncthreads();
    if(accept && state_id == 0){
        if constexpr (coll){
            // the flux label: the Boozer state carries it, the Cartesian
            // path reads the column the rhs tabulated for it
            double s_flux;
            if constexpr (map_rhs_to_coord<id>() == CoordSys::Boozer){
                double x1 = (double)state[0*PARTICLES_PER_BLOCK + p];
                double x2 = (double)state[1*PARTICLES_PER_BLOCK + p];
                s_flux = sqrt(x1*x1 + x2*x2);
            } else {
                constexpr int nout = map_rhs_to_n_deriv_outputs<id, coll>();
                s_flux = (double)derivs[(nout*6 + 6)*PARTICLES_PER_BLOCK + p];
            }
            collision_kick<T, id>(state, mu, derivs, (double)dt_p, s_flux, rng, v_out);
        }
        check_has_left<T, id, coll>(has_left, state, derivs);
    }
}

// helper function for a single DP5 evaluation
template<typename T, RHS id, bool coll, typename... Args>
__device__ void dp5_one_step(int deriv_id, T* x_temp, T* derivs, const T* __restrict__ quadpts_arr, int* cell_index_start,
                            T* shape_fun_vals, const T* __restrict__ t, const T* __restrict__ dt,
                            bool* symmetry_exploited, const T* __restrict__ state, const T* __restrict__ mu, const bool* __restrict__ is_valid, Args... args){
    // if the thread is responsible for a particle, compute the point at which the derivative will be computed
    switch(deriv_id){
        case 0: build_state<T, id, coll, 0>(x_temp, state, derivs, t, dt, is_valid); break;
        case 1: build_state<T, id, coll, 1>(x_temp, state, derivs, t, dt, is_valid); break;
        case 2: build_state<T, id, coll, 2>(x_temp, state, derivs, t, dt, is_valid); break;
        case 3: build_state<T, id, coll, 3>(x_temp, state, derivs, t, dt, is_valid); break;
        case 4: build_state<T, id, coll, 4>(x_temp, state, derivs, t, dt, is_valid); break;
        case 5: build_state<T, id, coll, 5>(x_temp, state, derivs, t, dt, is_valid); break;
        case 6: build_state<T, id, coll, 6>(x_temp, state, derivs, t, dt, is_valid); break;
    }
    compute_shape_fns<T, id>(x_temp, symmetry_exploited, cell_index_start, shape_fun_vals, is_valid);

    // ensure that all threads have updated x_temp before calculating derivatives, where a data race would occur
    __syncthreads();
    calc_derivs<T, id, coll>(deriv_id, derivs + threadIdx.x, quadpts_arr, x_temp + threadIdx.x, symmetry_exploited + threadIdx.x, cell_index_start,
         shape_fun_vals, mu + threadIdx.x, is_valid, args...);

    // ensure all particles have derivative calculations before accepting/rejecting timestep
    __syncthreads();
}


/*
 * This function puts it all together. The while loop keeps track of the work the block has remaining
 * The inner loop computes the 7 Dormand Prince derivative estimates.
 * Everything lives in shared memory except the data for the interpolant
 */
template<typename T, RHS id, bool coll, typename... Args>
__global__ void  particle_trace_kernel(T* out, T* init_pos, const T* __restrict__ quadpts_arr, T* derivs, T* mu,
                                            double* tmax,T* t, T* dt, T* dtmax, Args... args){
    constexpr int n_state_elts = map_rhs_to_n_state_elts<id>();
    int idx = threadIdx.x + blockIdx.x*PARTICLES_PER_BLOCK;

    __shared__ T x_temp[(n_state_elts+1) * PARTICLES_PER_BLOCK];
    constexpr int n_deriv = map_rhs_to_n_deriv_outputs<id, coll>();
    __shared__ T block_derivs[7 * n_deriv * PARTICLES_PER_BLOCK];
    __shared__ double block_tmax[PARTICLES_PER_BLOCK];
    __shared__ T block_dt[PARTICLES_PER_BLOCK];
    __shared__ bool symmetry_exploited[PARTICLES_PER_BLOCK];
    __shared__ int cell_index_start[3*PARTICLES_PER_BLOCK];
    __shared__ T shape_fun_vals[12*PARTICLES_PER_BLOCK]; // 4 shape function values for each of the 3 coordinates
    __shared__ T block_mu[PARTICLES_PER_BLOCK];
    __shared__ T block_t[PARTICLES_PER_BLOCK];
    __shared__ T block_dtmax[PARTICLES_PER_BLOCK];

    __shared__ T state[n_state_elts * PARTICLES_PER_BLOCK];
    __shared__ bool has_left[PARTICLES_PER_BLOCK];
    // collisional launches carry a per-particle RNG stream and the total
    // speed, which the kick changes; ncols is the output row width. The
    // arrays shrink to one element in a collisionless kernel so they cost it
    // no shared memory, and therefore no occupancy.
    constexpr int coll_slots = coll ? PARTICLES_PER_BLOCK : 1;
    __shared__ curandStatePhilox4_32_10_t rng_state[coll_slots];
    __shared__ T v_tot[coll_slots];
    constexpr int ncols = 3 + n_state_elts + (coll ? 1 : 0); 


    bool is_valid = idx < nparticles_d && threadIdx.x < PARTICLES_PER_BLOCK;
    __shared__ bool is_valid_arr[PARTICLES_PER_BLOCK];
    if(threadIdx.x < PARTICLES_PER_BLOCK){
        is_valid_arr[threadIdx.x] = is_valid;
    }
    // if thread is responsible for a valid particle id, load that particle's data
    if(is_valid){
        // block_t[threadIdx.x] = 0.0;
        has_left[threadIdx.x] = false;
        for(int i=0; i<n_state_elts; ++i){
            state[i*PARTICLES_PER_BLOCK + threadIdx.x] = init_pos[n_state_elts*idx + i];
        }
        block_dt[threadIdx.x] = dt[idx]; // copy input dt
        block_mu[threadIdx.x] = mu[idx]; // copy input mu
        block_t[threadIdx.x] = t[idx]; // copy input t
        block_tmax[threadIdx.x] = tmax[idx]; // copy input tmax
        block_dtmax[threadIdx.x] = dtmax[idx]; // copy input dtmax
        if constexpr (coll){
            // key the stream on the global particle index, so a particle's
            // draws do not depend on which block picked it up
            curand_init(coll_seed_d, (unsigned long long)idx, 0ULL, &rng_state[threadIdx.x]);
            v_tot[threadIdx.x] = T(v_total_d);
            // setup_kernel sized this step from the orbit alone, so the first
            // one can already reach past tmax; adjust_time only bounds the
            // steps after it. Clamp it here so the kick never covers an
            // interval the caller did not ask for.
            if(block_t[threadIdx.x] < block_tmax[threadIdx.x]){
                block_dt[threadIdx.x] = min(block_dt[threadIdx.x],
                    T(block_tmax[threadIdx.x] - block_t[threadIdx.x]));
            }
        }

        // write out initial state if tmax is 0
        if(block_tmax[threadIdx.x] == 0.0){
            out[ncols*idx] = block_t[threadIdx.x];
            for(int i=0; i<n_state_elts; ++i){
                out[ncols*idx + i + 1] = state[i*PARTICLES_PER_BLOCK + threadIdx.x];
            }
            out[ncols*idx + n_state_elts + 1] = block_dt[threadIdx.x];
            out[ncols*idx + n_state_elts + 2] = block_mu[threadIdx.x];
            if constexpr (coll){
                out[ncols*idx + n_state_elts + 3] = v_tot[threadIdx.x];
            }
        }
    }
    __syncthreads();

    // if there exists a particle which is real and hasn't not reached tmax or left, keep tracing
    while(__syncthreads_count(is_valid_arr[threadIdx.x % PARTICLES_PER_BLOCK] &&
                            !(block_t[threadIdx.x % PARTICLES_PER_BLOCK] >= block_tmax[threadIdx.x % PARTICLES_PER_BLOCK] || has_left[threadIdx.x % PARTICLES_PER_BLOCK])) > 0){

        // create a mask similar to is_valid_arr for particles where mu needs to be computed
        //
        // A collisional kernel cannot take the FSAL shortcut: the kick changes
        // vpar and mu after the last stage's derivative has been copied into
        // the first slot, so that derivative no longer describes the state the
        // next step starts from. Those kernels re-evaluate stage 0 every step.
        __shared__ bool needs_stage0[PARTICLES_PER_BLOCK];
        if(threadIdx.x < PARTICLES_PER_BLOCK){
            needs_stage0[threadIdx.x] = is_valid_arr[threadIdx.x]
                && (coll || block_t[threadIdx.x] == 0.0);
        }
        __syncthreads();

        const bool any_need_0 = __syncthreads_count(needs_stage0[threadIdx.x % PARTICLES_PER_BLOCK]) > 0;
        #pragma unroll 1
        for(int deriv_id = any_need_0 ? 0 : 1; deriv_id<7; ++deriv_id){
            dp5_one_step<T, id, coll>(deriv_id, x_temp, block_derivs, quadpts_arr, cell_index_start, shape_fun_vals, block_t, block_dt,
                                symmetry_exploited, state, block_mu, deriv_id == 0 ? needs_stage0 : is_valid_arr, args...);
        }
        
        if constexpr (coll){
            adjust_time<T, id, coll>(block_t, block_dt, block_tmax, state, block_derivs, x_temp, has_left, block_dtmax, is_valid_arr,
                               block_mu, &rng_state[threadIdx.x % PARTICLES_PER_BLOCK], v_tot);
        } else {
            adjust_time<T, id, coll>(block_t, block_dt, block_tmax, state, block_derivs, x_temp, has_left, block_dtmax, is_valid_arr);
        }


        // if the particle has left, go get another one
        if(threadIdx.x < PARTICLES_PER_BLOCK && is_valid_arr[threadIdx.x] && \
            (block_t[threadIdx.x] >= block_tmax[threadIdx.x] || has_left[threadIdx.x])){
            // write output for current particle
            out[ncols*idx] = block_t[threadIdx.x];
            for(int i=0; i<n_state_elts; ++i){
                out[ncols*idx + i + 1] = state[i*PARTICLES_PER_BLOCK + threadIdx.x];
            }
            out[ncols*idx + n_state_elts + 1] = block_dt[threadIdx.x];
            out[ncols*idx + n_state_elts + 2] = block_mu[threadIdx.x];
            if constexpr (coll){
                out[ncols*idx + n_state_elts + 3] = v_tot[threadIdx.x];
            }

            // load the next particle
            idx = atomicAdd(&next_particle_d, 1);
            if(idx < nparticles_d){
                T* loc_arr = init_pos + n_state_elts*idx;
                for(int i=0; i<n_state_elts; ++i){
                    state[i*PARTICLES_PER_BLOCK + threadIdx.x] = init_pos[n_state_elts*idx + i];
                }
                block_dt[threadIdx.x] = dt[idx];
                block_mu[threadIdx.x] = mu[idx];
                block_t[threadIdx.x] = t[idx];
                block_dtmax[threadIdx.x] = dtmax[idx];
                block_tmax[threadIdx.x] = tmax[idx];
                has_left[threadIdx.x] = false;
                symmetry_exploited[threadIdx.x] = false;

                if constexpr (coll){
                    curand_init(coll_seed_d, (unsigned long long)idx, 0ULL, &rng_state[threadIdx.x]);
                    v_tot[threadIdx.x] = T(v_total_d);
                    if(block_t[threadIdx.x] < block_tmax[threadIdx.x]){
                        block_dt[threadIdx.x] = min(block_dt[threadIdx.x],
                            T(block_tmax[threadIdx.x] - block_t[threadIdx.x]));
                    }
                }
            } else {
                is_valid_arr[threadIdx.x] = false;
            }
        }
        __syncthreads();
    }
    return;
}


// ---------------------------------------------------------------------------
// Copy the background profiles to the GPU so the collision kick can read
// them, and record the RNG seed. This is the GPU counterpart of
// make_thermal_views (collisions.h), which does the same job for the CPU.
// The returned pointers are the caller's to free once the launch is done.
// ---------------------------------------------------------------------------
static double* upload_collision_backgrounds(
    const vector<ThermalBackground>& backgrounds, unsigned long long rng_seed)
{
    double* owned = nullptr;
    int n = (int)backgrounds.size();
    gpuErrchk(cudaMemcpyToSymbol(coll_seed_d, &rng_seed, sizeof(unsigned long long)));

    if (n == 0) {
        int zero = 0;
        gpuErrchk(cudaMemcpyToSymbol(coll_n_backgrounds_d, &zero, sizeof(int)));
        return owned;
    }

    vector<double> all_backgrounds;
    int offset[COLL_MAX_SPECIES];
    for (int i = 0; i < n; ++i) {
        const ThermalBackground& bg = backgrounds[i];
        offset[i] = all_backgrounds.size();
        for (int j = 0; j < bg.s_grid.size(); ++j){
            all_backgrounds.push_back(bg.n_grid[j]);
            all_backgrounds.push_back(bg.T_grid[j]);
        }
    }

    double* nT_d; // stores n and T in device memory
    gpuErrchk(cudaMalloc(&nT_d, all_backgrounds.size() * sizeof(double)));
    gpuErrchk(cudaMemcpy(nT_d, all_backgrounds.data(),
                         all_backgrounds.size() * sizeof(double),
                         cudaMemcpyHostToDevice));


    ThermalBackgroundView views[COLL_MAX_SPECIES];
    for (int i = 0; i < n; ++i) {
        const ThermalBackground& bg = backgrounds[i];
        int np = (int)bg.s_grid.size();

        views[i].nT_grid = nT_d + offset[i];
        views[i].n_points = np;
        views[i].s_min    = bg.s_grid.front();
        views[i].s_max    = bg.s_grid.back();
        views[i].mass     = bg.mass;
        views[i].charge   = bg.charge;
    }
    gpuErrchk(cudaMemcpyToSymbol(coll_backgrounds_d, views, n * sizeof(ThermalBackgroundView)));
    gpuErrchk(cudaMemcpyToSymbol(coll_n_backgrounds_d, &n, sizeof(int)));
    return nT_d;
}

// Switch the kick back off and release the profile buffers, so a later
// collisionless launch does not see stale pointers in constant memory.
static void release_collision_backgrounds(double* owned)
{
    int zero = 0;
    gpuErrchk(cudaMemcpyToSymbol(coll_n_backgrounds_d, &zero, sizeof(int)));
    gpuErrchk(cudaFree(owned));
}

template<typename T, RHS id, bool coll, typename... Args>
vector<T> gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
    py::array_t<T> loc_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in,
    int nparticles, Args... args){

    constexpr int n_state_elts = map_rhs_to_n_state_elts<id>();
    //  read data in from python
    T* loc_init_arr = create_array(loc_init);
    T* vtang_arr = create_array(vtang);
    T* quadpts_arr = create_array(quad_pts);
    double* x1_range_arr = create_array(x1_range);
    double* x2_range_arr = create_array(x2_range);
    double* x3_range_arr = create_array(x3_range);
    T* dt_in_arr = create_array(dt_in);
    T* mu_in_arr = create_array(mu_in);
    double* tmax_arr = create_array(tmax);

    // allocate and copy to device memory
    double x1_range_ext[4];
    double x2_range_ext[4];
    double x3_range_ext[4];

    for(int i=0; i<3; ++i){
        x1_range_ext[i] = x1_range_arr[i];
        x2_range_ext[i] = x2_range_arr[i];
        x3_range_ext[i] = x3_range_arr[i];
    }
    // precompute inverse grid sizes
    x1_range_ext[3] = (x1_range_ext[2] - 1) / (x1_range_ext[1] - x1_range_ext[0]) ;
    x2_range_ext[3] = (x2_range_ext[2] - 1) /(x2_range_ext[1] - x2_range_ext[0]) ;
    x3_range_ext[3] = (x3_range_ext[2] - 1)/ (x3_range_ext[1] - x3_range_ext[0]) ;

    int n_x1 = (x1_range_ext[2]-1)/3;
    int n_x2 = (x2_range_ext[2]-1)/3;
    int n_x3 = (x3_range_ext[2]-1)/3;
    int n_x23 = 64*n_x1*n_x2*n_x3;

    // combine ranges into one array
    double grid_ranges[12];
    for(int i=0; i<4; ++i){
        grid_ranges[i] = x1_range_ext[i];
        grid_ranges[4 + i] = x2_range_ext[i];
        grid_ranges[8 + i] = x3_range_ext[i];
    }

    gpuErrchk(cudaMemcpyToSymbol(grid_ranges_d, grid_ranges, 12*sizeof(double)) );
    gpuErrchk(cudaMemcpyToSymbol(mass_d, &m, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(charge_d, &q, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(atol_d, &tol, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(rtol_d, &tol, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(v_total_d, &vtotal, sizeof(double)));


    gpuErrchk(cudaMemcpyToSymbol(n_x2_d, &n_x2, sizeof(int)) );
    gpuErrchk(cudaMemcpyToSymbol(n_x3_d, &n_x3, sizeof(int)) );
    gpuErrchk(cudaMemcpyToSymbol(n_x23_d, &n_x23, sizeof(int)) );
    gpuErrchk(cudaMemcpyToSymbol(nparticles_d, &nparticles, sizeof(int)));

    T init_pos[n_state_elts * nparticles];
    // load initial conditions
    for(int i=0; i<nparticles; ++i){
        int start = 3*i;

        T s = loc_init_arr[start];
        T theta = loc_init_arr[start+1];

        for(int j=0; j<3; j++){
            init_pos[n_state_elts*i + j] = loc_init_arr[start + j];
        }
        if constexpr(id == RHS::FO_Cartesian){
            init_pos[n_state_elts*i + 3] = vtang_arr[3*i + 0];
            init_pos[n_state_elts*i + 4] = vtang_arr[3*i + 1];
            init_pos[n_state_elts*i + 5] = vtang_arr[3*i + 2];
        } else {
            init_pos[n_state_elts*i + 3] = vtang_arr[i];
        }
    }



    T* init_pos_d;
    gpuErrchk(cudaMalloc((void**)&init_pos_d, n_state_elts * nparticles * sizeof(T)) );
    gpuErrchk(cudaMemcpy(init_pos_d, init_pos, n_state_elts * nparticles * sizeof(T), cudaMemcpyHostToDevice) );

    T* quadpts_d;
    gpuErrchk(cudaMalloc((void**)&quadpts_d, quad_pts.size() * sizeof(T)) );
    gpuErrchk(cudaMemcpy(quadpts_d, quadpts_arr, quad_pts.size() * sizeof(T), cudaMemcpyHostToDevice) );

    T* dt_d;
    gpuErrchk(cudaMalloc((void**)&dt_d, dt_in.size() * sizeof(T)) );
    gpuErrchk(cudaMemcpy(dt_d, dt_in_arr, dt_in.size() * sizeof(T), cudaMemcpyHostToDevice) );

    // scratch spaces
    T* mu_d;
    gpuErrchk(cudaMalloc((void**)&mu_d, nparticles * sizeof(T)) );
    gpuErrchk(cudaMemcpy(mu_d, mu_in_arr, nparticles * sizeof(T), cudaMemcpyHostToDevice) );

    T* t_d;
    cudaMalloc((void**)&t_d, nparticles*sizeof(T));
    cudaMemset(t_d, 0, nparticles*sizeof(T));

    double* tmax_d;
    gpuErrchk(cudaMalloc((void**)&tmax_d, nparticles * sizeof(double)) );
    gpuErrchk(cudaMemcpy(tmax_d, tmax_arr, nparticles * sizeof(double), cudaMemcpyHostToDevice) );

    T* dtmax_d;
    gpuErrchk(cudaMalloc((void**)&dtmax_d, nparticles * sizeof(T)) );

    // a collisional launch appends the total speed, which the kick changes
    constexpr int ncols = 3 + n_state_elts + (coll ? 1 : 0);
    T* out_d;
    gpuErrchk(cudaMalloc((void**)&out_d, ncols * nparticles * sizeof(T)) );

    // launch params
    int nthreads = THREADS_PER_BLOCK;
    int setup_nblks = nparticles / PARTICLES_PER_BLOCK + 1;

    // compute maximum number of blocks for a single wave for persistent threads
    int numSMs;
    cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, 0);
    int blocks_per_sm;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm,
        particle_trace_kernel<T, id, coll>, THREADS_PER_BLOCK, 0);
    int nblks = blocks_per_sm * numSMs;

    int scratch_nblks = max(setup_nblks, nblks);
    T* derivs_d;
    cudaMalloc((void**)&derivs_d, 7*map_rhs_to_n_deriv_outputs<id, coll>()*scratch_nblks*PARTICLES_PER_BLOCK*sizeof(T));


    setup_kernel<T, id, coll><<<setup_nblks, nthreads>>>(init_pos_d, quadpts_d, mu_d, dt_d, dtmax_d,
                                            t_d, derivs_d, nparticles, args...);


    // initialize global counter
    int n_total_threads = nblks*PARTICLES_PER_BLOCK;
    gpuErrchk(cudaMemcpyToSymbol(next_particle_d, &n_total_threads, sizeof(int)) );
    particle_trace_kernel<T, id, coll><<<nblks, nthreads>>>(out_d, init_pos_d, quadpts_d, derivs_d, mu_d, tmax_d, t_d, dt_d, dtmax_d, args...);

    T out[ncols*nparticles];
    gpuErrchk(cudaMemcpy(out, out_d, ncols * nparticles * sizeof(T), cudaMemcpyDeviceToHost) );

    gpuErrchk( cudaFree(quadpts_d) );
    gpuErrchk( cudaFree(init_pos_d) );
    gpuErrchk( cudaFree(out_d) );
    gpuErrchk(cudaFree(derivs_d));
    gpuErrchk(cudaFree(dt_d));
    gpuErrchk(cudaFree(t_d));
    gpuErrchk(cudaFree(tmax_d));
    gpuErrchk(cudaFree(dtmax_d));
    gpuErrchk(cudaFree(mu_d));
    vector<T> particle_output(ncols*nparticles);
    for(int i=0; i<ncols*nparticles; ++i){
        particle_output[i] = out[i];
    }

    return particle_output;
}

template<typename T>
vector<T> gc_cartesian_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<T> xyz_init, double m, double q, double vtotal, py::array_t<T> vtang,
        py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, int nparticles){
            return gpu_tracing<T, RHS::GC_CartesianVacuum, false>(quad_pts, rrange, phirange, zrange, xyz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles);
        }

template vector<double> gc_cartesian_gpu_tracing<double>(py::array_t<double> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<double> xyz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, int nparticles);

template vector<float> gc_cartesian_gpu_tracing<float>(py::array_t<float> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<float> xyz_init, double m, double q, double vtotal, py::array_t<float> vtang,
        py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, int nparticles);

template<typename T>
vector<T> fo_cartesian_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<T> xyz_init, double m, double q, double vtotal, py::array_t<T> vtang,
        py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, int nparticles){
            return gpu_tracing<T, RHS::FO_Cartesian, false>(quad_pts, rrange, phirange, zrange, xyz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles);
        }

template vector<double> fo_cartesian_gpu_tracing<double>(py::array_t<double> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<double> xyz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, int nparticles);

template vector<float> fo_cartesian_gpu_tracing<float>(py::array_t<float> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<float> xyz_init, double m, double q, double vtotal, py::array_t<float> vtang,
        py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, int nparticles);

template<typename T>
vector<T> boozer_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang,
        py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, bool vacuum){

    // read data in from python
    // T* stz_init_arr = create_array(stz_init);

    // for(int i=0; i<nparticles; ++i){
    //     T s = stz_init_arr[3*i];
    //     T theta = stz_init_arr[3*i+1];

    //     stz_init_arr[3*i] = s*cos(theta);
    //     stz_init_arr[3*i+1] = s*sin(theta);
    // }
    double inv_psi0_charge = 1.0 / (psi0*q);
    gpuErrchk(cudaMemcpyToSymbol(psi0_d, &psi0, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_charge_d, &inv_psi0_charge, sizeof(double)));
    double inv_psi0 = 1.0 / psi0;
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_d, &inv_psi0, sizeof(double)));

    std::vector<T> results;
    if (vacuum) {
        results = gpu_tracing<T, RHS::GC_BoozerVacuum, false>(quad_pts, srange, trange, zrange, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles);
    } else {
        results = gpu_tracing<T, RHS::GC_Boozer, false>(quad_pts, srange, trange, zrange, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles);
    }

    // for(int i=0; i<nparticles; ++i){
    //     T x1 = results[7*i+1];
    //     T x2 = results[7*i+2];

    //     results[7*i+1] = sqrt(x1*x1 + x2*x2);
    //     results[7*i+2] = atan2(x2, x1);
    // }

    return results;
}

template vector<double> boozer_gpu_tracing<double>(py::array_t<double> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles, bool vacuum);

template vector<float> boozer_gpu_tracing<float>(py::array_t<float> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<float> stz_init, double m, double q, double vtotal, py::array_t<float> vtang,
        py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, double psi0, int nparticles, bool vacuum);

// Collisional Cartesian tracing. Identical to cartesian_gpu_tracing apart
// from uploading the background profiles and a seed, and reading the
// 8-column quad-point layout whose last column is the flux label the
// profiles are parametrized by. mu is always the kernel's to derive, since
// collisions change it and a run cannot be continued from an earlier one.
vector<double> cartesian_collision_gpu_tracing(py::array_t<double> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<double> xyz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, int nparticles,
        const vector<ThermalBackground>& backgrounds, unsigned long long rng_seed){

    py::array_t<double> mu_in = py::array_t<double>(nparticles);
    std::fill_n(mu_in.mutable_data(), nparticles, -1.0);

    double* owned = upload_collision_backgrounds(backgrounds, rng_seed);
    vector<double> results = gpu_tracing<double, RHS::GC_CartesianVacuum, true>(
        quad_pts, rrange, phirange, zrange, xyz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles);
    release_collision_backgrounds(owned);
    return results;
}

// Collisional Boozer tracing. Identical to boozer_gpu_tracing apart from
// uploading the background profiles and a seed; the kick itself lives in the
// shared step logic. Initial conditions arrive in the pseudo-Cartesian
// coordinates the kernel integrates in, as they do for boozer_gpu_tracing.
vector<double> boozer_collision_gpu_tracing(py::array_t<double> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, double psi0, int nparticles,
        const vector<ThermalBackground>& backgrounds, bool vacuum, unsigned long long rng_seed){

    double inv_psi0_charge = 1.0 / (psi0*q);
    double inv_psi0 = 1.0 / psi0;
    gpuErrchk(cudaMemcpyToSymbol(psi0_d, &psi0, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_charge_d, &inv_psi0_charge, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_d, &inv_psi0, sizeof(double)));

    py::array_t<double> mu_in = py::array_t<double>(nparticles);
    std::fill_n(mu_in.mutable_data(), nparticles, -1.0);

    double* owned = upload_collision_backgrounds(backgrounds, rng_seed);
    vector<double> results;
    if (vacuum) {
        results = gpu_tracing<double, RHS::GC_BoozerVacuum, true>(
            quad_pts, srange, trange, zrange, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles);
    } else {
        results = gpu_tracing<double, RHS::GC_Boozer, true>(
            quad_pts, srange, trange, zrange, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles);
    }
    release_collision_backgrounds(owned);
    return results;
}

template<typename T>
vector<T> boozer_saw_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles){

    //  read data in from python
    T* stz_init_arr = create_array(stz_init);
    double* saw_srange_arr = create_array(saw_srange);
    int* saw_m_arr = create_array(saw_m);
    int* saw_n_arr = create_array(saw_n);
    T* saw_phihats_arr = create_array(saw_phihats);

    int* saw_m_d;
    gpuErrchk( cudaMalloc((void**)&saw_m_d, saw_m.size() * sizeof(int)) );
    gpuErrchk( cudaMemcpy(saw_m_d, saw_m_arr, saw_m.size() * sizeof(int), cudaMemcpyHostToDevice) );

    int* saw_n_d;
    gpuErrchk( cudaMalloc((void**)&saw_n_d, saw_n.size() * sizeof(int)) );
    gpuErrchk( cudaMemcpy(saw_n_d, saw_n_arr, saw_n.size() * sizeof(int), cudaMemcpyHostToDevice) );

    T* saw_phihats_d;
    gpuErrchk( cudaMalloc((void**)&saw_phihats_d, saw_phihats.size() * sizeof(T)) );
    gpuErrchk( cudaMemcpy(saw_phihats_d, saw_phihats_arr, saw_phihats.size() * sizeof(T), cudaMemcpyHostToDevice) );

    // for(int i=0; i<nparticles; ++i){
    //     T s = stz_init_arr[3*i];
    //     T theta = stz_init_arr[3*i+1];

    //     stz_init_arr[3*i] = s*cos(theta);
    //     stz_init_arr[3*i+1] = s*sin(theta);
    // }
    // copy saw s_range to constant memory
    double saw_srange_ext[4];
    for(int i=0; i<3; ++i){
        saw_srange_ext[i] = saw_srange_arr[i];
    }
    saw_srange_ext[3] = (saw_srange_ext[1] - saw_srange_ext[0]) / (saw_srange_ext[2] - 1);
    gpuErrchk(cudaMemcpyToSymbol(saw_srange_d, saw_srange_ext, 4*sizeof(double)) );
    gpuErrchk(cudaMemcpyToSymbol(psi0_d, &psi0, sizeof(double)));

    // copy inv_psi0 to constant memory
    double inv_psi0 = 1.0 / psi0;
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_d, &inv_psi0, sizeof(double)));

    std::vector<T> results =  gpu_tracing<T, RHS::GC_BoozerVacuumSAW, false>(quad_pts, srange, trange, zrange, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles,
                                                                        saw_omega, saw_m_d, saw_n_d, saw_phihats_d, saw_nharmonics);

    gpuErrchk( cudaFree(saw_m_d) );
    gpuErrchk( cudaFree(saw_n_d) );
    gpuErrchk( cudaFree(saw_phihats_d) );

    // for(int i=0; i<nparticles; ++i){
    //     T x1 = results[7*i+1];
    //     T x2 = results[7*i+2];

    //     results[7*i+1] = sqrt(x1*x1 + x2*x2);
    //     results[7*i+2] = atan2(x2, x1);
    // }

    return results;
}

template vector<double> boozer_saw_gpu_tracing<double>(py::array_t<double> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles);

template vector<float> boozer_saw_gpu_tracing<float>(py::array_t<float> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<float> saw_phihats, int saw_nharmonics,
        py::array_t<float> stz_init, double m, double q, double vtotal, py::array_t<float> vtang, py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, double psi0, int nparticles);

template<typename T>
vector<T> boozer_saw_nok_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles){

    //  read data in from python
    T* stz_init_arr = create_array(stz_init);
    double* saw_srange_arr = create_array(saw_srange);
    int* saw_m_arr = create_array(saw_m);
    int* saw_n_arr = create_array(saw_n);
    T* saw_phihats_arr = create_array(saw_phihats);

    int* saw_m_d;
    cudaMalloc((void**)&saw_m_d, saw_m.size() * sizeof(int));
    cudaMemcpy(saw_m_d, saw_m_arr, saw_m.size() * sizeof(int), cudaMemcpyHostToDevice);

    int* saw_n_d;
    cudaMalloc((void**)&saw_n_d, saw_n.size() * sizeof(int));
    cudaMemcpy(saw_n_d, saw_n_arr, saw_n.size() * sizeof(int), cudaMemcpyHostToDevice);

    T* saw_phihats_d;
    cudaMalloc((void**)&saw_phihats_d, saw_phihats.size() * sizeof(T));
    cudaMemcpy(saw_phihats_d, saw_phihats_arr, saw_phihats.size() * sizeof(T), cudaMemcpyHostToDevice);

    // for(int i=0; i<nparticles; ++i){
    //     T s = stz_init_arr[3*i];
    //     T theta = stz_init_arr[3*i+1];

    //     stz_init_arr[3*i] = s*cos(theta);
    //     stz_init_arr[3*i+1] = s*sin(theta);
    // }
    // copy saw s_range to constant memory
    double saw_srange_ext[4];
    for(int i=0; i<3; ++i){
        saw_srange_ext[i] = saw_srange_arr[i];
    }
    saw_srange_ext[3] = (saw_srange_ext[1] - saw_srange_ext[0]) / (saw_srange_ext[2] - 1);
    gpuErrchk(cudaMemcpyToSymbol(saw_srange_d, saw_srange_ext, 4*sizeof(double)) );
    gpuErrchk(cudaMemcpyToSymbol(psi0_d, &psi0, sizeof(double)));

    // copy inv_psi0 to constant memory
    double inv_psi0 = 1.0 / psi0;
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_d, &inv_psi0, sizeof(double)));

    std::vector<T> results =  gpu_tracing<T, RHS::GC_BoozerNoKSAW, false>(quad_pts, srange, trange, zrange, stz_init, m, q, vtotal, vtang, tmax, tol, dt_in, mu_in, nparticles,
                                                                        saw_omega, saw_m_d, saw_n_d, saw_phihats_d, saw_nharmonics);

    gpuErrchk( cudaFree(saw_m_d) );
    gpuErrchk( cudaFree(saw_n_d) );
    gpuErrchk( cudaFree(saw_phihats_d) );

    // for(int i=0; i<nparticles; ++i){
    //     T x1 = results[7*i+1];
    //     T x2 = results[7*i+2];

    //     results[7*i+1] = sqrt(x1*x1 + x2*x2);
    //     results[7*i+2] = atan2(x2, x1);
    // }
    return results;
}

template vector<double> boozer_saw_nok_gpu_tracing<double>(py::array_t<double> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles);

template vector<float> boozer_saw_nok_gpu_tracing<float>(py::array_t<float> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<float> saw_phihats, int saw_nharmonics,
        py::array_t<float> stz_init, double m, double q, double vtotal, py::array_t<float> vtang, py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, double psi0, int nparticles);

/*
 * This function accounts for exploiting stellarator symmetry
 * It is only used in the interpolant test.
 */
template<typename T>
__device__ void account_for_symmetry_cartesian(T* interpolants, bool* symmetry_exploited){
    if(symmetry_exploited[threadIdx.x]){
        interpolants[0] *= T(-1.0);
        interpolants[4] *= T(-1.0);
        interpolants[5] *= T(-1.0);
    }
}

template<typename T, RHS id>
__device__ void account_for_symmetry_boozer(T* interpolants, bool* symmetry_exploited){
    // modB, dmodBds, dmodBdtheta, dmodBdzeta, G, iota
    if(symmetry_exploited[threadIdx.x]){
        interpolants[2] *= T(-1.0);
        interpolants[3] *= T(-1.0);
    }
}
template<typename T, CoordSys coord>
__device__ void account_for_symmetry(T* interpolants, bool* symmetry_exploited){
    if constexpr(coord == CoordSys::Cartesian ){
        account_for_symmetry_cartesian(interpolants, symmetry_exploited);
    } else if constexpr(coord == CoordSys::Boozer){
        account_for_symmetry_boozer(interpolants, symmetry_exploited);
    } else{
        printf("default account_for_symmetry not implemented\n");
    }
};



// RHS-aware symmetry correction used by the interpolation test helper
template<typename T, RHS id, int n>
__device__ void account_for_symmetry_rhs(T* interpolants, bool* symmetry_exploited){
    if(!symmetry_exploited[threadIdx.x]) return;
    if constexpr ((id == RHS::GC_CartesianVacuum) || (id == RHS::FO_Cartesian)){
        interpolants[0] *= T(-1.0);
        if constexpr (n >= 6) {
            interpolants[4] *= T(-1.0);
            interpolants[5] *= T(-1.0);
        }
    } else if constexpr (id == RHS::GC_BoozerVacuum || id == RHS::GC_BoozerVacuumSAW){
        // Only theta/zeta derivatives flip sign
        interpolants[2] *= T(-1.0);
        interpolants[3] *= T(-1.0);
    } else if constexpr (id == RHS::GC_Boozer){
        // 12-field ordering: flip dB/dtheta, dB/dzeta, and K
        interpolants[2] *= T(-1.0);  // d|B|/dtheta
        interpolants[3] *= T(-1.0);  // d|B|/dzeta
        if constexpr (n >= 12) {
            interpolants[9] *= T(-1.0); // K
        }
    }
}


template <typename T, RHS id, int n>
__global__ void test_gpu_interpolation_kernel(T* quad_pts, T* loc, T* out, T* derivs, T* dt, T* t, int n_points){
    int idx = threadIdx.x + blockIdx.x*PARTICLES_PER_BLOCK;
    constexpr int n_state_elts = map_rhs_to_n_state_elts<id>();

    __shared__ T x_temp[(n_state_elts + 1) * PARTICLES_PER_BLOCK];
    __shared__ bool symmetry_exploited[PARTICLES_PER_BLOCK];
    __shared__ int cell_index_start[3*PARTICLES_PER_BLOCK];
    __shared__ T shape_fun_vals[12*PARTICLES_PER_BLOCK];

    __shared__ T state[n_state_elts * PARTICLES_PER_BLOCK];
    T* block_derivs = derivs + 7*map_rhs_to_n_deriv_outputs<id, false>()*blockIdx.x*PARTICLES_PER_BLOCK;
    T* block_dt = dt + blockIdx.x*PARTICLES_PER_BLOCK;
    T* block_t = t + blockIdx.x*PARTICLES_PER_BLOCK;

    __shared__ T block_interpolants[n*PARTICLES_PER_BLOCK];

    T* loc_arr = loc + 3*idx;
    T* out_arr  =  out + idx*n;

    bool is_valid = idx < n_points && threadIdx.x < PARTICLES_PER_BLOCK;

    __shared__ bool is_valid_arr[PARTICLES_PER_BLOCK];
    if(threadIdx.x < PARTICLES_PER_BLOCK){
        is_valid_arr[threadIdx.x] = is_valid;
    }
    if(is_valid){
        block_dt[threadIdx.x] = 1e-3; // needed for build_state
        symmetry_exploited[threadIdx.x] = false;
        for(int i=0; i<3; ++i){
            state[i*PARTICLES_PER_BLOCK + threadIdx.x] = loc_arr[i];
        }
        for(int i=3; i<n_state_elts; ++i){
            state[i*PARTICLES_PER_BLOCK + threadIdx.x] = 0.0; // dummy values
        }
        block_t[threadIdx.x] = 0.0; // dummy time value


        for(int i=0; i<n; ++i){
            block_interpolants[i*PARTICLES_PER_BLOCK + threadIdx.x] = 0.0;
        }
    }

    build_state<T, id, false, 0>(x_temp, state, block_derivs, block_t, block_dt, is_valid_arr);
    __syncthreads();
    compute_shape_fns<T, id>(x_temp, symmetry_exploited, cell_index_start, shape_fun_vals, is_valid_arr);
    __syncthreads();
    interpolate<T, n>(block_interpolants, quad_pts, cell_index_start, shape_fun_vals, is_valid_arr);
    __syncthreads();

    if(is_valid){
        for(int i=0; i<n; ++i){
            out_arr[i] = block_interpolants[i*PARTICLES_PER_BLOCK + threadIdx.x];

        }
        // Apply symmetry fixes with RHS/layout awareness
        account_for_symmetry_rhs<T, id, n>(out_arr, symmetry_exploited);
    }
}


template<typename T>
py::array_t<T> test_gpu_interpolation(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<T> loc, std::string rhs, int n_points){
    // read data in from python
    T* quadpts_arr = create_array<T>(quad_pts);
    double* x1_range_arr = create_array(x1_range);
    double* x2_range_arr = create_array(x2_range);
    double* x3_range_arr = create_array(x3_range);
    T* loc_arr = create_array<T>(loc);

    // map input data
    // Cartesian Coordinates
    if((rhs == "cartesian_vacuum") || (rhs == "fo_cartesian_vacuum")){
        for(int i=0; i<n_points; ++i){
            T x = loc_arr[3*i] * cos(loc_arr[3*i + 1]);
            T y = loc_arr[3*i] * sin(loc_arr[3*i + 1]);

            loc_arr[3*i] = x;
            loc_arr[3*i+1] = y;
        }
    }

    // Boozer Coordinates
    if((rhs == "boozer_vacuum") || (rhs == "boozer_saw_vacuum") || (rhs == "boozer") || (rhs == "boozer_saw_nok")){
        for(int i=0; i<n_points; ++i){
            T x1 = loc_arr[3*i] * cos(loc_arr[3*i + 1]);
            T x2 = loc_arr[3*i] * sin(loc_arr[3*i + 1]);

            loc_arr[3*i] = x1;
            loc_arr[3*i+1] = x2;
        }
    }

    int n;
    if(rhs == "cartesian_vacuum"){
        n = 7;
    } else if(rhs == "boozer_vacuum"){
        n = 6;
    } else if(rhs == "boozer_saw_vacuum" || rhs == "boozer_saw_nok"){
        n = 10;
    } else if(rhs == "boozer"){
        n = 12;
    } else if (rhs == "fo_cartesian_vacuum"){
        n = 4;
    } else{
        throw std::invalid_argument("Invalid RHS type");
    }   

    // allocate and copy to device memory
    double x1_range_ext[4];
    double x2_range_ext[4];
    double x3_range_ext[4];

    for(int i=0; i<3; ++i){
        x1_range_ext[i] = x1_range_arr[i];
        x2_range_ext[i] = x2_range_arr[i];
        x3_range_ext[i] = x3_range_arr[i];
    }
    // precompute inverse grid sizes
    x1_range_ext[3] = (x1_range_ext[2] - 1) / (x1_range_ext[1] - x1_range_ext[0]) ;
    x2_range_ext[3] = (x2_range_ext[2] - 1) /(x2_range_ext[1] - x2_range_ext[0]) ;
    x3_range_ext[3] = (x3_range_ext[2] - 1)/ (x3_range_ext[1] - x3_range_ext[0]) ;

    int n_x1 = (x1_range_ext[2]-1)/3;
    int n_x2 = (x2_range_ext[2]-1)/3;
    int n_x3 = (x3_range_ext[2]-1)/3;
    int n_x23 = 64*n_x1*n_x2*n_x3;

    double grid_ranges[12];
    for(int i=0; i<4; ++i){
        grid_ranges[i] = x1_range_ext[i];
        grid_ranges[4 + i] = x2_range_ext[i];
        grid_ranges[8 + i] = x3_range_ext[i];
    }

    gpuErrchk(cudaMemcpyToSymbol(grid_ranges_d, grid_ranges, 12*sizeof(double)) );

    gpuErrchk(cudaMemcpyToSymbol(n_x2_d, &n_x2, sizeof(int)) );
    gpuErrchk(cudaMemcpyToSymbol(n_x3_d, &n_x3, sizeof(int)) );
    gpuErrchk(cudaMemcpyToSymbol(n_x23_d, &n_x23, sizeof(int)) );

    T* quadpts_d;
    cudaMalloc((void**)&quadpts_d, quad_pts.size() * sizeof(T));
    cudaMemcpy(quadpts_d, quadpts_arr, quad_pts.size() * sizeof(T), cudaMemcpyHostToDevice);

    T* loc_d;
    cudaMalloc((void**)&loc_d, loc.size() * sizeof(T));
    cudaMemcpy(loc_d, loc_arr, loc.size() * sizeof(T), cudaMemcpyHostToDevice);

    T* derivs_d;
    cudaMalloc((void**)&derivs_d, 7*5*n_points * sizeof(T));
    T* dt_d;
    cudaMalloc((void**)&dt_d, n_points * sizeof(T));

    T* t_d;
    cudaMalloc((void**)&t_d, n_points * sizeof(T));

    T* out_d;
    cudaMalloc((void**)&out_d, n*n_points * sizeof(T));

    int nthreads = THREADS_PER_BLOCK;
    int nblks = n_points / PARTICLES_PER_BLOCK + 1;

    if(rhs == "cartesian_vacuum"){
        test_gpu_interpolation_kernel<T, RHS::GC_CartesianVacuum, 7><<<nblks, nthreads>>>(quadpts_d, loc_d, out_d, derivs_d, dt_d, t_d, n_points);
    } else if(rhs == "boozer_vacuum") {
        test_gpu_interpolation_kernel<T, RHS::GC_BoozerVacuum, 6><<<nblks, nthreads>>>(quadpts_d, loc_d, out_d, derivs_d, dt_d, t_d, n_points);
    } else if(rhs == "boozer_saw_vacuum" || rhs == "boozer_saw_nok") {
        test_gpu_interpolation_kernel<T, RHS::GC_BoozerVacuumSAW, 10><<<nblks, nthreads>>>(quadpts_d, loc_d, out_d, derivs_d, dt_d, t_d, n_points);
    } else if(rhs == "boozer") {
        test_gpu_interpolation_kernel<T, RHS::GC_Boozer, 12><<<nblks, nthreads>>>(quadpts_d, loc_d, out_d, derivs_d, dt_d, t_d, n_points);
    } else if(rhs == "fo_cartesian_vacuum") {
        test_gpu_interpolation_kernel<T, RHS::FO_Cartesian, 4><<<nblks, nthreads>>>(quadpts_d, loc_d, out_d, derivs_d, dt_d, t_d, n_points);
    }
    T out[n*n_points];
    gpuErrchk( cudaMemcpy(&out, out_d, n*n_points * sizeof(T), cudaMemcpyDeviceToHost) );

    auto result = py::array_t<T>(n*n_points, out);

    gpuErrchk( cudaFree(quadpts_d) );
    gpuErrchk( cudaFree(loc_d) );
    gpuErrchk( cudaFree(out_d) );

    return result;

}

// compile for desired types
template py::array_t<double> test_gpu_interpolation<double>(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<double> loc, std::string rhs, int n_points);
template py::array_t<float> test_gpu_interpolation<float>(py::array_t<float> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<float> loc, std::string rhs, int n_points);

template<typename T, RHS id, typename... Args>
__global__ void test_gpu_derivs_kernel(T* quad_pts, T* init_pos, T* time, T* out, T* derivs, T* mu, T* dt, T* dtmax, int n_points, Args... args){
    int idx = threadIdx.x + blockIdx.x*PARTICLES_PER_BLOCK;
    constexpr int n_state_elts = map_rhs_to_n_state_elts<id>();

    T* loc_arr = init_pos + n_state_elts*idx;
    T* out_arr  =  out + n_state_elts*idx;

    __shared__ T x_temp[(n_state_elts + 1) * PARTICLES_PER_BLOCK];
    T* block_derivs = derivs + 7*map_rhs_to_n_deriv_outputs<id, false>()*blockIdx.x*PARTICLES_PER_BLOCK;
    __shared__ bool symmetry_exploited[PARTICLES_PER_BLOCK];
    __shared__ int cell_index_start[3*PARTICLES_PER_BLOCK];
    __shared__ T shape_fun_vals[12*PARTICLES_PER_BLOCK];
    T* block_mu = mu + blockIdx.x*PARTICLES_PER_BLOCK;
    T* block_dt = dt + blockIdx.x*PARTICLES_PER_BLOCK;
    T* block_t = time + blockIdx.x*PARTICLES_PER_BLOCK;
    T* block_dtmax = dtmax + blockIdx.x*PARTICLES_PER_BLOCK;

    __shared__ T state[n_state_elts * PARTICLES_PER_BLOCK];

    bool is_valid = idx < n_points && threadIdx.x < PARTICLES_PER_BLOCK;
    __shared__ bool is_valid_arr[PARTICLES_PER_BLOCK];
    if(threadIdx.x < PARTICLES_PER_BLOCK){
        is_valid_arr[threadIdx.x] = is_valid;
    }
    if(is_valid){
        for(int i=0; i<n_state_elts; ++i){
            state[i*PARTICLES_PER_BLOCK + threadIdx.x] = loc_arr[i];
        }
    }
    __syncthreads();

    build_state<T, id, false, 0>(x_temp, state, block_derivs, block_t, block_dt, is_valid_arr);
    __syncthreads();
    compute_shape_fns<T, id>(x_temp, symmetry_exploited, cell_index_start, shape_fun_vals, is_valid_arr);

    __syncthreads();
    calc_derivs<T, id, false>(0, block_derivs + threadIdx.x, quad_pts, x_temp + threadIdx.x, symmetry_exploited + threadIdx.x,
         cell_index_start, shape_fun_vals, block_mu + threadIdx.x, is_valid_arr, args...);
    __syncthreads();

    if(is_valid){
        // copy back
        for(int i=0; i<n_state_elts; ++i){
            out_arr[i] = block_derivs[i*PARTICLES_PER_BLOCK + threadIdx.x];
        }

    }
}

template<typename T, RHS id, typename... Args>
py::array_t<T> test_gpu_derivatives(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
                                 py::array_t<T> loc, py::array_t<T> vpar, py::array_t<T> time, double v_total, double m, double q, int n_points, Args... args){

    T* quadpts_arr = create_array<T>(quad_pts);
    double* x1_range_arr = create_array<double>(x1_range);
    double* x2_range_arr = create_array<double>(x2_range);
    double* x3_range_arr = create_array<double>(x3_range);
    T* loc_arr = create_array<T>(loc);
    T* vpar_arr = create_array<T>(vpar);
    T* time_arr = create_array<T>(time);

    constexpr int n_state_elts = map_rhs_to_n_state_elts<id>();
    T init_pos[n_state_elts * n_points];
    // load initial conditions
    for(int i=0; i<n_points; ++i){
        T x1 = loc_arr[3*i + 0] * cos(loc_arr[3*i + 1]);
        T x2 = loc_arr[3*i + 0] * sin(loc_arr[3*i + 1]);
        init_pos[n_state_elts*i + 0] = x1;
        init_pos[n_state_elts*i + 1] = x2;
        init_pos[n_state_elts*i + 2] = loc_arr[3*i + 2];


        if constexpr(id == RHS::FO_Cartesian){
            init_pos[n_state_elts*i + 3] = vpar_arr[3*i + 0];
            init_pos[n_state_elts*i + 4] = vpar_arr[3*i + 1];
            init_pos[n_state_elts*i + 5] = vpar_arr[3*i + 2];
        } else {
            init_pos[n_state_elts*i + 3] = vpar_arr[i];
        }
    }

    T* quadpts_d;
    cudaMalloc((void**)&quadpts_d, quad_pts.size() * sizeof(T));
    cudaMemcpy(quadpts_d, quadpts_arr, quad_pts.size() * sizeof(T), cudaMemcpyHostToDevice);

    T* init_pos_d;
    cudaMalloc((void**)&init_pos_d, n_state_elts*n_points * sizeof(T));
    cudaMemcpy(init_pos_d, init_pos, n_state_elts*n_points * sizeof(T), cudaMemcpyHostToDevice);

    T* time_d;
    cudaMalloc((void**)&time_d, n_points*sizeof(T));
    cudaMemcpy(time_d, time_arr, n_points * sizeof(T), cudaMemcpyHostToDevice);

    // scratch spaces
    T* derivs_d;
    cudaMalloc((void**)&derivs_d, 7*map_rhs_to_n_deriv_outputs<id, false>()*n_points*sizeof(T));

    std::vector<T> dt_init(n_points, T(-1.0));
    T* dt_d;
    cudaMalloc((void**)&dt_d, n_points*sizeof(T));
    cudaMemcpy(dt_d, dt_init.data(), n_points*sizeof(T), cudaMemcpyHostToDevice);

    T* dtmax_d;
    cudaMalloc((void**)&dtmax_d, n_points*sizeof(T));

    std::vector<T> mu_init(n_points, T(-1.0));
    T* mu_d;
    cudaMalloc((void**)&mu_d, n_points*sizeof(T));
    cudaMemcpy(mu_d, mu_init.data(), n_points*sizeof(T), cudaMemcpyHostToDevice);

    T* out_d;
    cudaMalloc((void**)&out_d, n_state_elts*n_points * sizeof(T));

    // allocate and copy to device memory
    double x1_range_ext[4];
    double x2_range_ext[4];
    double x3_range_ext[4];

    for(int i=0; i<3; ++i){
        x1_range_ext[i] = x1_range_arr[i];
        x2_range_ext[i] = x2_range_arr[i];
        x3_range_ext[i] = x3_range_arr[i];
    }
    // precompute inverse grid sizes
    x1_range_ext[3] = (x1_range_ext[2] - 1) / (x1_range_ext[1] - x1_range_ext[0]) ;
    x2_range_ext[3] = (x2_range_ext[2] - 1) /(x2_range_ext[1] - x2_range_ext[0]) ;
    x3_range_ext[3] = (x3_range_ext[2] - 1)/ (x3_range_ext[1] - x3_range_ext[0]) ;

    int n_x1 = (x1_range_ext[2]-1)/3;
    int n_x2 = (x2_range_ext[2]-1)/3;
    int n_x3 = (x3_range_ext[2]-1)/3;
    int n_x23 = 64*n_x1*n_x2*n_x3;
    T tmax = 1e-2; // needed for setup_particle

    double grid_ranges[12];
    for(int i=0; i<4; ++i){
        grid_ranges[i] = x1_range_ext[i];
        grid_ranges[4 + i] = x2_range_ext[i];
        grid_ranges[8 + i] = x3_range_ext[i];
    }

    gpuErrchk(cudaMemcpyToSymbol(grid_ranges_d, grid_ranges, 12*sizeof(double)) );
    gpuErrchk(cudaMemcpyToSymbol(mass_d, &m, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(charge_d, &q, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(v_total_d, &v_total, sizeof(double)));

    gpuErrchk(cudaMemcpyToSymbol(n_x2_d, &n_x2, sizeof(int)) );
    gpuErrchk(cudaMemcpyToSymbol(n_x3_d, &n_x3, sizeof(int)) );
    gpuErrchk(cudaMemcpyToSymbol(n_x23_d, &n_x23, sizeof(int)) );

    bool is_test = true;
    gpuErrchk(cudaMemcpyToSymbol(is_test_d, &is_test, sizeof(bool)) );

    int nthreads = THREADS_PER_BLOCK;
    int nblks = n_points / PARTICLES_PER_BLOCK + 1;

    setup_kernel<T, id, false><<<nblks, nthreads>>>(init_pos_d, quadpts_d, mu_d, dt_d, dtmax_d,
                                                time_d, derivs_d, n_points, args...);
    test_gpu_derivs_kernel<T, id><<<nblks, nthreads>>>(quadpts_d, init_pos_d, time_d, out_d, derivs_d, mu_d,
                                                             dt_d, dtmax_d, n_points, args...);

    T out[n_state_elts*n_points];
    gpuErrchk( cudaMemcpy(&out, out_d, n_state_elts*n_points * sizeof(T), cudaMemcpyDeviceToHost) );
    auto result = py::array_t<T>(n_state_elts*n_points, out);

    gpuErrchk( cudaFree(quadpts_d) );
    gpuErrchk( cudaFree(init_pos_d) );
    gpuErrchk( cudaFree(time_d) );
    gpuErrchk( cudaFree(derivs_d) );
    gpuErrchk( cudaFree(mu_d) );
    gpuErrchk( cudaFree(dt_d) );
    gpuErrchk( cudaFree(dtmax_d) );
    gpuErrchk( cudaFree(out_d) );

    return result;
}


template<typename T>
py::array_t<T> test_derivatives_gc_cartesian(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<T> loc, py::array_t<T> vpar, double v_total, double m, double q, int n_points){
    py::array_t<T> time = py::array_t<T>(n_points); // dummy time
    std::fill(time.mutable_data(), time.mutable_data() + n_points, 0.0);
    return test_gpu_derivatives<T, RHS::GC_CartesianVacuum>(quad_pts, x1_range, x2_range, x3_range, loc, vpar, time, v_total, m, q, n_points);
}

template py::array_t<double> test_derivatives_gc_cartesian(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<double> loc, py::array_t<double> vpar, double v_total, double m, double q, int n_points);
template py::array_t<float> test_derivatives_gc_cartesian(py::array_t<float> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<float> loc, py::array_t<float> vpar, double v_total, double m, double q, int n_points);

template<typename T>
py::array_t<T> test_derivatives_fo_cartesian(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<T> loc, py::array_t<T> vpar, double v_total, double m, double q, int n_points){
    py::array_t<T> time = py::array_t<T>(n_points); // dummy time
    std::fill(time.mutable_data(), time.mutable_data() + n_points, 0.0);
    return test_gpu_derivatives<T, RHS::FO_Cartesian>(quad_pts, x1_range, x2_range, x3_range, loc, vpar, time, v_total, m, q, n_points);
}

template py::array_t<double> test_derivatives_fo_cartesian(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<double> loc, py::array_t<double> vpar, double v_total, double m, double q, int n_points);
template py::array_t<float> test_derivatives_fo_cartesian(py::array_t<float> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<float> loc, py::array_t<float> vpar, double v_total, double m, double q, int n_points);



template<typename T>
py::array_t<T> test_derivatives_boozer(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<T> loc, py::array_t<T> vpar, double v_total, double m, double q, double psi0, int n_points, bool vacuum){
    gpuErrchk(cudaMemcpyToSymbol(psi0_d, &psi0, sizeof(double)));
    double inv_psi0_charge = 1.0 / (psi0*q);
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_charge_d, &inv_psi0_charge, sizeof(double)));
    double inv_psi0 = 1.0 / psi0;
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_d, &inv_psi0, sizeof(double)));

    py::array_t<T> time = py::array_t<T>(n_points); // dummy time
    std::fill(time.mutable_data(), time.mutable_data() + n_points, T(0.0));

    if (vacuum) {
        return test_gpu_derivatives<T, RHS::GC_BoozerVacuum>(quad_pts, x1_range, x2_range, x3_range, loc, vpar, time, v_total, m, q, n_points);
    } else {
        return test_gpu_derivatives<T, RHS::GC_Boozer>(quad_pts, x1_range, x2_range, x3_range, loc, vpar, time, v_total, m, q, n_points);
    }
}

template py::array_t<double> test_derivatives_boozer<double>(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<double> loc, py::array_t<double> vpar, double v_total, double m, double q, double psi0, int n_points, bool vacuum);
template py::array_t<float> test_derivatives_boozer<float>(py::array_t<float> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<float> loc, py::array_t<float> vpar, double v_total, double m, double q, double psi0, int n_points, bool vacuum);

template<typename T>
py::array_t<T> test_derivatives_saw(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> loc, py::array_t<T> vpar, py::array_t<T> time, double v_total, double m, double q,  double psi0, int n_points){

    double* saw_srange_arr = create_array(saw_srange);
    int* saw_m_arr = create_array(saw_m);
    int* saw_n_arr = create_array(saw_n);
    T* saw_phihats_arr = create_array(saw_phihats);

    int* saw_m_d;
    cudaMalloc((void**)&saw_m_d, saw_m.size() * sizeof(int));
    cudaMemcpy(saw_m_d, saw_m_arr, saw_m.size() * sizeof(int), cudaMemcpyHostToDevice);

    int* saw_n_d;
    cudaMalloc((void**)&saw_n_d, saw_n.size() * sizeof(int));
    cudaMemcpy(saw_n_d, saw_n_arr, saw_n.size() * sizeof(int), cudaMemcpyHostToDevice);

    T* saw_phihats_d;
    cudaMalloc((void**)&saw_phihats_d, saw_phihats.size() * sizeof(T));
    cudaMemcpy(saw_phihats_d, saw_phihats_arr, saw_phihats.size() * sizeof(T), cudaMemcpyHostToDevice);

    // allocate and copy to device memory
    double saw_srange_ext[4];
    for(int i=0; i<3; ++i){
        saw_srange_ext[i] = saw_srange_arr[i];

    }
    saw_srange_ext[3] = (saw_srange_ext[1] - saw_srange_ext[0]) / (saw_srange_ext[2] - 1);

    gpuErrchk(cudaMemcpyToSymbol(psi0_d, &psi0, sizeof(double)));
    double inv_psi0 = 1.0 / psi0;
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_d, &inv_psi0, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(saw_srange_d, saw_srange_ext, 4*sizeof(double)) );

    py::array_t<T> out = test_gpu_derivatives<T, RHS::GC_BoozerVacuumSAW>(quad_pts, x1_range, x2_range, x3_range, loc, vpar, time, v_total, m, q, n_points,
                                                                        saw_omega, saw_m_d, saw_n_d, saw_phihats_d, saw_nharmonics);

    gpuErrchk( cudaFree(saw_m_d) );
    gpuErrchk( cudaFree(saw_n_d) );
    gpuErrchk( cudaFree(saw_phihats_d) );
    return out;
}

template py::array_t<double> test_derivatives_saw<double>(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> loc, py::array_t<double> vpar, py::array_t<double> time, double v_total, double m, double q,  double psi0, int n_points);
template py::array_t<float> test_derivatives_saw<float>(py::array_t<float> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<float> saw_phihats, int saw_nharmonics,
        py::array_t<float> loc, py::array_t<float> vpar, py::array_t<float> time, double v_total, double m, double q,  double psi0, int n_points);

template<typename T>
py::array_t<T> test_derivatives_saw_nok(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> loc, py::array_t<T> vpar, py::array_t<T> time, double v_total, double m, double q,  double psi0, int n_points){

    double* saw_srange_arr = create_array(saw_srange);
    int* saw_m_arr = create_array(saw_m);
    int* saw_n_arr = create_array(saw_n);
    T* saw_phihats_arr = create_array(saw_phihats);

    int* saw_m_d;
    cudaMalloc((void**)&saw_m_d, saw_m.size() * sizeof(int));
    cudaMemcpy(saw_m_d, saw_m_arr, saw_m.size() * sizeof(int), cudaMemcpyHostToDevice);

    int* saw_n_d;
    cudaMalloc((void**)&saw_n_d, saw_n.size() * sizeof(int));
    cudaMemcpy(saw_n_d, saw_n_arr, saw_n.size() * sizeof(int), cudaMemcpyHostToDevice);

    T* saw_phihats_d;
    cudaMalloc((void**)&saw_phihats_d, saw_phihats.size() * sizeof(T));
    cudaMemcpy(saw_phihats_d, saw_phihats_arr, saw_phihats.size() * sizeof(T), cudaMemcpyHostToDevice);

    // allocate and copy to device memory
    double saw_srange_ext[4];
    for(int i=0; i<3; ++i){
        saw_srange_ext[i] = saw_srange_arr[i];
    }
    saw_srange_ext[3] = (saw_srange_ext[1] - saw_srange_ext[0]) / (saw_srange_ext[2] - 1);

    gpuErrchk(cudaMemcpyToSymbol(psi0_d, &psi0, sizeof(double)));
    double inv_psi0 = 1.0 / psi0;
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_d, &inv_psi0, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(saw_srange_d, saw_srange_ext, 4*sizeof(double)) );

    py::array_t<T> out = test_gpu_derivatives<T, RHS::GC_BoozerNoKSAW>(quad_pts, x1_range, x2_range, x3_range, loc, vpar, time, v_total, m, q, n_points,
                                                                        saw_omega, saw_m_d, saw_n_d, saw_phihats_d, saw_nharmonics);
    gpuErrchk( cudaFree(saw_m_d) );
    gpuErrchk( cudaFree(saw_n_d) );
    gpuErrchk( cudaFree(saw_phihats_d) );

    return out;
}

template py::array_t<double> test_derivatives_saw_nok<double>(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> loc, py::array_t<double> vpar, py::array_t<double> time, double v_total, double m, double q,  double psi0, int n_points);
template py::array_t<float> test_derivatives_saw_nok<float>(py::array_t<float> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<float> saw_phihats, int saw_nharmonics,
        py::array_t<float> loc, py::array_t<float> vpar, py::array_t<float> time, double v_total, double m, double q,  double psi0, int n_points);

template<RHS id, typename... Args>
__global__ void test_gpu_timestep_kernel(double* out, double* init_pos, double* quadpts_arr, double* derivs, double* mu,
                                            double* tmax, double* t, double* dt, double* dtmax, int nparticles, Args... args){
    
    constexpr int n_state_elts = map_rhs_to_n_state_elts<id>();
    int idx = threadIdx.x + blockIdx.x*PARTICLES_PER_BLOCK;
    double* loc_arr = init_pos + n_state_elts*idx;

    __shared__ double x_temp[(n_state_elts+1) * PARTICLES_PER_BLOCK];
    __shared__ double block_dt[PARTICLES_PER_BLOCK];
    __shared__ bool symmetry_exploited[PARTICLES_PER_BLOCK];
    double* block_derivs = derivs + 7*map_rhs_to_n_deriv_outputs<id, false>()*blockIdx.x*PARTICLES_PER_BLOCK;
    double* block_tmax = tmax + blockIdx.x*PARTICLES_PER_BLOCK;
    __shared__ int cell_index_start[3 * PARTICLES_PER_BLOCK];
    __shared__ double shape_fun_vals[12 * PARTICLES_PER_BLOCK];
    __shared__ double block_mu[PARTICLES_PER_BLOCK];
    __shared__ double block_t[PARTICLES_PER_BLOCK];
    __shared__ double block_dtmax[PARTICLES_PER_BLOCK];

    __shared__ double state[n_state_elts * PARTICLES_PER_BLOCK];
    __shared__ bool has_left[PARTICLES_PER_BLOCK];

    bool is_valid = idx < nparticles && threadIdx.x < PARTICLES_PER_BLOCK;
    __shared__ bool is_valid_arr[PARTICLES_PER_BLOCK];
    if(threadIdx.x < PARTICLES_PER_BLOCK){
        is_valid_arr[threadIdx.x] = is_valid;
    }
    // if thread is responsible for a valid particle id, load that particle's data
    if(is_valid){
        has_left[threadIdx.x] = false;
        for(int i=0; i<n_state_elts; ++i){
            state[i*PARTICLES_PER_BLOCK + threadIdx.x] = loc_arr[i];
        }

        // load shared dt, t, mu, dtmax
        block_dt[threadIdx.x] = dt[idx];
        block_mu[threadIdx.x] = mu[idx];
        block_t[threadIdx.x] = t[idx];
        block_dtmax[threadIdx.x] = dtmax[idx];

    }
    __syncthreads();

    // if there exists a particle at t=0, which is a real particle, then keep tracing
    while(__syncthreads_count(block_t[threadIdx.x % PARTICLES_PER_BLOCK] == 0.0  && is_valid_arr[threadIdx.x % PARTICLES_PER_BLOCK]) > 0){
        // calculate the 7 Dormand-Prince 5 derivatives
        dp5_one_step<double, id, false>(0, x_temp, block_derivs, quadpts_arr, cell_index_start, shape_fun_vals, block_t, block_dt,
                            symmetry_exploited, state, block_mu, is_valid_arr, args...);
        dp5_one_step<double, id, false>(1, x_temp, block_derivs, quadpts_arr, cell_index_start, shape_fun_vals, block_t, block_dt,
                            symmetry_exploited, state, block_mu, is_valid_arr, args...);
        dp5_one_step<double, id, false>(2, x_temp, block_derivs, quadpts_arr, cell_index_start, shape_fun_vals, block_t, block_dt,
                            symmetry_exploited, state, block_mu, is_valid_arr, args...);
        dp5_one_step<double, id, false>(3, x_temp, block_derivs, quadpts_arr, cell_index_start, shape_fun_vals, block_t, block_dt,
                            symmetry_exploited, state, block_mu, is_valid_arr, args...);
        dp5_one_step<double, id, false>(4, x_temp, block_derivs, quadpts_arr, cell_index_start, shape_fun_vals, block_t, block_dt,
                            symmetry_exploited, state, block_mu, is_valid_arr, args...);
        dp5_one_step<double, id, false>(5, x_temp, block_derivs, quadpts_arr, cell_index_start, shape_fun_vals, block_t, block_dt,
                            symmetry_exploited, state, block_mu, is_valid_arr, args...);
        dp5_one_step<double, id, false>(6, x_temp, block_derivs, quadpts_arr, cell_index_start, shape_fun_vals, block_t, block_dt,
                            symmetry_exploited, state, block_mu, is_valid_arr, args...);
        adjust_time<double, id, false>(block_t, block_dt, block_tmax, state, block_derivs, x_temp, has_left, block_dtmax, is_valid_arr);
        // if the particle moved, write output and load the next particle that is needed
        if(threadIdx.x < PARTICLES_PER_BLOCK && is_valid_arr[threadIdx.x] && block_t[threadIdx.x] != 0.0){
            // write output for current particle
            out[(n_state_elts+1)*idx] = block_t[threadIdx.x];
            for(int i=0; i<n_state_elts; ++i){
                out[(n_state_elts+1)*idx + i + 1] = state[i*PARTICLES_PER_BLOCK + threadIdx.x];
            }

            // load the next particle
            idx = atomicAdd(&next_particle_d, 1);
            if(idx < nparticles){
                double* loc_arr = init_pos + n_state_elts*idx;
                for(int i=0; i<n_state_elts; ++i){
                    state[i*PARTICLES_PER_BLOCK + threadIdx.x] = loc_arr[i];
                }
                block_dt[threadIdx.x] = dt[idx];
                block_mu[threadIdx.x] = mu[idx];
                block_t[threadIdx.x] = t[idx];
                block_dtmax[threadIdx.x] = dtmax[idx];
                has_left[threadIdx.x] = false;
                symmetry_exploited[threadIdx.x] = false;
            } else {
                is_valid_arr[threadIdx.x] = false;
            }
        }

        __syncthreads();
    }
    return;
}

template<RHS id, typename... Args>
vector<double> test_gpu_timestep(py::array_t<double> quad_pts, py::array_t<double> x1_range,
        py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<double> loc_init, double m, double q, double vtotal, py::array_t<double> vtang,
        double tol, int nparticles, Args... args){

    constexpr int n_state_elts = map_rhs_to_n_state_elts<id>();

    //  read data in from python
    double* loc_init_arr = create_array(loc_init);
    double* vtang_arr = create_array(vtang);
    double init_pos[n_state_elts*nparticles];
    // load initial conditions
    for(int i=0; i<nparticles; ++i){
        double s     = loc_init_arr[3*i];
        double theta = loc_init_arr[3*i + 1];
        init_pos[n_state_elts*i + 0] = s * cos(theta);
        init_pos[n_state_elts*i + 1] = s * sin(theta);
        init_pos[n_state_elts*i + 2] = loc_init_arr[3*i + 2];

        if constexpr(id == RHS::FO_Cartesian){
            init_pos[n_state_elts*i + 3] = vtang_arr[3*i + 0];
            init_pos[n_state_elts*i + 4] = vtang_arr[3*i + 1];
            init_pos[n_state_elts*i + 5] = vtang_arr[3*i + 2];
        } else {
            init_pos[n_state_elts*i + 3] = vtang_arr[i];
        }
    }

    double* quadpts_arr = create_array(quad_pts);
    double* x1_range_arr = create_array(x1_range);
    double* x2_range_arr = create_array(x2_range);
    double* x3_range_arr = create_array(x3_range);

    // allocate and copy to device memory
    double x1_range_ext[4];
    double x2_range_ext[4];
    double x3_range_ext[4];

    for(int i=0; i<3; ++i){
        x1_range_ext[i] = x1_range_arr[i];
        x2_range_ext[i] = x2_range_arr[i];
        x3_range_ext[i] = x3_range_arr[i];
    }
    // precompute inverse grid sizes
    x1_range_ext[3] = (x1_range_ext[2] - 1) / (x1_range_ext[1] - x1_range_ext[0]) ;
    x2_range_ext[3] = (x2_range_ext[2] - 1) /(x2_range_ext[1] - x2_range_ext[0]) ;
    x3_range_ext[3] = (x3_range_ext[2] - 1)/ (x3_range_ext[1] - x3_range_ext[0]) ;

    int n_x1 = (x1_range_ext[2]-1)/3;
    int n_x2 = (x2_range_ext[2]-1)/3;
    int n_x3 = (x3_range_ext[2]-1)/3;
    int n_x23 = 64*n_x1*n_x2*n_x3;
    double tmax = 1e-2; // needed for setup_particle

    double grid_ranges[12];
    for(int i=0; i<4; ++i){
        grid_ranges[i] = x1_range_ext[i];
        grid_ranges[4 + i] = x2_range_ext[i];
        grid_ranges[8 + i] = x3_range_ext[i];
    }

    gpuErrchk(cudaMemcpyToSymbol(grid_ranges_d, grid_ranges, 12*sizeof(double)) );
    gpuErrchk(cudaMemcpyToSymbol(mass_d, &m, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(charge_d, &q, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(atol_d, &tol, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(rtol_d, &tol, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(v_total_d, &vtotal, sizeof(double)));

    gpuErrchk(cudaMemcpyToSymbol(n_x2_d, &n_x2, sizeof(int)) );
    gpuErrchk(cudaMemcpyToSymbol(n_x3_d, &n_x3, sizeof(int)) );
    gpuErrchk(cudaMemcpyToSymbol(n_x23_d, &n_x23, sizeof(int)) );

    double* init_pos_d;
    gpuErrchk(cudaMalloc((void**)&init_pos_d, n_state_elts * nparticles * sizeof(double)) );
    gpuErrchk(cudaMemcpy(init_pos_d, init_pos, n_state_elts * nparticles * sizeof(double), cudaMemcpyHostToDevice) );

    double* quadpts_d;
    gpuErrchk( cudaMalloc((void**)&quadpts_d, quad_pts.size() * sizeof(double)) );
    gpuErrchk( cudaMemcpy(quadpts_d, quadpts_arr, quad_pts.size() * sizeof(double), cudaMemcpyHostToDevice) );

    std::vector<double> mu_init(nparticles, -1.0);
    double* mu_d;
    cudaMalloc((void**)&mu_d, nparticles*sizeof(double));
    cudaMemcpy(mu_d, mu_init.data(), nparticles*sizeof(double), cudaMemcpyHostToDevice);

    double* t_d;
    cudaMalloc((void**)&t_d, nparticles*sizeof(double));
    cudaMemset(t_d, 0, nparticles*sizeof(double));

    // scratch workspaces
    std::vector<double> dt_init(nparticles, double(-1.0));
    double* dt_d;
    cudaMalloc((void**)&dt_d, nparticles*sizeof(double));
    cudaMemcpy(dt_d, dt_init.data(), nparticles*sizeof(double), cudaMemcpyHostToDevice);

    std::vector<double> tmax_init(nparticles, double(1e-2));
    double* tmax_d;
    cudaMalloc((void**)&tmax_d, nparticles*sizeof(double));
    cudaMemcpy(tmax_d, tmax_init.data(), nparticles*sizeof(double), cudaMemcpyHostToDevice);

    double* dtmax_d;
    cudaMalloc((void**)&dtmax_d, nparticles*sizeof(double));

    double* out_d;
    gpuErrchk( cudaMalloc((void**)&out_d, (n_state_elts+1) * nparticles * sizeof(double)) );

    // launch params
    int nthreads = THREADS_PER_BLOCK;
    int setup_nblks = nparticles / PARTICLES_PER_BLOCK + 1;

    // compute maximum number of blocks for a single wave for persistent threads
    int numSMs;
    cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, 0);
    int blocks_per_sm;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm,
        test_gpu_timestep_kernel<id>, THREADS_PER_BLOCK, 0);
    int nblks = blocks_per_sm * numSMs;

    int scratch_nblks = max(setup_nblks, nblks);
    double* derivs_d;
    cudaMalloc((void**)&derivs_d, 7*map_rhs_to_n_deriv_outputs<id, false>()*scratch_nblks*PARTICLES_PER_BLOCK*sizeof(double));


    setup_kernel<double, id, false><<<setup_nblks, nthreads>>>(init_pos_d, quadpts_d, mu_d, dt_d, dtmax_d,
                                            t_d, derivs_d, nparticles, args...);

    // initialize global counter
    int n_total_threads = nblks*PARTICLES_PER_BLOCK;
    gpuErrchk(cudaMemcpyToSymbol(next_particle_d, &n_total_threads, sizeof(int)) );
    test_gpu_timestep_kernel<id><<<nblks, nthreads>>>(out_d, init_pos_d, quadpts_d, derivs_d, mu_d, tmax_d, t_d, dt_d, dtmax_d, nparticles, args...);

    gpuErrchk( cudaPeekAtLastError() );
    gpuErrchk( cudaDeviceSynchronize() );

    double out[(n_state_elts+1)*nparticles];
    gpuErrchk( cudaMemcpy(out, out_d, (n_state_elts+1) * nparticles * sizeof(double), cudaMemcpyDeviceToHost) );

    vector<double> particle_output((n_state_elts+1)*nparticles);
    for(int i=0; i<(n_state_elts+1)*nparticles; ++i){
        particle_output[i] = out[i];
    }

    gpuErrchk( cudaFree(init_pos_d) );
    gpuErrchk( cudaFree(quadpts_d) );
    gpuErrchk( cudaFree(out_d) );
    gpuErrchk( cudaFree(derivs_d));
    gpuErrchk( cudaFree(mu_d));
    gpuErrchk( cudaFree(dt_d));
    gpuErrchk( cudaFree(t_d));
    gpuErrchk( cudaFree(dtmax_d));

    return particle_output;
}

vector<double> test_timestep_gc_cartesian(py::array_t<double> quad_pts, py::array_t<double> x1_range,
        py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<double> loc_init, double m, double q, double vtotal, py::array_t<double> vtang,
        double tol, int nparticles){
    bool rescale_abstol_var = false;
    gpuErrchk(cudaMemcpyToSymbol(rescale_abstol_var_d, &rescale_abstol_var, sizeof(bool)) );
    return test_gpu_timestep<RHS::GC_CartesianVacuum>(quad_pts, x1_range, x2_range, x3_range, loc_init, m, q, vtotal, vtang, tol, nparticles);
}

vector<double> test_timestep_fo_cartesian(py::array_t<double> quad_pts, py::array_t<double> x1_range,
        py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<double> loc_init, double m, double q, double vtotal, py::array_t<double> vtang,
        double tol, int nparticles){
    bool rescale_abstol_var = false;
    gpuErrchk(cudaMemcpyToSymbol(rescale_abstol_var_d, &rescale_abstol_var, sizeof(bool)) );
    return test_gpu_timestep<RHS::FO_Cartesian>(quad_pts, x1_range, x2_range, x3_range, loc_init, m, q, vtotal, vtang, tol, nparticles);
}

vector<double> test_timestep_boozer(py::array_t<double> quad_pts, py::array_t<double> x1_range,
        py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<double> loc_init, double m, double q, double vtotal, py::array_t<double> vtang,
        double tol, double psi0, int nparticles, bool vacuum){

    gpuErrchk(cudaMemcpyToSymbol(psi0_d, &psi0, sizeof(double)));
    double inv_psi0_charge = 1.0 / (psi0*q);
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_charge_d, &inv_psi0_charge, sizeof(double)));
    double inv_psi0 = 1.0 / psi0;
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_d, &inv_psi0, sizeof(double)));

    vector<double> particle_output;
    if (vacuum) {
        particle_output = test_gpu_timestep<RHS::GC_BoozerVacuum>(quad_pts, x1_range, x2_range, x3_range, loc_init, m, q, vtotal, vtang, tol, nparticles);
    } else {
        particle_output = test_gpu_timestep<RHS::GC_Boozer>(quad_pts, x1_range, x2_range, x3_range, loc_init, m, q, vtotal, vtang, tol, nparticles);
    }

    for(int i=0; i<nparticles; ++i){
        double x1 = particle_output[5*i + 1];
        double x2 = particle_output[5*i + 2];
        double s = sqrt(x1*x1 + x2*x2);
        double theta = atan2(x2, x1);

        particle_output[5*i] = particle_output[5*i];
        particle_output[5*i+1] = s;
        particle_output[5*i+2] = theta;
        particle_output[5*i+3] = particle_output[5*i+3];
        particle_output[5*i+4] = particle_output[5*i+4];
    }

    return particle_output;
}

vector<double> test_timestep_saw(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> loc_init, double m, double q, double v_total, py::array_t<double> vtang, py::array_t<double> time,
        double tol, double psi0, int nparticles){

    double* saw_srange_arr = create_array(saw_srange);
    int* saw_m_arr = create_array(saw_m);
    int* saw_n_arr = create_array(saw_n);
    double* saw_phihats_arr = create_array(saw_phihats);

    int* saw_m_d;
    cudaMalloc((void**)&saw_m_d, saw_m.size() * sizeof(int));
    cudaMemcpy(saw_m_d, saw_m_arr, saw_m.size() * sizeof(int), cudaMemcpyHostToDevice);

    int* saw_n_d;
    cudaMalloc((void**)&saw_n_d, saw_n.size() * sizeof(int));
    cudaMemcpy(saw_n_d, saw_n_arr, saw_n.size() * sizeof(int), cudaMemcpyHostToDevice);

    double* saw_phihats_d;
    cudaMalloc((void**)&saw_phihats_d, saw_phihats.size() * sizeof(double));
    cudaMemcpy(saw_phihats_d, saw_phihats_arr, saw_phihats.size() * sizeof(double), cudaMemcpyHostToDevice);

    double* out_d;
    gpuErrchk( cudaMalloc((void**)&out_d, 5 * nparticles * sizeof(double)) );

    // allocate and copy to device memory
    double saw_srange_ext[4];
    for(int i=0; i<3; ++i){
        saw_srange_ext[i] = saw_srange_arr[i];
    }
    saw_srange_ext[3] = (saw_srange_ext[1] - saw_srange_ext[0]) / (saw_srange_ext[2] - 1);

    gpuErrchk(cudaMemcpyToSymbol(psi0_d, &psi0, sizeof(double)));
    double inv_psi0 = 1.0 / psi0;
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_d, &inv_psi0, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(saw_srange_d, saw_srange_ext, 4*sizeof(double)) );
    vector<double> particle_output = test_gpu_timestep<RHS::GC_BoozerVacuumSAW>(quad_pts, x1_range, x2_range, x3_range, loc_init, m, q, v_total, vtang, tol, nparticles,
                                                                        saw_omega, saw_m_d, saw_n_d, saw_phihats_d, saw_nharmonics);
    for(int i=0; i<nparticles; ++i){
        double x1 = particle_output[5*i + 1];
        double x2 = particle_output[5*i + 2];
        double s = sqrt(x1*x1 + x2*x2);
        double theta = atan2(x2, x1);

        particle_output[5*i] = particle_output[5*i];
        particle_output[5*i+1] = s;
        particle_output[5*i+2] = theta;
        particle_output[5*i+3] = particle_output[5*i+3];
        particle_output[5*i+4] = particle_output[5*i+4];
    }
    gpuErrchk( cudaFree(saw_m_d) );
    gpuErrchk( cudaFree(saw_n_d) );
    gpuErrchk( cudaFree(saw_phihats_d) );
    gpuErrchk( cudaFree(out_d) );

    return particle_output;

};

vector<double> test_timestep_saw_nok(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> loc_init, double m, double q, double v_total, py::array_t<double> vtang, py::array_t<double> time,
        double tol, double psi0, int nparticles){

    double* saw_srange_arr = create_array(saw_srange);
    int* saw_m_arr = create_array(saw_m);
    int* saw_n_arr = create_array(saw_n);
    double* saw_phihats_arr = create_array(saw_phihats);

    int* saw_m_d;
    cudaMalloc((void**)&saw_m_d, saw_m.size() * sizeof(int));
    cudaMemcpy(saw_m_d, saw_m_arr, saw_m.size() * sizeof(int), cudaMemcpyHostToDevice);

    int* saw_n_d;
    cudaMalloc((void**)&saw_n_d, saw_n.size() * sizeof(int));
    cudaMemcpy(saw_n_d, saw_n_arr, saw_n.size() * sizeof(int), cudaMemcpyHostToDevice);

    double* saw_phihats_d;
    cudaMalloc((void**)&saw_phihats_d, saw_phihats.size() * sizeof(double));
    cudaMemcpy(saw_phihats_d, saw_phihats_arr, saw_phihats.size() * sizeof(double), cudaMemcpyHostToDevice);

    double* out_d;
    gpuErrchk( cudaMalloc((void**)&out_d, 5 * nparticles * sizeof(double)) );

    // allocate and copy to device memory
    double saw_srange_ext[4];
    for(int i=0; i<3; ++i){
        saw_srange_ext[i] = saw_srange_arr[i];
    }
    saw_srange_ext[3] = (saw_srange_ext[1] - saw_srange_ext[0]) / (saw_srange_ext[2] - 1);

    gpuErrchk(cudaMemcpyToSymbol(psi0_d, &psi0, sizeof(double)));
    double inv_psi0 = 1.0 / psi0;
    gpuErrchk(cudaMemcpyToSymbol(inv_psi0_d, &inv_psi0, sizeof(double)));
    gpuErrchk(cudaMemcpyToSymbol(saw_srange_d, saw_srange_ext, 4*sizeof(double)) );
    vector<double> particle_output = test_gpu_timestep<RHS::GC_BoozerNoKSAW>(quad_pts, x1_range, x2_range, x3_range, loc_init, m, q, v_total, vtang, tol, nparticles,
                                                                        saw_omega, saw_m_d, saw_n_d, saw_phihats_d, saw_nharmonics);
    for(int i=0; i<nparticles; ++i){
        double x1 = particle_output[5*i + 1];
        double x2 = particle_output[5*i + 2];
        double s = sqrt(x1*x1 + x2*x2);
        double theta = atan2(x2, x1);

        particle_output[5*i] = particle_output[5*i];
        particle_output[5*i+1] = s;
        particle_output[5*i+2] = theta;
        particle_output[5*i+3] = particle_output[5*i+3];
        particle_output[5*i+4] = particle_output[5*i+4];
    }
    gpuErrchk( cudaFree(saw_m_d) );
    gpuErrchk( cudaFree(saw_n_d) );
    gpuErrchk( cudaFree(saw_phihats_d) );
    gpuErrchk( cudaFree(out_d) );

    return particle_output;

};
