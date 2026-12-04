#pragma once
#include <memory>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include "boozermagneticfield.h"
#include "shearalfvenwave.h"
#include "regular_grid_interpolant_3d.h"
#include "tracing_helpers.h"
#include "collisions.h"

using std::array;
using std::shared_ptr;
using std::vector;
using std::tuple;
using std::function;

namespace py = pybind11;


// Base class for RHS functions
class BaseRHS {
public:
    virtual ~BaseRHS() = default;
    virtual void operator()(const vector<double>& y, vector<double>& dydt, double t) = 0;
    virtual int get_state_size() const = 0;
    virtual void set_mu(double) {
        throw std::invalid_argument(
            "this right-hand side does not support collisions: mu is not settable"
        );
    }
};

// Overloaded solve() function that accepts a BaseRHS object
tuple<vector<vector<double>>, vector<vector<double>>>
solve(
    BaseRHS& rhs,
    vector<double> stzvt,
    double tau_max,
    double dtau,
    double dtau_max,
    double abstol,
    double reltol,
    vector<double> phases,
    vector<double> n_zetas,
    vector<double> m_thetas,
    vector<double> omegas,
    vector<shared_ptr<StoppingCriterion>> stopping_criteria,
    double dtau_save,
    vector<double> vpars,
    bool phases_stop=false,
    bool vpars_stop=false,
    bool forget_exact_path=false,
    int axis=0,
    double vnorm=1,
    double tnorm=1,
    string ode_solver="boost",
    double DP_hmin=0.0
);

tuple<vector<vector<double>>, vector<vector<double>>>
particle_guiding_center_boozer_perturbed_tracing(
        shared_ptr<ShearAlfvenWave> perturbed_field,
        vector<double> stz_init,
        double m,
        double q,
        double vtotal,
        double vtang,
        double mu,
        double tmax,
        double abstol,
        double reltol,
        bool vacuum,
        bool noK,
        vector<double> phases,
        vector<double> n_zetas,
        vector<double> m_thetas,
        vector<double> omegas,
        vector<shared_ptr<StoppingCriterion>> stopping_criteria,
        double dt_save=1e-6,
        bool phases_stop=false,
        bool vpars_stop=false,
        bool forget_exact_path=false,
        int axis=0,
        vector<double> vpars={},
        string ode_solver="boost",
        double DP_hmin=0.0
);


class CartesianCollisionField;  // cartesian_field.h

// Collisional guiding-center tracing in Cartesian coordinates in a coil
// field; rows [t, x, y, z, v_par, v]: the start, every dt_save if it is
// positive, and the end (tracing.cpp).
tuple<vector<vector<double>>, vector<vector<double>>>
particle_guiding_center_cartesian_collision_tracing(
        shared_ptr<CartesianCollisionField> field,
        vector<double> xyz_init,
        double m,
        double q,
        double vtotal,
        double vtang,
        double tmax,
        const vector<ThermalBackground>& backgrounds,
        vector<shared_ptr<StoppingCriterion>> stopping_criteria={},
        double abstol=1e-9,
        double reltol=1e-9,
        string ode_solver="boost",
        double DP_hmin=0.0,
        uint64_t rng_seed=0,
        double dt_save=0.0
);

tuple<vector<vector<double>>, vector<vector<double>>>
particle_guiding_center_boozer_collision_tracing(
        shared_ptr<BoozerMagneticField> field,
        vector<double> stz_init,
        double m,
        double q,
        double vtotal,
        double vtang,
        double tmax,
        const vector<ThermalBackground>& backgrounds,
        bool vacuum,
        bool noK,
        vector<shared_ptr<StoppingCriterion>> stopping_criteria={},
        int axis=2,
        double abstol=1e-9,
        double reltol=1e-9,
        string ode_solver="dormand_prince",
        double DP_hmin=0.0,
        uint64_t rng_seed=0
);

tuple<vector<vector<double>>, vector<vector<double>>>
particle_guiding_center_boozer_perturbed_collision_tracing(
        shared_ptr<ShearAlfvenWave> perturbed_field,
        vector<double> stz_init,
        double m,
        double q,
        double vtang,
        double mu_init,
        double tmax,
        const vector<ThermalBackground>& backgrounds,
        bool vacuum,
        bool noK,
        vector<shared_ptr<StoppingCriterion>> stopping_criteria={},
        int axis=2,
        double abstol=1e-9,
        double reltol=1e-9,
        string ode_solver="dormand_prince",
        double DP_hmin=0.0,
        uint64_t rng_seed=0
);

tuple<vector<vector<double>>, vector<vector<double>>>
particle_guiding_center_boozer_tracing(
        shared_ptr<BoozerMagneticField> field,
        vector<double> stz_init,
        double m,
        double q,
        double vtotal,
        double vtang,
        double tmax,
        bool vacuum,
        bool noK,
        vector<double> phases={},
        vector<double> n_zetas={},
        vector<double> m_thetas={},
        vector<double> omegas={},
        vector<double> vpars={},
        vector<shared_ptr<StoppingCriterion>> stopping_criteria={},
        double dt_save=1e-6,
        bool forget_exact_path=false,
        bool phases_stop=false,
        bool vpars_stop=false,
        int axis=0,
        double abstol=1e-9,
        double reltol=1e-9,
        string ode_solver="boost",
        bool predictor_step=true,
        double roottol=1e-9,
        double dt=1e-7,
        double DP_hmin=0.0
);

vector<double> simsopt_derivs_boozer(shared_ptr<BoozerMagneticField> field, vector<double> loc, double m, double q, double vtotal, double vtang, bool vacuum);
vector<double> simsopt_derivs_saw(shared_ptr<ShearAlfvenWave> perturbed_field, vector<double> loc, double m, double q, double vtotal, double vtang, double time, std::string rhs);

#if defined(USE_CUDA) || defined(USE_METAL)
template<typename T>
vector<T> cartesian_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<T> xyz_init, double m, double q, double vtotal, py::array_t<T> vtang,
        py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, int nparticles);

template<typename T>
vector<T> boozer_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang,
        py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles, bool vacuum);

// Collisional tracing runs in double precision only: the collision
// coefficients and the Milstein step are evaluated in double on the CPU too,
// and the kick is small compared with the orbit step it corrects.
vector<double> cartesian_collision_gpu_tracing(py::array_t<double> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<double> xyz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, int nparticles,
        const vector<ThermalBackground>& backgrounds, unsigned long long rng_seed=0);

vector<double> boozer_collision_gpu_tracing(py::array_t<double> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, double psi0, int nparticles,
        const vector<ThermalBackground>& backgrounds, bool vacuum=false, unsigned long long rng_seed=0);

template<typename T>
vector<T> boozer_saw_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles);

template<typename T>
vector<T> boozer_saw_nok_gpu_tracing(py::array_t<T> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> stz_init, double m, double q, double vtotal, py::array_t<T> vtang, py::array_t<double> tmax, double tol, py::array_t<T> dt_in, py::array_t<T> mu_in, double psi0, int nparticles);

template<typename T>
py::array_t<T> test_gpu_interpolation(py::array_t<T> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange, py::array_t<T> loc, std::string coordinates, int n_points);

template<typename T>
py::array_t<T> test_derivatives_cartesian(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<T> loc, py::array_t<T> vpar, double v_total, double m, double q, int n_points);

template<typename T>
py::array_t<T> test_derivatives_boozer(py::array_t<T> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange, py::array_t<T> loc, py::array_t<T> vpar, double v_total, double m, double q,  double psi0, int n_points, bool vacuum = false);

template<typename T>
py::array_t<T> test_derivatives_saw(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> loc, py::array_t<T> vpar, py::array_t<T> time, double v_total, double m, double q,  double psi0, int n_points);

template<typename T>
py::array_t<T> test_derivatives_saw_nok(py::array_t<T> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<T> saw_phihats, int saw_nharmonics,
        py::array_t<T> loc, py::array_t<T> vpar, py::array_t<T> time, double v_total, double m, double q,  double psi0, int n_points);

vector<double> test_timestep_cartesian(py::array_t<double> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<double> loc_init, double m, double q, double vtotal, py::array_t<double> vtang,
        double tol, int nparticles);

vector<double> test_timestep_boozer(py::array_t<double> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        double tol, double psi0, int nparticles, bool vacuum);

vector<double> test_timestep_saw(py::array_t<double> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> time,
        double tol, double psi0, int nparticles);


vector<double> test_timestep_saw_nok(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> loc_init, double m, double q, double v_total, py::array_t<double> vtang, py::array_t<double> time,
        double tol, double psi0, int nparticles);

#ifdef USE_METAL
// The Metal backend (metal_wrapper.mm) defines these entry points as explicit
// specializations: float does the work, double throws, since Apple GPUs have
// no FP64. Declaring the specializations here keeps the bindings' use of them
// well-formed.
template<> vector<float> boozer_gpu_tracing<float>(py::array_t<float> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<float> stz_init, double m, double q, double vtotal, py::array_t<float> vtang,
        py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, double psi0, int nparticles, bool vacuum);
template<> vector<double> boozer_gpu_tracing<double>(py::array_t<double> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles, bool vacuum);
template<> py::array_t<float> test_gpu_interpolation<float>(py::array_t<float> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange, py::array_t<float> loc, std::string coordinates, int n_points);
template<> py::array_t<double> test_gpu_interpolation<double>(py::array_t<double> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> loc, std::string coordinates, int n_points);
template<> py::array_t<float> test_derivatives_boozer<float>(py::array_t<float> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange, py::array_t<float> loc, py::array_t<float> vpar, double v_total, double m, double q, double psi0, int n_points, bool vacuum);
template<> py::array_t<double> test_derivatives_boozer<double>(py::array_t<double> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> loc, py::array_t<double> vpar, double v_total, double m, double q, double psi0, int n_points, bool vacuum);
template<> vector<float> cartesian_gpu_tracing<float>(py::array_t<float> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<float> xyz_init, double m, double q, double vtotal, py::array_t<float> vtang,
        py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, int nparticles);
template<> vector<double> cartesian_gpu_tracing<double>(py::array_t<double> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<double> xyz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, int nparticles);
template<> py::array_t<float> test_derivatives_cartesian<float>(py::array_t<float> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<float> loc, py::array_t<float> vpar, double v_total, double m, double q, int n_points);
template<> py::array_t<double> test_derivatives_cartesian<double>(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range, py::array_t<double> loc, py::array_t<double> vpar, double v_total, double m, double q, int n_points);
template<> vector<float> boozer_saw_gpu_tracing<float>(py::array_t<float> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<float> saw_phihats, int saw_nharmonics,
        py::array_t<float> stz_init, double m, double q, double vtotal, py::array_t<float> vtang, py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, double psi0, int nparticles);
template<> vector<double> boozer_saw_gpu_tracing<double>(py::array_t<double> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles);
template<> vector<float> boozer_saw_nok_gpu_tracing<float>(py::array_t<float> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<float> saw_phihats, int saw_nharmonics,
        py::array_t<float> stz_init, double m, double q, double vtotal, py::array_t<float> vtang, py::array_t<double> tmax, double tol, py::array_t<float> dt_in, py::array_t<float> mu_in, double psi0, int nparticles);
template<> vector<double> boozer_saw_nok_gpu_tracing<double>(py::array_t<double> quad_pts, py::array_t<double> srange, py::array_t<double> trange, py::array_t<double> zrange,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang, py::array_t<double> tmax, double tol, py::array_t<double> dt_in, py::array_t<double> mu_in, double psi0, int nparticles);
template<> py::array_t<float> test_derivatives_saw<float>(py::array_t<float> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<float> saw_phihats, int saw_nharmonics,
        py::array_t<float> loc, py::array_t<float> vpar, py::array_t<float> time, double v_total, double m, double q,  double psi0, int n_points);
template<> py::array_t<double> test_derivatives_saw<double>(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> loc, py::array_t<double> vpar, py::array_t<double> time, double v_total, double m, double q,  double psi0, int n_points);
template<> py::array_t<float> test_derivatives_saw_nok<float>(py::array_t<float> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<float> saw_phihats, int saw_nharmonics,
        py::array_t<float> loc, py::array_t<float> vpar, py::array_t<float> time, double v_total, double m, double q,  double psi0, int n_points);
template<> py::array_t<double> test_derivatives_saw_nok<double>(py::array_t<double> quad_pts, py::array_t<double> x1_range, py::array_t<double> x2_range, py::array_t<double> x3_range,
        double saw_omega, py::array_t<double> saw_srange, py::array_t<int> saw_m, py::array_t<int> saw_n, py::array_t<double> saw_phihats, int saw_nharmonics,
        py::array_t<double> loc, py::array_t<double> vpar, py::array_t<double> time, double v_total, double m, double q,  double psi0, int n_points);
// Collisional Boozer tracing on Metal: the CUDA entry point's arguments with
// the field table in float (the double overload above throws).
vector<double> boozer_collision_gpu_tracing(py::array_t<float> quad_pts, py::array_t<double> srange,
        py::array_t<double> trange, py::array_t<double> zrange, py::array_t<double> stz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, double psi0, int nparticles,
        const vector<ThermalBackground>& backgrounds, bool vacuum=false, unsigned long long rng_seed=0);
// Collisional Cartesian tracing on Metal, likewise (the table's eighth column
// is the flux label).
vector<double> cartesian_collision_gpu_tracing(py::array_t<float> quad_pts, py::array_t<double> rrange,
        py::array_t<double> phirange, py::array_t<double> zrange, py::array_t<double> xyz_init, double m, double q, double vtotal, py::array_t<double> vtang,
        py::array_t<double> tmax, double tol, py::array_t<double> dt_in, int nparticles,
        const vector<ThermalBackground>& backgrounds, unsigned long long rng_seed=0);
// The Metal collision kernels' building blocks, for the tests.
py::tuple test_gpu_collisions(int mode, py::array_t<float> in_f, py::array_t<uint32_t> in_u, int n_items,
        const vector<ThermalBackground>& backgrounds, double m, double q, unsigned long long rng_seed);
// SHA-256 of the Metal sources (kernel, then wrapper) this build compiled.
const char* metal_sources_sha256();
#endif
#endif
