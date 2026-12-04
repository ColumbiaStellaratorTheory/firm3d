#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "pybind11/functional.h"
namespace py = pybind11;
using std::shared_ptr;
using std::vector;
#include "tracing.h"
#include "tracing_helpers.h"
#include "cartesian_field.h"
#ifdef USE_GSL
    #include "symplectic.h"
#endif



void init_tracing(py::module_ &m){
    py::class_<StoppingCriterion, shared_ptr<StoppingCriterion>>(m, "StoppingCriterion", py::module_local());
    py::class_<IterationStoppingCriterion, shared_ptr<IterationStoppingCriterion>, StoppingCriterion>(m, "IterationStoppingCriterion", py::module_local())
        .def(py::init<int>());
    py::class_<MaxToroidalFluxStoppingCriterion, shared_ptr<MaxToroidalFluxStoppingCriterion>, StoppingCriterion>(m, "MaxToroidalFluxStoppingCriterion", py::module_local())
        .def(py::init<double>());
    py::class_<MinToroidalFluxStoppingCriterion, shared_ptr<MinToroidalFluxStoppingCriterion>, StoppingCriterion>(m, "MinToroidalFluxStoppingCriterion", py::module_local())
        .def(py::init<double>());
    py::class_<ToroidalTransitStoppingCriterion, shared_ptr<ToroidalTransitStoppingCriterion>, StoppingCriterion>(m, "ToroidalTransitStoppingCriterion", py::module_local())
        .def(py::init<int>());
    py::class_<StepSizeStoppingCriterion, shared_ptr<StepSizeStoppingCriterion>, StoppingCriterion>(m, "StepSizeStoppingCriterion", py::module_local())
        .def(py::init<double>());
    py::class_<LevelsetStoppingCriterion, shared_ptr<LevelsetStoppingCriterion>, StoppingCriterion>(m, "LevelsetStoppingCriterion", py::module_local(),
            "Stops a Cartesian trace where an (r, phi, z) interpolant of the signed distance to the plasma boundary is negative (simsopt's LevelsetStoppingCriterion).")
        .def(py::init<shared_ptr<CylindricalInterpolant>>(), py::arg("levelset"));

    py::class_<CartesianCollisionField, shared_ptr<CartesianCollisionField>>(m, "CartesianCollisionField", py::module_local(),
            "A coil field for collisional tracing in Cartesian coordinates: B and grad|B| in cylindrical components and the flux label, interpolated on one (r, phi, z) grid (cartesian_field.h).")
        // flux_label may be None (collisionless tracing): taken as an object,
        // as this pybind11 does not pass None to a holder-typed argument
        .def(py::init([](shared_ptr<CylindricalInterpolant> B_cyl,
                         shared_ptr<CylindricalInterpolant> GradAbsB_cyl,
                         py::object flux_label, int nfp, bool stellsym) {
                 return std::make_shared<CartesianCollisionField>(
                     B_cyl, GradAbsB_cyl,
                     flux_label.is_none()
                         ? nullptr
                         : flux_label.cast<shared_ptr<CylindricalInterpolant>>(),
                     nfp, stellsym);
             }),
             py::arg("B_cyl"), py::arg("GradAbsB_cyl"), py::arg("flux_label"),
             py::arg("nfp"), py::arg("stellsym"))
        .def_property_readonly("has_flux_label", &CartesianCollisionField::has_flux_label)
        .def("evaluate",
             [](CartesianCollisionField& self, double x, double y, double z) {
                 double B[3], G[3], AbsB;
                 self.evaluate(x, y, z, B, G, AbsB);
                 return py::make_tuple(vector<double>(B, B + 3), vector<double>(G, G + 3), AbsB);
             },
             py::arg("x"), py::arg("y"), py::arg("z"),
             "(B, grad|B|, |B|) at a Cartesian point, B and grad|B| in Cartesian components.")
        .def("flux_label", &CartesianCollisionField::flux_label,
             py::arg("x"), py::arg("y"), py::arg("z"), "The flux label at a Cartesian point.");

    m.attr("COLL_MAX_SPECIES") = py::int_(COLL_MAX_SPECIES);

    py::class_<ThermalBackground>(m, "ThermalBackground")
        .def(py::init<>())
        .def_readwrite("s_grid",     &ThermalBackground::s_grid)
        .def_readwrite("n_grid",     &ThermalBackground::n_grid)
        .def_readwrite("T_grid",     &ThermalBackground::T_grid)
        .def_readwrite("mass",       &ThermalBackground::mass)
        .def_readwrite("charge",     &ThermalBackground::charge);

    py::class_<CollisionCoefficients>(m, "CollisionCoefficients")
        .def_readonly("D_par",     &CollisionCoefficients::D_par)
        .def_readonly("dD_par_dv", &CollisionCoefficients::dD_par_dv)
        .def_readonly("nu_D",      &CollisionCoefficients::nu_D)
        .def_readonly("K",         &CollisionCoefficients::K)
        .def_readonly("v_cutoff",  &CollisionCoefficients::v_cutoff);

    m.def("chandrasekhar_G", &chandrasekhar_G, py::arg("x"));
    m.def("chandrasekhar_G_deriv", &chandrasekhar_G_deriv, py::arg("x"));

    m.def("milstein_collision_step",
        [](double v, double xi, const CollisionCoefficients& coef,
           double h, double dW_v, double dW_xi) {
            milstein_collision_step(v, xi, coef, h, dW_v, dW_xi);
            return py::make_tuple(v, xi);
        },
        py::arg("v"),
        py::arg("xi"),
        py::arg("coef"),
        py::arg("h"),
        py::arg("dW_v"),
        py::arg("dW_xi")
    );

    m.def("compute_collision_coefficients", &compute_collision_coefficients,
        py::arg("v"),
        py::arg("s"),
        py::arg("m_a"),
        py::arg("q_a"),
        py::arg("backgrounds")
    );

    m.def("min_coulomb_log", &min_coulomb_log,
        py::arg("v"),
        py::arg("s"),
        py::arg("m_a"),
        py::arg("q_a"),
        py::arg("backgrounds")
    );

    m.def("collision_substeps", &collision_substeps,
        py::arg("v"),
        py::arg("coef"),
        py::arg("h")
    );

    m.def("particle_guiding_center_boozer_collision_tracing",
        &particle_guiding_center_boozer_collision_tracing,
        py::arg("field"),
        py::arg("stz_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("tmax"),
        py::arg("backgrounds"),
        py::arg("vacuum"),
        py::arg("noK"),
        py::arg("stopping_criteria")=vector<shared_ptr<StoppingCriterion>>{},
        py::arg("axis")=2,
        py::arg("abstol")=1e-9,
        py::arg("reltol")=1e-9,
        py::arg("ode_solver")="dormand_prince",
        py::arg("DP_hmin")=0.0,
        py::arg("rng_seed")=uint64_t(0)
    );

    m.def("particle_guiding_center_cartesian_collision_tracing",
        &particle_guiding_center_cartesian_collision_tracing,
        py::arg("field"),
        py::arg("xyz_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("tmax"),
        py::arg("backgrounds"),
        py::arg("stopping_criteria")=vector<shared_ptr<StoppingCriterion>>{},
        py::arg("abstol")=1e-9,
        py::arg("reltol")=1e-9,
        py::arg("ode_solver")="boost",
        py::arg("DP_hmin")=0.0,
        py::arg("rng_seed")=uint64_t(0),
        py::arg("dt_save")=0.0
    );

    m.def("particle_guiding_center_boozer_perturbed_collision_tracing",
        &particle_guiding_center_boozer_perturbed_collision_tracing,
        py::arg("perturbed_field"),
        py::arg("stz_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtang"),
        py::arg("mu_init"),
        py::arg("tmax"),
        py::arg("backgrounds"),
        py::arg("vacuum"),
        py::arg("noK"),
        py::arg("stopping_criteria")=vector<shared_ptr<StoppingCriterion>>{},
        py::arg("axis")=2,
        py::arg("abstol")=1e-9,
        py::arg("reltol")=1e-9,
        py::arg("ode_solver")="dormand_prince",
        py::arg("DP_hmin")=0.0,
        py::arg("rng_seed")=uint64_t(0)
    );

    m.def("particle_guiding_center_boozer_tracing", &particle_guiding_center_boozer_tracing,
        py::arg("field"),
        py::arg("stz_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("tmax"),
        py::arg("vacuum"),
        py::arg("noK"),
        py::arg("phases")=vector<double>{},
        py::arg("n_zetas")=vector<double>{},
        py::arg("m_thetas")=vector<double>{},
        py::arg("omegas")=vector<double>{},
        py::arg("vpars")=vector<double>{},
        py::arg("stopping_criteria")=vector<shared_ptr<StoppingCriterion>>{},
        py::arg("dt_save")=1e-6,
        py::arg("forget_exact_path")=false,
        py::arg("phases_stop")=false,
        py::arg("vpars_stop")=false,
        py::arg("axis")=0,
        py::arg("abstol")=1e-9,
        py::arg("reltol")=1e-9,
        py::arg("ODE_solver")="boost",
        py::arg("predictor_step")=true,
        py::arg("roottol")=1e-9,
        py::arg("dt")=1e-7,
        py::arg("DP_hmin")=0.0
        );

    m.def("particle_guiding_center_boozer_perturbed_tracing", &particle_guiding_center_boozer_perturbed_tracing,
        py::arg("pertrurbed_field"),
        py::arg("stz_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("mu"),
        py::arg("tmax"),
        py::arg("abstol"),
        py::arg("reltol"),
        py::arg("vacuum"),
        py::arg("noK"),
        py::arg("phases")=vector<double>{},
        py::arg("n_zetas")=vector<double>{},
        py::arg("m_thetas")=vector<double>{},
        py::arg("omegas")=vector<double>{},
        py::arg("stopping_criteria")=vector<shared_ptr<StoppingCriterion>>{},
        py::arg("dt_save")=1e-6,
        py::arg("phases_stop")=false,
        py::arg("vpars_stop")=false,
        py::arg("forget_exact_path")=false,
        py::arg("axis")=0,
        py::arg("vpars")=vector<double>{},
        py::arg("ODE_solver")="boost",
        py::arg("DP_hmin")=0.0
    );

#ifdef USE_CUDA
    m.def("cartesian_gpu_tracing", &cartesian_gpu_tracing<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("rrange"),
        py::arg("phirange"),
        py::arg("zrange"),
        py::arg("xyz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("nparticles")
        );

    m.def("cartesian_gpu_tracing", &cartesian_gpu_tracing<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("rrange"),
        py::arg("phirange"),
        py::arg("zrange"),
        py::arg("xyz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("nparticles")
        );

    m.def("boozer_gpu_tracing", &boozer_gpu_tracing<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("vacuum") = false
        );

    m.def("boozer_gpu_tracing", &boozer_gpu_tracing<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("vacuum") = false
        );


    m.def("boozer_collision_gpu_tracing", &boozer_collision_gpu_tracing,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("backgrounds"),
        py::arg("vacuum")=false,
        py::arg("rng_seed")=(unsigned long long)0
    );

    m.def("cartesian_collision_gpu_tracing", &cartesian_collision_gpu_tracing,
        py::arg("quad_pts").noconvert(),
        py::arg("rrange"),
        py::arg("phirange"),
        py::arg("zrange"),
        py::arg("xyz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("nparticles"),
        py::arg("backgrounds"),
        py::arg("rng_seed")=(unsigned long long)0
    );

    m.def("boozer_saw_gpu_tracing", &boozer_saw_gpu_tracing<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles")
        );

    m.def("boozer_saw_gpu_tracing", &boozer_saw_gpu_tracing<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles")
        );

    m.def("boozer_saw_nok_gpu_tracing", &boozer_saw_nok_gpu_tracing<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles")
        );

    m.def("boozer_saw_nok_gpu_tracing", &boozer_saw_nok_gpu_tracing<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles")
        );

    m.def("test_gpu_interpolation", &test_gpu_interpolation<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("coordinates"),
        py::arg("n_points")
        );

    m.def("test_gpu_interpolation", &test_gpu_interpolation<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("coordinates"),
        py::arg("n_points")
        );


    m.def("test_derivatives_cartesian", &test_derivatives_cartesian<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("n_points")
        );

    m.def("test_derivatives_cartesian", &test_derivatives_cartesian<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("n_points")
        );


    m.def("test_derivatives_boozer", &test_derivatives_boozer<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points"),
        py::arg("vacuum") = false
    );

    m.def("test_derivatives_boozer", &test_derivatives_boozer<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points"),
        py::arg("vacuum") = false
    );

    m.def("test_derivatives_saw", &test_derivatives_saw<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("time").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points")
    );

    m.def("test_derivatives_saw", &test_derivatives_saw<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("time").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points")
    );

    m.def("test_derivatives_saw_nok", &test_derivatives_saw_nok<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("time").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points")
    );

    m.def("test_derivatives_saw_nok", &test_derivatives_saw_nok<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("time").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points")
    );

    m.def("simsopt_derivs_boozer", &simsopt_derivs_boozer,
        py::arg("field"),
        py::arg("loc"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("vacuum")
        );

    m.def("simsopt_derivs_saw", &simsopt_derivs_saw,
        py::arg("perturbed_field"),
        py::arg("loc"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("time"),
        py::arg("rhs")
        );


    m.def("test_timestep_cartesian", &test_timestep_cartesian,
        py::arg("quad_pts"),
        py::arg("rrange"),
        py::arg("phirange"),
        py::arg("zrange"),
        py::arg("loc_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("tol"),
        py::arg("nparticles")
        );

    m.def("test_timestep_boozer", &test_timestep_boozer,
        py::arg("quad_pts"),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("stz_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("tol"),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("vacuum")=false
        );

    m.def("test_timestep_saw", &test_timestep_saw,
        py::arg("quad_pts"),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats"),
        py::arg("saw_nharmonics"),
        py::arg("stz_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("time"),
        py::arg("tol"),
        py::arg("psi0"),
        py::arg("nparticles")
        );

        m.def("test_timestep_saw_nok", &test_timestep_saw_nok,
        py::arg("quad_pts"),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats"),
        py::arg("saw_nharmonics"),
        py::arg("stz_init"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("time"),
        py::arg("tol"),
        py::arg("psi0"),
        py::arg("nparticles")
        );
    m.attr("gpu_backend") = "cuda";
#endif

#ifdef USE_METAL
    // Metal backend: the Boozer (equilibrium and shear-Alfven-wave) and
    // vacuum Cartesian kernels in single precision, and collisional Boozer
    // tracing. The double overloads exist to fail with an informative error,
    // since Apple GPUs have no FP64; Cartesian collisions and the double-only
    // timestep test bindings are not provided.
    m.def("boozer_gpu_tracing", &boozer_gpu_tracing<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("vacuum") = false
        );

    m.def("boozer_gpu_tracing", &boozer_gpu_tracing<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("vacuum") = false
        );

    m.def("cartesian_gpu_tracing", &cartesian_gpu_tracing<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("rrange"),
        py::arg("phirange"),
        py::arg("zrange"),
        py::arg("xyz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("nparticles")
        );

    m.def("cartesian_gpu_tracing", &cartesian_gpu_tracing<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("rrange"),
        py::arg("phirange"),
        py::arg("zrange"),
        py::arg("xyz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("nparticles")
        );

    m.def("test_gpu_interpolation", &test_gpu_interpolation<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("coordinates"),
        py::arg("n_points")
        );

    m.def("test_gpu_interpolation", &test_gpu_interpolation<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("coordinates"),
        py::arg("n_points")
        );

    m.def("test_derivatives_boozer", &test_derivatives_boozer<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points"),
        py::arg("vacuum") = false
        );

    m.def("test_derivatives_boozer", &test_derivatives_boozer<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points"),
        py::arg("vacuum") = false
        );

    m.def("test_derivatives_cartesian", &test_derivatives_cartesian<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("n_points")
        );

    m.def("test_derivatives_cartesian", &test_derivatives_cartesian<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("n_points")
        );

    // shear Alfven waves: the same signatures as the CUDA bindings above
    m.def("boozer_saw_gpu_tracing", &boozer_saw_gpu_tracing<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles")
        );

    m.def("boozer_saw_gpu_tracing", &boozer_saw_gpu_tracing<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles")
        );

    m.def("boozer_saw_nok_gpu_tracing", &boozer_saw_nok_gpu_tracing<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles")
        );

    m.def("boozer_saw_nok_gpu_tracing", &boozer_saw_nok_gpu_tracing<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("mu_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles")
        );

    m.def("test_derivatives_saw", &test_derivatives_saw<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("time").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points")
    );

    m.def("test_derivatives_saw", &test_derivatives_saw<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("time").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points")
    );

    m.def("test_derivatives_saw_nok", &test_derivatives_saw_nok<double>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("time").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points")
    );

    m.def("test_derivatives_saw_nok", &test_derivatives_saw_nok<float>,
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("saw_omega"),
        py::arg("saw_srange"),
        py::arg("saw_m"),
        py::arg("saw_n"),
        py::arg("saw_phihats").noconvert(),
        py::arg("saw_nharmonics"),
        py::arg("loc").noconvert(),
        py::arg("vpar").noconvert(),
        py::arg("time").noconvert(),
        py::arg("v_total"),
        py::arg("m"),
        py::arg("q"),
        py::arg("psi0"),
        py::arg("n_points")
    );

    // CPU reference derivatives, used by the GPU tests; compiled regardless
    // of backend but only needed alongside the GPU bindings
    m.def("simsopt_derivs_boozer", &simsopt_derivs_boozer,
        py::arg("field"),
        py::arg("loc"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("vacuum")
        );

    m.def("simsopt_derivs_saw", &simsopt_derivs_saw,
        py::arg("perturbed_field"),
        py::arg("loc"),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang"),
        py::arg("time"),
        py::arg("rhs")
        );

    // the float overload first: pybind11 takes the first that matches, and
    // quad_pts is noconvert, so a double table reaches the throwing one
    m.def("boozer_collision_gpu_tracing",
        py::overload_cast<py::array_t<float>, py::array_t<double>, py::array_t<double>,
                          py::array_t<double>, py::array_t<double>, double, double, double,
                          py::array_t<double>, py::array_t<double>, double,
                          py::array_t<double>, double, int,
                          const vector<ThermalBackground>&, bool, unsigned long long>(
            &boozer_collision_gpu_tracing),
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("backgrounds"),
        py::arg("vacuum")=false,
        py::arg("rng_seed")=(unsigned long long)0
    );

    m.def("boozer_collision_gpu_tracing",
        py::overload_cast<py::array_t<double>, py::array_t<double>, py::array_t<double>,
                          py::array_t<double>, py::array_t<double>, double, double, double,
                          py::array_t<double>, py::array_t<double>, double,
                          py::array_t<double>, double, int,
                          const vector<ThermalBackground>&, bool, unsigned long long>(
            &boozer_collision_gpu_tracing),
        py::arg("quad_pts").noconvert(),
        py::arg("srange"),
        py::arg("trange"),
        py::arg("zrange"),
        py::arg("stz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("psi0"),
        py::arg("nparticles"),
        py::arg("backgrounds"),
        py::arg("vacuum")=false,
        py::arg("rng_seed")=(unsigned long long)0
    );

    // as for boozer_collision_gpu_tracing: the float overload first
    m.def("cartesian_collision_gpu_tracing",
        py::overload_cast<py::array_t<float>, py::array_t<double>, py::array_t<double>,
                          py::array_t<double>, py::array_t<double>, double, double, double,
                          py::array_t<double>, py::array_t<double>, double,
                          py::array_t<double>, int,
                          const vector<ThermalBackground>&, unsigned long long>(
            &cartesian_collision_gpu_tracing),
        py::arg("quad_pts").noconvert(),
        py::arg("rrange"),
        py::arg("phirange"),
        py::arg("zrange"),
        py::arg("xyz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("nparticles"),
        py::arg("backgrounds"),
        py::arg("rng_seed")=(unsigned long long)0
    );

    m.def("cartesian_collision_gpu_tracing",
        py::overload_cast<py::array_t<double>, py::array_t<double>, py::array_t<double>,
                          py::array_t<double>, py::array_t<double>, double, double, double,
                          py::array_t<double>, py::array_t<double>, double,
                          py::array_t<double>, int,
                          const vector<ThermalBackground>&, unsigned long long>(
            &cartesian_collision_gpu_tracing),
        py::arg("quad_pts").noconvert(),
        py::arg("rrange"),
        py::arg("phirange"),
        py::arg("zrange"),
        py::arg("xyz_init").noconvert(),
        py::arg("m"),
        py::arg("q"),
        py::arg("vtotal"),
        py::arg("vtang").noconvert(),
        py::arg("tmax"),
        py::arg("tol"),
        py::arg("dt_in").noconvert(),
        py::arg("nparticles"),
        py::arg("backgrounds"),
        py::arg("rng_seed")=(unsigned long long)0
    );

    m.def("test_gpu_collisions", &test_gpu_collisions,
        py::arg("mode"),
        py::arg("in_f").noconvert(),
        py::arg("in_u").noconvert(),
        py::arg("n_items"),
        py::arg("backgrounds"),
        py::arg("m"),
        py::arg("q"),
        py::arg("rng_seed")=(unsigned long long)0
    );

    m.attr("gpu_backend") = "metal";
    m.attr("metal_sources_sha256") = metal_sources_sha256();
#endif


}
