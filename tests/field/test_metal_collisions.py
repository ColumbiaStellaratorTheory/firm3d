"""
Coulomb collisions on the Metal backend (docs/metal/collisions.md).

The building blocks first, each against an independent reference: Philox
against the Random123 known-answer vectors, the Chandrasekhar functions and
the coefficients against the double-precision C++ the CPU tracer runs, and
the float32 kick against a double replay of the same random numbers. Then
upstream's GPU collision tests (tests/field/test_gpu_collisions.py, which
run on CUDA only), ported to the Metal backend's single precision, and the
properties particular to it: split dispatches stay bitwise identical, and a
double-precision field is refused.
"""

import os
import re
import subprocess
import unittest

import numpy as np
import firm3dpp
from scipy.special import erf
from scipy.stats import kstest

from firm3d.catapult.field import CatapultBoozerField, CatapultCartesianField
from firm3d.catapult.tracing import (
    trace_particles_boozer_gpu,
    trace_particles_boozer_with_collisions_gpu,
    trace_particles_cartesian_gpu,
    trace_particles_cartesian_with_collisions_gpu,
)
from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
)
from firm3d.field.coordinates import boozer_to_cylindrical
from firm3d.field.collisions import (
    ThermalBackground,
    trace_particles_boozer_with_collisions,
)
from firm3d.util.constants import (
    ALPHA_PARTICLE_CHARGE as CHARGE,
)
from firm3d.util.constants import (
    ALPHA_PARTICLE_MASS as MASS,
)
from firm3d.util.constants import (
    ELECTRON_MASS,
    ELEMENTARY_CHARGE,
    PROTON_MASS,
)
from firm3d.util.constants import (
    FUSION_ALPHA_PARTICLE_ENERGY as ENERGY,
)
from tests.field.test_gpu_collisions import (
    HAS_SIMSOPT,
    build_cartesian_field,
    distance_flux_label,
    equilibrium_flux_label,
    rphiz_to_xyz,
    sample_rphiz_inside,
    zero_background,
)
from tests.field.test_metal import run_fresh_interpreter

HAS_METAL = getattr(firm3dpp, "gpu_backend", None) == "metal"

RES = 15  # interpolant resolution, as upstream's collision tests
V_ALPHA = np.sqrt(2 * ENERGY / MASS)  # fusion-born alpha speed [m/s]

# test_gpu_collisions modes (metal_kernel.metal)
PHILOX, CHANDRASEKHAR, COEFFICIENTS, KICK, NORMALS = range(5)

# Backgrounds of upstream's examples/gpu_boozer_collisional_tracing, the
# collisions benchmark's workload: deuterium and tritium at half the electron
# density each, all at one temperature.
N_E_AXIS = 1e20  # electron density on axis [m^-3]
T_AXIS_EV = 11.5e3  # temperature on axis [eV]


def reactor_backgrounds(
    n_e_axis: float = N_E_AXIS, t_axis_ev: float = T_AXIS_EV
) -> list[ThermalBackground]:
    """D-T-electron backgrounds with reactor profiles, by default the
    reactor's axis values (n_e [m^-3], T [eV])."""

    def density(fraction: float):
        return lambda s: fraction * n_e_axis * (1 - s**5)

    def temperature(s):
        return t_axis_ev * (1 - s)

    return [
        ThermalBackground(
            density(0.5), temperature, 2 * PROTON_MASS, ELEMENTARY_CHARGE
        ),
        ThermalBackground(
            density(0.5), temperature, 3 * PROTON_MASS, ELEMENTARY_CHARGE
        ),
        ThermalBackground(density(1.0), temperature, ELECTRON_MASS, -ELEMENTARY_CHARGE),
    ]


def cpp(backgrounds: list[ThermalBackground]) -> list:
    return [b._to_cpp() for b in backgrounds]


def gpu_blocks(
    mode: int,
    n_items: int,
    in_f: np.ndarray | None = None,
    in_u: np.ndarray | None = None,
    backgrounds: list | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """One test_gpu_collisions launch, for an alpha particle; (out_f, out_u)."""
    in_f = np.zeros(1, np.float32) if in_f is None else in_f
    in_u = np.zeros(1, np.uint32) if in_u is None else in_u
    return firm3dpp.test_gpu_collisions(
        mode,
        np.ascontiguousarray(in_f, dtype=np.float32).ravel(),
        np.ascontiguousarray(in_u, dtype=np.uint32).ravel(),
        n_items,
        [] if backgrounds is None else backgrounds,
        MASS,
        CHARGE,
        seed,
    )


@unittest.skipUnless(HAS_METAL, "Metal backend not available")
class TestMetalCollisionBuildingBlocks(unittest.TestCase):
    def test_philox_matches_the_random123_known_answers(self):
        # kat_vectors of Random123 1.09, philox4x32 with 10 rounds:
        # counter (4 words), key (2 words), result (4 words)
        kat = [
            ([0, 0, 0, 0], [0, 0], [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]),
            (
                [0xFFFFFFFF] * 4,
                [0xFFFFFFFF] * 2,
                [0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD],
            ),
            (
                [0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344],
                [0xA4093822, 0x299F31D0],
                [0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1],
            ),
        ]
        in_u = np.array([ctr + key for ctr, key, _ in kat])
        _, out = gpu_blocks(PHILOX, len(kat), in_u=in_u)
        np.testing.assert_array_equal(
            out.reshape(-1, 4), np.array([want for _, _, want in kat], np.uint32)
        )

    def test_normals_are_standard_normal(self):
        # 1000 streams of 200 draws: two normals per draw
        streams, draws = np.meshgrid(np.arange(1000), np.arange(200), indexing="ij")
        in_u = np.column_stack([streams.ravel(), draws.ravel()])
        z, _ = gpu_blocks(NORMALS, len(in_u), in_u=in_u, seed=11)
        z = z.astype(np.float64).reshape(1000, 200, 2)
        result = kstest(z.ravel(), "norm")
        self.assertGreater(result.pvalue, 1e-3, f"KS {result.statistic:.4f}, seed 11")
        # the pair's two members, and neighbouring streams, are uncorrelated
        for a, b, what in (
            (z[..., 0], z[..., 1], "pair members"),
            (z[:-1], z[1:], "neighbouring streams"),
        ):
            corr = np.corrcoef(a.ravel(), b.ravel())[0, 1]
            self.assertLess(abs(corr), 5 / np.sqrt(a.size), f"{what}, seed 11")

    def test_chandrasekhar_functions(self):
        # from deep below thermal to deep above; the reference's own
        # cancellation stays below 1e-11 relative from x = 1e-2
        x = np.concatenate([np.geomspace(1e-2, 1, 400), np.linspace(1, 12, 400)])
        x32 = x.astype(np.float32)
        out, _ = gpu_blocks(CHANDRASEKHAR, x.size, in_f=x32)
        erf_x, G, Gp = out.reshape(-1, 3).astype(np.float64).T
        xd = x32.astype(np.float64)
        G_ref = np.array([firm3dpp.chandrasekhar_G(t) for t in xd])
        Gp_ref = np.array([firm3dpp.chandrasekhar_G_deriv(t) for t in xd])
        np.testing.assert_allclose(erf_x, erf(xd), rtol=3e-7)
        # just above x = 1, G's definition doubles erf's error
        np.testing.assert_allclose(G, G_ref, rtol=5e-7)
        # G' changes sign near x = 0.97, so compare it on its own scale
        np.testing.assert_allclose(Gp, Gp_ref, rtol=0, atol=3e-7)

    def test_coefficients_match_the_cpu_tracer(self):
        backgrounds = cpp(reactor_backgrounds())
        rng = np.random.default_rng(5)
        v = rng.uniform(0.05, 1.2, 1000) * V_ALPHA
        s = rng.uniform(0, 0.95, 1000)
        out, _ = gpu_blocks(
            COEFFICIENTS, v.size, in_f=np.column_stack([v, s]), backgrounds=backgrounds
        )
        out = out.reshape(-1, 6).astype(np.float64)
        np.testing.assert_array_equal(out[:, 5], 1.0, "coefficients refused")
        # against the double C++ at the float32-rounded inputs the kernel saw
        v32, s32 = (a.astype(np.float32).astype(np.float64) for a in (v, s))
        ref = [
            firm3dpp.compute_collision_coefficients(a, b, MASS, CHARGE, backgrounds)
            for a, b in zip(v32, s32, strict=True)
        ]
        for j, name in enumerate(("D_par", "dD_par_dv", "nu_D", "K", "v_cutoff")):
            want = np.array([getattr(c, name) for c in ref])
            np.testing.assert_allclose(out[:, j], want, rtol=1e-5, err_msg=name)

    def test_nonpositive_coulomb_log_is_refused(self):
        # dense and cold enough that the Debye length falls below the
        # closest approach, where the CPU throws and CUDA skips the kick
        cold = ThermalBackground(
            lambda s: 1e30, lambda s: 1.0, 2 * PROTON_MASS, ELEMENTARY_CHARGE
        )
        v, s = 0.01 * V_ALPHA, 0.5
        self.assertLessEqual(
            firm3dpp.min_coulomb_log(v, s, MASS, CHARGE, cpp([cold]))[0], 0.0
        )
        out, _ = gpu_blocks(
            COEFFICIENTS, 1, in_f=np.array([v, s]), backgrounds=cpp([cold])
        )
        self.assertEqual(out[5], 0.0)

    def test_kick_matches_a_double_replay(self):
        """
        Kicks at frozen positions, 4000 orbit steps of 0.5 us, against the
        CPU's double-precision coefficients and Milstein step driven by the
        normals the kernel drew. docs/metal/collisions.md measured the
        float32 floor at 3e-6 of v0 over 20,000 steps; the speed diffuses by
        about 5e-3 of v0 over these 4000.
        """
        backgrounds = cpp(reactor_backgrounds())
        n, kicks, h, seed = 32, 4000, np.float32(5e-7), 3
        rng = np.random.default_rng(seed)
        s = rng.uniform(0, 0.95, n).astype(np.float32)
        xi0 = rng.uniform(-1, 1, n).astype(np.float32)
        v0 = np.float32(V_ALPHA)
        in_f = np.column_stack(
            [np.full(n, v0), xi0, s, np.full(n, h), np.full(n, kicks)]
        )
        out, draws = gpu_blocks(KICK, n, in_f=in_f, backgrounds=backgrounds, seed=seed)
        out = out.reshape(n, 2).astype(np.float64)
        np.testing.assert_array_equal(draws, kicks, "every kick a single sub-step")

        streams, k = np.meshgrid(np.arange(n), np.arange(kicks), indexing="ij")
        z, _ = gpu_blocks(
            NORMALS,
            n * kicks,
            in_u=np.column_stack([streams.ravel(), k.ravel()]),
            seed=seed,
        )
        dW = z.astype(np.float64).reshape(n, kicks, 2) * np.sqrt(float(h))
        dv, dxi = np.empty(n), np.empty(n)
        for i in range(n):
            v, xi = float(v0), float(xi0[i])
            for j in range(kicks):
                c = firm3dpp.compute_collision_coefficients(
                    v, float(s[i]), MASS, CHARGE, backgrounds
                )
                v, xi = firm3dpp.milstein_collision_step(
                    v, xi, c, float(h), dW[i, j, 0], dW[i, j, 1]
                )
            dv[i], dxi[i] = (out[i, 0] - v) / float(v0), out[i, 1] - xi
        rms_v, rms_xi = np.sqrt(np.mean(dv**2)), np.sqrt(np.mean(dxi**2))
        self.assertLess(rms_v, 1e-5, f"rms speed drift / v0, seed {seed}")
        self.assertLess(rms_xi, 1e-5, f"rms pitch drift, seed {seed}")


@unittest.skipUnless(HAS_METAL, "Metal backend not available")
class TestMetalCollisionsBoozer(unittest.TestCase):
    """
    Upstream's TestGPUCollisionsBoozer, ported to the Metal backend: the
    same physics checks, with a single-precision field and times compared
    in float32, the precision the kernel keeps them in.
    """

    @classmethod
    def setUpClass(cls) -> None:
        bri = BoozerRadialInterpolant(
            "examples/inputs/boozmn_aten_rescaled_low_res.nc", 3, enforce_vacuum=True
        )
        cls.field = InterpolatedBoozerField(
            bri, 3, ns_interp=RES, ntheta_interp=RES, nzeta_interp=RES
        )
        cls.cfield = CatapultBoozerField(cls.field, RES, RES, RES, precision="single")

    @staticmethod
    def launch(n: int, seed: int) -> np.ndarray:
        """n launch points on s = 0.3 at random angles."""
        rng = np.random.default_rng(seed)
        return np.column_stack(
            [
                np.full(n, 0.3),
                rng.uniform(0, 2 * np.pi, n),
                rng.uniform(0, 2 * np.pi, n),
            ]
        )

    def ensemble(
        self,
        background: ThermalBackground,
        Ekin: float,
        xi0: float,
        tmax: float,
        n: int = 256,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Final (xi, v) of n particles traced with collisions."""
        vtotal = np.sqrt(2 * Ekin / MASS)
        out = trace_particles_boozer_with_collisions_gpu(
            self.cfield,
            self.launch(n, seed),
            xi0 * vtotal * np.ones(n),
            backgrounds=background,
            tmax=tmax,
            mass=MASS,
            charge=CHARGE,
            Ekin=Ekin,
            tol=1e-8,
            rng_seed=seed,
        )
        self.assertTrue(np.all(np.isfinite(out)), f"non-finite results, seed {seed}")
        np.testing.assert_array_equal(out[:, 0], np.float32(tmax), f"seed {seed}")
        v, vpar = out[:, 5], out[:, 4]
        self.assertTrue(
            np.all(v >= np.abs(vpar) * (1 - 1e-6)),
            f"speed below |v_par|, so mu would be negative; seed {seed}",
        )
        return vpar / v, v

    def test_zero_density_reproduces_the_collisionless_path(self):
        """
        Every coefficient vanishes, so the collisional trace must follow the
        collisionless one: up to float32 rounding, since the kick rebuilds
        v_par and mu from (v, xi) after every step.
        """
        n, seed = 256, 0
        stz = self.launch(n, seed)
        vpar = 0.5 * V_ALPHA * np.ones(n)
        kw = {"mass": MASS, "charge": CHARGE, "Ekin": ENERGY, "tol": 1e-8}
        res_tys, _ = trace_particles_boozer_gpu(
            self.cfield, stz.copy(), vpar, tmax=2e-6, forget_exact_path=True, **kw
        )
        without = np.array([ty[-1] for ty in res_tys])
        # land where the collisionless run stopped, so that the kick is the
        # only difference
        zero = zero_background()
        no_kick = trace_particles_boozer_with_collisions_gpu(
            self.cfield,
            stz.copy(),
            vpar,
            backgrounds=zero,
            tmax=without[:, 0],  # pyright: ignore[reportArgumentType]
            rng_seed=seed,
            **kw,
        )
        self.assertEqual(no_kick.shape, (n, 7))
        differing = np.mean(np.abs(no_kick[:, 4] - without[:, 4]) > 1e-4 * V_ALPHA)
        self.assertLess(differing, 0.1, f"fraction differing in v_par, seed {seed}")
        # The speed is rebuilt from v_par, mu and the interpolated |B|, which
        # the orbit conserves only as well as the table's |B| and gradient
        # interpolants agree: the collisionless trace of these particles
        # already strays up to 3.6e-5 of v0 (rms 6.5e-6) after one step.
        # Upstream's double-precision test allows 1e-3; a wrong column would
        # be off by orders of magnitude.
        np.testing.assert_allclose(no_kick[:, 5], V_ALPHA, rtol=1e-4)

    def test_collisions_isotropize_the_pitch(self):
        deuterium = ThermalBackground(
            lambda s: 1e25, lambda s: 1e3, 2 * PROTON_MASS, ELEMENTARY_CHARGE
        )
        xi, _ = self.ensemble(deuterium, 0.01 * ENERGY, xi0=0.9, tmax=2e-6)
        mean_xi, mean_xi2 = np.mean(xi), np.mean(xi**2)
        # the stationary pitch distribution is U(-1, 1): <xi> = 0, <xi^2> = 1/3
        self.assertLess(abs(mean_xi), 0.15, f"<xi> = {mean_xi:.3f}, launched at 0.9")
        self.assertGreater(mean_xi2, 0.24, f"<xi^2> = {mean_xi2:.3f}")
        self.assertLess(mean_xi2, 0.43, f"<xi^2> = {mean_xi2:.3f}")

    def test_electron_drag_slows_without_scattering_pitch(self):
        electrons = ThermalBackground(
            lambda s: 1e25, lambda s: 10e3, ELECTRON_MASS, -ELEMENTARY_CHARGE
        )
        xi, v = self.ensemble(electrons, ENERGY, xi0=0.5, tmax=1e-6)
        ratio = np.mean(v) / V_ALPHA
        # integrating dv/dt = K(v) over tmax gives v/v0 = 0.825
        self.assertGreater(ratio, 0.80, f"<v>/v0 = {ratio:.3f}; too little drag")
        self.assertLess(ratio, 0.87, f"<v>/v0 = {ratio:.3f}; too much drag")
        self.assertAlmostEqual(np.mean(xi), 0.5, delta=0.05)

    def test_cpu_and_gpu_agree_at_tmax(self):
        """
        Upstream's endpoint regression test: tmax is a tenth of one orbit
        step, so both tracers must stop at tmax and kick over the step that
        reaches it, and their speed distributions must agree. Its failure
        modes (no final kick: v = v0 exactly; an uncapped last step: <v>/v0
        about 0.19 against 0.92) lie far outside these tolerances.
        """
        from scipy.stats import ks_2samp

        Ekin = 0.01 * ENERGY
        v0 = np.sqrt(2 * Ekin / MASS)
        n, seed, tmax = 256, 0, 1e-8
        stz = self.launch(n, seed)
        vpar = 0.5 * v0 * np.ones(n)
        deuterium = ThermalBackground(
            lambda s: 1e25, lambda s: 1e3, 2 * PROTON_MASS, ELEMENTARY_CHARGE
        )
        kw = {
            "backgrounds": deuterium,
            "tmax": tmax,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": Ekin,
            "tol": 1e-8,
            "rng_seed": seed,
        }
        res_tys, _ = trace_particles_boozer_with_collisions(
            self.field, stz.copy(), vpar.copy(), **kw
        )
        cpu = np.array([traj[-1] for traj in res_tys])
        gpu = trace_particles_boozer_with_collisions_gpu(
            self.cfield, stz.copy(), vpar.copy(), **kw
        )
        np.testing.assert_allclose(cpu[:, 0], tmax, rtol=1e-12)
        np.testing.assert_array_equal(gpu[:, 0], np.float32(tmax))
        for who, v in (("CPU", cpu[:, 5]), ("GPU", gpu[:, 5])):
            moved = np.mean(np.abs(v - v0) > 1e-5 * v0)
            self.assertGreater(moved, 0.99, f"{who}: final kick missing, seed {seed}")
        v_cpu, v_gpu = cpu[:, 5], gpu[:, 5]
        d_mean = abs(np.mean(v_cpu) - np.mean(v_gpu)) / v0
        self.assertLess(d_mean, 0.01, f"<v>/v0 differs by {d_mean:.4f}, seed {seed}")
        d_std = abs(np.std(v_cpu) - np.std(v_gpu)) / np.std(v_cpu)
        self.assertLess(d_std, 0.10, f"spread differs by {d_std:.3f}, seed {seed}")
        ks = ks_2samp(v_cpu, v_gpu).statistic  # pyright: ignore[reportAttributeAccessIssue]
        self.assertLess(ks, 0.15, f"KS {ks:.3f}, seed {seed}")

    def test_double_precision_field_is_refused(self):
        double = CatapultBoozerField(self.field, RES, RES, RES, precision="double")
        with self.assertRaisesRegex(ValueError, "precision='single'"):
            trace_particles_boozer_with_collisions_gpu(
                double,
                self.launch(4, 0),
                np.zeros(4),
                backgrounds=reactor_backgrounds(),
            )


@unittest.skipUnless(HAS_METAL and HAS_SIMSOPT, "Metal backend or simsopt missing")
class TestMetalCollisionsCartesian(unittest.TestCase):
    """
    Upstream's TestGPUCollisionsCartesian, ported to the Metal backend: the
    kick in Cartesian coordinates reads the background profiles at the flux
    label of the table's eighth column. Single-precision fields, float32
    tolerances, and tol 1e-7, the finest float32 resolves.
    """

    TOL = 1e-7

    def setUp(self) -> None:
        # upstream's samplers draw from numpy's global generator
        self.addCleanup(np.random.set_state, np.random.get_state())
        np.random.seed(0)
        self.surf, self.sc, self.bsh, self.rrange, _, self.zrange = (
            build_cartesian_field()
        )

    def test_zero_density_matches_the_collisionless_cartesian_path(self):
        n = 128
        rphiz = sample_rphiz_inside(n, self.rrange, self.zrange, self.sc, lo=0.2)
        xyz = rphiz_to_xyz(rphiz)
        vpar = 0.5 * V_ALPHA * np.ones(n)
        kw = {"mass": MASS, "charge": CHARGE, "Ekin": ENERGY, "tol": self.TOL}
        plain = CatapultCartesianField(self.bsh, self.sc, precision="single")
        labelled = CatapultCartesianField(
            self.bsh,
            self.sc,
            flux_label=distance_flux_label(self.sc),
            precision="single",
        )
        res_tys, _ = trace_particles_cartesian_gpu(
            plain, xyz.copy(), vpar, tmax=1e-6, forget_exact_path=True, **kw
        )
        without = np.array([ty[-1] for ty in res_tys])
        # land where the collisionless run stopped: the kick is the only
        # difference, and the eighth column must not perturb the orbit
        no_kick = trace_particles_cartesian_with_collisions_gpu(
            labelled,
            xyz.copy(),
            vpar,
            backgrounds=zero_background(),
            tmax=without[:, 0],  # pyright: ignore[reportArgumentType]
            rng_seed=0,
            **kw,
        )
        self.assertEqual(no_kick.shape, (n, 7))
        self.assertTrue(np.all(np.isfinite(no_kick)), "non-finite results")
        np.testing.assert_array_equal(
            no_kick[:, 0].astype(np.float32), without[:, 0].astype(np.float32)
        )
        scale = np.linalg.norm(xyz, axis=1)
        same_position = (
            np.linalg.norm(no_kick[:, 1:4] - without[:, 1:4], axis=1) < 1e-4 * scale
        )
        same_vpar = np.abs(no_kick[:, 4] - without[:, 4]) < 1e-4 * V_ALPHA
        agree = np.mean(same_position & same_vpar)
        self.assertGreater(agree, 0.9, f"only {agree:.2f} follow the collisionless run")
        # as for Boozer: v is rebuilt from v_par, mu and the interpolated |B|
        np.testing.assert_allclose(no_kick[:, 5], V_ALPHA, rtol=1e-4)

    def test_cartesian_collisions_read_the_flux_label(self):
        # the density cut at s = 0.5 sits at boundary distance 0.15, between
        # the deep band (collides) and the shallow band (must not)
        label = distance_flux_label(self.sc, scale=0.3)
        cfield = CatapultCartesianField(
            self.bsh, self.sc, flux_label=label, precision="single"
        )
        n_deep, n_shallow = 64, 64
        deep = sample_rphiz_inside(n_deep, self.rrange, self.zrange, self.sc, lo=0.2)
        shallow = sample_rphiz_inside(
            n_shallow, self.rrange, self.zrange, self.sc, lo=0.04, hi=0.10
        )
        xyz = rphiz_to_xyz(np.vstack((deep, shallow)))
        n = n_deep + n_shallow
        dense_core = ThermalBackground(
            n_profile=lambda s: 1e21 if s < 0.5 else 0.0,
            T_profile=lambda s: 1e3,
            mass=2 * PROTON_MASS,
            charge=ELEMENTARY_CHARGE,
        )
        energy = 0.01 * ENERGY  # 0.1 v_alpha: orbits stay near their surface
        vtotal = np.sqrt(2 * energy / MASS)
        kw = {
            "xyz_inits": xyz,
            "parallel_speeds": 0.5 * vtotal * np.ones(n),
            "tmax": 1e-6,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": energy,
            "tol": self.TOL,
            "rng_seed": 0,
        }
        out = trace_particles_cartesian_with_collisions_gpu(
            cfield, backgrounds=dense_core, **kw
        )
        control = trace_particles_cartesian_with_collisions_gpu(
            cfield, backgrounds=zero_background(), **kw
        )
        self.assertTrue(np.all(np.isfinite(out)), "non-finite results")
        moved = np.mean(np.abs(out[:n_deep, 5] - vtotal) > 1e-4 * vtotal)
        self.assertGreater(moved, 0.9, f"only {moved:.2f} of the deep ensemble kicked")
        identical = np.all(out[n_deep:] == control[n_deep:], axis=1)
        self.assertGreater(
            np.mean(identical),
            0.9,
            f"only {np.mean(identical):.2f} of the shallow ensemble matches the "
            "zero-density control; the flux label reaching the kick is wrong",
        )

    def test_cross_coordinate_alpha_relaxation(self):
        """
        Upstream's cross-coordinate check: one ensemble relaxes alike traced
        in Boozer coordinates (the equilibrium field, s from the state) and
        in Cartesian ones (the coil field, s from the flux label), and a
        constant label misses by far more than the two differ.
        """
        bri = BoozerRadialInterpolant(
            "examples/inputs/wout_aten_rescaled.nc", 3, enforce_vacuum=True
        )
        bfield = InterpolatedBoozerField(
            bri, 3, ns_interp=RES, ntheta_interp=RES, nzeta_interp=RES
        )
        cbooz = CatapultBoozerField(bfield, RES, RES, RES, precision="single")
        ccart = CatapultCartesianField(
            self.bsh,
            self.sc,
            flux_label=equilibrium_flux_label(bfield, bri.nfp),
            precision="single",
        )
        cwrong = CatapultCartesianField(
            self.bsh,
            self.sc,
            flux_label=lambda pts: np.zeros(len(pts)),
            precision="single",
        )

        # 50/50 DT with electrons, density boosted 500x so that the full
        # slowing down fits in a sub-millisecond trace
        def ne(s):
            return 5e22 * (1.0 - 0.8 * s**2)

        def te(s):
            return 10e3 * (1.0 - 0.8 * s) + 1e3

        bgs = [
            ThermalBackground(
                lambda s: 0.5 * ne(s), te, 2 * PROTON_MASS, ELEMENTARY_CHARGE
            ),
            ThermalBackground(
                lambda s: 0.5 * ne(s), te, 3 * PROTON_MASS, ELEMENTARY_CHARGE
            ),
            ThermalBackground(ne, te, ELECTRON_MASS, -ELEMENTARY_CHARGE),
        ]
        n, xi0 = 512, 0.9
        rng = np.random.default_rng(0)
        stz = np.column_stack(
            [
                rng.uniform(0.05, 0.6, n),
                rng.uniform(0, 2 * np.pi, n),
                rng.uniform(0, 2 * np.pi, n),
            ]
        )
        xyz = rphiz_to_xyz(boozer_to_cylindrical(bfield, stz.copy()))
        vpar = xi0 * V_ALPHA * np.ones(n)
        kw = {
            "backgrounds": bgs,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": ENERGY,
            "tol": self.TOL,
            "rng_seed": 0,
        }

        def moments(out: np.ndarray, tmax: float, who: str) -> tuple[float, float]:
            confined = out[:, 0] == np.float32(tmax)
            self.assertGreater(np.mean(confined), 0.95, f"{who} losses at {tmax:g}")
            v = out[confined, 5]
            return np.mean(v**2) / V_ALPHA**2, np.mean(out[confined, 4] / v)

        def trace(cf, tmax: float) -> np.ndarray:
            if cf is cbooz:
                return trace_particles_boozer_with_collisions_gpu(
                    cf, stz.copy(), vpar.copy(), tmax=tmax, **kw
                )
            return trace_particles_cartesian_with_collisions_gpu(
                cf, xyz.copy(), vpar.copy(), tmax=tmax, **kw
            )

        # drag stage: a quarter of the energy gone, the pitch not scattered
        t_early = 1e-4
        e_b, xi_b = moments(trace(cbooz, t_early), t_early, "Boozer")
        e_c, xi_c = moments(trace(ccart, t_early), t_early, "Cartesian")
        self.assertLess(e_b, 0.85, "drag has not started; the regime is wrong")
        self.assertLess(
            abs(e_b - e_c), 0.02, f"drag stage <E>/E0 {e_b:.4f} vs {e_c:.4f}"
        )
        for who, xi in (("Boozer", xi_b), ("Cartesian", xi_c)):
            self.assertGreater(xi, xi0 - 0.03, f"{who} pitch scattered by drag")

        # scattering stage: the pitch decayed alike in both
        t_late = 6e-4
        booz, cart = trace(cbooz, t_late), trace(ccart, t_late)
        e_b, xi_b = moments(booz, t_late, "Boozer")
        e_c, xi_c = moments(cart, t_late, "Cartesian")
        e_w, _ = moments(trace(cwrong, t_late), t_late, "control")
        self.assertLess(abs(e_b - e_c), 0.02, f"late <E>/E0 {e_b:.4f} vs {e_c:.4f}")
        for who, xi in (("Boozer", xi_b), ("Cartesian", xi_c)):
            self.assertLess(xi, xi0 - 0.03, f"{who} pitch did not decay")
        self.assertLess(abs(xi_b - xi_c), 0.05, f"<xi> {xi_b:.3f} vs {xi_c:.3f}")
        self.assertGreater(
            abs(e_b - e_w), 0.04, "a constant label agrees too: the check is blind"
        )


# A collisional trace in a fresh interpreter, whose environment sets how the
# host splits it into dispatches; saves the final states.
SPLIT_SCRIPT = """
import sys
import numpy as np
from firm3d.catapult.field import CatapultBoozerField
from firm3d.catapult.tracing import trace_particles_boozer_with_collisions_gpu
from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant, InterpolatedBoozerField)
from tests.field.test_metal_collisions import RES, V_ALPHA, reactor_backgrounds
bri = BoozerRadialInterpolant(
    "examples/inputs/boozmn_aten_rescaled_low_res.nc", 3, enforce_vacuum=True)
field = InterpolatedBoozerField(bri, 3, ns_interp=RES, ntheta_interp=RES,
                                nzeta_interp=RES)
cfield = CatapultBoozerField(field, RES, RES, RES, precision="single")
rng = np.random.default_rng(4)
n = 64
stz = np.column_stack([rng.uniform(0.1, 0.6, n), rng.uniform(0, 2*np.pi, n),
                       rng.uniform(0, 2*np.pi, n)])
vpar = rng.uniform(-1, 1, n) * V_ALPHA
out = trace_particles_boozer_with_collisions_gpu(
    cfield, stz, vpar, backgrounds=reactor_backgrounds(), tmax=2e-5, tol=1e-6,
    rng_seed=4)
np.save(sys.argv[1], out)
"""


@unittest.skipUnless(HAS_METAL, "Metal backend not available")
class TestMetalCollisionDispatchChunking(unittest.TestCase):
    def test_split_collisional_trace_is_bitwise_identical(self):
        """
        Each particle's Philox draw count, mu and speed persist in device
        memory between dispatches, so however the host splits a collisional
        trace, it must draw, and end, exactly as one dispatch does.
        """
        traces, dispatches = {}, {}
        for max_steps in ("100000", "1", "7"):
            env = dict(
                os.environ, FIRM3D_METAL_MAX_STEPS=max_steps, FIRM3D_METAL_PROFILE="1"
            )
            traces[max_steps], stderr = run_fresh_interpreter(SPLIT_SCRIPT, env)
            counts = re.findall(r"trace: \d+ particles, (\d+) dispatches", stderr)
            self.assertEqual(len(counts), 1, stderr)
            dispatches[max_steps] = int(counts[0])
            # the page-aligned table, as for collisionless traces, not a copy
            self.assertEqual(
                re.findall(r"field table: \d+ bytes, ([a-z ]+)", stderr),
                ["read in place"],
                stderr,
            )
        self.assertEqual(dispatches["100000"], 1, "the reference must be one dispatch")
        for max_steps in ("1", "7"):
            self.assertGreater(
                dispatches[max_steps], 1, f"FIRM3D_METAL_MAX_STEPS={max_steps}"
            )
        for max_steps in ("1", "7"):
            np.testing.assert_array_equal(
                traces[max_steps],
                traces["100000"],
                err_msg=f"FIRM3D_METAL_MAX_STEPS={max_steps}",
            )


# Blocks of the trace kernel the host takes the GPU to hold at once per core,
# and particles per block (metal_wrapper.mm: RESIDENT_BLOCKS_PER_CORE,
# PARTICLES_PER_BLOCK); the host reads the cores as gpu_core_count() does.
RESIDENT_BLOCKS_PER_CORE = 8
PARTICLES_PER_BLOCK = 8
FALLBACK_GPU_CORES = 8


def gpu_cores() -> int:
    """The GPU's cores, from the IORegistry, as the Metal host reads them."""
    out = subprocess.run(
        ["ioreg", "-rc", "AGXAccelerator", "-d1"], capture_output=True, text=True
    ).stdout
    found = re.search(r'"gpu-core-count" = (\d+)', out)
    return int(found.group(1)) if found else FALLBACK_GPU_CORES


# A collisional trace in a dense, cold plasma (n_e 1e23 m^-3, 100 eV), where
# the alphas slow down within a few steps and a kick sub-steps thousands of
# times: one step of one GPU wave of blocks then outlasts the dispatch
# target, so the host plans the dispatches in groups of blocks. A template
# for str.format: n, the particle count.
GROUPED_SCRIPT = """
import sys
import numpy as np
from firm3d.catapult.field import CatapultBoozerField
from firm3d.catapult.tracing import trace_particles_boozer_with_collisions_gpu
from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant, InterpolatedBoozerField)
from tests.field.test_metal_collisions import RES, V_ALPHA, reactor_backgrounds
bri = BoozerRadialInterpolant(
    "examples/inputs/boozmn_aten_rescaled_low_res.nc", 3, enforce_vacuum=True)
field = InterpolatedBoozerField(bri, 3, ns_interp=RES, ntheta_interp=RES,
                                nzeta_interp=RES)
cfield = CatapultBoozerField(field, RES, RES, RES, precision="single")
rng = np.random.default_rng(4)
n = {n}
stz = np.column_stack([rng.uniform(0.1, 0.6, n), rng.uniform(0, 2*np.pi, n),
                       rng.uniform(0, 2*np.pi, n)])
vpar = rng.uniform(-1, 1, n) * V_ALPHA
out = trace_particles_boozer_with_collisions_gpu(
    cfield, stz, vpar, backgrounds=reactor_backgrounds(1e23, 100.0), tmax=1e-5,
    tol=1e-6, rng_seed=4)
np.save(sys.argv[1], out)
"""


@unittest.skipUnless(HAS_METAL, "Metal backend not available")
class TestMetalCollisionGroupedDispatches(unittest.TestCase):
    def test_grouped_dispatches_trace_bitwise_as_whole_ones(self):
        """
        Where one step over every block would overrun the dispatch target, the
        host dispatches the blocks in groups, each its own command buffer, at
        an offset into the particles. Every block must still trace its own
        particles, with their own Philox streams: exactly as when every
        dispatch covers all blocks (one step each).
        """
        # one and a half GPU waves of blocks, so that the plan must group them
        n = 3 * RESIDENT_BLOCKS_PER_CORE * gpu_cores() * PARTICLES_PER_BLOCK // 2
        script = GROUPED_SCRIPT.format(n=n)
        base = {k: v for k, v in os.environ.items() if k != "FIRM3D_METAL_MAX_STEPS"}
        traces, groups = {}, {}
        for label, extra in (
            ("planned", {}),
            ("whole", {"FIRM3D_METAL_MAX_STEPS": "1"}),
        ):
            env = dict(base, FIRM3D_METAL_PROFILE="1", **extra)
            traces[label], stderr = run_fresh_interpreter(script, env)
            found = re.findall(
                r"trace: \d+ particles, .* in up to (\d+) groups", stderr
            )
            self.assertEqual(len(found), 1, stderr)
            groups[label] = int(found[0])
        self.assertGreater(groups["planned"], 1, "the plan did not group the blocks")
        self.assertEqual(groups["whole"], 1)
        np.testing.assert_array_equal(traces["planned"], traces["whole"])
