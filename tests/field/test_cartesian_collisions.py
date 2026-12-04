"""
Collisional guiding-centre tracing on the CPU in Cartesian coordinates
(firm3d.field.cartesian_collisions).

With collisions off the tracer must be simsopt's guiding-centre tracer
(trace_particles, mode "gc_vac"), from which its field, equations and stepper
are ported: these tests check that first, then that its collisions relax an
ensemble as the Boozer CPU tracer does (upstream's cross-coordinate check, as
tests/field/test_metal_collisions.py makes it for the GPU), and its seeding.
"""

import time
import unittest

import numpy as np

from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
)
from firm3d.field.cartesian_collisions import (
    cartesian_collision_field,
    classifier_levelset,
    classifier_stopping_criterion,
    trace_particles_cartesian_with_collisions,
)
from firm3d.field.collisions import (
    ThermalBackground,
    trace_particles_boozer_with_collisions,
)
from firm3d.field.coordinates import boozer_to_cylindrical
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
from firm3d.field.tracing import MaxToroidalFluxStoppingCriterion
from tests.field.test_gpu_collisions import (
    HAS_SIMSOPT,
    build_cartesian_field,
    distance_flux_label,
    equilibrium_flux_label,
    rphiz_to_xyz,
    sample_rphiz_inside,
)

V_ALPHA = np.sqrt(2 * ENERGY / MASS)  # fusion-born alpha speed [m/s]
DEGREE = 3  # build_cartesian_field's interpolant degree
CLASSIFIER_H, CLASSIFIER_P = 0.1, 2  # build_cartesian_field's SurfaceClassifier
TOL = 1e-9  # ODE tolerance: well resolved, so that traces are comparable
RES = 15  # Boozer interpolant resolution, as upstream's collision tests


def setup_field():
    """The coil field and classifier, and their firm3d counterparts."""
    surf, sc, bsh, rrange, _, zrange = build_cartesian_field()
    field = cartesian_collision_field(
        bsh, DEGREE, surf.nfp, True, distance_flux_label(sc)
    )
    return surf, sc, bsh, rrange, zrange, field


@unittest.skipUnless(HAS_SIMSOPT, "simsopt not available")
class TestCartesianCollisionField(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.surf, cls.sc, cls.bsh, cls.rrange, cls.zrange, cls.field = setup_field()

    def test_field_is_simsopts_interpolated_field(self):
        """
        B, grad|B| and |B| at points over the whole torus, below the midplane
        too (stellarator symmetry), equal simsopt's InterpolatedField's: the
        same interpolation rule and grid filled from its node values, so they
        differ by rounding only.
        """
        np.random.seed(1)
        xyz = rphiz_to_xyz(sample_rphiz_inside(64, self.rrange, self.zrange, self.sc))
        self.bsh.set_points(xyz)
        B, G, AbsB = self.bsh.B(), self.bsh.GradAbsB(), self.bsh.AbsB()[:, 0]
        for i, (x, y, z) in enumerate(xyz):
            b, g, absb = self.field.evaluate(x, y, z)
            # relative to |B| (and its gradient's scale): rounding of the
            # degree-3 interpolation's few hundred operations, ~1e-15
            np.testing.assert_allclose(b, B[i], rtol=0, atol=1e-12 * AbsB[i])
            np.testing.assert_allclose(
                g, G[i], rtol=0, atol=1e-12 * np.linalg.norm(G[i])
            )
            self.assertAlmostEqual(absb, AbsB[i], delta=1e-12 * AbsB[i])
        self.assertTrue(np.any(xyz[:, 2] < 0) and np.any(xyz[:, 2] > 0))

    def test_levelset_is_the_classifiers(self):
        """The signed distance, rebuilt, equals the SurfaceClassifier's."""
        np.random.seed(2)
        rphiz = sample_rphiz_inside(64, self.rrange, self.zrange, self.sc, lo=-0.05)
        levelset = classifier_levelset(self.sc, CLASSIFIER_H, CLASSIFIER_P)
        ours = np.zeros((len(rphiz), 1))
        levelset.evaluate_batch(rphiz, ours)
        # the same degree-2 rule on the same grid from the same node values;
        # distances are of order 0.1-1 m
        np.testing.assert_allclose(
            ours, self.sc.evaluate_rphiz(rphiz), rtol=0, atol=1e-12
        )

    def test_flux_label_follows_the_symmetries(self):
        """
        A flux label a + b r^2 + c z^2, stellarator symmetric and of degree
        at most 3 in each coordinate, which the degree-3 rule reproduces
        exactly: it is read back to rounding everywhere, below the midplane
        and in every field period, through the symmetry maps.
        """
        surf, _, bsh, _, _, _ = build_cartesian_field()
        a, b, c = 0.1, 0.01, 0.02

        def label(rphiz):
            return a + b * rphiz[:, 0] ** 2 + c * rphiz[:, 2] ** 2

        field = cartesian_collision_field(bsh, DEGREE, surf.nfp, True, label)
        np.random.seed(3)
        rphiz = sample_rphiz_inside(64, self.rrange, self.zrange, self.sc)
        ours = [field.flux_label(*p) for p in rphiz_to_xyz(rphiz)]
        # values of order 1, from a few hundred operations
        np.testing.assert_allclose(ours, label(rphiz), rtol=0, atol=1e-12)
        self.assertTrue(np.any(rphiz[:, 2] < 0) and np.any(rphiz[:, 2] > 0))

    def test_seams_are_simsopts(self):
        """
        On the seams of the symmetry maps (phi at 0 and at period boundaries,
        z at 0) the field is simsopt's, and continuous across them.
        """
        period = 2 * np.pi / self.surf.nfp
        r = 0.5 * (self.rrange[0] + self.rrange[1])
        rphiz = np.array(
            [
                [r, k * period + d, z]
                for k in (0, 1, 2)
                for d in (-1e-9, 0.0, 1e-9)
                for z in (-1e-9, 0.0, 1e-9)
            ]
        )
        rphiz[:, 1] %= 2 * np.pi
        xyz = rphiz_to_xyz(rphiz)
        self.bsh.set_points(xyz)
        B = self.bsh.B()
        ours = np.array([self.field.evaluate(*p)[0] for p in xyz])
        scale = np.max(np.abs(B))
        np.testing.assert_allclose(ours, B, rtol=0, atol=1e-12 * scale)
        # across a seam, 2e-9 rad or m apart: B changes by ~1e-9 of itself
        self.assertLess(np.max(np.ptp(ours.reshape(3, 9, 3), axis=1)), 1e-6 * scale)

    def test_off_the_grid_the_field_extrapolates(self):
        """Just beyond the grid's outer radius the field continues smoothly
        from the last cell (as the GPU kernels clamp to it), finite and close
        to its value at the edge."""
        rmax = self.rrange[1]
        inside, outside = (
            rphiz_to_xyz(np.array([[rmax * f, 0.3, 0.2]])) for f in (0.999, 1.01)
        )
        b_in = np.array(self.field.evaluate(*inside[0])[0])
        b_out = np.array(self.field.evaluate(*outside[0])[0])
        self.assertTrue(np.all(np.isfinite(b_out)))
        # 1% beyond the edge: within a few percent of the edge value
        self.assertLess(np.linalg.norm(b_out - b_in), 0.05 * np.linalg.norm(b_in))

    def test_builder_checks_the_field_and_restores_its_points(self):
        """A wrong nfp is refused; the field's points are left as they were."""
        surf, sc, bsh, _, _, _ = build_cartesian_field()
        points = np.array([[10.0, 0.1, 0.2], [11.0, 0.2, -0.1]])
        bsh.set_points_cyl(points)
        cartesian_collision_field(bsh, DEGREE, surf.nfp, True, distance_flux_label(sc))
        np.testing.assert_array_equal(bsh.get_points_cyl(), points)
        with self.assertRaisesRegex(ValueError, "departs from the InterpolatedField"):
            cartesian_collision_field(
                bsh, DEGREE, surf.nfp + 1, True, distance_flux_label(sc)
            )
        np.testing.assert_array_equal(bsh.get_points_cyl(), points)


@unittest.skipUnless(HAS_SIMSOPT, "simsopt not available")
class TestCollisionlessIsSimsopt(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.surf, cls.sc, cls.bsh, cls.rrange, cls.zrange, cls.field = setup_field()

    def trace_both(self, xyz, vpar, tmax, tol):
        """Final states (t, x, y, z, vpar[, v]) of simsopt's tracer and this
        one, without collisions, from the same starts."""
        # simsopt is installed wherever these tests run (HAS_SIMSOPT)
        from simsopt.field import LevelsetStoppingCriterion as SimsoptLevelset
        from simsopt.field import trace_particles

        common = {
            "tmax": tmax,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": ENERGY,
            "tol": tol,
        }
        theirs, _ = trace_particles(
            self.bsh,
            xyz,
            vpar,
            mode="gc_vac",
            forget_exact_path=True,
            stopping_criteria=[SimsoptLevelset(self.sc.dist)],
            **common,
        )
        ours, _ = trace_particles_cartesian_with_collisions(
            self.field,
            xyz,
            vpar,
            [],
            stopping_criteria=[
                classifier_stopping_criterion(self.sc, CLASSIFIER_H, CLASSIFIER_P)
            ],
            **common,
        )
        return np.array([t[-1] for t in theirs]), np.array([t[-1] for t in ours])

    def test_first_steps_are_simsopts_to_rounding(self):
        """
        Over the first few steps (0.1 us, about five), simsopt's tracer and
        this one agree to rounding: the same field, equations, initial and
        maximum step, and stepper.
        """
        np.random.seed(4)
        xyz = rphiz_to_xyz(sample_rphiz_inside(8, self.rrange, self.zrange, self.sc))
        vpar = np.random.uniform(-1, 1, 8) * V_ALPHA
        theirs, ours = self.trace_both(xyz, vpar, 1e-7, TOL)
        # positions of order 10 m: a few units in the last place
        np.testing.assert_allclose(ours[:, 1:4], theirs[:, 1:4], rtol=0, atol=1e-12)
        np.testing.assert_allclose(ours[:, 4], theirs[:, 4], rtol=1e-12, atol=0)

    def test_long_traces_differ_by_integration_error_only(self):
        """
        Over hundreds of steps the two part, as two equally valid solutions:
        the field's rounding-level differences flip the stepper's discrete
        step-size decisions (it grows the step only below half the error
        bound). They lose the same alphas, and the confined ones differ by
        no more than each departs from a tight-tolerance trace.
        """
        n, tmax = 32, 2e-5
        np.random.seed(4)
        xyz = rphiz_to_xyz(sample_rphiz_inside(n, self.rrange, self.zrange, self.sc))
        vpar = np.random.uniform(-1, 1, n) * V_ALPHA
        theirs, ours = self.trace_both(xyz, vpar, tmax, TOL)
        reference, _ = self.trace_both(xyz, vpar, tmax, 1e-12)
        lost_theirs, lost_ours = theirs[:, 0] < tmax, ours[:, 0] < tmax
        # a particle within an integration error of the boundary may be lost
        # in one and not the other (and simsopt tests for loss past tmax)
        self.assertLessEqual(np.sum(lost_ours != lost_theirs), 1)
        confined = ~lost_ours & ~lost_theirs
        self.assertGreater(confined.sum(), n // 2)
        apart = np.max(np.abs(ours[confined, 1:4] - theirs[confined, 1:4]))
        error = max(
            np.max(np.abs(x[confined, 1:4] - reference[confined, 1:4]))
            for x in (ours, theirs)
        )
        self.assertLessEqual(
            apart, 2 * error, f"apart {apart:.2e} m, integration error {error:.2e} m"
        )
        # energy is conserved to integration accuracy only: no worse here
        # than in simsopt's tracer, whose speed follows from its end state
        self.bsh.set_points(xyz[confined])
        mu = (V_ALPHA**2 - vpar[confined] ** 2) / (2 * self.bsh.AbsB()[:, 0])
        self.bsh.set_points(np.ascontiguousarray(theirs[confined, 1:4]))
        v_theirs = np.sqrt(theirs[confined, 4] ** 2 + 2 * mu * self.bsh.AbsB()[:, 0])
        drift_ours = np.max(np.abs(ours[confined, 5] / V_ALPHA - 1))
        drift_theirs = np.max(np.abs(v_theirs / V_ALPHA - 1))
        self.assertLessEqual(
            drift_ours,
            2 * drift_theirs + 1e-12,
            f"speed drift {drift_ours:.2e}, simsopt's {drift_theirs:.2e}",
        )


@unittest.skipUnless(HAS_SIMSOPT, "simsopt not available")
class TestCartesianCollisions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.surf, cls.sc, cls.bsh, cls.rrange, cls.zrange, cls.field = setup_field()
        cls.stop = [classifier_stopping_criterion(cls.sc, CLASSIFIER_H, CLASSIFIER_P)]
        np.random.seed(5)
        cls.xyz = rphiz_to_xyz(
            sample_rphiz_inside(6, cls.rrange, cls.zrange, cls.sc, lo=0.3)
        )
        cls.vpar = np.random.uniform(-1, 1, 6) * V_ALPHA
        cls.backgrounds = cls.backgrounds_for_tests()

    @staticmethod
    def backgrounds_for_tests():
        """Deuterium and electrons, 1e20 m^-3 and 11 keV on axis."""
        return [
            ThermalBackground(
                lambda s: 1e20 * (1 - s**2),
                lambda s: 1e4 * (1 - s) + 1e3,
                2 * PROTON_MASS,
                ELEMENTARY_CHARGE,
            ),
            ThermalBackground(
                lambda s: 1e20 * (1 - s**2),
                lambda s: 1e4 * (1 - s) + 1e3,
                ELECTRON_MASS,
                -ELEMENTARY_CHARGE,
            ),
        ]

    def trace(self, xyz, vpar, rng_seed, tmax=1e-4):
        res, _ = trace_particles_cartesian_with_collisions(
            self.field,
            xyz,
            vpar,
            self.backgrounds,
            tmax=tmax,
            mass=MASS,
            charge=CHARGE,
            Ekin=ENERGY,
            tol=1e-7,
            stopping_criteria=self.stop,
            rng_seed=rng_seed,
        )
        return np.array([t[-1] for t in res])

    def test_seeded_per_particle(self):
        """The same seed traces the same; another seed differs; and particle i
        draws from rng_seed + i, so a subset reproduces its traces."""
        a = self.trace(self.xyz, self.vpar, 7)
        np.testing.assert_array_equal(a, self.trace(self.xyz, self.vpar, 7))
        self.assertFalse(
            np.array_equal(a[:, 5], self.trace(self.xyz, self.vpar, 8)[:, 5])
        )
        np.testing.assert_array_equal(
            a[2:3], self.trace(self.xyz[2:3], self.vpar[2:3], 9)
        )

    def test_survivors_end_at_tmax(self):
        """A confined particle's last kick ends exactly at tmax."""
        tmax = 1e-4
        end = self.trace(self.xyz, self.vpar, 7, tmax)
        confined = end[:, 0] >= tmax * (1 - 1e-12)
        self.assertGreater(confined.sum(), 0)
        np.testing.assert_array_equal(end[confined, 0], tmax)

    def test_a_start_outside_the_plasma_stops_at_once(self):
        """A particle born outside the boundary is lost on its first step."""
        np.random.seed(7)
        outside = rphiz_to_xyz(
            sample_rphiz_inside(
                1, self.rrange, self.zrange, self.sc, lo=-0.09, hi=-0.02
            )
        )
        res, hits = trace_particles_cartesian_with_collisions(
            self.field,
            outside,
            np.array([0.5 * V_ALPHA]),
            self.backgrounds,
            tmax=1e-4,
            mass=MASS,
            charge=CHARGE,
            Ekin=ENERGY,
            tol=1e-7,
            stopping_criteria=self.stop,
        )
        self.assertEqual(len(hits[0]), 1)
        self.assertEqual(hits[0][0][1], -1.0)  # the first criterion, the boundary
        self.assertLess(res[0][-1][0], 1e-6)  # one step: far below tmax

    def test_dormand_prince_traces_alike(self):
        """
        firm3d's own Dormand-Prince solver and simsopt's (boost) trace alike:
        without collisions (where traces are deterministic; with them, the
        two step sequences draw different random numbers) they differ by no
        more than each departs from a tight-tolerance trace.
        """
        kw = {
            "tmax": 1e-4,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": ENERGY,
            "stopping_criteria": self.stop,
        }

        def ends(solver, tol):
            res, _ = trace_particles_cartesian_with_collisions(
                self.field, self.xyz, self.vpar, [], ode_solver=solver, tol=tol, **kw
            )
            return np.array([t[-1] for t in res])

        boost, dp = ends("boost", 1e-7), ends("dormand_prince", 1e-7)
        reference = ends("boost", 1e-12)
        confined = (boost[:, 0] >= 1e-4) & (dp[:, 0] >= 1e-4)
        self.assertGreater(confined.sum(), 0)
        apart = np.max(np.abs(dp[confined, 1:4] - boost[confined, 1:4]))
        error = max(
            np.max(np.abs(x[confined, 1:4] - reference[confined, 1:4]))
            for x in (boost, dp)
        )
        self.assertLessEqual(
            apart, 2 * error, f"apart {apart:.2e} m, error {error:.2e} m"
        )


@unittest.skipUnless(HAS_SIMSOPT, "simsopt not available")
class TestSaving(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.surf, cls.sc, cls.bsh, cls.rrange, cls.zrange, cls.field = setup_field()
        cls.stop = [classifier_stopping_criterion(cls.sc, CLASSIFIER_H, CLASSIFIER_P)]
        np.random.seed(8)
        cls.xyz = rphiz_to_xyz(
            sample_rphiz_inside(4, cls.rrange, cls.zrange, cls.sc, lo=0.3)
        )
        cls.vpar = np.random.uniform(-1, 1, 4) * V_ALPHA

    def trace(self, tmax, dt_save=None, backgrounds=(), field=None):
        res, _ = trace_particles_cartesian_with_collisions(
            field or self.field,
            self.xyz,
            self.vpar,
            list(backgrounds),
            tmax=tmax,
            mass=MASS,
            charge=CHARGE,
            Ekin=ENERGY,
            tol=1e-7,
            stopping_criteria=self.stop,
            rng_seed=5,
            dt_save=dt_save,
        )
        return res

    def test_saves_every_dt_save_as_a_trace_to_then_ends(self):
        """
        A confined trajectory holds its start, every multiple of dt_save, and
        its end, once (10 x 1e-6 rounds below 1e-5: no second row at tmax);
        the state saved at T is, bit for bit, the end of the same trace run
        to tmax = T (the same steps, the same dense output).
        """
        dt_save, n = 1e-6, 10
        saved = self.trace(n * dt_save, dt_save)
        for k in (3, 7):
            ends = self.trace(k * dt_save)
            for traj, end in zip(saved, ends):
                if traj[-1, 0] < n * dt_save:
                    continue  # lost before the end
                np.testing.assert_array_equal(traj[:, 0], np.arange(n + 1) * dt_save)
                np.testing.assert_array_equal(traj[k], end[-1])

    def test_saving_leaves_a_collisional_trace_as_it_was(self):
        """Saving reads the dense output only: the kicks, their random draws
        and the final states are those of a trace that saves nothing."""
        bgs = TestCartesianCollisions.backgrounds_for_tests()
        plain = self.trace(3e-5, None, bgs)
        saving = self.trace(3e-5, 1e-6, bgs)
        for a, b in zip(plain, saving):
            np.testing.assert_array_equal(a[-1], b[-1])

    def test_collisions_need_a_flux_label(self):
        """A field built without a label traces without collisions only."""
        field = cartesian_collision_field(self.bsh, DEGREE, self.surf.nfp, True)
        self.assertFalse(field.has_flux_label)
        self.trace(1e-6, field=field)
        with self.assertRaisesRegex(ValueError, "flux label"):
            self.trace(
                1e-6, None, TestCartesianCollisions.backgrounds_for_tests(), field
            )


@unittest.skipUnless(HAS_SIMSOPT, "simsopt not available")
class TestKicksKeepTheStepSize(unittest.TestCase):
    def test_a_trace_through_empty_kicks_costs_what_a_free_one_does(self):
        """
        Each kick re-initializes the stepper, which must resume at the step
        size it proposes next. Were it restarted at the step just taken (as
        the boost solver's get_hnext did until 2026-12-03), its step size
        could never grow from the first, a thousandth of the largest, and a
        collisional trace would take about 100x the steps. With no background
        density a kick changes nothing physical, so a trace through such
        kicks must cost about what a collisionless one does: the kicks'
        bookkeeping, not 100x.
        """
        surf, sc, bsh, rrange, zrange, field = setup_field()
        np.random.seed(6)
        xyz = rphiz_to_xyz(sample_rphiz_inside(4, rrange, zrange, sc, lo=0.3))
        vpar = np.random.uniform(-1, 1, 4) * V_ALPHA
        empty = [
            ThermalBackground(
                lambda s: 0.0 * s,
                lambda s: 1e3 + 0.0 * s,
                2 * PROTON_MASS,
                ELEMENTARY_CHARGE,
            )
        ]
        kw = {
            "tmax": 3e-4,
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": ENERGY,
            "tol": 1e-6,
            "ode_solver": "boost",
        }

        def cpu_seconds(backgrounds):
            t0 = time.process_time()
            trace_particles_cartesian_with_collisions(
                field, xyz, vpar, backgrounds, **kw
            )
            return time.process_time() - t0

        free, kicked = cpu_seconds([]), cpu_seconds(empty)
        # measured 1-2x on an M4 (the kick computes coefficients each step);
        # a frozen step size costs ~100x
        self.assertLess(kicked, 5 * free, f"kicked {kicked:.3f} s, free {free:.3f} s")


@unittest.skipUnless(HAS_SIMSOPT, "simsopt not available")
class TestCrossCoordinateRelaxation(unittest.TestCase):
    def test_alphas_relax_as_in_boozer_coordinates(self):
        """
        Upstream's cross-coordinate check, on the CPU: one ensemble relaxes
        alike traced in Boozer coordinates (the equilibrium field, s from the
        state) and in Cartesian ones (the coil field, s from the flux label),
        and a constant label misses by far more than the two differ.
        """
        surf, sc, bsh, _, _, _ = setup_field()
        bri = BoozerRadialInterpolant(
            "examples/inputs/wout_aten_rescaled.nc", 3, enforce_vacuum=True
        )
        bfield = InterpolatedBoozerField(
            bri, 3, ns_interp=RES, ntheta_interp=RES, nzeta_interp=RES
        )
        ccart = cartesian_collision_field(
            bsh, DEGREE, surf.nfp, True, equilibrium_flux_label(bfield, bri.nfp)
        )
        cwrong = cartesian_collision_field(
            bsh, DEGREE, surf.nfp, True, lambda pts: np.zeros(len(pts))
        )
        stop = [classifier_stopping_criterion(sc, CLASSIFIER_H, CLASSIFIER_P)]

        # 50/50 DT with electrons, the density boosted 500x so that the
        # slowing down fits in a sub-millisecond trace (as the GPU test)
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
        n, xi0, tmax = 128, 0.9, 1e-4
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
            "mass": MASS,
            "charge": CHARGE,
            "Ekin": ENERGY,
            "tol": 1e-7,
            "rng_seed": 0,
            "tmax": tmax,
        }

        def moments(res, who):
            end = np.array([t[-1] for t in res])
            confined = end[:, 0] >= tmax * (1 - 1e-12)
            self.assertGreater(np.mean(confined), 0.95, f"{who} losses")
            v = end[confined, 5]
            return np.mean(v**2) / V_ALPHA**2, np.mean(end[confined, 4] / v)

        booz, _ = trace_particles_boozer_with_collisions(
            bfield,
            stz,
            vpar,
            bgs,
            stopping_criteria=[MaxToroidalFluxStoppingCriterion(1.0)],
            **kw,
        )
        cart, _ = trace_particles_cartesian_with_collisions(
            ccart, xyz, vpar, bgs, stopping_criteria=stop, **kw
        )
        wrong, _ = trace_particles_cartesian_with_collisions(
            cwrong, xyz, vpar, bgs, stopping_criteria=stop, **kw
        )
        e_b, xi_b = moments(booz, "Boozer")
        e_c, xi_c = moments(cart, "Cartesian")
        e_w, _ = moments(wrong, "control")
        self.assertLess(e_b, 0.85, "drag has not started; the regime is wrong")
        # mean energy over 128 alphas: the fields differ (coils vs the
        # equilibrium), which upstream's GPU test bounds by 0.02 at 512
        self.assertLess(abs(e_b - e_c), 0.03, f"<E>/E0 {e_b:.4f} vs {e_c:.4f}")
        self.assertLess(abs(xi_b - xi_c), 0.05, f"<xi> {xi_b:.3f} vs {xi_c:.3f}")
        self.assertGreater(abs(e_b - e_w), 0.04, "a constant label agrees too")


if __name__ == "__main__":
    unittest.main()
