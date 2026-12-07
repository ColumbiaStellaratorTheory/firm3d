"""Tests of the outside-code study's conversions and analysis.

None runs SIMPLE: they check what the study hands it (start.dat rows, the
namelist, the coordinate conventions the marker map relies on) and how it
reads SIMPLE's output files back, on synthetic data and on the repository's
own Wistell-A booz_xform file.
"""

import copy
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from ruamel.yaml import YAML
from scipy.io import netcdf_file

from tooling import common as bc
from tooling.outside import ascot
from tooling.outside import compare as cmp
from tooling.outside import report
from tooling.outside import run as runner
from tooling.outside import simple
from tooling.outside import study as st
from tooling.outside import vmec
from tests.benchmarks.support import CONFIG, N, TMAX, final_states, rng

STUDY_CONFIG = bc.BENCH_DIR / "studies" / "outside-code" / "config.yaml"
OUTSIDE = CONFIG["outside_code"]
BOOZMN = bc.REPO_ROOT / "examples" / "inputs" / "boozmn_aten_rescaled.nc"
WOUT = bc.REPO_ROOT / "examples" / "inputs" / "wout_aten_rescaled.nc"
ALPHA = bc.Particle(
    mass=6.644657345e-27, charge=3.204353268e-19, energy=5.639661751679999e-13
)
LOST_FRACTION = float(CONFIG["lost_fraction"])


def synthetic_outputs(run_dir: Path, codes: np.ndarray, t_loss: np.ndarray) -> None:
    """Write times_lost.dat and orbit_exit_code.dat as SIMPLE's list-directed
    output does, NaN times for unresolved markers."""
    n = len(codes)
    generator = rng(7)
    times = np.column_stack(
        (
            np.arange(1, n + 1),
            t_loss,
            generator.uniform(-1, 1, n),  # kappa
            generator.uniform(0, 1, n),  # start rho
            generator.uniform(1e-5, 2e-4, n),  # J_perp [1/G]
            generator.uniform(0, 1, (n, simple.END_COLUMNS)),
        )
    )
    exits = np.column_stack(
        (np.arange(1, n + 1), codes, t_loss, np.zeros(n), np.zeros(n))
    )
    np.savetxt(run_dir / "times_lost.dat", times, fmt="%.16e")
    np.savetxt(run_dir / "orbit_exit_code.dat", exits, fmt="%.16e")


class StartRows(unittest.TestCase):
    def test_rows_are_rho_angles_unit_speed_and_pitch(self) -> None:
        generator = rng(1)
        points = generator.uniform(0, 1, (N, 3))
        speed = 1.3e7
        vpar = generator.uniform(-speed, speed, N)
        rows = simple.start_rows(points, vpar, speed)
        np.testing.assert_array_equal(rows[:, 0] ** 2, np.sqrt(points[:, 0]) ** 2)
        np.testing.assert_array_equal(rows[:, 1:3], points[:, 1:3])
        np.testing.assert_array_equal(rows[:, 3], 1.0)
        np.testing.assert_array_equal(rows[:, 4], vpar / speed)

    def test_rejects_s_outside_the_plasma_and_too_fast_markers(self) -> None:
        with self.assertRaises(ValueError):
            simple.start_rows(np.array([[1.1, 0.0, 0.0]]), np.array([0.0]), 1.0)
        with self.assertRaises(ValueError):
            simple.start_rows(np.array([[0.5, 0.0, 0.0]]), np.array([2.0]), 1.0)
        with self.assertRaises(ValueError):
            simple.start_rows(np.zeros((3, 3)), np.zeros(2), 1.0)

    def test_start_file_round_trips_bit_for_bit(self) -> None:
        rows = rng(2).uniform(-1, 1, (N, simple.START_COLUMNS))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "start.dat"
            simple.write_start(path, rows)
            np.testing.assert_array_equal(np.loadtxt(path), rows)


class Namelist(unittest.TestCase):
    def test_literals(self) -> None:
        text = simple.namelist(
            "config", {"a": True, "b": 3, "c": 1.0e-13, "d": "x'y.nc", "e": False}
        )
        self.assertEqual(
            text.splitlines(),
            [
                "&config",
                "a = .true.",
                "b = 3",
                "c = 1.00000000000000003d-13",  # 1e-13, 18 significant places
                "d = 'x''y.nc'",
                "e = .false.",
                "/",
            ],
        )

    def test_rejects_other_types(self) -> None:
        with self.assertRaises(TypeError):
            simple.namelist("config", {"a": [1, 2]})

    def test_particle_in_simple_units(self) -> None:
        # SIMPLE takes the mass in proton masses and the energy in eV
        self.assertAlmostEqual(simple.mass_number(ALPHA.mass), 3.9725997, places=7)
        self.assertAlmostEqual(simple.energy_ev(ALPHA.energy) / 3.52e6, 1.0, places=12)


class Outputs(unittest.TestCase):
    def setUp(self) -> None:
        self.codes = np.array([0, 1, 1, 4, 102, 0, 3, 1])
        self.t_loss = np.array([TMAX, 1e-4, 2e-3, TMAX, np.nan, TMAX, -1.0, 5e-6])

    def read(self) -> simple.SimpleResult:
        with tempfile.TemporaryDirectory() as tmp:
            synthetic_outputs(Path(tmp), self.codes, self.t_loss)
            return simple.read_results(Path(tmp), len(self.codes))

    def test_fates(self) -> None:
        result = self.read()
        np.testing.assert_array_equal(result.lost(), self.codes == 1)
        # traced to the end or lost: not skipped, failed near the axis, unresolved
        np.testing.assert_array_equal(result.resolved(), np.isin(self.codes, (0, 1)))

    def test_final_states(self) -> None:
        result = self.read()
        speed = 1.3e7
        final = result.final_states(speed, TMAX, radius_is_rho=True)
        expected_t = np.where(self.codes == 1, self.t_loss, TMAX)
        np.testing.assert_array_equal(final[:, 0], expected_t)
        np.testing.assert_array_equal(final[:, 1], result.end[:, 0] ** 2)
        np.testing.assert_allclose(
            final[:, 4], result.end[:, 4] * result.end[:, 3] * speed
        )
        self.assertEqual(
            int(bc.lost_mask(final[:, 0], TMAX).sum()), int((self.codes == 1).sum())
        )

    def test_b_from_perpendicular_invariant(self) -> None:
        result = self.read()
        pitch = np.linspace(-0.9, 0.9, result.n)
        b = result.b_start_tesla(pitch)
        np.testing.assert_allclose(b * 1e4 * result.perp_inv, 1 - pitch**2)

    def test_rejects_files_of_other_markers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            synthetic_outputs(Path(tmp), self.codes, self.t_loss)
            with self.assertRaises(simple.SimpleOutputError):
                simple.read_results(Path(tmp), len(self.codes) + 1)

    def test_time_log(self) -> None:
        text = (
            "        3.37 real         1.06 user         0.18 sys\n"
            "           488620032  maximum resident set size\n"
            "            14008800  peak memory footprint\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "time.log"
            path.write_text(text)
            self.assertEqual(
                runner.read_time_log(path),
                {
                    "wall_s": 3.37,
                    "user_s": 1.06,
                    "max_rss_bytes": 488620032.0,
                    "peak_footprint_bytes": 14008800.0,
                },
            )
            path.write_text("no time here")
            with self.assertRaises(ValueError):
                runner.read_time_log(path)


class CoordinateConventions(unittest.TestCase):
    """The marker map (s, theta, zeta) -> (sqrt(s), theta, zeta) holds only if
    SIMPLE's chartmap and FIRM3D put a Boozer point at the same place, with
    the field pointing the same way. Checked on the Wistell-A file itself."""

    @classmethod
    def setUpClass(cls) -> None:
        from firm3d.field.boozermagneticfield import BoozerRadialInterpolant

        cls.bri = BoozerRadialInterpolant(
            str(BOOZMN), 3, enforce_vacuum=True, no_K=True, write_boozmn=False
        )
        with netcdf_file(BOOZMN, "r", mmap=False) as f:
            cls.boozmn = {k: np.array(v.data) for k, v in f.variables.items()}

    def points_on_surfaces(self) -> tuple[np.ndarray, np.ndarray]:
        """Random points on booz_xform's own surfaces, where FIRM3D's radial
        splines return the file's harmonics, and those surfaces' indices."""
        b = self.boozmn
        generator = rng(3)
        n = int(OUTSIDE["npoints"])
        k = generator.integers(0, len(b["jlist"]), n)
        s_half = (b["jlist"] - 1.5) / (int(b["ns_b"]) - 1)
        points = np.column_stack((s_half[k], generator.uniform(0, 2 * np.pi, (n, 2))))
        return points, k

    def test_chartmap_geometry_is_firm3d_geometry(self) -> None:
        # SIMPLE's converter: R, Z from rmnc_b, zmns_b, phi = zeta + sum(pmns_b)
        b = self.boozmn
        points, k = self.points_on_surfaces()
        angle = (
            b["ixm_b"][None, :] * points[:, 1:2] - b["ixn_b"][None, :] * points[:, 2:3]
        )
        r = np.sum(b["rmnc_b"][k] * np.cos(angle), axis=1)
        z = np.sum(b["zmns_b"][k] * np.sin(angle), axis=1)
        phi = points[:, 2] + np.sum(b["pmns_b"][k] * np.sin(angle), axis=1)
        self.bri.set_points(np.ascontiguousarray(points))
        phi_firm3d = points[:, 2] - self.bri.nu()[:, 0]
        atol = float(OUTSIDE["geometry_atol_m"])
        np.testing.assert_allclose(self.bri.R()[:, 0], r, rtol=0, atol=atol)
        np.testing.assert_allclose(self.bri.Z()[:, 0], z, rtol=0, atol=atol)
        np.testing.assert_allclose(phi_firm3d, phi, rtol=0, atol=atol / r.min())

    def test_firm3d_field_is_the_geometry_field(self) -> None:
        # sqrt(g) of (s, theta, zeta) times B^2 / G is psi0 only if FIRM3D's
        # flux sign matches the geometry: then FIRM3D traces the physical
        # field, which the chartmap also has (its torflux is psi0 too)
        bri = self.bri
        points = np.column_stack(
            (
                rng(4).uniform(0.05, 0.95, int(OUTSIDE["npoints"])),
                rng(5).uniform(0, 2 * np.pi, (int(OUTSIDE["npoints"]), 2)),
            )
        )
        bri.set_points(np.ascontiguousarray(points))
        r = bri.R()[:, 0]
        dphi = -np.column_stack(
            (bri.dnuds()[:, 0], bri.dnudtheta()[:, 0], bri.dnudzeta()[:, 0])
        )
        dphi[:, 2] += 1.0
        dr = np.column_stack(
            (bri.dRds()[:, 0], bri.dRdtheta()[:, 0], bri.dRdzeta()[:, 0])
        )
        dz = np.column_stack(
            (bri.dZds()[:, 0], bri.dZdtheta()[:, 0], bri.dZdzeta()[:, 0])
        )
        # rows: (dR, R dphi, dZ), a right-handed frame; columns: s, theta, zeta
        jacobian = np.linalg.det(np.stack((dr, r[:, None] * dphi, dz), axis=1))
        psi0 = jacobian * bri.modB()[:, 0] ** 2 / bri.G()[:, 0]
        torflux = -self.boozmn["phi_b"][-1] / (2 * np.pi)  # SIMPLE's converter
        self.assertEqual(np.sign(torflux), np.sign(bri.psi0))
        # the sign at every point; the size on the median, as the radial
        # splines' derivatives err by a few 1e-3 at some points
        self.assertTrue(np.all(np.sign(psi0) == np.sign(bri.psi0)))
        np.testing.assert_allclose(
            np.median(psi0), bri.psi0, rtol=float(OUTSIDE["jacobian_rtol"])
        )


class VmecInversion(unittest.TestCase):
    """Points placed by VMEC's own series are found again from (R, phi, Z)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.geometry = vmec.VmecGeometry(WOUT)

    def test_round_trip(self) -> None:
        generator = rng(6)
        n = int(OUTSIDE["npoints"])
        s = generator.uniform(1e-4, 1.0, n)
        theta = generator.uniform(0, 2 * np.pi, n)
        phi = generator.uniform(0, 2 * np.pi, n)
        r, z = self.geometry.rz(s, theta, phi)[:2]
        # guesses off by as much as Boozer angles are from VMEC's
        guess_s = np.clip(s * generator.uniform(0.8, 1.2, n), 0, 1)
        guess_theta = theta + generator.uniform(-0.5, 0.5, n)
        tol = float(OUTSIDE["inversion_tol_m"])
        found = self.geometry.invert(r, z, phi, guess_s, guess_theta, tol, 50)
        self.assertTrue(np.all(found.residual_m < tol))
        # a residual of tol_m is a radial error of about tol_m / (a / 2)
        np.testing.assert_allclose(
            found.s, s, rtol=0, atol=float(OUTSIDE["inversion_s_atol"])
        )
        dtheta = np.angle(np.exp(1j * (found.theta - theta)))
        far = s > 0.01  # near the axis theta is ill-defined by construction
        np.testing.assert_allclose(
            dtheta[far], 0, atol=float(OUTSIDE["inversion_theta_atol"])
        )

    def test_start_rows_keep_s(self) -> None:
        rows = simple.vmec_start_rows(
            np.array([0.25]), np.array([1.0]), np.array([2.0]), np.array([-3.0]), 6.0
        )
        np.testing.assert_array_equal(rows, [[0.25, 1.0, 2.0, 1.0, -0.5]])

    def test_points_outside_fail(self) -> None:
        r, z = self.geometry.rz(np.array([1.0]), np.array([0.0]), np.array([0.0]))[:2]
        with self.assertRaises(vmec.VmecError):
            self.geometry.invert(
                r * 1.1, z, np.array([0.0]), np.array([0.9]), np.array([0.0]), 1e-9, 50
            )


class AscotMarkersAndEnds(unittest.TestCase):
    def test_markers_in_ascot_units(self) -> None:
        speed = 1.3e7
        markers = ascot.gc_markers(
            np.array([10.0, 11.0]),
            np.array([0.0, np.pi / 2]),
            np.array([0.5, -0.5]),
            np.array([speed / 2, -speed]),
            speed,
            ALPHA.mass,
            ALPHA.charge,
            ALPHA.energy,
        )
        np.testing.assert_array_equal(markers["ids"], [1, 2])
        np.testing.assert_array_equal(markers["phi"], [0.0, 90.0])
        np.testing.assert_array_equal(markers["pitch"], [0.5, -1.0])
        np.testing.assert_array_equal(markers["charge"], [2, 2])
        # back to SI with ASCOT5's own constants, to float64 rounding
        np.testing.assert_allclose(
            markers["mass"] * ascot.ASCOT_AMU_KG, ALPHA.mass, rtol=1e-15
        )
        np.testing.assert_allclose(
            markers["energy"] * ascot.ASCOT_E_C, ALPHA.energy, rtol=1e-15
        )
        self.assertAlmostEqual(float(markers["mass"][0]), 4.0015062, places=6)

    def test_end_states_decoded_and_ordered(self) -> None:
        shift = ascot.A5PY_ENDCOND_SHIFT
        arrays = {
            # out of order, as a5py may return them
            "ids": np.array([3, 1, 2]),
            "endcond": np.array([ascot.ENDCOND_RHOMAX, ascot.ENDCOND_TLIM, 0]) << shift,
            "mileage": np.array([1e-4, 1e-2, 5e-6]),
            "rho": np.array([1.0, 0.5, 0.01]),
            "errormsg": np.array([0, 0, 7]),
        }
        end = ascot.read_end(arrays, 3)
        np.testing.assert_array_equal(end.lost(), [False, False, True])
        np.testing.assert_array_equal(end.resolved(), [True, False, True])
        final = end.final_states(1e-2)
        np.testing.assert_array_equal(final[:, 0], [1e-2, 1e-2, 1e-4])
        with self.assertRaises(ValueError):
            ascot.read_end(arrays, 4)


class StudyConfig(unittest.TestCase):
    def raw(self) -> dict[str, Any]:
        return bc.load_config(STUDY_CONFIG)

    def test_committed_config_parses(self) -> None:
        study = st.Study.from_config(self.raw())
        case = study.cases["wistell-a"]
        self.assertEqual(case.benchmark, "alpha-loss-wistell-a")
        self.assertEqual(case.simple_runs["symplectic-pilot"].nparticles, 100)
        self.assertEqual(case.simple_runs["symplectic"].nparticles, case.nparticles)

    def test_namelist_takes_the_case_from_the_benchmark(self) -> None:
        study = st.Study.from_config(self.raw())
        case = study.cases["wistell-a"]
        run = case.simple_runs["symplectic"]
        values = st.simple_namelist(study, case, run, ALPHA)
        self.assertEqual(values["ntestpart"], case.nparticles)
        self.assertEqual(values["trace_time"], case.tmax_s)
        self.assertEqual(values["n_e"], 2)
        self.assertEqual(values["field_input"], "wistell-a_50x48x96.nc")
        self.assertEqual(values["integmode"], 1)
        self.assertEqual(values["contr_pp"], -1.0e10)

    def test_wout_field_case(self) -> None:
        raw = self.raw()
        case = raw["cases"]["wistell-a"]
        case["simple_field"] = "wout"
        del case["chartmap"]
        case["vmec_inversion"] = {"tol_m": 1e-9, "max_iter": 50}
        # a benchmark of the study's own, by path: the coil wout as a loss case
        case["benchmark"] = "suite/upstream-boozer-collisional/config.yaml"
        study = st.Study.from_config(raw)
        parsed = study.cases["wistell-a"]
        run = parsed.simple_runs["symplectic"]
        self.assertIsNone(run.chartmap)
        values = st.simple_namelist(study, parsed, run, ALPHA)
        self.assertEqual(values["field_input"], "wout_aten_rescaled.nc")
        self.assertEqual(values["coord_input"], "wout_aten_rescaled.nc")
        self.assertIsNone(parsed.ascot)
        case["ascot"] = {
            "field": {"phimin": 0, "phimax": 90},
            "options": {"SIM_MODE": 2},
            "runs": {"pilot": {"nparticles": 100}, "full": {}},
        }
        ascot_case = st.Study.from_config(raw).cases["wistell-a"].ascot
        self.assertIsNotNone(ascot_case)
        if ascot_case is not None:
            self.assertEqual(ascot_case.runs, {"pilot": 100, "full": parsed.nparticles})
        # a wout field takes no chartmap grid, and needs the inversion; ASCOT5
        # runs need distinct names and the case's markers at most
        for edit in (
            lambda c: c["ascot"]["runs"].update(symplectic={}),
            lambda c: c["ascot"]["runs"].update(big={"nparticles": 10**9}),
            lambda c: c.update(chartmap={"nrho": 50, "ntheta": 48, "nzeta": 96}),
            lambda c: c.pop("vmec_inversion"),
            lambda c: c["simple_runs"]["symplectic"].update(
                chartmap={"nrho": 50, "ntheta": 48, "nzeta": 96}
            ),
            lambda c: c.update(simple_field="mgrid"),
        ):
            bad = copy.deepcopy(raw)
            edit(bad["cases"]["wistell-a"])
            with self.assertRaises(st.StudyConfigError):
                st.Study.from_config(bad)

    def test_rejects_derived_keys_unknown_keys_and_oversized_runs(self) -> None:
        for edit in (
            lambda c: c["cases"]["wistell-a"]["simple_runs"]["symplectic"][
                "namelist"
            ].update(ntestpart=7),
            lambda c: c["simple"]["namelist"].update(trace_time=1.0),
            lambda c: c["cases"]["wistell-a"].update(typo=1),
            lambda c: c["cases"]["wistell-a"]["simple_runs"]["symplectic"].update(
                nparticles=10**9
            ),
            lambda c: c["cases"]["wistell-a"]["comparisons"].append(
                {"a": "firm3d-cpu", "b": "nonesuch"}
            ),
        ):
            raw = self.raw()
            edit(raw)
            with self.assertRaises(st.StudyConfigError):
                st.Study.from_config(raw)


class Comparisons(unittest.TestCase):
    def traces(self) -> tuple[cmp.Trace, cmp.Trace]:
        a = final_states(N, TMAX, LOST_FRACTION, offset=10)
        a[: N // 4, 0] = np.where(
            bc.lost_mask(a[: N // 4, 0], TMAX), a[: N // 4, 0], TMAX
        )
        b = a.copy()
        b[0, 0] = TMAX  # lost in a only
        resolved = np.ones(N, dtype=bool)
        resolved[1] = False  # unresolved in b
        return (
            cmp.Trace("a", a, np.ones(N, dtype=bool)),
            cmp.Trace("b", b, resolved),
        )

    def test_pair_leaves_out_unresolved_markers(self) -> None:
        a, b = self.traces()
        # survivors end on float32(tmax), just below tmax: keep them out
        pair = cmp.compare_pair(a, b, TMAX, prompt_s=0.99 * TMAX)
        self.assertEqual(pair.n, N - 1)
        self.assertEqual(pair.n_excluded, 1)
        self.assertEqual(pair.check.only_a, 1)
        self.assertEqual(pair.check.only_b, 0)
        lost_both = int((a.lost(TMAX) & b.lost(TMAX)).sum())
        self.assertEqual(pair.check.n_both, lost_both)
        # every loss is before 0.9 tmax, so every lost marker is a prompt one
        self.assertEqual(len(pair.prompt), lost_both + 1)
        self.assertEqual(pair.prompt_agree, lost_both)

    def test_pair_of_different_sizes_uses_the_shared_markers(self) -> None:
        a, b = self.traces()
        short = cmp.Trace("short", b.final[: N // 2], b.resolved[: N // 2])
        self.assertEqual(cmp.compare_pair(a, short, TMAX, TMAX).n, N // 2 - 1)

    def test_summary_and_curve(self) -> None:
        a, _ = self.traces()
        s0 = np.linspace(0, 1, N)
        summary = cmp.summarise(a, s0, TMAX)
        self.assertEqual(summary.n_lost, int(a.lost(TMAX).sum()))
        self.assertTrue(summary.low <= summary.n_lost / N <= summary.high)
        times = np.geomspace(1e-6, TMAX, 50)
        frac, low, high = cmp.loss_curve(a, times, TMAX)
        self.assertTrue(np.all(np.diff(frac) >= 0))
        self.assertTrue(np.all((low <= frac) & (frac <= high)))
        self.assertAlmostEqual(frac[-1], summary.n_lost / N)

    def test_field_check_skips_missing_values(self) -> None:
        check = cmp.field_check(
            np.array([1.0, np.nan, 2.02]), np.array([1.0, 5.0, 2.0])
        )
        self.assertEqual(check["npoints"], 2)
        self.assertAlmostEqual(check["max_abs_rel"], 0.01)


class Plan(unittest.TestCase):
    def test_plan_lists_markers_then_each_run(self) -> None:
        study = st.Study.from_config(bc.load_config(STUDY_CONFIG))
        with tempfile.TemporaryDirectory() as tmp:
            lines = runner.plan(
                STUDY_CONFIG, study, Path(tmp) / "out", Path(tmp) / "work"
            )
        self.assertIn(" markers ", lines[0])
        n_runs = sum(len(c.simple_runs) for c in study.cases.values())
        self.assertEqual(sum(" collect " in line for line in lines), n_runs)
        n_cases = len(study.cases)
        self.assertEqual(sum(" markers " in line for line in lines), n_cases)
        self.assertEqual(sum("simple.x simple.in" in line for line in lines), n_runs)


class Report(unittest.TestCase):
    """The report on the committed config's wistell-a case, with synthetic
    markers and one synthetic SIMPLE run filed (the FIRM3D traces are the
    committed ones)."""

    def test_report_writes_tables_and_plots(self) -> None:
        study = st.Study.from_config(bc.load_config(STUDY_CONFIG))
        case = study.cases["wistell-a"]
        run = case.simple_runs["symplectic-pilot"]
        generator = rng(8)
        n = case.nparticles
        points = generator.uniform(0, 1, (n, 3))
        speed = case.benchmark_config().particle.velocity
        vpar = generator.uniform(-speed, speed, n)
        modb = generator.uniform(5.0, 7.0, n)
        pitch = vpar[: run.nparticles] / speed
        codes = np.zeros(run.nparticles, dtype=int)
        codes[:3] = simple.EXIT_LCFS
        codes[3] = simple.EXIT_CORE_FAILURE
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / case.name).mkdir()
            np.savez(
                out / case.name / runner.MARKERS,
                points=points,
                vpar=vpar,
                modB_exact=modb,
                modB_interp=modb,
            )
            path = runner.simple_result_path(out, case.name, run.name)
            np.savez(
                path.with_suffix(".npz"),
                exit_code=codes,
                t_loss=np.where(codes == simple.EXIT_LCFS, 1e-4, run.tmax_s),
                trap_par=np.zeros(run.nparticles),
                # SIMPLE's |B| 1e-4 above FIRM3D's at every start
                perp_inv=(1 - pitch**2) / (modb[: run.nparticles] * 1.0001e4),
                start_rho=np.sqrt(points[: run.nparticles, 0]),
                end=np.ones((run.nparticles, simple.END_COLUMNS)),
            )
            bc.write_json(path, {"time": {"wall_s": 12.0}})
            raw = bc.load_config(STUDY_CONFIG)
            raw["cases"] = {"wistell-a": raw["cases"]["wistell-a"]}
            config_path = out / "config.yaml"
            YAML().dump(raw, config_path)
            report.main([str(config_path), str(out)])
            text = (out / "summary.md").read_text()
            summary = bc.load_config(out / "summary.json")["wistell-a"]
            self.assertTrue((out / "plots" / "wistell-a_loss_fraction.png").is_file())
        self.assertIn("| symplectic-pilot | 100 | 1 | 3 ", text)
        self.assertIn("Not filed yet: rk45-pilot, symplectic, rk45.", text)
        # markdownlint: FIRM3D's traces have no wall time, yet no cell is
        # empty (MD060), and the empty flux table leaves no blank run (MD012)
        self.assertIn(f"| {report.NO_VALUE} |", text)
        self.assertNotIn("|  |", text)
        self.assertNotIn("\n\n\n", text)
        bands = summary["field_check"]["symplectic-pilot"]
        self.assertEqual(
            sum(b["vs_radial_interpolant"]["npoints"] for b in bands.values()),
            100 - int(np.sum(np.abs(pitch) > report.FIELD_CHECK_MAX_PITCH)),
        )
        check = bands["0.05-1"]["vs_radial_interpolant"]
        # 1.0001 - 1, up to float64 rounding of the synthetic J_perp
        self.assertAlmostEqual(check["max_abs_rel"], 1e-4, places=10)
        # of the configured comparisons, only these have both traces filed
        self.assertEqual(
            [c["b"] for c in summary["comparisons"]], ["firm3d-gpu", "symplectic-pilot"]
        )


if __name__ == "__main__":
    unittest.main()
