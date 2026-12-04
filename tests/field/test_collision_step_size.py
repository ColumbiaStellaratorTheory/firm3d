"""
A collisional trace's step size must keep adapting across its kicks.

solve_sde re-initializes the ODE solver after every collision kick (the kick
changes v_par and mu, so the solver's cached derivative is stale), at the step
size the solver reports through get_hnext. Until 2026-12-03 the boost solver
reported the step just taken, not the one it would take next, so a collisional
trace with ode_solver="boost" never grew its step from the first (a thousandth
of the largest) and took about 100x the steps of a dormand_prince one.
"""

import time
import unittest

import numpy as np

from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
)
from firm3d.field.collisions import (
    ThermalBackground,
    trace_particles_boozer_with_collisions,
)
from firm3d.field.tracing import MaxToroidalFluxStoppingCriterion
from firm3d.util.constants import (
    ALPHA_PARTICLE_CHARGE,
    ALPHA_PARTICLE_MASS,
    ELECTRON_MASS,
    ELEMENTARY_CHARGE,
    FUSION_ALPHA_PARTICLE_ENERGY,
    PROTON_MASS,
)

RES = 15  # interpolant resolution, as upstream's collision tests


class TestBoozerKicksKeepTheStepSize(unittest.TestCase):
    def test_boost_steps_as_dormand_prince_does(self):
        """
        The same collisional Boozer trace costs about the same with either
        solver: the step sizes adapt alike between kicks. Measured within
        1.5x of each other on an M4; a frozen step size costs ~100x.
        """
        bri = BoozerRadialInterpolant(
            "examples/inputs/boozmn_aten_rescaled_low_res.nc", 3, enforce_vacuum=True
        )
        field = InterpolatedBoozerField(
            bri, 3, ns_interp=RES, ntheta_interp=RES, nzeta_interp=RES
        )
        backgrounds = [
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
        rng = np.random.default_rng(0)
        stz = np.column_stack(
            [
                np.full(4, 0.3),
                rng.uniform(0, 2 * np.pi, 4),
                rng.uniform(0, 2 * np.pi, 4),
            ]
        )
        velocity = np.sqrt(2 * FUSION_ALPHA_PARTICLE_ENERGY / ALPHA_PARTICLE_MASS)
        vpar = rng.uniform(-0.9, 0.9, 4) * velocity

        def cpu_seconds(solver: str) -> float:
            t0 = time.process_time()
            trace_particles_boozer_with_collisions(
                field,
                stz.copy(),
                vpar.copy(),
                backgrounds,
                tmax=1e-3,
                mass=ALPHA_PARTICLE_MASS,
                charge=ALPHA_PARTICLE_CHARGE,
                Ekin=FUSION_ALPHA_PARTICLE_ENERGY,
                tol=1e-7,
                ode_solver=solver,
                stopping_criteria=[MaxToroidalFluxStoppingCriterion(1.0)],
            )
            return time.process_time() - t0

        boost, dp = cpu_seconds("boost"), cpu_seconds("dormand_prince")
        self.assertLess(
            boost, 5 * dp, f"boost {boost:.3f} s, dormand_prince {dp:.3f} s"
        )


if __name__ == "__main__":
    unittest.main()
