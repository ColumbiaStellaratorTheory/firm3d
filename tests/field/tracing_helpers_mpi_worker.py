"""
The MPI half of test_tracing_helpers.py's sampling tests, run by it under
mpiexec with two ranks: rank 0 alone evaluates the normalisation grid, unless
evaluating the field is collective, which must neither hang the other ranks
nor leave them without rank 0's error. An
AssertionError aborts the job (python -m mpi4py) and a hang runs into the
test's timeout; each rank prints "ok" once all checks pass.
"""

from pathlib import Path

from mpi4py import MPI

from firm3d.field.boozermagneticfield import (
    BoozerAnalytic,
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
)
from firm3d.field.tracing_helpers import initialize_position_profile

comm = MPI.COMM_WORLD
NPARTICLES = 10
BOOZMN = Path(__file__).parents[1] / "test_files/boozmn_LandremanPaul2021_QA_lowres.nc"


class UnpicklableError(Exception):
    """An error mpi4py cannot send to the other ranks: it carries a lambda."""


def sample(field, profile):
    """NPARTICLES positions drawn with profile, sampled on rank 0."""
    return initialize_position_profile(
        field,
        NPARTICLES,
        profile,
        ns_max=5,
        ntheta_max=5,
        nzeta_max=5,
        comm=comm,
        seed=0,
    )


def failing_profile(s):
    raise UnpicklableError(lambda: s)


analytic = BoozerAnalytic(etabar=1.2, B0=1.0, N=0, G0=1.1, psi0=1.0, iota0=0.4)

# A vacuum field interpolated across the ranks builds I, which it is not
# asked to initialise, on first use and on every rank at once.
field = InterpolatedBoozerField(
    analytic, 1, ns_interp=4, ntheta_interp=4, nzeta_interp=4, comm=comm
)
assert field.field_type == "vac", field.field_type
points = sample(field, lambda s: 1.0)
assert points is not None, "the sample was not broadcast"
assert points.shape == (NPARTICLES, 3), points.shape

# A radial interpolant built across the ranks evaluates several points
# collectively, each rank summing its share of the Fourier modes: every rank
# has to evaluate the normalisation grid with rank 0, or rank 0 waits for them.
radial = BoozerRadialInterpolant(
    str(BOOZMN), order=3, no_K=True, write_boozmn=False, comm=comm
)
points = sample(radial, lambda s: 1.0)
assert points.shape == (NPARTICLES, 3), points.shape

# Rank 0 raises its own error; the others, which cannot receive it, a
# RuntimeError naming it.
try:
    sample(analytic, failing_profile)
except (UnpicklableError, RuntimeError) as e:
    expected = UnpicklableError if comm.rank == 0 else RuntimeError
    assert type(e) is expected, repr(e)
    assert comm.rank == 0 or "UnpicklableError" in str(e), str(e)
else:
    raise AssertionError("an error in the profile was not raised")

print("ok", flush=True)
