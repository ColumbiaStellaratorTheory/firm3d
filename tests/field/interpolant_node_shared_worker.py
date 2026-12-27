"""
The MPI half of test_interpolant_node_shared.py, run by it under mpiexec with
four ranks on one node: an interpolant built with a communicator keeps its
per-cell values once per rank, unless it is asked to share them. The ranks of
one memory domain then keep them once, in memory they share, and every rank
must evaluate and export exactly what a serial build does, also after another
rank has dropped its copy. The checks name each rank's domain themselves, so
that they do not depend on the machine's own. An AssertionError aborts the job
(python -m mpi4py), which the test sees as a non-zero exit; each rank prints
"ok" once all checks pass.
"""

import gc

import firm3dpp as sopp
import numpy as np
from mpi4py import MPI

from firm3d.field.boozermagneticfield import BoozerAnalytic, InterpolatedBoozerField

comm = MPI.COMM_WORLD
RANKS = 4
RULE = sopp.UniformInterpolationRule(3)
# uneven cell counts, so that a transposed index would show
RANGES = ((0.0, 1.0, 4), (0.0, 2.0, 5), (-1.0, 1.0, 6))
VALUE_SIZE = 2


def values(xs: list[float], ys: list[float], zs: list[float]) -> list[float]:
    """Two smooth functions of (x, y, z), interleaved per point."""
    x, y, z = np.asarray(xs), np.asarray(ys), np.asarray(zs)
    out = np.column_stack([np.sin(3 * x) * np.cos(y) + z**3, np.exp(x * y) - z])
    return list(out.reshape(-1))


def skip_corner(xs: list[float], ys: list[float], zs: list[float]) -> list[bool]:
    """Skip the mesh nodes with x > 0.6 and y > 1.1, so some cells go."""
    return list((np.asarray(xs) > 0.6) & (np.asarray(ys) > 1.1))


def new_interpolant(skip) -> sopp.RegularGridInterpolant3D:
    if skip is None:
        return sopp.RegularGridInterpolant3D(RULE, *RANGES, VALUE_SIZE, True)
    return sopp.RegularGridInterpolant3D(RULE, *RANGES, VALUE_SIZE, True, skip)


def build_serial(skip) -> sopp.RegularGridInterpolant3D:
    """The interpolant of values on RANGES, built by this rank alone."""
    interp = new_interpolant(skip)
    interp.interpolate_batch(values)
    return interp


def build_mpi(skip, *args: int) -> sopp.RegularGridInterpolant3D:
    """The same, built across comm; args are interpolate_batch's share and domain."""
    interp = new_interpolant(skip)
    interp.interpolate_batch(values, comm.py2f(), *args)
    return interp


def evaluate(interp: sopp.RegularGridInterpolant3D, points: np.ndarray) -> np.ndarray:
    out = np.zeros((len(points), VALUE_SIZE))
    interp.evaluate_batch(points, out)
    return out


def check(skip) -> None:
    """MPI builds vs serial: shared only as asked, bitwise the same values."""
    rng = np.random.default_rng(1)
    lo = [r[0] for r in RANGES]
    hi = [r[1] for r in RANGES]
    points = rng.uniform(lo, hi, (500, 3))
    serial = build_serial(skip)
    assert not serial.is_node_shared()
    expected = evaluate(serial, points)
    vals = serial.get_interpolant_data()["vals"]

    def same_as_serial(interp: sopp.RegularGridInterpolant3D) -> None:
        # the same doubles in other memory: equal to the last bit
        np.testing.assert_array_equal(evaluate(interp, points), expected)
        np.testing.assert_array_equal(interp.get_interpolant_data()["vals"], vals)

    # each case: interpolate_batch's share and domain, and whether this rank
    # then shares its values
    cases = [
        ((), False),  # a copy per rank unless asked
        ((False,), False),
        ((True, 0), True),  # one domain: all four ranks share
        ((True, comm.rank % 2), True),  # two domains of two ranks
        ((True, min(comm.rank, 1)), comm.rank > 0),  # rank 0 alone in its domain
        ((True, comm.rank), False),  # every rank alone
    ]
    for args, shares in cases:
        interp = build_mpi(skip, *args)
        assert interp.is_node_shared() == shares, (args, comm.rank)
        same_as_serial(interp)
    # in the domains the ranks are running in, which the machine decides
    same_as_serial(build_mpi(skip, True))

    # rank 0 created the memory; dropping its copy must neither need the
    # other ranks nor take theirs away
    shared = build_mpi(skip, True, 0)
    held = [shared] if comm.rank != 0 else []
    del shared
    gc.collect()
    comm.Barrier()
    for interp in held:
        np.testing.assert_array_equal(evaluate(interp, points), expected)


def check_field() -> None:
    """A Boozer field's share_memory reaches its interpolants: same values."""
    analytic = BoozerAnalytic(etabar=1.2, B0=1.0, N=0, G0=1.1, psi0=1.0, iota0=0.4)
    points = np.random.default_rng(2).uniform(0.1, 0.9, (50, 3))
    modB = []
    for share_memory in (False, True):
        field = InterpolatedBoozerField(
            analytic,
            1,
            ns_interp=4,
            ntheta_interp=4,
            nzeta_interp=4,
            comm=comm,
            share_memory=share_memory,
        )
        field.set_points(points)
        modB.append(field.modB().copy())
    assert np.isfinite(modB[0]).all()
    np.testing.assert_array_equal(modB[1], modB[0])


def main() -> None:
    assert comm.size == RANKS, f"run under mpiexec with {RANKS} ranks"
    on_one_node = comm.Split_type(MPI.COMM_TYPE_SHARED).size == comm.size
    assert on_one_node, "run the ranks on one node"
    check(None)
    check(skip_corner)
    check_field()
    print("ok", flush=True)


main()
