"""
The MPI half of test_interpolant_node_shared.py, run by it under mpiexec with
several ranks on one node: an interpolant built with a communicator keeps its
per-cell values once per node, in memory the node's ranks share, and must
evaluate and export exactly what a serial build does, also after another rank
has dropped its copy. An AssertionError aborts the job (python -m mpi4py),
which the test sees as a non-zero exit; each rank prints "ok" once all checks
pass.
"""

import gc

import firm3dpp as sopp
import numpy as np
from mpi4py import MPI

comm = MPI.COMM_WORLD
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


def build(skip, mpi: bool) -> sopp.RegularGridInterpolant3D:
    """The interpolant of values on RANGES, built serially or across comm."""
    if skip is None:
        interp = sopp.RegularGridInterpolant3D(RULE, *RANGES, VALUE_SIZE, True)
    else:
        interp = sopp.RegularGridInterpolant3D(RULE, *RANGES, VALUE_SIZE, True, skip)
    if mpi:
        interp.interpolate_batch(values, comm.py2f())
    else:
        interp.interpolate_batch(values)
    return interp


def evaluate(interp: sopp.RegularGridInterpolant3D, points: np.ndarray) -> np.ndarray:
    out = np.zeros((len(points), VALUE_SIZE))
    interp.evaluate_batch(points, out)
    return out


def check(skip) -> None:
    """MPI build vs serial: shared on the node, bitwise the same values."""
    rng = np.random.default_rng(1)
    lo = [r[0] for r in RANGES]
    hi = [r[1] for r in RANGES]
    points = rng.uniform(lo, hi, (500, 3))
    serial = build(skip, mpi=False)
    shared = build(skip, mpi=True)
    on_one_node = comm.Split_type(MPI.COMM_TYPE_SHARED).size == comm.size
    assert on_one_node, "run the ranks on one node"
    assert shared.is_node_shared()
    assert not serial.is_node_shared()
    expected = evaluate(serial, points)
    # the same doubles in other memory: equal to the last bit
    np.testing.assert_array_equal(evaluate(shared, points), expected)
    np.testing.assert_array_equal(
        shared.get_interpolant_data()["vals"], serial.get_interpolant_data()["vals"]
    )
    # rank 0 created the memory; dropping its copy must neither need the
    # other ranks nor take theirs away
    held = [shared] if comm.rank != 0 else []
    del shared
    gc.collect()
    comm.Barrier()
    for interp in held:
        np.testing.assert_array_equal(evaluate(interp, points), expected)


def main() -> None:
    assert comm.size > 1, "run under mpiexec with several ranks"
    check(None)
    check(skip_corner)
    print("ok", flush=True)


main()
