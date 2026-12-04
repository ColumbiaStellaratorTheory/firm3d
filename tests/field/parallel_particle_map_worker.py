"""
The MPI half of test_parallel_particle_map.py, run by it under mpiexec with
several ranks: checks parallel_particle_map's hand-out, ordering and failure
handling, and that tracers using it return, on every rank, exactly what they
return serially. An AssertionError aborts the job (python -m mpi4py), which
the test sees as a non-zero exit; each rank prints "ok" once all checks pass.
"""

import time

import numpy as np
from mpi4py import MPI

from firm3d._core.util import _node_block, parallel_particle_map
from firm3d.field.boozermagneticfield import BoozerAnalytic
from firm3d.field.collisions import (
    ThermalBackground,
    trace_particles_boozer_with_collisions,
)
from firm3d.field.tracing import trace_particles_boozer
from firm3d.util.constants import (
    ALPHA_PARTICLE_MASS,
    ELEMENTARY_CHARGE,
    FUSION_ALPHA_PARTICLE_ENERGY,
    PROTON_MASS,
)

comm = MPI.COMM_WORLD
N = 23  # not a multiple of the ranks


def check_hand_out() -> None:
    """Results land in index order on every rank, and every rank works."""

    def trace_one(i: int) -> tuple[int, int]:
        time.sleep(0.002 * (i % 4))  # uneven costs
        return i, comm.rank

    results = parallel_particle_map(comm, N, trace_one, "test")
    assert [i for i, _ in results] == list(range(N)), results
    assert comm.allgather(results) == [results] * comm.size
    assert {rank for _, rank in results} == set(range(comm.size)), results


def check_failure() -> None:
    """A failed particle raises on every rank: its own exception where it
    failed, a RuntimeError naming it on the others."""

    def trace_one(i: int) -> int:
        if i == 5:
            raise ValueError("bad particle")
        return i

    try:
        parallel_particle_map(comm, N, trace_one, "test")
    except ValueError as exc:
        assert str(exc) == "bad particle", exc
        failed_here = True
    except RuntimeError as exc:
        assert "particle 5: ValueError: bad particle" in str(exc), exc
        failed_here = False
    else:
        raise AssertionError("no failure raised")
    assert sum(comm.allgather(failed_here)) == 1


def check_node_blocks() -> None:
    """Nodes take contiguous blocks, in node order, in proportion to ranks."""
    node = comm.Split(comm.rank // 2, key=comm.rank)  # nodes of two ranks
    block = _node_block(comm, node, N)
    sizes = [min(2, comm.size - 2 * k) for k in range((comm.size + 1) // 2)]
    starts = np.cumsum([0, *sizes])
    expected = (
        starts[comm.rank // 2] * N // comm.size,
        starts[comm.rank // 2 + 1] * N // comm.size,
    )
    assert block == expected, (block, expected)
    node.Free()


def check_tracers_match_serial() -> None:
    """Each particle's trace is the serial one, bit for bit."""
    field = BoozerAnalytic(0.25, 5.3, 0, 32.86, 10.6, 1.0, Bbar=5.3)
    rng = np.random.default_rng(1)
    stz = np.column_stack(
        [
            np.full(N, 0.3),
            rng.uniform(0, 2 * np.pi, N),
            rng.uniform(0, 2 * np.pi, N),
        ]
    )
    v = np.sqrt(2 * FUSION_ALPHA_PARTICLE_ENERGY / ALPHA_PARTICLE_MASS)
    vpar = rng.uniform(-0.9, 0.9, N) * v
    background = ThermalBackground(
        n_profile=lambda s: 1e23,
        T_profile=lambda s: 1e3,
        mass=2 * PROTON_MASS,
        charge=ELEMENTARY_CHARGE,
    )
    traces = {
        "collisionless": lambda c: trace_particles_boozer(
            field, stz.copy(), vpar.copy(), tmax=1e-6, dt_save=1e-7, comm=c
        ),
        "collisional": lambda c: trace_particles_boozer_with_collisions(
            field, stz.copy(), vpar.copy(), [background], tmax=1e-6, comm=c
        ),
    }
    for name, trace in traces.items():
        parallel, serial = trace(comm), trace(None)
        for got, want in zip(parallel, serial):
            assert len(got) == N, name
            for g, w in zip(got, want):
                assert np.array_equal(g, w, equal_nan=True), name


check_hand_out()
check_failure()
check_node_blocks()
check_tracers_match_serial()
print("ok", flush=True)
