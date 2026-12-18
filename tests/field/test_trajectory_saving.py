"""
Tests for the trajectory-saving loop shared by the CATAPULT GPU tracers,
driven by a stand-in for the kernel so they need no GPU: the loop's job is
bookkeeping between launches, and the stand-in follows the kernel's rule for
where a launch stops.
"""

import unittest

import numpy as np

from firm3d.catapult.tracing import _left_boozer, _save_trajectories

DT_SAVE = 1e-6
# 2000 save intervals: a loss-detection tolerance relative to the absolute
# time grows past a whole interval after about 1000 of them
TMAX = 2000 * DT_SAVE
# the stepped stand-in's step: incommensurate with DT_SAVE, so that loss steps
# fall across save times as well as inside intervals
STEP = 0.37 * DT_SAVE
# loss times of the stepped stand-in's particles, one per tenth of an interval
STEPPED_LOSSES = (np.arange(40) / 10 + 100.05) * DT_SAVE


def fake_chunk(
    inits: np.ndarray,
    parallel_speeds: np.ndarray,
    local_tmax: np.ndarray,
    dt: np.ndarray,
    mu: np.ndarray,
) -> np.ndarray:
    """
    Stand in for one kernel launch. Position column 0 carries the absolute
    time the particle has reached and column 1 its loss time. As the kernel
    does, a survivor stops at local_tmax and a lost particle stops at its loss
    (at once, without advancing, if it is launched again after it). Returns
    the (nparticles, 7) rows (t, x1, x2, x3, vpar, dt, mu).
    """
    start, loss = inits[:, 0], inits[:, 1]
    t = np.where(start + local_tmax > loss, np.maximum(loss - start, 0.0), local_tmax)
    positions = np.column_stack((start + t, loss, inits[:, 2]))
    return np.column_stack((t, positions, parallel_speeds, dt, mu))


def stepped_chunk(
    inits: np.ndarray,
    parallel_speeds: np.ndarray,
    local_tmax: np.ndarray,
    dt: np.ndarray,
    mu: np.ndarray,
) -> np.ndarray:
    """
    As fake_chunk, but in steps of STEP, as the kernel does: a launch stops
    on the first step boundary at or past local_tmax or the loss, whichever
    comes first, so the step that loses a particle can also end its chunk.
    A particle launched again after its loss is lost on its first step.
    """
    start, loss = inits[:, 0], inits[:, 1]
    steps_to_tmax = np.ceil(local_tmax / STEP)
    steps_to_loss = np.maximum(np.ceil((loss - start) / STEP), 1.0)
    t = np.where(local_tmax > 0, np.minimum(steps_to_tmax, steps_to_loss) * STEP, 0.0)
    positions = np.column_stack((start + t, loss, inits[:, 2]))
    return np.column_stack((t, positions, parallel_speeds, dt, mu))


def stepped_left(rows: np.ndarray) -> np.ndarray:
    """The stepped stand-in's loss test: the particle has reached its loss."""
    return rows[:, 1] >= rows[:, 2]


class SaveTrajectoriesTests(unittest.TestCase):
    def setUp(self) -> None:
        # lost early, lost mid-interval late in the trace, lost in the last
        # interval, and confined
        self.loss = np.array([300.5, 1500.5, 1999.5, np.inf]) * DT_SAVE
        n = self.loss.size
        inits = np.column_stack((np.zeros(n), self.loss, np.zeros(n)))
        self.trajectories = _save_trajectories(
            fake_chunk, inits, np.ones(n), TMAX, DT_SAVE, np.full(n, 1e-8), np.ones(n)
        )

    def test_a_lost_particle_stops_at_its_loss(self) -> None:
        for i, loss in enumerate(self.loss[:-1]):
            traj = self.trajectories[i]
            with self.subTest(loss=loss):
                # the loop sums each launch's time in float64: 2000 terms
                np.testing.assert_allclose(traj[-1, 0], loss, rtol=1e-12)
                self.assertEqual(len(traj), int(loss / DT_SAVE) + 1)

    def test_no_row_follows_a_loss(self) -> None:
        for i, loss in enumerate(self.loss[:-1]):
            traj = self.trajectories[i]
            with self.subTest(loss=loss):
                self.assertTrue(np.all(traj[:-1, 0] < loss))

    def test_a_confined_particle_reaches_tmax_once_per_interval(self) -> None:
        traj = self.trajectories[-1]
        self.assertEqual(len(traj), 2000)
        np.testing.assert_allclose(traj[-1, 0], TMAX, rtol=1e-12)


class LossOnTheLastStepOfAChunkTests(unittest.TestCase):
    def trace(self, left) -> list:
        n = STEPPED_LOSSES.size
        inits = np.column_stack((np.zeros(n), STEPPED_LOSSES, np.zeros(n)))
        return _save_trajectories(
            stepped_chunk,
            inits,
            np.ones(n),
            TMAX,
            DT_SAVE,
            np.full(n, 1e-8),
            np.ones(n),
            left,
        )

    def rows_after_loss(self, trajectories: list) -> list:
        """How many rows each trajectory has after the first at its loss."""
        return [
            len(traj) - 1 - int(np.argmax(traj[:, 0] >= loss))
            for traj, loss in zip(trajectories, STEPPED_LOSSES)
        ]

    def test_without_left_a_loss_on_a_chunk_end_gets_a_row_after_it(self) -> None:
        # the case left is for occurs among these particles
        self.assertGreater(max(self.rows_after_loss(self.trace(None))), 0)

    def test_with_left_no_row_follows_a_loss(self) -> None:
        trajectories = self.trace(stepped_left)
        self.assertEqual(self.rows_after_loss(trajectories), [0] * STEPPED_LOSSES.size)
        for traj, loss in zip(trajectories, STEPPED_LOSSES):
            self.assertGreaterEqual(traj[-1, 0], loss)


class LeftBoozerTests(unittest.TestCase):
    def test_left_is_s_at_least_one_in_the_rows_precision(self) -> None:
        # s = hypot(x1, x2) of the rows (t, x1, x2, x3, ...): inside, on the
        # boundary, and outside it, in float32 as the kernel's single precision
        rows = np.zeros((3, 7), dtype=np.float32)
        rows[:, 1] = [0.6, 0.6, 0.8]
        rows[:, 2] = [0.79, 0.8, 0.8]
        np.testing.assert_array_equal(_left_boozer(rows), [False, True, True])


if __name__ == "__main__":
    unittest.main()
