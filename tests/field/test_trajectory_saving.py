"""
Tests for the trajectory-saving loop shared by the CATAPULT GPU tracers,
driven by a stand-in for the kernel so they need no GPU: the loop's job is
bookkeeping between launches, and the stand-in follows the kernel's rule for
where a launch stops.
"""

import unittest

import numpy as np

from firm3d.catapult.tracing import _save_trajectories

DT_SAVE = 1e-6
# 2000 save intervals: a loss-detection tolerance relative to the absolute
# time grows past a whole interval after about 1000 of them
TMAX = 2000 * DT_SAVE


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


if __name__ == "__main__":
    unittest.main()
