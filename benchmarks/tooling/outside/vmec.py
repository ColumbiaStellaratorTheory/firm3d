"""A VMEC equilibrium's geometry, to place markers in VMEC coordinates.

An outside code that reads a VMEC ``wout`` file starts its markers in
VMEC's (s, theta_V, phi) or in cylindrical (R, phi, Z). FIRM3D's markers
are in Boozer (s, theta_B, zeta_B); its radial interpolant gives their
(R, phi = zeta - nu, Z). This module finds the VMEC (s, theta_V) of a
point (R, phi, Z), by Newton's method on VMEC's own Fourier series of R
and Z, so that both codes start each marker at the same physical point.

Only stellarator-symmetric files (lasym false) are read. VMEC's toroidal
angle is the cylindrical one; its harmonics are cos(m theta - n phi) with
n including the field periods (``xn``).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.io import netcdf_file


class VmecError(ValueError):
    """The file is not one this module reads, or a point has no VMEC image."""


@dataclass(frozen=True)
class Inversion:
    """VMEC coordinates of points, and how well they reproduce them."""

    s: np.ndarray  # (n,) float64 normalised toroidal flux
    theta: np.ndarray  # (n,) float64 VMEC poloidal angle in [0, 2 pi) [rad]
    residual_m: np.ndarray  # (n,) float64 distance of VMEC's (R, Z) from the target [m]


class VmecGeometry:
    """R(s, theta, phi) and Z(s, theta, phi) of a ``wout`` file.

    The harmonics, given on VMEC's full radial grid s_j = j / (ns - 1), are
    cubic splines in rho = sqrt(s), in which an m >= 1 harmonic is smooth at
    the axis (it goes as rho^m), unlike in s.
    """

    def __init__(self, path: Path) -> None:
        """Read a ``wout`` file.

        Raises
        ------
        VmecError
            If the file is stellarator-asymmetric.
        """
        with netcdf_file(path, "r", mmap=False) as f:
            v = f.variables
            if int(v["lasym__logical__"].data):
                raise VmecError(f"{path}: asymmetric equilibria are not supported")
            self.nfp = int(v["nfp"].data)
            self.xm = np.array(v["xm"].data, dtype=np.float64)
            self.xn = np.array(v["xn"].data, dtype=np.float64)
            rmnc = np.array(v["rmnc"].data, dtype=np.float64)
            zmns = np.array(v["zmns"].data, dtype=np.float64)
        rho = np.sqrt(np.linspace(0.0, 1.0, rmnc.shape[0]))
        self._rmnc = CubicSpline(rho, rmnc, axis=0)
        self._zmns = CubicSpline(rho, zmns, axis=0)

    def rz(
        self, s: np.ndarray, theta: np.ndarray, phi: np.ndarray
    ) -> tuple[np.ndarray, ...]:
        """R, Z and their rho and theta derivatives at points.

        Parameters
        ----------
        s, theta, phi : np.ndarray
            (n,) float64 VMEC coordinates, angles [rad].

        Returns
        -------
        tuple[np.ndarray, ...]
            (n,) float64 R, Z [m], dR/drho, dZ/drho [m], dR/dtheta,
            dZ/dtheta [m/rad].
        """
        rho = np.sqrt(np.asarray(s, dtype=np.float64))
        angle = (
            self.xm[None, :] * np.asarray(theta)[:, None]
            - self.xn[None, :] * np.asarray(phi)[:, None]
        )
        cos, sin = np.cos(angle), np.sin(angle)
        rmn, zmn = self._rmnc(rho), self._zmns(rho)
        drmn, dzmn = self._rmnc(rho, 1), self._zmns(rho, 1)
        return (
            np.sum(rmn * cos, axis=1),
            np.sum(zmn * sin, axis=1),
            np.sum(drmn * cos, axis=1),
            np.sum(dzmn * sin, axis=1),
            -np.sum(rmn * self.xm * sin, axis=1),
            np.sum(zmn * self.xm * cos, axis=1),
        )

    def invert(
        self,
        r: np.ndarray,
        z: np.ndarray,
        phi: np.ndarray,
        s_guess: np.ndarray,
        theta_guess: np.ndarray,
        tol_m: float,
        max_iter: int,
    ) -> Inversion:
        """VMEC (s, theta) of points (R, phi, Z), by Newton's method in (rho, theta).

        Parameters
        ----------
        r, z, phi : np.ndarray
            (n,) float64 cylindrical points: R, Z [m], phi [rad].
        s_guess, theta_guess : np.ndarray
            (n,) float64 starting guesses: the Boozer s and theta_B are close.
        tol_m : float
            Distance at which a point counts as found [m].
        max_iter : int
            Newton iterations at most.

        Raises
        ------
        VmecError
            If a point is not found within max_iter iterations, or lies
            outside the last closed flux surface.
        """
        rho = np.sqrt(np.clip(np.asarray(s_guess, dtype=np.float64), 0.0, 1.0))
        theta = np.asarray(theta_guess, dtype=np.float64).copy()
        residual = np.full(rho.shape, np.inf)
        for _ in range(max_iter + 1):
            rv, zv, r_rho, z_rho, r_th, z_th = self.rz(rho**2, theta, phi)
            dr, dz = r - rv, z - zv
            residual = np.hypot(dr, dz)
            if np.all(residual < tol_m):
                break
            det = r_rho * z_th - r_th * z_rho
            step_rho = (dr * z_th - dz * r_th) / det
            step_th = (r_rho * dz - z_rho * dr) / det
            # rho < 0 is the opposite ray through the axis: fold it back
            rho = rho + step_rho
            theta = np.where(rho < 0.0, theta + step_th + np.pi, theta + step_th)
            rho = np.abs(rho)
        if not np.all(residual < tol_m):
            raise VmecError(
                f"{int(np.sum(residual >= tol_m))} points not found "
                f"in {max_iter} iterations"
            )
        if np.any(rho > 1.0):
            raise VmecError(
                f"{int(np.sum(rho > 1.0))} points outside the last closed surface"
            )
        return Inversion(rho**2, np.mod(theta, 2.0 * np.pi), residual)
