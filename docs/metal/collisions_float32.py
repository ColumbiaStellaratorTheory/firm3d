"""Can the collision kick run in float32? The measurement behind collisions.md.

Ports the kick (coefficients, sub-stepping, Milstein step, boundaries) of
src/firm3dpp/collisions.h to vectorised numpy twice: in float64, checked
against firm3dpp.compute_collision_coefficients, and in float32 as the Metal
kernel would run it, with every SI constant combination precomputed in double
on the host and rounded once. Both are driven by the same Gaussian increments
through 10 ms of fixed orbit steps for alphas frozen at their birth flux
surfaces, in the backgrounds of upstream's
examples/gpu_boozer_collisional_tracing. Reports the coefficients' float32
errors, then the float32-minus-float64 drift of v and xi, with the kick's
increments added term by term and summed first, against the diffusion they
would have to stay well below.

Usage (from the repository root): .venv/bin/python docs/metal/collisions_float32.py
"""

import json
import sys
from dataclasses import dataclass

import firm3dpp
import numpy as np
from scipy.special import erf

from firm3d.field.collisions import ThermalBackground
from firm3d.util.constants import (
    ALPHA_PARTICLE_CHARGE,
    ALPHA_PARTICLE_MASS,
    ELECTRON_MASS,
    ELEMENTARY_CHARGE,
    FUSION_ALPHA_PARTICLE_ENERGY,
    PROTON_MASS,
)

# The workload: upstream's example, and the orbit step its Perlmutter run
# ends on (median dt_end of gpu_boozer_collisional_tracing_particle_data.csv).
N_REF = 1e20  # electron density on axis [m^-3]
T_AXIS_EV = 11.5e3  # temperature on axis [eV]
TMAX = 1e-2  # tracing time [s]
ORBIT_STEP = 5e-7  # fixed orbit step the kick is applied over [s]
NPARTICLES = 10_000
SEED = 0
S_MAX = 0.95  # birth surfaces sampled uniformly in [0, S_MAX], dimensionless

# collisions.h
EPS0 = 8.8541878188e-12  # [F/m]
HBAR = 1.054571817e-34  # [J s]
EV = 1.602176634e-19  # [J/eV]
CUTOFF = 0.1  # reflecting speed boundary / sqrt(T_min / m_a)
SUBSTEP_SAFETY = 0.05
MAX_SUBSTEPS = 10_000

M_A, Q_A = ALPHA_PARTICLE_MASS, ALPHA_PARTICLE_CHARGE
V0 = np.sqrt(2 * FUSION_ALPHA_PARTICLE_ENERGY / M_A)


def n_e(s: np.ndarray) -> np.ndarray:
    return N_REF * (1 - s**5)


def t_ev(s: np.ndarray) -> np.ndarray:
    return T_AXIS_EV * (1 - s)


SPECIES = [  # (density fraction of n_e, mass [kg], charge [C])
    (0.5, 2 * PROTON_MASS, ELEMENTARY_CHARGE),
    (0.5, 3 * PROTON_MASS, ELEMENTARY_CHARGE),
    (1.0, ELECTRON_MASS, -ELEMENTARY_CHARGE),
]


@dataclass
class Coefficients:
    D_par: np.ndarray  # [m^2/s^3]
    dD_par_dv: np.ndarray  # [m/s^2]  # noqa: N815 (collisions.h names)
    nu_D: np.ndarray  # [1/s]  # noqa: N815
    K: np.ndarray  # [m/s^2]
    v_cutoff: np.ndarray  # [m/s]


def coefficients(v: np.ndarray, s: np.ndarray, dtype: type) -> Coefficients:
    """compute_collision_coefficients_core, in dtype throughout.

    Profiles are evaluated analytically here; the kernel will interpolate
    them on a grid as the CPU tracer does, which both precisions share.
    """
    f = np.dtype(dtype).type
    v, s = v.astype(dtype), s.astype(dtype)
    T_J = (t_ev(s.astype(np.float64)) * EV).astype(dtype)
    ne = n_e(s.astype(np.float64)).astype(dtype)
    inv_lD_sq = np.zeros_like(v)
    for frac, _, q_b in SPECIES:
        # host constant q_b^2 / eps0 (q_b^2 alone is near float32's normal floor)
        inv_lD_sq += f(frac) * ne * f(q_b * q_b / EPS0) / T_J
    lambda_D = np.where(inv_lD_sq > 0, 1 / np.sqrt(inv_lD_sq), f(0))
    T_min = T_J  # every species shares T(s)
    v_cutoff = f(CUTOFF) * np.sqrt(T_min / f(M_A))

    D_par = np.zeros_like(v)
    dD_par_dv = np.zeros_like(v)
    nu_D = np.zeros_like(v)
    K = np.zeros_like(v)
    for frac, m_b, q_b in SPECIES:
        m_r = M_A * m_b / (M_A + m_b)
        v_th = np.sqrt(f(2 / m_b) * T_J)
        x = v / v_th
        # Coulomb log; host constants |q_a q_b| / (4 pi eps0 m_r), hbar / (2 m_r)
        v_eff_sq = v * v + v_th * v_th
        bcl = f(abs(Q_A * q_b) / (4 * np.pi * EPS0 * m_r)) / v_eff_sq
        bqm = f(HBAR / (2 * m_r)) / np.sqrt(v_eff_sq)
        lnL = np.log(lambda_D / np.maximum(bcl, bqm))
        erf_x = erf(x.astype(np.float64)).astype(dtype)  # the kernel's erf: ~1e-7
        two_exp = f(2 / np.sqrt(np.pi)) * np.exp(-x * x)
        G = (erf_x - x * two_exp) / (f(2) * x * x)
        Gp = two_exp - f(2) * G / x
        # host constant q_a^2 q_b^2 / (4 pi eps0^2 m_a^2): q^4 underflows float32
        gamma = (
            f(frac) * ne * lnL * f((Q_A * q_b) ** 2 / (4 * np.pi * EPS0**2 * M_A**2))
        )
        D_b = gamma * G / v
        D_par += D_b
        dD_b = gamma * (Gp / v_th - G / v) / v
        dD_par_dv += dD_b
        nu_D += gamma * (erf_x - G) / (v * v * v)
        K += -gamma * G * f(M_A) / T_J + dD_b + f(2) * D_b / v
    return Coefficients(D_par, dD_par_dv, nu_D, K, v_cutoff)


def substeps(v: np.ndarray, c: Coefficients, h: float) -> np.ndarray:
    """collision_substeps, in float64 (an integer decision; see collisions.md)."""
    v = v.astype(np.float64)
    drift = np.maximum(
        c.nu_D.astype(np.float64) * h, np.abs(c.K.astype(np.float64)) * h / v
    )
    spread = np.sqrt(2 * c.D_par.astype(np.float64) * h) / v
    n = np.maximum(drift / SUBSTEP_SAFETY, (spread / SUBSTEP_SAFETY) ** 2)
    return np.ceil(np.clip(n, 1, MAX_SUBSTEPS)).astype(int)


def milstein(v, xi, c: Coefficients, h, z_v, z_xi, dtype, increment_first=True):
    """milstein_collision_step with dW = z sqrt(h), in dtype.

    increment_first sums each increment before adding it to the state. Added
    term by term, as collisions.h writes it, the drag K h (about -16 m/s, nearly
    constant per particle) meets a float32 v that always lies on its 1 m/s
    grid, so it is rounded the same way every step: a drift that grows
    linearly, with a sign of its own per particle.
    """
    f = np.dtype(dtype).type
    h = f(h)
    dW_v, dW_xi = z_v.astype(dtype) * np.sqrt(h), z_xi.astype(dtype) * np.sqrt(h)
    g_v = np.sqrt(f(2) * c.D_par)
    g_xi = np.sqrt(c.nu_D * (f(1) - xi) * (f(1) + xi))
    if increment_first:
        v_new = v + (c.K * h + g_v * dW_v + f(0.5) * c.dD_par_dv * (dW_v * dW_v - h))
        xi_new = xi + (
            -xi * c.nu_D * h + g_xi * dW_xi - f(0.5) * xi * c.nu_D * (dW_xi * dW_xi - h)
        )
    else:
        v_new = v + c.K * h + g_v * dW_v + f(0.5) * c.dD_par_dv * (dW_v * dW_v - h)
        xi_new = (
            xi
            - xi * c.nu_D * h
            + g_xi * dW_xi
            - f(0.5) * xi * c.nu_D * (dW_xi * dW_xi - h)
        )
    v_new = np.where(v_new < c.v_cutoff, f(2) * c.v_cutoff - v_new, v_new)
    xi_new = np.where(xi_new > 1, f(2) - xi_new, xi_new)
    xi_new = np.where(xi_new < -1, f(-2) - xi_new, xi_new)
    return v_new, np.clip(xi_new, f(-1), f(1))


def check_float64_port(rng: np.random.Generator) -> float:
    """Largest relative difference of the float64 port from the C++."""
    bgs = [
        ThermalBackground(
            n_profile=lambda s, fr=fr: fr * n_e(s),
            T_profile=t_ev,
            mass=m_b,
            charge=q_b,
            n_grid_points=4096,
        )._to_cpp()
        for fr, m_b, q_b in SPECIES
    ]
    v = rng.uniform(0.05 * V0, 1.2 * V0, 200)
    s = rng.uniform(0, S_MAX, 200)
    ours = coefficients(v, s, np.float64)
    worst = 0.0
    for i in range(v.size):
        ref = firm3dpp.compute_collision_coefficients(v[i], s[i], M_A, Q_A, bgs)
        for name in ("D_par", "dD_par_dv", "nu_D", "K"):
            a, b = getattr(ours, name)[i], getattr(ref, name)
            worst = max(worst, abs(a - b) / max(abs(b), 1e-300))
    return worst  # the C++ interpolates profiles linearly on its grid


def coefficient_errors(rng: np.random.Generator) -> dict[str, float]:
    v = rng.uniform(0.05 * V0, 1.2 * V0, 100_000)
    s = rng.uniform(0, S_MAX, 100_000)
    c64, c32 = coefficients(v, s, np.float64), coefficients(v, s, np.float32)
    out = {}
    for name in ("D_par", "dD_par_dv", "nu_D", "K", "v_cutoff"):
        a, b = getattr(c32, name).astype(np.float64), getattr(c64, name)
        rel = np.abs(a - b) / np.abs(b)
        out[name] = {"median": float(np.median(rel)), "max": float(rel.max())}
    return out


def kick_ensembles(rng: np.random.Generator) -> dict:
    """10 ms of kicks: float64, and float32 summed term by term and increment first."""
    s = rng.uniform(0, S_MAX, NPARTICLES)
    xi0 = rng.uniform(-1, 1, NPARTICLES)
    f32 = (np.full(NPARTICLES, V0, np.float32), xi0.astype(np.float32))
    state = {"float64": (np.full(NPARTICLES, V0), xi0.copy()), "term by term": f32}
    state["increment first"] = f32
    n_steps = round(TMAX / ORBIT_STEP)
    max_sub = 1
    for _ in range(n_steps):
        z = rng.standard_normal((2, NPARTICLES))
        c64 = coefficients(state["float64"][0], s, np.float64)
        n_sub = substeps(state["float64"][0], c64, ORBIT_STEP)
        max_sub = max(max_sub, int(n_sub.max()))
        if max_sub > 1:
            raise NotImplementedError("sub-stepping regime: extend the driver")
        v, xi = state["float64"]
        state["float64"] = milstein(v, xi, c64, ORBIT_STEP, z[0], z[1], np.float64)
        for key in ("term by term", "increment first"):
            v, xi = state[key]
            c = coefficients(v, s, np.float32)
            state[key] = milstein(
                v, xi, c, ORBIT_STEP, z[0], z[1], np.float32, key == "increment first"
            )
    v64, xi64 = state["float64"]
    # the diffusion proper: spread of v about its mean on each birth surface
    bins = np.minimum((s / S_MAX * 19).astype(int), 18)
    v_mean = np.bincount(bins, v64) / np.bincount(bins)
    out = {
        "steps": n_steps,
        "max_substeps": max_sub,
        "slowing <v64>/v0 - 1": float(v64.mean() / V0 - 1),
        "spread std(v64)/v0, all surfaces": float(v64.std() / V0),
        "diffusion std(v64 - surface mean)/v0": float((v64 - v_mean[bins]).std() / V0),
        "std(xi64)": float(xi64.std()),
    }
    for key in ("term by term", "increment first"):
        v32, xi32 = (a.astype(np.float64) for a in state[key])
        dv, dxi = (v32 - v64) / V0, xi32 - xi64
        out[f"float32, {key}"] = {
            "bias <v32 - v64>/v0": float(dv.mean()),
            "rms (v32 - v64)/v0": float(np.sqrt(np.mean(dv**2))),
            "max |v32 - v64|/v0": float(np.abs(dv).max()),
            "bias <xi32 - xi64>": float(dxi.mean()),
            "rms (xi32 - xi64)": float(np.sqrt(np.mean(dxi**2))),
        }
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    report = {
        "float64 port vs C++, max relative difference": check_float64_port(rng),
        "float32 coefficient relative error": coefficient_errors(rng),
        "10 ms of kicks, float32 vs float64": kick_ensembles(rng),
    }
    json.dump(report, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
