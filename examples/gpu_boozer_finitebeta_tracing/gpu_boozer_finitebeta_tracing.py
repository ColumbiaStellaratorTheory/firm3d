#!/usr/bin/env python

import numpy as np
import pandas as pd

from firm3d.catapult.field import CatapultBoozerField
from firm3d.catapult.tracing import trace_particles_boozer_gpu
from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
)
from firm3d.field.tracing_helpers import (
    initialize_position_profile,
    initialize_velocity_uniform,
)
from firm3d.util.constants import (
    ALPHA_PARTICLE_CHARGE,
    ALPHA_PARTICLE_MASS,
    FUSION_ALPHA_PARTICLE_ENERGY,
)
from firm3d.util.functions import (
    PRECISION_SUFFIX,
    gpu_example_precisions,
    in_github_actions,
    in_gpu_benchmark,
    sigmav,
)
import json
import time

# double then single precision by default, to compare them; on the Metal
# backend (Apple GPUs, no float64) run with --precision single
precisions = gpu_example_precisions(
    "Trace alphas in the ARIES-CS finite-beta field on the GPU.", compare=True
)

if in_gpu_benchmark:
    resolution, nparticles, tol, tmax = 15, 100000, 1e-6, 1e-2
elif in_github_actions:
    resolution, nparticles, tol, tmax = 5, 100, 1e-4, 1e-4
else:
    resolution, nparticles, tol, tmax = 15, 30000, 1e-6, 1e-4

### CREATE A FIELD FOR TRACING
boozmn_filename = "../inputs/boozmn_ariescs_low_res.nc"
start_bri = time.perf_counter()
bri = BoozerRadialInterpolant(boozmn_filename, 3, enforce_vacuum=False)
bri_time = time.perf_counter() - start_bri

start_ibf = time.perf_counter()
field = InterpolatedBoozerField(
    bri,
    3,
    ns_interp=resolution,
    ntheta_interp=resolution,
    nzeta_interp=resolution,
)
ibf_time = time.perf_counter() - start_ibf
# set seed for consistency
np.random.seed(8)

# Define fusion birth distribution
# Bader, A., et al. "Modeling of energetic particle transport in optimized
# stellarators." Nuclear Fusion 61.11 (2021): 116060.
nD = lambda s: 1 - s**5  # Normalized density
nT = nD
T = lambda s: 11.5 * (1 - s)  # Temperature in keV

# D-T cross-section
# Reactivity profile
reactivity = lambda s: nD(s) * nT(s) * sigmav(T(s))
stz_inits = initialize_position_profile(field, nparticles, reactivity, seed=1)

Ekin = FUSION_ALPHA_PARTICLE_ENERGY
mass = ALPHA_PARTICLE_MASS
charge = ALPHA_PARTICLE_CHARGE
# Isotropic pitch angle: v_par/v drawn uniformly in [-1, 1] at fixed birth energy
v0 = np.sqrt(2 * Ekin / mass)
vpar_inits = initialize_velocity_uniform(v0, nparticles, seed=1)

# The field is tabulated for the GPU once per precision, at the resolution and
# precision to trace in; the tracing calls then need neither.
fields, setup_times = {}, {}
for precision in precisions:
    start_setup = time.perf_counter()
    fields[precision] = CatapultBoozerField(
        bri, resolution, resolution, resolution, precision=precision
    )
    setup_times[precision] = time.perf_counter() - start_setup

# Trace in each precision; the inputs are cast to the field's precision. As for
# the CPU tracer, res_tys holds each particle's (t, s, theta, zeta, vpar) rows
# and res_hits its boundary crossing, so the same post-processing serves both.
results, trace_times = {}, {}
for precision in precisions:
    start_trace = time.perf_counter()
    results[precision] = trace_particles_boozer_gpu(
        fields[precision],
        stz_inits,
        vpar_inits,
        tmax=tmax,
        mass=mass,
        charge=charge,
        Ekin=Ekin,
        tol=tol,
        forget_exact_path=True,
    )
    trace_times[precision] = time.perf_counter() - start_trace

columns = {
    "s_start": stz_inits[:, 0],
    "t_start": stz_inits[:, 1],
    "z_start": stz_inits[:, 2],
    "vpar_start": vpar_inits,
}
loss_fractions = {}
for precision in precisions:
    sfx = PRECISION_SUFFIX[precision]
    res_tys, res_hits = results[precision]
    final = np.array([traj[-1] for traj in res_tys])
    columns.update(
        {
            f"last_time_{sfx}": final[:, 0],
            f"s_end_{sfx}": final[:, 1],
            f"t_end_{sfx}": final[:, 2],
            f"z_end_{sfx}": final[:, 3],
            f"vpar_end_{sfx}": final[:, 4],
        }
    )
    loss_fractions[sfx] = float(np.mean([len(hits) > 0 for hits in res_hits]))

pd.DataFrame(columns).to_csv("./particle_data.csv")

print(f"tmax= {tmax}")
print(f"Number of particles= {nparticles}")
for sfx in ("flt", "dbl"):
    if sfx in loss_fractions:
        print(f"{sfx.capitalize()}. Loss fraction: {loss_fractions[sfx]:.3f}")

### record for regression testing
# catapult_setup times the first field built: the double one, unless only
# single precision is traced
timing_result = {
    "nparticles": nparticles,
    "tolerance": tol,
    "resolution": resolution,
    **{f"loss_fraction_{sfx}": lf for sfx, lf in loss_fractions.items()},
    "tmax": tmax,
    "times": {
        "bri_setup": bri_time,
        "field_interpolation": ibf_time,
        "catapult_setup": setup_times[precisions[0]],
        **{f"tracing_{PRECISION_SUFFIX[p]}": t for p, t in trace_times.items()},
    },
}
with open("gpu_boozer_finitebeta_tracing_results.json", "w") as f:
    json.dump(timing_result, f, indent=2)
