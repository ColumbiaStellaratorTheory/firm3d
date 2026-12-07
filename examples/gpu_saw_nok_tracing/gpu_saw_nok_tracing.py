import numpy as np

from firm3d.catapult.field import CatapultPerturbedBoozerField
from firm3d.catapult.tracing import trace_particles_boozer_perturbed_gpu
from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    InterpolatedBoozerField,
    ShearAlfvenWavesSuperposition,
)
from firm3d.field.tracing_helpers import initialize_position_profile

# for SAW wave
from firm3d.saw.ae3d import AE3DEigenvector
from firm3d.util.constants import ALPHA_PARTICLE_CHARGE as CHARGE
from firm3d.util.constants import ALPHA_PARTICLE_MASS as MASS
from firm3d.util.constants import FUSION_ALPHA_PARTICLE_ENERGY as ENERGY
from firm3d.util.functions import (
    PRECISION_SUFFIX,
    gpu_example_precisions,
    in_github_actions,
    in_gpu_benchmark,
    sigmav,
)

import pandas as pd
import json
import time

# double then single precision by default, to compare them; on the Metal
# backend (Apple GPUs, no float64) run with --precision single
precisions = gpu_example_precisions(
    "Trace alphas in the ARIES-CS no-K field under shear Alfven waves on the GPU.",
    compare=True,
)

np.random.seed(1800)

### tracing parameters
if in_gpu_benchmark:
    nparticles, tmax, tol, n_metagrid_pts = 100000, 1e-2, 1e-6, 15
elif in_github_actions:
    nparticles, tmax, tol, n_metagrid_pts = 100, 1e-4, 1e-4, 5
else:
    nparticles, tmax, tol, n_metagrid_pts = 100000, 1e-4, 1e-6, 15

### CREATE A FIELD FOR TRACING
boozmn_filename = "../inputs/boozmn_ariescs_low_res.nc"

start_bri = time.perf_counter()
bri = BoozerRadialInterpolant(boozmn_filename, 3, no_K=True)
bri_time = time.perf_counter() - start_bri

nfp = bri.nfp
degree = 3
srange = (0, 1, n_metagrid_pts)
thetarange = (0, np.pi, n_metagrid_pts)
zetarange = (0, 2 * np.pi / nfp, n_metagrid_pts)

start_ibf = time.perf_counter()
field = InterpolatedBoozerField(
    bri,
    degree,
    ns_interp=n_metagrid_pts,
    ntheta_interp=n_metagrid_pts,
    nzeta_interp=n_metagrid_pts,
)
ibf_time = time.perf_counter() - start_ibf

### SET UP A PERTURBED B FIELD
saw_filename = "../tracing_with_AE/ae.npy"

# generate saw object
saw = ShearAlfvenWavesSuperposition.from_ae3d(
    eigenvector=AE3DEigenvector.load_from_numpy(
        filename=saw_filename,
    ),
    B0=field,
    max_dB_normal_by_B0=5e-3,
    minor_radius_meters=1.7,
)


# Define fusion birth distribution
# Bader, A., et al. "Modeling of energetic particle transport in optimized
# stellarators." Nuclear Fusion 61.11 (2021): 116060.
nD = lambda s: 1 - s**5  # Normalized density
nT = nD
T = lambda s: 11.5 * (1 - s)  # Temperature in keV

# Reactivity profile
reactivity = lambda s: nD(s) * nT(s) * sigmav(T(s))

stz_inits = initialize_position_profile(field, nparticles, reactivity)

# tabulate the perturbed field for the GPU once per precision
fields, setup_times = {}, {}
for precision in precisions:
    start_setup = time.perf_counter()
    fields[precision] = CatapultPerturbedBoozerField(
        saw, n_metagrid_pts, n_metagrid_pts, n_metagrid_pts, precision=precision
    )
    setup_times[precision] = time.perf_counter() - start_setup
print(f"number of harmonics: {fields[precisions[0]].saw_nharmonics}")

VELOCITY = np.sqrt(2 * ENERGY / MASS)
vpar_init = np.random.uniform(-VELOCITY, VELOCITY, (nparticles,))

# The waves do work on the particles, so, as for trace_particles_boozer_perturbed,
# the magnetic moment is given per particle rather than the energy.
field.set_points(stz_inits)
mu_init = (VELOCITY**2 - vpar_init**2) / (2 * field.modB()[:, 0])

results, trace_times = {}, {}
for precision in precisions:
    start_trace = time.perf_counter()
    results[precision] = trace_particles_boozer_perturbed_gpu(
        fields[precision],
        stz_inits,
        vpar_init,
        mu_init,
        tmax=tmax,
        mass=MASS,
        charge=CHARGE,
        Ekin=ENERGY,
        tol=tol,
    )
    trace_times[precision] = time.perf_counter() - start_trace

columns = {
    "s_start": stz_inits[:, 0],
    "t_start": stz_inits[:, 1],
    "z_start": stz_inits[:, 2],
    "vpar_start": vpar_init,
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
    "resolution": n_metagrid_pts,
    **{f"loss_fraction_{sfx}": lf for sfx, lf in loss_fractions.items()},
    "tmax": tmax,
    "times": {
        "bri_setup": bri_time,
        "field_interpolation": ibf_time,
        "catapult_setup": setup_times[precisions[0]],
        **{f"tracing_{PRECISION_SUFFIX[p]}": t for p, t in trace_times.items()},
    },
}
with open("gpu_saw_nok_tracing_results.json", "w") as f:
    json.dump(timing_result, f, indent=2)
