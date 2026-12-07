import numpy as np
import pandas as pd
from simsopt.field import (
    BiotSavart,
    InterpolatedField,
    SurfaceClassifier,
    coils_via_symmetries,
    load_coils_from_makegrid_file,
)
from simsopt.field.sampling import draw_uniform_on_surface
from simsopt.geo import SurfaceRZFourier
from simsopt.util.constants import (
    ALPHA_PARTICLE_CHARGE,
    ALPHA_PARTICLE_MASS,
    FUSION_ALPHA_PARTICLE_ENERGY,
)

from firm3d.catapult.field import CatapultCartesianField
from firm3d.catapult.tracing import trace_particles_cartesian_gpu
from firm3d.field.tracing_helpers import (
    initialize_velocity_uniform,
)
from firm3d.util.functions import (
    PRECISION_SUFFIX,
    gpu_example_precisions,
    in_github_actions,
    in_gpu_benchmark,
)
import json
import time

# double then single precision by default, to compare them; on the Metal
# backend (Apple GPUs, no float64) run with --precision single
precisions = gpu_example_precisions(
    "Trace alphas in the ATEN coil field in Cartesian coordinates on the GPU.",
    compare=True,
)

degree = 3  # degree of interpolant
resolution = 16  # resolution of interpolant
order = 12  # order of coil curves
if in_gpu_benchmark:
    nparticles, tmax, tol = 100000, 1e-2, 1e-6
elif in_github_actions:
    nparticles, tmax, tol = 100, 1e-5, 1e-8
else:
    nparticles, tmax, tol = 1000, 1e-5, 1e-8

filename = "../inputs/coils.curves_22_7_21"
wout_filename = "../inputs/wout_aten_rescaled.nc"

surf = SurfaceRZFourier.from_wout(wout_filename)

coils = load_coils_from_makegrid_file(filename, order, ppp=20, group_names=None)

curves = []
currents = []
for _i, coil in enumerate(coils):
    curves.append(coil.curve)
    currents.append(coil.current)

# coils.curves_22_7_21 holds the stellarator-symmetric half of a full-torus
# 40-coil set, so only stellsym is applied here.
coils_full = coils_via_symmetries(curves, currents, 1, True)

start_field = time.perf_counter()
bs = BiotSavart(coils_full)
field_time = time.perf_counter() - start_field

surf_launch = SurfaceRZFourier.from_wout(wout_filename, s=0.3)

sc_particle = SurfaceClassifier(surf, h=0.1, p=2)
rs = np.linalg.norm(surf.gamma()[:, :, 0:2], axis=2)
zs = surf.gamma()[:, :, 2]

rrange = (np.min(rs), np.max(rs), resolution)
phirange = (0, 2 * np.pi / surf.nfp, resolution * 2)
# exploit stellarator symmetry and only consider positive z values:
zrange = (0, np.max(zs), resolution // 2)

start_if = time.perf_counter()
bsh = InterpolatedField(
    bs, degree, rrange, phirange, zrange, True, nfp=surf.nfp, stellsym=True
)
if_time = time.perf_counter() - start_if

# sample particles from surface
xyz, _ = draw_uniform_on_surface(surf_launch, nparticles, safetyfactor=10)

v0 = np.sqrt(2 * FUSION_ALPHA_PARTICLE_ENERGY / ALPHA_PARTICLE_MASS)
vpar_inits = initialize_velocity_uniform(v0, nparticles)

# Tabulate the field and the boundary distance for the GPU in each precision,
# then trace in it. As upstream does, each precision's table is built just
# before its trace, and catapult_setup times the first one built.
setup_times, results, trace_times = {}, {}, {}
for precision in precisions:
    start_setup = time.perf_counter()
    field_gpu = CatapultCartesianField(bsh, sc_particle, precision=precision)
    setup_times[precision] = time.perf_counter() - start_setup

    start_trace = time.perf_counter()
    results[precision] = trace_particles_cartesian_gpu(
        field_gpu,
        xyz,
        vpar_inits,
        tmax=tmax,
        mass=ALPHA_PARTICLE_MASS,
        charge=ALPHA_PARTICLE_CHARGE,
        Ekin=FUSION_ALPHA_PARTICLE_ENERGY,
        tol=tol,
        forget_exact_path=True,
    )
    trace_times[precision] = time.perf_counter() - start_trace

columns = {
    "x_start": xyz[:, 0],
    "y_start": xyz[:, 1],
    "z_start": xyz[:, 2],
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
            f"x_end_{sfx}": final[:, 1],
            f"y_end_{sfx}": final[:, 2],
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
timing_result = {
    "nparticles": nparticles,
    "tolerance": tol,
    "resolution": resolution,
    **{f"loss_fraction_{sfx}": lf for sfx, lf in loss_fractions.items()},
    "tmax": tmax,
    "times": {
        "field_setup": field_time,
        "field_interpolation": if_time,
        "catapult_setup": setup_times[precisions[0]],
        **{f"tracing_{PRECISION_SUFFIX[p]}": t for p, t in trace_times.items()},
    },
}
with open("gpu_cartesian_tracing_results.json", "w") as f:
    json.dump(timing_result, f, indent=2)
