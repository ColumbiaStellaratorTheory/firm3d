# Study: is saw-nok's CPU-vs-GPU loss difference sample scatter?

[← All benchmarks](../../README.md)

**Question.** On the M4 the [upstream-saw-nok benchmark](../../suite/upstream-saw-nok/README.md)
finds the GPU losing 6% fewer of its 10,000 alphas than the CPU (95% CI −9% to −2%), in the runs of
2026-12-06 and 2026-12-07 alike, whose traces are bitwise the same. At 10 ms these orbits are chaotic,
so roundoff decides many fates. Is the −6% a bias of the GPU, or the scatter of one sample?

**Method.** The benchmark's config ([config.yaml](config.yaml)) with three changes: numpy seed 1801
instead of 1800, so every alpha is new; 20,000 alphas instead of 10,000; and the scaling leg at 100
alphas only, since only the validation leg is wanted. Each backend traced the sample once, with the
suite's own legs, on the code of the suite runs (the tracer unchanged since `a6879e99`):

```bash
cd benchmarks
CONFIG=studies/saw-nok-fresh-sample/config.yaml
python -m tooling.legs.metal_loss $CONFIG metal.json
mpiexec -n 10 -x OMP_NUM_THREADS=1 -x VECLIB_MAXIMUM_THREADS=1 \
    python -m mpi4py -m tooling.legs.cpu_loss $CONFIG cpu.json
```

Each leg also writes `<backend>_final_states.npz` beside its JSON. The CPU leg takes about 34 minutes
with 10 ranks on an M4; the GPU leg about 19 s.

## Answer (M4 MacBook Pro, 2026-12-06)

**Sample scatter.** On the 20,000 fresh alphas the CPU loses 3,305 and the GPU 3,343: +1.1% (95% CI
−1.4% to +3.8%). 961 alphas are lost only on the CPU and 999 only on the GPU, an even split (p 0.4),
and the loss times agree (×1.003, p 0.32). The suite's −6% is therefore not a property of the GPU;
the benchmark page shows the suite's sample is also scattered against upstream's CUDA double trace,
the CPU by +4% and the GPU by −2%.

The comparison is that of the benchmark pages (`tooling/analysis/physics_check.py`, `compare`):

```bash
cd benchmarks
PYTHONPATH=. python -c "
import numpy as np
from tooling.analysis.physics_check import compare
d = 'studies/saw-nok-fresh-sample/results/2026-12-06_Mac16-1_M4-10gpu/'
cpu, gpu = (np.load(d + f'{b}_final_states.npz')['final_states'] for b in ('cpu', 'metal'))
c = compare(cpu, gpu, 0.01)
print(c.only_a, c.only_b, c.loss_change, c.loss_change_ci, c.fate_p)
"
```

## Results

`results/2026-12-06_Mac16-1_M4-10gpu/` holds each backend's leg output (`cpu.json`, `metal.json`)
and final states (`cpu_final_states.npz`, `metal_final_states.npz`). The machine: MacBook Pro
(Mac16,1), Apple M4, CPU 10 (4P+6E), GPU 10-core, 16 GB, macOS 27.2.1.
