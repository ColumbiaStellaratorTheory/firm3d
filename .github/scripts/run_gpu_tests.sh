#!/bin/bash
#SBATCH --job-name=firm3d-gpu-ci
#SBATCH -C gpu&hbm80g
#SBATCH -q debug
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH -n 1
#SBATCH --time=00:30:00

# Usage: sbatch run_gpu_tests.sh <work_dir> <firm3d_dir>
#   work_dir    - directory for output files (slurm log, coverage, exit code)
#   firm3d_dir  - path to the firm3d checkout ($GITHUB_WORKSPACE on the runner)
#
# Expects a conda environment named "firm3d-ci" to already exist.
# Create it once with tests/perlmutter/setup_ci_env.sh.

set -euo pipefail

WORK_DIR="${1:?Usage: $0 <work_dir> <firm3d_dir>}"
FIRM3D_DIR="${2:?Usage: $0 <work_dir> <firm3d_dir>}"
EXIT_CODE_FILE="$WORK_DIR/test_exit_code.txt"

echo "=== firm3d GPU CI on $(hostname) ==="
echo "Work dir  : $WORK_DIR"
echo "Firm3d dir: $FIRM3D_DIR"
echo "Commit    : $(git -C $FIRM3D_DIR rev-parse HEAD)"
echo "Started  : $(date)"

# ── Modules ───────────────────────────────────────────────────────────────────
module load cudatoolkit python cray-hdf5/1.14.3.7 cray-netcdf/4.9.2.1

# ── Conda environment ──────────────────────────────────────────────────────────
# Conda isn't available in non-interactive shells without sourcing its init.
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/.conda")
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate firm3d-ci

# ── Build firm3d with CUDA ────────────────────────────────────────────────────
cd "$FIRM3D_DIR"
echo "--- Installing firm3d ---"
export CMAKE_BUILD_PARALLEL_LEVEL=${SLURM_CPUS_PER_TASK:-32}
# This non-isolated build needs the metadata backend and a fallback for system Boost.
python -m pip install "setuptools>=77.0.3" "boost-headers==1.85.0.post1"
env CC=cc CXX=CC CUDAARCHS=native pip install -v --no-build-isolation -e ".[dev]" 2>&1 | tee "$WORK_DIR/build.log"

if ! grep -q "GPU bindings will be compiled with" "$WORK_DIR/build.log"; then
    echo "ERROR: GPU bindings were not compiled." >&2
    echo "1" > "$EXIT_CODE_FILE"
    exit 1
fi

# ── GPU sanity check ──────────────────────────────────────────────────────────
nvidia-smi
python -c "import firm3dpp; print('firm3dpp loaded OK')"

# ── Run tests ─────────────────────────────────────────────────────────────────
# Disable exit-on-error for the test command so we can capture its exit code
# and always write EXIT_CODE_FILE even when tests fail.
echo "--- Running GPU tests ---"
set +e
python -m coverage run -m unittest tests.field.test_gpu tests.field.test_gpu_collisions
TEST_EXIT=$?
set -e

python -m coverage xml -o "$WORK_DIR/coverage.xml" || true

echo "$TEST_EXIT" > "$EXIT_CODE_FILE"
echo "Finished: $(date)  (exit $TEST_EXIT)"
if  [ "$TEST_EXIT" -ne 0 ]; then
    exit $TEST_EXIT
fi

# if the correctness tests were successful, run the regression tests
export FIRM3D_GPU_BENCHMARK=1

run_example() {
    local rc=0
    (cd "examples/$1" && CUDA_VISIBLE_DEVICES=$3 OMP_NUM_THREADS=32 python "$1.py") > "$WORK_DIR/$1.log" 2>&1 || rc=$?
    cp "examples/$1/$2" "$WORK_DIR/$2" || rc=1
    echo "$rc" > "$WORK_DIR/$1.exit"
}

set +e
(run_example gpu_boozer_vacuum_tracing         gpu_boozer_vacuum_tracing_results.json         0
 run_example gpu_boozer_finitebeta_tracing     gpu_boozer_finitebeta_tracing_results.json     0) &
(run_example gpu_saw_tracing                   gpu_boozer_saw_tracing_results.json            1
 run_example gpu_saw_nok_tracing               gpu_saw_nok_tracing_results.json               1) &
(run_example gpu_cartesian_tracing             gpu_cartesian_tracing_results.json             2
 run_example gpu_cartesian_collisional_tracing gpu_cartesian_collisional_tracing_results.json 2) &
(run_example gpu_boozer_collisional_tracing    gpu_boozer_collisional_tracing_results.json    3
 run_example gpu_fullorbit_tracing             gpu_fullorbit_tracing_results.json             3) &
wait
set -e

EXAMPLES_EXIT=0
for f in "$WORK_DIR"/*.exit; do
    name=$(basename "$f" .exit)
    echo "===== $name (exit $(cat "$f")) ====="
    cat "$WORK_DIR/$name.log"
    [ "$(cat "$f")" -eq 0 ] || EXAMPLES_EXIT=1
done

echo "$EXAMPLES_EXIT" > "$EXIT_CODE_FILE"
echo "Finished: $(date)  (exit $EXAMPLES_EXIT)"
exit $EXAMPLES_EXIT
