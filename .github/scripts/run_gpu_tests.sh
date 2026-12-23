#!/bin/bash
#SBATCH --job-name=firm3d-gpu-ci
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH --gpus-per-task=1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --time=00:30:00

# Usage: sbatch run_gpu_tests.sh <work_dir> <firm3d_dir> [--isolate]
#   work_dir    - directory for output files (slurm log, coverage, exit code)
#   firm3d_dir  - path to the firm3d checkout ($GITHUB_WORKSPACE on the runner)
#
# Expects a conda environment named "firm3d-ci" to already exist.
# Create it once with tests/perlmutter/setup_ci_env.sh.

set -euo pipefail

WORK_DIR="${1:?Usage: $0 <work_dir> <firm3d_dir>}"
FIRM3D_DIR="${2:?Usage: $0 <work_dir> <firm3d_dir>}"
EXIT_CODE_FILE="$WORK_DIR/test_exit_code.txt"

# Site module and conda startup require the scheduler socket. Finish trusted
# setup before entering the offline build, without inspecting the PR checkout.
if [[ ${3:-} != --venv ]]; then
    module load cudatoolkit python cray-hdf5/1.14.3.7 cray-netcdf/4.9.2.1
    CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/.conda")
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate firm3d-ci
fi

# Fork comparisons stage each checkout inside its own scratch directory.
# Keep runner files read-only and block network and scheduler socket access.
# These protections still require trusted code on the shared account.
if [[ ${3:-} == --isolate ]]; then
    exec bwrap --die-with-parent --unshare-pid --unshare-net \
        --ro-bind / / --tmpfs /run \
        --dev-bind /dev /dev --proc /proc --tmpfs /tmp \
        --bind "$WORK_DIR" "$WORK_DIR" --chdir "$WORK_DIR" \
        /bin/bash "$WORK_DIR/run_gpu_tests.sh" "$WORK_DIR" "$FIRM3D_DIR" --venv
elif [[ ${3:-} == --venv ]]; then
    # Dependencies are provisioned in firm3d-ci before the offline build.
    export PIP_NO_INDEX=1 PIP_NO_CACHE_DIR=1
    python -m venv --system-site-packages "$WORK_DIR/venv"
    source "$WORK_DIR/venv/bin/activate"
fi

echo "=== firm3d GPU CI on $(hostname) ==="
echo "Work dir  : $WORK_DIR"
echo "Firm3d dir: $FIRM3D_DIR"
echo "Commit    : $(git -C $FIRM3D_DIR rev-parse HEAD)"
echo "Started  : $(date)"

# ── Build firm3d with CUDA ────────────────────────────────────────────────────
cd "$FIRM3D_DIR"
echo "--- Installing firm3d ---"
env CC=cc CXX=CC pip install -v --no-build-isolation -e ".[dev]" 2>&1 | tee "$WORK_DIR/build.log"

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

# A timeout during benchmarks must leave no success marker for the runner.
echo "Unit tests finished: $(date)  (exit $TEST_EXIT)"
if [ "$TEST_EXIT" -ne 0 ]; then
    echo "$TEST_EXIT" > "$EXIT_CODE_FILE"
    exit "$TEST_EXIT"
fi

# Run every benchmark, but only count it as successful if its timings were saved.
export FIRM3D_GPU_BENCHMARK=1
EXAMPLES_EXIT=0

run_benchmark() {
    local example=$1
    local result="${2:-$1}_results.json"
    if (cd "examples/$example" && python "$example.py" &&
        [[ -f $result && -s $result && ! -L $result ]] &&
        cp "$result" "$WORK_DIR/"); then
        echo "$example exit: 0"
    else
        echo "$example failed to run or save $result (exit $?)" >&2
        EXAMPLES_EXIT=1
    fi
}

run_benchmark gpu_boozer_vacuum_tracing
run_benchmark gpu_boozer_finitebeta_tracing
run_benchmark gpu_saw_tracing gpu_boozer_saw_tracing
run_benchmark gpu_saw_nok_tracing
run_benchmark gpu_cartesian_tracing
run_benchmark gpu_cartesian_collisional_tracing
run_benchmark gpu_boozer_collisional_tracing

echo "$EXAMPLES_EXIT" > "$EXIT_CODE_FILE"
echo "Finished: $(date)  (exit $EXAMPLES_EXIT)"
exit $EXAMPLES_EXIT
