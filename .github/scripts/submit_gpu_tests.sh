#!/usr/bin/env bash
# Run from the checkout that owns the CI scripts. The checkout to build may
# be different (e.g. a reviewed fork). Only submit the trusted batch script.
set -euo pipefail

work_dir=${1:?Expected a results directory}
source_dir=${2:?Expected a firm3d checkout}
: "${NERSC_ACCOUNT:?NERSC_ACCOUNT is missing. Use the manual workflow for fork PRs.}"

mkdir -p "$work_dir"
submission=$(
    # sbatch exports its environment by default. The batch job needs the
    # Perlmutter module environment, but not the Actions command files.
    account=$NERSC_ACCOUNT
    unset NERSC_ACCOUNT "${!GITHUB_@}" "${!ACTIONS_@}"
    sbatch --parsable --account="$account" --output="$work_dir/slurm-%j.out" \
        .github/scripts/run_gpu_tests.sh "$work_dir" "$source_dir"
)
# Some Slurm configurations return "jobid;cluster".
job_id=${submission%%;*}
if [[ ! $job_id =~ ^[0-9]+$ ]]; then
    echo "::error::sbatch did not return a numeric job ID"
    exit 1
fi
echo "Submitted SLURM job $job_id"
trap 'scancel "$job_id" 2>/dev/null || true' EXIT
trap 'exit 143' INT TERM

while true; do
    touch "$work_dir/.runner-keepalive"
    state=$(squeue -j "$job_id" -h -o '%T' 2>/dev/null || true)
    echo "  $(date '+%H:%M:%S')  state: ${state:-DONE}"
    case "$state" in
        PENDING|CONFIGURING|RUNNING|COMPLETING)
            # Let a cancellation interrupt the wait and run scancel immediately.
            sleep 60 & wait $!
            ;;
        FAILED|TIMEOUT|CANCELLED|OUT_OF_MEMORY)
            cat "$work_dir/slurm-$job_id.out" || true
            echo "::error::SLURM job ended in state $state"
            exit 1 ;;
        *) break ;;
    esac
done

cat "$work_dir/slurm-$job_id.out"
if [[ ! -f "$work_dir/test_exit_code.txt" ]]; then
    echo "::error::SLURM job did not produce test_exit_code.txt"
    exit 1
fi
exit_code=$(cat "$work_dir/test_exit_code.txt")
if [[ $exit_code != 0 ]]; then
    echo "::error::GPU tests failed (exit $exit_code)"
    exit 1
fi
echo "All GPU tests passed."
if [[ -f "$work_dir/coverage.xml" ]]; then
    echo "coverage=true" >> "$GITHUB_OUTPUT"
fi
