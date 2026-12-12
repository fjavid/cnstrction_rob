#!/bin/bash
# Single-GPU study workers. Submit several at once from the repository root, for example four:
#   sbatch --account=<allocation> --array=1-4 scripts/narval/worker.sbatch
# After every worker has finished, build the report (reads results only; a plain `study` run would start
# any unfinished episode again, on the login node):
#   python -m newton_demo.earth_hole.cli study --report-only --output results/earth_hole/study
# Warp's kernel cache is <environment>/cache/warp (newton_demo.common.initialize), shared by every job.
# The time limit allows one worker 9.8 h of episodes, if the array tasks start far apart.
#SBATCH --job-name=earth-hole-worker
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=14:00:00
#SBATCH --output=earth_hole_worker_%A_%a.out
set -euo pipefail
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES     # the .venv has its own CPython; Alliance's Python paths stay out
cd "$SLURM_SUBMIT_DIR"
source "${EARTH_HOLE_ENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
bash scripts/narval/worker.sh
