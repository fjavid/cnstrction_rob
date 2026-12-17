#!/bin/bash
# One numerical case per task: independent frozen stroke and 20-cycle episode.
# No tests or video. See numerics_v2.TIME_LIMITS for measured cost ratios.
# Slurm gives an array one common allocation limit; timeout enforces the
# individual case limits (65 to 195 minutes) inside that allocation.
#SBATCH --job-name=earth-hole-v2-numerics
#SBATCH --account=def-mmehride_gpu
#SBATCH --array=0-9
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=03:20:00
#SBATCH --output=earth_hole_v2_numerics_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES
source "${EARTH_HOLE_ENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=src

# All large output goes on scratch; the familiar results path is only a link.
scratch_output="${SCRATCH:?SCRATCH must name Narval scratch}/earth_hole_v2/numerics_${SLURM_ARRAY_JOB_ID}"
output="results/earth_hole_v2/numerics_${SLURM_ARRAY_JOB_ID}"
mkdir -p "$scratch_output" results/earth_hole_v2
if [[ ! -e "$output" ]]; then
  ln -sT "$scratch_output" "$output" 2>/dev/null || [[ -L "$output" ]]
fi
[[ "$(readlink -f "$output")" == "$(readlink -f "$scratch_output")" ]]

read -r case_name limit_s < <(python -c '
import sys
from newton_demo.earth_hole.numerics_v2 import case_plan
row = case_plan()[int(sys.argv[1])]
print(row["case"], row["time_limit_s"])
' "$SLURM_ARRAY_TASK_ID")
echo "Array index $SLURM_ARRAY_TASK_ID: $case_name, limit ${limit_s}s"
status=0
timeout --signal=TERM --kill-after=30s "${limit_s}s" \
  python -m newton_demo.earth_hole.numerics_v2 --case "$case_name" --output "$output" \
  > "$scratch_output/${case_name}.log" 2>&1 || status=$?
echo "$status" > "$scratch_output/${case_name}.exit_code.txt"
exit "$status"
