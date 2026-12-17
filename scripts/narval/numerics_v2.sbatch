#!/bin/bash
# One numerical case per task: independent frozen stroke and 20-cycle episode.
# No tests or video. See numerics_v2.case_plan for estimated costs and limits.
# Slurm gives an array one common allocation limit; timeout enforces the
# individual case limits inside that allocation (default: 65 to 195 minutes;
# grid30: 80 to 135 minutes). Select grid30 with BOTH submission options:
# --array=0-5 --export=ALL,EARTH_HOLE_CASE_SET=grid30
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

case_set="${EARTH_HOLE_CASE_SET:-default}"
read -r case_name limit_s case_count < <(python -c '
import sys
from newton_demo.earth_hole.numerics_v2 import case_plan
plan = case_plan(sys.argv[1])
row = plan[int(sys.argv[2])]
print(row["case"], row["time_limit_s"], len(plan))
' "$case_set" "$SLURM_ARRAY_TASK_ID")
if [[ "$SLURM_ARRAY_TASK_MIN" != 0 || "$SLURM_ARRAY_TASK_MAX" != "$((case_count-1))" || "$SLURM_ARRAY_TASK_COUNT" != "$case_count" ]]; then
  echo "Case set $case_set requires --array=0-$((case_count-1))" >&2
  exit 1
fi

# All large output goes on scratch; the familiar results path is only a link.
scratch_output="${SCRATCH:?SCRATCH must name Narval scratch}/earth_hole_v2/numerics_${SLURM_ARRAY_JOB_ID}"
output="results/earth_hole_v2/numerics_${SLURM_ARRAY_JOB_ID}"
mkdir -p "$scratch_output" results/earth_hole_v2
if [[ ! -e "$output" ]]; then
  ln -sT "$scratch_output" "$output" 2>/dev/null || [[ -L "$output" ]]
fi
[[ "$(readlink -f "$output")" == "$(readlink -f "$scratch_output")" ]]

echo "Case set $case_set, array index $SLURM_ARRAY_TASK_ID: $case_name, limit ${limit_s}s"
status=0
timeout --signal=TERM --kill-after=30s "${limit_s}s" \
  python -m newton_demo.earth_hole.numerics_v2 --case-set "$case_set" --case "$case_name" --output "$output" \
  > "$scratch_output/${case_name}.log" 2>&1 || status=$?
echo "$status" > "$scratch_output/${case_name}.exit_code.txt"
exit "$status"
