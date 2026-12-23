#!/bin/bash
# Tasks 0..5: 3 holes * 2 seeds; task 6: extra seed on 0.10 m. Each task has its own scene and action seed.
# 7*8*20 = 1120 attempted transitions (plus 160 in the separate pilot).
# Per task: 160*90 = 14400 s (4 A100 h); *1.25 + 600 setup = 18600 s cap.
# Add 600 s for check/margin: 19200 s (05:20:00). Seven tasks: 28 raw A100 h.
# Submit after inspecting the pilot. CPU tests run only in collect_pilot.sbatch.
#SBATCH --job-name=earth-hole-collect
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=05:20:00
#SBATCH --array=0-6
#SBATCH --output=earth_hole_collect_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES
source "${EARTH_HOLE_ENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=src
holes=(d05 d05 d10 d10 d15 d15 d10)
seeds=(101 102 103 104 105 106 107)
hole="${holes[$SLURM_ARRAY_TASK_ID]}"
seed="${seeds[$SLURM_ARRAY_TASK_ID]}"
output="${SCRATCH:?SCRATCH must name Narval scratch}/earth_hole_v2/collect_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${hole}_s${seed}"
mkdir -p "$output"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$output/gpu.txt"
override=$(python -c 'import json,sys; print(json.dumps({"simulation":{"seed":int(sys.argv[1])}}))' "$seed")
status=0
timeout 18600s python -m newton_demo.earth_hole.cli collect \
  --config "configs/earth_hole_v2/collect_${hole}.json" --runs 1 --seed "$seed" \
  --override "$override" --output "$output/data" \
  2>&1 | tee "$output/collection.log" || status=$?
if [[ -f "$output/data/transitions.npz" ]]; then
  timeout 600s python -m newton_demo.earth_hole.cli validate --check collection \
    --dataset "$output/data/transitions.npz" --output "$output/check" \
    2>&1 | tee "$output/check.log" || status=$?
fi
echo "$status" > "$output/exit_code.txt"
exit "$status"
