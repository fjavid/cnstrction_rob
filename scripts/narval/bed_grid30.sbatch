#!/bin/bash
# Only the original second-design full dig_step benchmark, at the new 30 mm grid.
# Counts 1,2,3,4,6,8, three fresh-process repeats each. No tests or floor cases.
# Job 12317451: benchmark 05:19:52 to 06:24:25 = 3873 s, including setup.
# At 40 mm, the GPU saturates from 4 worlds: 42-47 s per world-cycle.
# Scale by particle count: 1280000/547200 = 2.339 (rounded).
# Expected 3873*2.339 = 9058.95 s = 2.52 GPU h.
# 3873*2.339*1.30 + 600 = 12376.63 s; round up to 3 h 30 min.
# Stop at the first out-of-memory count and retain the smaller-count results.
# Run alone on its A100. The output path is a scratch symlink, as in numerics_v2.
#SBATCH --job-name=earth-hole-bed-grid30
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=03:30:00
#SBATCH --output=earth_hole_bed_grid30_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES
source "${EARTH_HOLE_ENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=src

scratch_output="${SCRATCH:?SCRATCH must name Narval scratch}/earth_hole_v2/bed_grid30_${SLURM_JOB_ID}"
output="results/earth_hole_v2/bed_grid30_${SLURM_JOB_ID}"
mkdir -p "$scratch_output" results/earth_hole_v2
if [[ ! -e "$output" ]]; then
  ln -sT "$scratch_output" "$output" 2>/dev/null || [[ -L "$output" ]]
fi
[[ "$(readlink -f "$output")" == "$(readlink -f "$scratch_output")" ]]

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$output/gpu.txt"
cat "$output/gpu.txt"
status=0
python -m newton_demo.earth_hole.bed --check world-count \
  --config configs/earth_hole_v2/scene.json --output "$output/benchmark" \
  2>&1 | tee "$output/benchmark.log" || status=$?
echo "$status" > "$output/exit_code.txt"
exit "$status"
