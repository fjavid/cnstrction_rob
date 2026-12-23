#!/bin/bash
# 8 worlds * 20 cycles = 160 attempted transitions on the 0.10 m hole.
# Benchmark 12816194: 90 s/world-cycle, or 720 s per 8-world cycle.
# 160*90 = 14400 s (4 A100 h); *1.25 + 600 setup = 18600 s collection cap.
# CPU tests 9000 + collection 18600 + check/margin 600 = 28200 s (07:50:00).
# Run this first; inspect valid/held counts and measured seconds per transition.
#SBATCH --job-name=earth-hole-collect-pilot
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=07:50:00
#SBATCH --output=earth_hole_collect_pilot_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES
source "${EARTH_HOLE_ENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=src
output="${SCRATCH:?SCRATCH must name Narval scratch}/earth_hole_v2/collect_pilot_${SLURM_JOB_ID}"
mkdir -p "$output"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$output/gpu.txt"
timeout 9000s python -m pytest -q -p no:cacheprovider \
  tests/test_earth_hole_v2_collection.py tests/test_earth_hole_v2_freeze.py \
  tests/test_earth_hole_v2_branching.py tests/test_earth_hole_planning.py \
  tests/test_earth_hole_surrogate.py -k "not gpu" 2>&1 | tee "$output/cpu_tests.log" || { echo 1 > "$output/exit_code.txt"; exit 1; }
status=0
timeout 18600s python -m newton_demo.earth_hole.cli collect \
  --config configs/earth_hole_v2/collect_d10.json --runs 1 --seed 100 \
  --override '{"simulation":{"seed":100}}' --output "$output/data" \
  2>&1 | tee "$output/collection.log" || status=$?
if [[ -f "$output/data/transitions.npz" ]]; then
  timeout 600s python -m newton_demo.earth_hole.cli validate --check collection \
    --dataset "$output/data/transitions.npz" --output "$output/check" \
    2>&1 | tee "$output/check.log" || status=$?
fi
echo "$status" > "$output/exit_code.txt"
exit "$status"
