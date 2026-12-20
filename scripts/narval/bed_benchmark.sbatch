#!/bin/bash
# Fixed deeper bed, full no-dump cycle benchmark, and paired floor-depth diagnostic.
# Historical 40 mm job; reruns now use 30 mm via scene.json and must not reuse results/earth_hole_v2/bed.
# Run this job alone on its GPU. No installation or copied result inputs are needed.
# 547200/243000 = 2.25185 times the particles. At 8 worlds, 16*2.25185 = 36.03 wall s/sim s.
# Three repeats of counts 1+2+3+4+6+8: 72 world-cycles * (10.5+.6) * 36.03/8 = 3599 s.
# Floor cases allow .6+10+10.5 = 21.1 sim s each. The lower bed has 47/38 as many particles.
# (1+47/38)*21.1*36.03/8 = 212.56 s; settled check: 1.6*36.03/8 = 7.21 s.
# 2.5*(3599.36+212.56+7.21)+1200 = 10747.82 s = 179.13 min; request 3 hours.
# The factor covers small-world efficiency, host work and setup; 1200 s covers compilation/tests.
# Floor cases run in fresh processes before the benchmark, so their results survive a later timeout.
# Linear memory estimate at 8 worlds: 3.6 GB * 2.25185 = 8.11 GB, not a measured bound.
# Sparse-cell capacity is doubled for the larger domain; the benchmark records actual Warp pool peaks.
#SBATCH --job-name=earth-hole-bed
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --output=earth_hole_bed_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES
source "${EARTH_HOLE_ENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=src
output=results/earth_hole_v2/bed
mkdir -p "$output"
status=0
step() { echo; echo "=== $1 ($(date +%T))"; }
step "GPU and driver"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$output/gpu.txt" || status=$?
cat "$output/gpu.txt"
step "CPU tests (a failure does not stop GPU steps)"
python -m pytest -q -p no:cacheprovider tests/test_earth_hole_removal.py tests/test_earth_hole_dig.py \
  tests/test_earth_hole_v2_lip.py tests/test_earth_hole_v2_cylinder.py tests/test_earth_hole_robot.py \
  tests/test_earth_hole_v2_bed.py -k "not gpu" 2>&1 | tee "$output/cpu_tests.log" || status=$?
step "Settled new bed, first-study physics limits"
python -m newton_demo.earth_hole.bed --check settled --output "$output" \
  2>&1 | tee "$output/settled.log" || status=$?
step "Deepest cut in a prepared pit, floor at -0.24 m"
python -m newton_demo.earth_hole.bed --check floor-base --output "$output" \
  2>&1 | tee "$output/floor_base.log" || status=$?
step "Same pit and reference, floor at -0.36 m, fresh process"
python -m newton_demo.earth_hole.bed --check floor-lowered --output "$output" \
  2>&1 | tee "$output/floor_lowered.log" || status=$?
step "Compare the completed floor cases"
python -m newton_demo.earth_hole.bed --check floor --output "$output" \
  2>&1 | tee "$output/floor.log" || status=$?
step "World-count benchmark: full dig, two 1 s holds and removal"
python -m newton_demo.earth_hole.cli benchmark --config configs/earth_hole_v2/scene.json \
  --worlds 1,2,3,4,6,8 --repeats 3 --output "$output/benchmark" \
  2>&1 | tee "$output/benchmark.log" || status=$?
step "done (exit code $status)"
echo "$status" > "$output/exit_code.txt"
exit "$status"
