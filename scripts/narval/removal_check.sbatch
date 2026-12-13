#!/bin/bash
# GPU check of the cycle without dumping (R9 of SPECS/newton_earth_hole_v2_plan.md): two worlds dig two
# strokes each, and after every stroke the bucket's load is taken out of the simulation. Steps continue
# after a failure. Needs no copied results.
#   sbatch --account=<allocation> scripts/narval/removal_check.sbatch
# Read afterwards: results/earth_hole_v2/removal_check/removal_check.json and the job's .out file.
#SBATCH --job-name=earth-hole-removal
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH --output=earth_hole_removal_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES
source "${EARTH_HOLE_ENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
output=results/earth_hole_v2/removal_check
step() { echo; echo "=== $1 ($(date +%T))"; }
step "GPU and driver"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
step "CPU tests: the shortened cycle, and particles switched off in a small soil column"
time python -m pytest -q -p no:cacheprovider tests/test_earth_hole_removal.py -k "not gpu" 2>&1 | tail -5
step "Removal check on the GPU at the first study's resolution"
time python -m newton_demo.earth_hole.cli validate --check removal \
  --config configs/earth_hole/removal_check.json --output "$output"
echo "exit code $?"
step "Video of world 0 (EGL)"
EARTH_HOLE_EGL_DEVICE=${EARTH_HOLE_EGL_DEVICE:-0} timeout 1800 python -m newton_demo.earth_hole.cli replay \
  --run "$output" --output "$output/video" --record 2>&1 | tail -8
step "done"
