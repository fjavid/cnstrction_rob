#!/bin/bash
# Matched strokes with blunt, chamfer and wedge MPM lips on the first study's bed.
#   sbatch --account=<allocation> scripts/narval/lip_pilot.sbatch
# Read results/earth_hole_v2/lip_pilot/lip_pilot.json and the job's output.
#SBATCH --job-name=earth-hole-lip
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH --output=earth_hole_lip_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES
source "${EARTH_HOLE_ENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
output=results/earth_hole_v2/lip_pilot
status=0
step() { echo; echo "=== $1 ($(date +%T))"; }
step "GPU and driver"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
step "CPU tests for the bevel, cylinder, removal and reference paths"
time python -m pytest -q -p no:cacheprovider tests/test_earth_hole_v2_lip.py tests/test_earth_hole_v2_cylinder.py \
  tests/test_earth_hole_removal.py tests/test_earth_hole_dig.py -k "not gpu" || status=$?
step "Three-lip pilot on the GPU at the first study's resolution"
time python -m newton_demo.earth_hole.cli validate --check lip \
  --config configs/earth_hole_v2/lip_pilot.json --output "$output" || status=$?
step "Three videos of world 0, 75 mm stroke (EGL)"
# Cap rendering at 15 minutes per lip, leaving 45 minutes for tests and all three runs.
for lip in blunt chamfer wedge; do
  EARTH_HOLE_EGL_DEVICE=${EARTH_HOLE_EGL_DEVICE:-0} timeout 900 python -m newton_demo.earth_hole.cli replay \
    --run "$output/$lip" --output "$output/$lip/video" --record 2>&1 | tail -8 || status=$?
done
step "done (exit code $status)"
exit "$status"
