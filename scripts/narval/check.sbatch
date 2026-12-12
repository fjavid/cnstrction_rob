#!/bin/bash
# Check a Narval GPU node before submitting workers: driver and GPU, Warp on the GPU, the CPU tests, one
# soil cycle on the GPU (shows whether the copied kernel cache is used), and an EGL replay of one saved
# cycle on each EGL device (shows whether rendering runs on the GPU). Steps continue after a failure.
#   sbatch --account=<allocation> scripts/narval/check.sbatch
# The replay needs results/earth_hole/pilot/nominal_40mm/scoop copied from the workstation.
#SBATCH --job-name=earth-hole-check
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=earth_hole_check_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
step() { echo; echo "=== $1 ($(date +%T))"; }
step "GPU and driver"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
step "Warp"
python -c "import warp as wp; wp.init(); print(wp.get_device('cuda:0').name, wp.get_cuda_driver_version())"
step "CPU tests"
time python -m pytest -q -p no:cacheprovider tests/test_earth_hole_*.py -k "not gpu" 2>&1 | tail -5
step "One soil cycle on the GPU"
time python -m pytest -q -p no:cacheprovider tests/test_earth_hole_episode.py -k gpu 2>&1 | tail -5
for device in 0 1 2; do
  step "EGL replay, device $device"
  EARTH_HOLE_EGL_DEVICE=$device timeout 900 python -m newton_demo.earth_hole.cli replay \
    --run results/earth_hole/pilot/nominal_40mm/scoop --output "$SLURM_TMPDIR/egl_$device" --record 2>&1 | tail -3
  grep -h '"renderer"\|"decoded_frames"' "$SLURM_TMPDIR/egl_$device/recording.json" 2>/dev/null
done
step "done"
