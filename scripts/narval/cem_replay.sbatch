#!/bin/bash
# Replay an existing CEM run; no search or episode rerun.
# 20*8*90 s/world-cycle * 1.25 + 600 s setup = 18600 s replay cap.
# Video 6000 s + margin 600 s = 25200 s (07:00:00).
# Usage: sbatch scripts/narval/cem_replay.sbatch /scratch/fjavid/earth_hole_v2/cem_shallow_12897406
# Same prebuilt venv as cem_shallow.sbatch; no Alliance Python module.
#SBATCH --job-name=earth-hole-cem-replay
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=07:00:00
#SBATCH --output=earth_hole_cem_replay_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES
source "${EARTH_HOLE_ENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=src
run="${1:?Pass the existing run folder containing cem_mpc/}"
output="${SCRATCH:?SCRATCH must name Narval scratch}/earth_hole_v2/cem_replay_${SLURM_JOB_ID}"
mkdir "$output"
if [[ ! -f "$run/cem_mpc/config.json" || ! -f "$run/cem_mpc/summary.json" || ! -f "$run/cem_mpc/episode.json" || ! -d "$run/cem_mpc/decisions" ]]; then
  echo "missing cem_mpc files" >&2
  echo 2 > "$output/exit_code.txt"
  exit 2
fi
status=0
step() { echo; echo "=== $1 ($(date +%T))"; }
step "GPU and driver"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$output/gpu.txt" || status=$?
cat "$output/gpu.txt"
step "Record executed cycles; verify reproduction and count replay separately"
replay_status=0
timeout 18600s python -m newton_demo.earth_hole.cli reexecute --run "$run/cem_mpc" \
  --output "$output/recorded" 2>&1 | tee "$output/reexecution.log" || replay_status=$?
if [[ "$replay_status" == 0 ]]; then
  step "Video of world 0, saved dig and both holds"
  EARTH_HOLE_EGL_DEVICE=${EARTH_HOLE_EGL_DEVICE:-0} timeout 6000s python -m newton_demo.earth_hole.cli replay \
    --run "$output/recorded" --output "$output/video" --record \
    2>&1 | tee "$output/video.log" || status=$?
else
  status=$replay_status
fi
step "done (exit code $status), output $output"
echo "$status" > "$output/exit_code.txt"
exit "$status"
