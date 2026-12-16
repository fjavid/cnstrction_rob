#!/bin/bash
# One world for one sequential heuristic episode. No spare candidate worlds.
# Reruns of a commit whose tests already ran on Narval may set
# EARTH_HOLE_SKIP_TESTS=1 and EARTH_HOLE_SKIP_VIDEO=1. Both default off.
# Scalar reporting always runs, before video, even after episode failure.
# Narval CPU tests measured 3471 s; retain the 4500 s cap.
# Deep GPU job 12358924: 60 cycles between minutes 55 and 170,
# including recording and stroke choice: 115 wall seconds per cycle.
# 16 * 115 * 1.25 = 2300 s; episode cap 2400 s includes setup.
# Video on EGL device 0: 16 * 163 = 2608 frames.
# 2608 * (51 s / 294 frames) * (547200 / 243000) = 1018.76 s.
# 2x margin = 2037.51 s; rounded video cap 2400 s.
# 4500 tests + 2400 episode + 2400 video + 600 report/margin
# = 9900 s (02:45:00).
#SBATCH --job-name=earth-hole-shallow
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=02:45:00
#SBATCH --output=earth_hole_shallow_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES
source "${EARTH_HOLE_ENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=src
output="results/earth_hole_v2/${EARTH_HOLE_RUN_NAME:-heuristic_shallow}_${SLURM_JOB_ID}"
mkdir -p "$output"
status=0
step() { echo; echo "=== $1 ($(date +%T))"; }
step "GPU and driver"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$output/gpu.txt" || status=$?
cat "$output/gpu.txt"
if [[ "${EARTH_HOLE_SKIP_TESTS:-0}" != 1 ]]; then
  step "CPU tests (a failure does not stop GPU steps)"
  timeout 4500s python -m pytest -q -p no:cacheprovider tests/test_earth_hole_v2_heuristic.py \
    tests/test_earth_hole_v2_bed.py tests/test_earth_hole_removal.py tests/test_earth_hole_dig.py \
    tests/test_earth_hole_v2_cylinder.py tests/test_earth_hole_v2_lip.py tests/test_earth_hole_robot.py \
    -k "not gpu" 2>&1 | tee "$output/cpu_tests.log" || status=$?
fi
step "One persistent episode, no dumping"
timeout 2400s python -m newton_demo.earth_hole.cylinder_episode \
  --config "${EARTH_HOLE_CONFIG:-configs/earth_hole_v2/heuristic_shallow.json}" --output "$output" \
  2>&1 | tee "$output/episode.log" || status=$?
step "Report completed cycles, including a timed-out episode"
python -m newton_demo.earth_hole.cylinder_episode --report-only --output "$output" \
  2>&1 | tee "$output/report.log" || status=$?
if [[ "${EARTH_HOLE_SKIP_VIDEO:-0}" != 1 ]]; then
  step "Video of world 0, saved dig and both holds"
  EARTH_HOLE_EGL_DEVICE=${EARTH_HOLE_EGL_DEVICE:-0} timeout 2400s python -m newton_demo.earth_hole.cli replay --run "$output" \
    --output "$output/video" --record 2>&1 | tee "$output/video.log" || status=$?
fi
step "done (exit code $status)"
echo "$status" > "$output/exit_code.txt"
exit "$status"
