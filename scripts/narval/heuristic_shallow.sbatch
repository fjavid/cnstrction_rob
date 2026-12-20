#!/bin/bash
# One world for one sequential heuristic episode. No spare candidate worlds.
# Reruns of a commit whose tests already ran on Narval may set
# EARTH_HOLE_SKIP_TESTS=1 and EARTH_HOLE_SKIP_VIDEO=1. Both default off.
# Scalar reporting always runs, before video, even after episode failure.
# Narval CPU tests measured 3471 s at 40 mm. Job 12816196 hit the 4500 s cap
# after 70 passing tests; the cap is now 9000 s.
# 30 mm job 12624038: 1291 s / 8 cycles, about 161 s/cycle.
# 20 * 161 * 1.25 + 300 setup = 4325 s; round episode cap to 4500 s.
# Video on EGL device 0: 20 * 163 = 3260 frames.
# 3260 * (51 s / 294 frames) * (1280000 / 243000) = 2978.82 s.
# 2x margin = 5957.64 s; rounded video cap 6000 s.
# 9000 tests + 4500 episode + 6000 video + 600 report/margin
# = 20100 s (05:35:00). Tests and world-0 video remain on by default.
#SBATCH --job-name=earth-hole-shallow
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=05:35:00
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
  timeout 9000s python -m pytest -q -p no:cacheprovider tests/test_earth_hole_v2_heuristic.py \
    tests/test_earth_hole_v2_bed.py tests/test_earth_hole_removal.py tests/test_earth_hole_dig.py \
    tests/test_earth_hole_v2_cylinder.py tests/test_earth_hole_v2_lip.py tests/test_earth_hole_robot.py \
    -k "not gpu" 2>&1 | tee "$output/cpu_tests.log" || status=$?
fi
step "One persistent episode, no dumping"
timeout 4500s python -m newton_demo.earth_hole.cylinder_episode \
  --config "${EARTH_HOLE_CONFIG:-configs/earth_hole_v2/heuristic_shallow.json}" --output "$output" \
  2>&1 | tee "$output/episode.log" || status=$?
step "Report completed cycles, including a timed-out episode"
python -m newton_demo.earth_hole.cylinder_episode --report-only --output "$output" \
  2>&1 | tee "$output/report.log" || status=$?
if [[ "${EARTH_HOLE_SKIP_VIDEO:-0}" != 1 ]]; then
  step "Video of world 0, saved dig and both holds"
  EARTH_HOLE_EGL_DEVICE=${EARTH_HOLE_EGL_DEVICE:-0} timeout 6000s python -m newton_demo.earth_hole.cli replay --run "$output" \
    --output "$output/video" --record 2>&1 | tee "$output/video.log" || status=$?
fi
step "done (exit code $status)"
echo "$status" > "$output/exit_code.txt"
exit "$status"
