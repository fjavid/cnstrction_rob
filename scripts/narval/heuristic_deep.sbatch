#!/bin/bash
# One world for one sequential heuristic episode. No spare candidate worlds.
# Six older CPU files: Narval 1402.74 s, about 2.1x their Mac time.
# Heuristic file: about 940 s on Mac. Narval estimate 1402.74 + 2.1*940
# = 3376.74 s; test cap 4500 s (33% margin over that estimate).
# Narval benchmark 12317451: 77.3 wall seconds per dig_step, one world.
# (60 cycles + 0.6/10.5 initial settle) * 77.3 = 4642.42 s;
# 1.5 for host work/recording = 6963.63 s; episode cap 8400 s
# (review round 3: host work per cycle may reach 35 to 38 s on Narval).
# Video on EGL device 0: 60 * 163 = 9780 frames;
# 9780 * (51 s / 294 frames) * (547200 / 243000) = 3820.34 s.
# 2x margin = 7640.67 s; rounded cap 8400 s.
# 4500 tests + 8400 episode + 8400 video + 600 report/margin
# = 21900 s. Caps preserve time for the report before video.
#SBATCH --job-name=earth-hole-deep
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=06:05:00
#SBATCH --output=earth_hole_deep_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES
source "${EARTH_HOLE_ENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=src
output="results/earth_hole_v2/heuristic_deep_${SLURM_JOB_ID}"
mkdir -p "$output"
status=0
step() { echo; echo "=== $1 ($(date +%T))"; }
step "GPU and driver"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$output/gpu.txt" || status=$?
cat "$output/gpu.txt"
step "CPU tests (a failure does not stop GPU steps)"
timeout 4500s python -m pytest -q -p no:cacheprovider tests/test_earth_hole_v2_heuristic.py \
  tests/test_earth_hole_v2_bed.py tests/test_earth_hole_removal.py tests/test_earth_hole_dig.py \
  tests/test_earth_hole_v2_cylinder.py tests/test_earth_hole_v2_lip.py tests/test_earth_hole_robot.py \
  -k "not gpu" 2>&1 | tee "$output/cpu_tests.log" || status=$?
step "One persistent episode, no dumping"
timeout 8400s python -m newton_demo.earth_hole.cylinder_episode \
  --config configs/earth_hole_v2/heuristic_deep.json --output "$output" \
  2>&1 | tee "$output/episode.log" || status=$?
step "Report completed cycles, including a timed-out episode"
python -m newton_demo.earth_hole.cylinder_episode --report-only --output "$output" \
  2>&1 | tee "$output/report.log" || status=$?
step "Video of world 0, saved dig and both holds"
EARTH_HOLE_EGL_DEVICE=${EARTH_HOLE_EGL_DEVICE:-0} timeout 8400s python -m newton_demo.earth_hole.cli replay --run "$output" \
  --output "$output/video" --record 2>&1 | tee "$output/video.log" || status=$?
step "done (exit code $status)"
echo "$status" > "$output/exit_code.txt"
exit "$status"
