#!/bin/bash
# Frozen 8 worlds, 20 executed cycles; population 8 (one candidate per world).
# From first-study search_pilot.json: 3 generations, 2 elites, min std 0.05,
# horizon 2, execute 1, replan. Final decision has horizon 1.
# Benchmark 12816194: about 90 s per world-cycle at 8 worlds, 17.5 GB.
# Candidates: 3*8*(19*2+1) = 936 world-cycles.
# Execution: 20*8 = 160 world-cycles, INCLUDING seven idle companion worlds.
# Total: 1096*90 = 98640 s (27.4 h); *1.25 + 600 = 123900 s episode cap.
# Recording replay: 20*8*90*1.25 + 600 = 18600 s cap, separately counted.
# World-0 video: heuristic_shallow's full-budget estimate 2979 s, cap 6000 s.
# Tests 9000 + removed-soil continuation 1800 + episode 123900 + replay 18600
# + video 6000 + scalar reports/margin 600 = 159900 s (44:25:00).
# Tests and video default on. Scalar report precedes recording and video,
# including after an episode timeout. Failed CPU tests or a failed GPU
# continuation block CEM.
# Penalty weight 100 is provisional (user, 2026-12-21); the pilot sets the study value.
#SBATCH --job-name=earth-hole-cem-shallow
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=44:25:00
#SBATCH --output=earth_hole_cem_shallow_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES
source "${EARTH_HOLE_ENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=src
config="${EARTH_HOLE_CONFIG:-configs/earth_hole_v2/cem_shallow.json}"
python -c 'import sys; from newton_demo.earth_hole.config import load_config; from newton_demo.earth_hole.cylinder_planning import require_weight; require_weight(load_config(sys.argv[1]))' "$config"
scratch_output="${SCRATCH:?SCRATCH must name Narval scratch}/earth_hole_v2/cem_shallow_${SLURM_JOB_ID}"
output="results/earth_hole_v2/cem_shallow_${SLURM_JOB_ID}"
mkdir -p "$scratch_output" results/earth_hole_v2
if [[ ! -e "$output" ]]; then
  ln -sT "$scratch_output" "$output" 2>/dev/null || [[ -L "$output" ]]
fi
[[ "$(readlink -f "$output")" == "$(readlink -f "$scratch_output")" ]]
status=0
step() { echo; echo "=== $1 ($(date +%T))"; }
step "GPU and driver"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$output/gpu.txt" || status=$?
cat "$output/gpu.txt"
if [[ "${EARTH_HOLE_SKIP_TESTS:-0}" != 1 ]]; then
  step "CPU tests (9000 s cap)"
  timeout 9000s python -m pytest -q -p no:cacheprovider tests/test_earth_hole_v2_branching.py \
    tests/test_earth_hole_continuation.py tests/test_earth_hole_planning.py tests/test_earth_hole_mpc.py \
    tests/test_earth_hole_surrogate.py tests/test_earth_hole_v2_cylinder.py tests/test_earth_hole_v2_freeze.py \
    -k "not gpu" 2>&1 | tee "$output/cpu_tests.log" || status=$?
  if [[ "$status" != 0 ]]; then
    echo "CPU tests failed; CEM not started"
    echo "$status" > "$output/exit_code.txt"
    exit "$status"
  fi
fi
step "Removed-soil GPU continuation, including all three flag arrays"
continuation_status=0
timeout 1800s python -m newton_demo.earth_hole.cli validate --check continuation --cycle removed \
  --config "$config" --output "$output/continuation" \
  2>&1 | tee "$output/continuation.log" || continuation_status=$?
if [[ "$continuation_status" != 0 ]]; then
  echo "$continuation_status" > "$output/exit_code.txt"
  exit "$continuation_status"
fi
step "CEM episode, plan two cycles and execute one"
timeout 123900s python -m newton_demo.earth_hole.cli compare --methods cem_mpc \
  --config "$config" --seed 0 --output "$output" \
  2>&1 | tee "$output/episode.log" || status=$?
step "Scalar report from completed decisions, including after timeout"
timeout 600s python -m newton_demo.earth_hole.cli compare --methods cem_mpc --report-only \
  --config "$config" --output "$output" 2>&1 | tee "$output/report.log" || status=$?
if [[ "${EARTH_HOLE_SKIP_VIDEO:-0}" != 1 ]]; then
  step "Record executed cycles; verify reproduction and count replay separately"
  replay_status=0
  timeout 18600s python -m newton_demo.earth_hole.cli reexecute --run "$output/cem_mpc" \
    --output "$output/recorded" 2>&1 | tee "$output/reexecution.log" || replay_status=$?
  if [[ "$replay_status" == 0 ]]; then
    step "Video of world 0, saved dig and both holds"
    EARTH_HOLE_EGL_DEVICE=${EARTH_HOLE_EGL_DEVICE:-0} timeout 6000s python -m newton_demo.earth_hole.cli replay \
      --run "$output/recorded" --output "$output/video" --record \
      2>&1 | tee "$output/video.log" || status=$?
  else
    status=$replay_status
  fi
fi
step "done (exit code $status)"
echo "$status" > "$output/exit_code.txt"
exit "$status"
