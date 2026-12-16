#!/bin/bash
# Four strokes x two modes x about 120 s on A100 = 960 s.
# Keep the deep job's 4500 s CPU-test and 14400 s GPU caps, plus 600 s margin.
# A PD deadline miss is an expected diagnostic result, not a process failure.
#SBATCH --job-name=earth-hole-replay
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=05:25:00
#SBATCH --output=earth_hole_replay_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES
source "${EARTH_HOLE_ENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=src
export EARTH_HOLE_EGL_DEVICE=${EARTH_HOLE_EGL_DEVICE:-0}
output="results/earth_hole_v2/replay_strokes_${SLURM_JOB_ID}"
mkdir -p "$output"
status=0
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$output/gpu.txt" || status=$?
cat "$output/gpu.txt"
if [[ "${EARTH_HOLE_SKIP_TESTS:-0}" != 1 ]]; then
  timeout 4500s python -m pytest -q -p no:cacheprovider tests/test_earth_hole_v2_execution.py \
    tests/test_earth_hole_v2_heuristic.py tests/test_earth_hole_v2_bed.py tests/test_earth_hole_removal.py \
    tests/test_earth_hole_dig.py tests/test_earth_hole_v2_cylinder.py tests/test_earth_hole_v2_lip.py \
    tests/test_earth_hole_robot.py -k "not gpu" 2>&1 | tee "$output/cpu_tests.log" || status=$?
fi
timeout 14400s python -m newton_demo.earth_hole.replay_strokes --output "$output" \
  2>&1 | tee "$output/replay.log" || status=$?
echo "$status" > "$output/exit_code.txt"
exit "$status"
