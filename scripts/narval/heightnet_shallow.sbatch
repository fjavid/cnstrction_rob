#!/bin/bash
# Ready for Narval's return on 2027-01-05; model folder is positional argument 1.
# Horizon 1, at most 8 distinct candidates, one 8-world verification batch.
# Benchmark 12816194: 90 s/world-cycle => verification 8*90 = 720 s.
# commit executes world 0 but HOLDS seven companions: another 8*90 = 720 s.
# 20 decisions: (8+8)*20 = 320 world-cycles, 28800 s = 8 h Newton work.
# Episode cap: 28800*1.25 + 600 = 36600 s (includes model/setup allowance;
# CPU Adam timing remains to be measured). Replay: 20*8*90*1.25+600 = 18600 s.
# Tests 9000 + continuation 1800 + episode 36600 + replay 18600 + video 6000
# + report/margin 600 = 72600 s = 20:10:00. Replay is charged separately.
# Provisional fill weight 100, as CEM reference 12897406. No new CEM run.
#SBATCH --job-name=earth-hole-heightnet-shallow
#SBATCH --account=def-mmehride_gpu
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=20:10:00
#SBATCH --output=earth_hole_heightnet_shallow_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
output="${SCRATCH:?SCRATCH must name Narval scratch}/earth_hole_v2/heightnet_shallow_${SLURM_JOB_ID}"
mkdir -p "$output"
trap 'code=$?; printf "%s\n" "$code" > "$output/exit_code.txt"' EXIT
model="${1:?Usage: sbatch scripts/narval/heightnet_shallow.sbatch /path/to/model}"
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES
source "${EARTH_HOLE_ENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=src
config="${EARTH_HOLE_CONFIG:-configs/earth_hole_v2/heightnet_shallow.json}"
status=0
step() { echo; echo "=== $1 ($(date +%T))"; }
step "CPU tests first (9000 s cap; any failure blocks the pilot)"
timeout 9000s python -m pytest -q -p no:cacheprovider \
  tests/test_earth_hole_v2_heightnet_planning.py tests/test_earth_hole_v2_heightnet.py \
  tests/test_earth_hole_v2_branching.py tests/test_earth_hole_v2_collection.py \
  tests/test_earth_hole_planning.py tests/test_earth_hole_mpc.py tests/test_earth_hole_v2_freeze.py \
  -k "not gpu" 2>&1 | tee "$output/cpu_tests.log"
step "Model and frozen pilot preflight"
python - "$config" "$model" <<'PY'
import json
import sys
from pathlib import Path
from newton_demo.earth_hole.config import load_config
from newton_demo.earth_hole.cylinder_planning import require_weight
config = load_config(sys.argv[1])
model = Path(sys.argv[2])
require_weight(config)
assert config["simulation"]["world_count"] == 8 and config["simulation"]["seed"] == 42
assert config["episode"]["maximum_cycles"] == 20 and config["search"]["horizon_cycles"] == 1
assert config["target"]["depth_m"] == .1 and config["target"]["footprint"]["size_m"] == [.3, .3]
assert config["target"]["footprint"]["center_xy_m"] == [.1, 0.]
assert config["search"]["cylinder_fill_penalty_weight"] == 100.
assert config["heightnet_search"]["shortlist"] == 8
assert (model/"ensemble.pt").is_file()
assert json.loads((model/"checks.json").read_text())["accepted"], "HeightNet held-out model gate failed"
PY
step "GPU and driver"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$output/gpu.txt"
cat "$output/gpu.txt"
step "Removed-soil GPU continuation, including all three flag arrays"
timeout 1800s python -m newton_demo.earth_hole.cli validate --check continuation --cycle removed \
  --config "$config" --output "$output/continuation" 2>&1 | tee "$output/continuation.log"
step "HeightNet episode, plan one cycle and execute one"
timeout 36600s python -m newton_demo.earth_hole.cli compare --methods heightnet_mpc \
  --model-dir "$model" --config "$config" --seed 0 --output "$output" \
  2>&1 | tee "$output/episode.log" || status=$?
step "Scalar report and ranking gate, including after timeout"
timeout 600s python -m newton_demo.earth_hole.cli compare --methods heightnet_mpc --report-only \
  --config "$config" --output "$output" 2>&1 | tee "$output/report.log" || status=$?
if [[ "${EARTH_HOLE_SKIP_VIDEO:-0}" != 1 ]]; then
  step "Record executed cycles and check exact scalar reproduction"
  replay_status=0
  timeout 18600s python -m newton_demo.earth_hole.cli reexecute --run "$output/heightnet_mpc" \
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
step "done (exit code $status; inspect summary.json/pilot_gate_passed before any study run)"
exit "$status"
