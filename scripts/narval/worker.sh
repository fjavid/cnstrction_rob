#!/bin/bash
# One study worker on the GPU in CUDA_VISIBLE_DEVICES. Workers share results/earth_hole/study through
# claim files, so any number of them can run at once (one per GPU), in one job or in several. Each:
#   1. runs the next unclaimed study episode, until none is left (the episodes are timed: one per GPU);
#   2. re-executes the recording sources that no other worker has taken (no timing is reported from them) and
#      renders each into one video with the GPU's EGL device (EARTH_HOLE_EGL_DEVICE, default 0);
#   3. runs the refined re-executions, waiting for episodes other workers are still running.
# A task whose job ended before it finished keeps its claim: delete it before resubmitting (rm for
# <method>.claim and <method>_refined.claim files, rmdir for <source>_recorded.claim folders).
set -euo pipefail
STUDY=results/earth_hole/study
# The inputs live under results/, which git ignores: a missing one would crash a task that then keeps its claim.
for input in $STUDY/manifest.json $STUDY/ledger.jsonl results/earth_hole/surrogate/pilot/ensemble.pt \
             results/earth_hole/mpc/pilot_42/cem_mpc/mpc.json; do
  [ -f "$input" ] || { echo "missing input: $input (copy it from the workstation)"; exit 1; }
done
echo "worker on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, $(date '+%F %T')"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES:-0}"
python -c "import warp as wp; wp.init(); assert wp.is_cuda_available(), 'Warp found no CUDA device'"
python -m newton_demo.earth_hole.cli study --worker --config configs/earth_hole/study.json --output $STUDY
for source in results/earth_hole/mpc/pilot_42/{heuristic_episode,surrogate_mpc,cem_mpc} \
              $STUDY/round_medium/scene_7/{heuristic_episode,surrogate_mpc,cem_mpc}; do
  [ -f "$source/mpc.json" ] && [ ! -f "${source}_recorded/reexecution.json" ] || continue
  mkdir "${source}_recorded.claim" 2>/dev/null || continue      # mkdir succeeds for one worker only
  python -m newton_demo.earth_hole.cli reexecute --run "$source" --output "${source}_recorded" > "${source}_recorded.log" 2>&1 \
    || { echo "recording re-execution failed: $source (see ${source}_recorded.log)"; continue; }
  EARTH_HOLE_EGL_DEVICE=${EARTH_HOLE_EGL_DEVICE:-0} python -m newton_demo.earth_hole.cli replay --run "${source}_recorded" \
    --output "${source}_recorded/video" --record > "${source}_recorded_video.log" 2>&1 \
    || echo "rendering failed: $source (see ${source}_recorded_video.log)"
done
# The frozen heuristic episode's saved cycles, if copied here.
episode=results/earth_hole/pilot/heuristic_fourth
if [ -d $episode/cycle_01 ] && [ ! -f $episode/video/episode.mp4 ] && mkdir $episode/video.claim 2>/dev/null; then
  EARTH_HOLE_EGL_DEVICE=${EARTH_HOLE_EGL_DEVICE:-0} python -m newton_demo.earth_hole.cli replay --run $episode --output $episode/video \
    --record > ${episode}_video.log 2>&1 || echo "rendering failed: $episode (see ${episode}_video.log)"
fi
python -m newton_demo.earth_hole.cli study --worker --refined --output $STUDY
echo "worker done $(date '+%F %T')"
