#!/bin/bash
# One job with a whole Narval GPU node: four study workers, one per A100, each with 12 cores.
#   sbatch --account=<allocation> scripts/narval/node.sbatch
# Equivalent to `sbatch --array=1-4 scripts/narval/worker.sbatch`; whole-node jobs can wait longer to start.
# Limitation: rendering uses EGL device ${EARTH_HOLE_EGL_DEVICE:-0} in every worker, and EGL sees all four
# GPUs here, so a worker's videos can render on a GPU where another worker's timed episode runs. The array
# job (one GPU per job) has no such overlap; it ran the study.
#SBATCH --job-name=earth-hole-node
#SBATCH --nodes=1
#SBATCH --gpus-per-node=a100:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --time=14:00:00
#SBATCH --output=earth_hole_node_%j.out
set -euo pipefail
unset PIP_CONFIG_FILE PYTHONPATH EBPYTHONPREFIXES     # the .venv has its own CPython; Alliance's Python paths stay out
cd "$SLURM_SUBMIT_DIR"
source "${EARTH_HOLE_ENV:-.venv}/bin/activate"
export OMP_NUM_THREADS=12
pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu bash scripts/narval/worker.sh > earth_hole_node_${SLURM_JOB_ID}_gpu$gpu.out 2>&1 &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done     # the job fails if any worker failed
exit $status
