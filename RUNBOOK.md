# Runbook

Commands and operating procedures for this repo.

## Environment

<!-- How to get a working environment: interpreter, virtualenv path, install
command. Agents use the exact interpreter named here. -->

Use `.venv/bin/python` for every command. Install dependencies with
`.venv/bin/python -m pip install --no-cache-dir -r requirements.txt`, then
`.venv/bin/python -m pip install --no-deps --no-build-isolation -e .`.
See `README.md` for platform details and interactive viewer setup.

## Tests

<!-- The targeted command and the full command, with expected runtime, so an
agent can choose the cheap one during development and the slow one before a
handoff. -->

```bash
# targeted analytical validation
.venv/bin/python -m pytest -q tests/test_smoke.py::test_pendulum_converges

# Original CPU checks (about 20 seconds with warm compilation caches)
.venv/bin/python -m pytest -q tests/test_smoke.py -k 'not cuda_graph'

# Full suite, including NewtonEarth GPU isolation and graph checks (several minutes)
.venv/bin/python -m pytest -q
```

## Common tasks

<!-- Build, lint, format, run, evaluate. One line each. -->

```bash
# Complete the planned experiment sequence
bash scripts/run_experiments.sh results/final

# Separate construction study; includes Newton finite differences and refined checks
bash scripts/run_newton_earth.sh

# A single coupled GPU task
.venv/bin/python -m newton_demo.cable --device cuda:0 --graph on

# Rebuild figures from recorded results
.venv/bin/python -m newton_demo.plot --input results/final
```

The first run compiles Warp kernels and can take several minutes. Inspect the
individual `run.log` and `metrics.json` files for benchmark failures or skipped
capabilities. Keep GPU benchmark processes sequential for useful timing comparisons.

## Generated artifacts

Git contains source, configuration, plans and written reports. `results/`,
datasets, checkpoints, recordings, profiler traces and logs are ignored.
Commands that inspect or summarize saved artifacts require the corresponding
simulation/data-generation commands first. Historical paths in the reports
refer to local experiment outputs, not files included in a fresh clone.

## Articulated excavation

Use `.venv/bin/python` and `requirements-articulated.txt`. The primary spec is
`SPECS/newton_earth_articulated_plan.md`; model assumptions are documented in
`docs/earth_articulated_physics.md`. Do not change the old bucket-only task to
run the articulated experiment.

```bash
.venv/bin/python -m newton_demo.earth_articulated.cli simulate --output results/earth_articulated_corrected/my_run
.venv/bin/python -m newton_demo.earth_articulated.cli plot --run results/earth_articulated_corrected/my_run
.venv/bin/python -m newton_demo.earth_articulated.cli replay --run results/earth_articulated_corrected/my_run --viewer gl --record
.venv/bin/python -m newton_demo.earth_articulated.cli validate --check physics --output results/earth_articulated_corrected/my_physics_check
.venv/bin/python -m newton_demo.earth_articulated.cli validate --check worlds --output results/earth_articulated_corrected/my_world_check
.venv/bin/python -m newton_demo.earth_articulated.cli benchmark --config configs/earth_articulated/benchmark.json --output results/earth_articulated_corrected/my_benchmark
```

Physics requires CUDA. One process owns GPU physics at a time. Native GL uses
headless software EGL device1 on this cloud host; replay is CPU rendering of
saved actual poses/particles. Keep rendering/training out of dedicated timing
runs. A failed sparse-grid capacity check is a failed run, not a data label.
Fine-grid leakage or other numerical failures remain visible in result metadata.
World validation writes both the original particle-label repeatability result
and the separately amended aggregate/isolation assessment. Passing the latter
does not erase a failed particle-label check or demonstrate convergence.

Training/reproduction uses two Latin-hypercube blocks, not one combined LHS:

```bash
.venv/bin/python -m newton_demo.earth_articulated.dataset --samples 32 --world-count 32 --seed 42 --output results/earth_articulated_corrected/pilot_k6
.venv/bin/python -m newton_demo.earth_articulated.dataset --samples 128 --world-count 32 --seed 43 --pilot results/earth_articulated_corrected/pilot_k6 --output results/earth_articulated_corrected/dataset_k6
.venv/bin/python -m newton_demo.earth_articulated.surrogate --dataset results/earth_articulated_corrected/dataset_k6 --output results/earth_articulated_corrected/surrogate_k6 --seed 7
.venv/bin/python scripts/run_articulated_searches.py --seeds 3,7,19
.venv/bin/python -m newton_demo.earth_articulated.reporting
```

For K8, add `--num-spline-points 8` to both collection commands and use separate
`pilot_k8`, `dataset_k8`, `surrogate_k8` paths. Run its search with
`--spline-count 8 --methods surrogate --seeds 3`. The default FD budget formula
is sized for K6; changing dimensions requires compatible probe count/batch and
budget settings, rather than silently reducing its number of Newton calls.
Search `--resume` skips completed summaries only; reuse the same source/config
and checkpoint. Change output root for a new experiment. Do not train one model
across arbitrary machine parameters or spline dimensions without adding those
features and regenerating the dataset.

After searches complete, compare selected paths at the already tested numerical
reference and build final summaries:

```bash
.venv/bin/python -m newton_demo.earth_articulated.refine
.venv/bin/python -m newton_demo.earth_articulated.reporting
.venv/bin/python -m pytest tests/test_earth_articulated.py tests/test_articulated_leakage.py tests/test_articulated_reconciliation.py -q
.venv/bin/python -m pytest tests/test_newton_earth.py tests/test_smoke.py -q
```

The first command requires a saved `refined_baseline/config.json` under the
selected root. That baseline uses 30 mm grid, 2.5 ms coupling, 0.625 ms rigid step,
100 MPM iterations and32768 cells per world, with all physical parameters and
9.4s horizon unchanged. Use a config JSON overriding those five simulation keys
and run `cli simulate` to reproduce it. Validation is additional compute, not
part of the168-call search budget. Do not interpret a coarse-grid improvement
as a converged physical result when the reference disagrees.

The exact reference preset is now also provided, so its baseline command is:

```bash
.venv/bin/python -m newton_demo.earth_articulated.cli simulate --config configs/earth_articulated/refined.json --output results/earth_articulated_corrected/refined_baseline
```

Every new saved run includes `parameters.json` (one vector per simulated world).
To rerun an optimized trajectory with actual physics, use its saved configuration
and parameters, then plot or record the result:

```bash
.venv/bin/python -m newton_demo.earth_articulated.cli simulate --config results/earth_articulated_corrected/optimization_k6/surrogate_seed3/best/config.json --parameters results/earth_articulated_corrected/optimization_k6/surrogate_seed3/best/parameters.json --output results/earth_articulated_corrected/reproduced_best
```

A one-dimensional JSON vector is also accepted and replicated over the requested
world count. Native live path overlays use that same supplied vector. Changing
objective weights alone does not require retraining physical metric predictions;
changing the machine/material/trajectory representation does.

An extra data-only reference isolates the benefit of optimization beyond picking
the best offline sample; it reuses data and adds one N=1 call per spline count:

```bash
.venv/bin/python -m newton_demo.earth_articulated.refine --data-only
```

These are additional reference calls, outside each 176-call method comparison.
Do not combine results with different objective weights/machine/material/hydraulic
settings in one comparison root; the report command checks those sections.

After all nine K6 searches and numerical-reference checks are complete, export
actual recorded motion (no additional physics calls):

```bash
.venv/bin/python -m newton_demo.earth_articulated.deliver
```

This selects the best verified K6 surrogate run and the best verified K6 run
across methods, writes selection metadata and physical plots, renders native
Newton GL recordings, and decodes all videos as a file-integrity check.
If a feasible K8 search exists, it also exports `optimized_k8/recording/`.
`baseline_vs_surrogate.mp4` places the unchanged baseline on the left and the
best surrogate result on the right, using equal cameras/timestamps/frame rates.
Selection is best-of-seeds for a demo; method comparisons report all seeds.
An interrupted export can be resumed with the same command: it reuses a video
only when the raw trajectory hash, completion metadata and full decoded frame
count match. This applies to the unchanged camera/export settings of this study;
use a new output directory when changing visualization settings.
These are nominal-preset selections. All four selected paths fail at least one
constraint in the current finer-reference check, and the K8 nominal is invalid.
Completion of a simulation command is not a feasibility certificate: inspect
`valid_physics`, `feasible` and `failure_reasons` in `metrics.json`. Invalid
baselines keep a null objective and undefined improvement in the summary.

Regenerate comparison/diagnostic figures and CSVs without any new physics:

```bash
.venv/bin/python -m newton_demo.earth_articulated.reporting
.venv/bin/python scripts/plot_articulated_reconciliation.py --run results/earth_articulated_corrected/optimized_surrogate
```

Reporting includes fixed-phase comparisons, strict cavity/inner-skin counts,
objective terms, new-proposal feasibility and seeded proposal-origin attribution.

Search settings can be changed without retraining physical predictions. Pass
`optimize --search-config path.json` with, for example:

```json
{"optimization": {"fd_steps": 8, "newton_search_budget": 264},
 "surrogate": {"optimizer_restarts": 32, "optimization_steps": 200}}
```

The FD example obeys `8 + 8*(24+8) = 264` for K6. CEM budgets must divide its
population size; every physical batch is charged. Only `optimization` settings
and the surrogate's restart/step/margin search settings are accepted here.
Machine, material, trajectory representation and model architecture remain tied
to the dataset/checkpoint. `cli optimize --config` is an alias for this search
config; it does not silently override the physics of a trained surrogate.
The frozen comparison protocol uses the nominal defaults, not these examples.


Check preserved sources and the completed delivery without running physics:

```bash
.venv/bin/python scripts/validate_articulated_delivery.py --sources-only
.venv/bin/python scripts/validate_articulated_delivery.py
.venv/bin/python scripts/validate_articulated_delivery.py --run-tests
```

The full check reads the saved clean pytest process status/JUnit report, all
ten search summaries, invalid K8 nominal, refined failures and native recordings.
It checks the generated reporting outputs, including the null nominal; it does
not invoke `reporting.report()` or create a synthetic reporting test case.
It decodes every MP4 and rechecks raw-state hashes. Add `--run-tests` to
rerun the full CPU/GPU suite and record its actual process exit status; run this
without concurrent GPU experiments or rendering. It writes
`results/earth_articulated_corrected/final_validation.json`; it does not replace
physical validation or establish numerical convergence.


## Hole excavation study

Spec `SPECS/newton_earth_hole_plan.md`, batches `TASKS/newton_earth_hole.md`,
measurements `PROGRESS.md`. Outputs go under `results/earth_hole/`. Run one GPU
job at a time.

```bash
# Hole metrics against synthetic scenes (CPU, about 25 seconds)
.venv/bin/python -m newton_demo.earth_hole.cli validate --check target --output results/earth_hole/target_validation

# Contact diagnostics on the preserved 3R machine (GPU). Stages reuse finished cases found on disk,
# except `reproduce`, which always reruns its 8 runs (about 11 minutes).
for stage in reproduce variability repair sweep leak geometry scenes depth qualify watertight; do
  .venv/bin/python -m newton_demo.earth_hole.cli diagnose --stage $stage --output results/earth_hole/numerics/contact
done
.venv/bin/python -m newton_demo.earth_hole.cli validate --check contact --output results/earth_hole/numerics/contact

# Four-joint machine in air, then a native recording of the saved states
.venv/bin/python -m newton_demo.earth_hole.cli simulate --config configs/earth_hole/air.json --output results/earth_hole/air
.venv/bin/python -m newton_demo.earth_hole.cli replay --run results/earth_hole/air/reference --viewer gl --record

# One scoop, swing, dump and return in soil (GPU, about 2 minutes), then its recording (CPU)
.venv/bin/python -m newton_demo.earth_hole.cli simulate --config configs/earth_hole/single_cycle.json --output results/earth_hole/pilot/nominal_40mm
.venv/bin/python -m newton_demo.earth_hole.cli replay --run results/earth_hole/pilot/nominal_40mm/scoop --viewer gl --record
# A pilot variant: any part of the configuration can be overridden with a JSON object
.venv/bin/python -m newton_demo.earth_hole.cli simulate --config configs/earth_hole/single_cycle.json \
  --override '{"simulation": {"grid_spacing_m": 0.03, "particle_spacing_m": 0.01, "coupling_dt_s": 0.0025, "rigid_dt_s": 0.000625, "mpm_iterations": 100, "cells_per_world": 65536}}' \
  --output results/earth_hole/pilot/refined_30mm
# Check of the single-cycle pilots (CPU, reads `<case>/summary.json` of the eight cases named in `pilot_report.CASES`)
.venv/bin/python -m newton_demo.earth_hole.cli validate --check pilot --output results/earth_hole/pilot

# Table and figure of the single-stroke pilots `stroke_*` (CPU, about 3 minutes; each run's command is in its log)
.venv/bin/python -m newton_demo.earth_hole.cli validate --check strokes --output results/earth_hole/pilot

# Several cycles chosen by the stroke heuristic from the measured terrain, no soil reset (GPU, about 2 minutes per cycle)
.venv/bin/python -m newton_demo.earth_hole.cli simulate --method heuristic --config configs/earth_hole/pilot.json --output results/earth_hole/pilot/heuristic_fourth
# The same heuristic on an off-axis ellipse
.venv/bin/python -m newton_demo.earth_hole.cli simulate --method heuristic --config configs/earth_hole/pilot_offaxis.json --output results/earth_hole/pilot/heuristic_offaxis
# Every saved episode's cycles and final state measured again with the current metric code (CPU, a few minutes)
.venv/bin/python -m newton_demo.earth_hole.cli validate --check episodes --output results/earth_hole/pilot

# Soil presets: slump, plate drag and plate press for three friction values at two settings (GPU), then the check (CPU)
.venv/bin/python -m newton_demo.earth_hole.cli sweep --check soils --config configs/earth_hole/single_cycle.json --output results/earth_hole/soils
.venv/bin/python -m newton_demo.earth_hole.cli validate --check soils --output results/earth_hole/soils
# Numerics: the frozen stroke of `configs/earth_hole/numerics.json` with one factor changed per case, each case in its
# own process (GPU; skips cases already on disk), then the comparison with the nominal case (CPU)
.venv/bin/python -m newton_demo.earth_hole.cli sweep --check numerics --output results/earth_hole/numerics
.venv/bin/python -m newton_demo.earth_hole.cli validate --check numerics --output results/earth_hole/numerics

# Continuation: save/restore and branching of a running episode at 2 and 4 worlds, graphs on and off (GPU, one
# process per case), then the checks (CPU)
.venv/bin/python -m newton_demo.earth_hole.cli sweep --check continuation --output results/earth_hole/continuation
.venv/bin/python -m newton_demo.earth_hole.cli validate --check continuation --output results/earth_hole/continuation

# Throughput: approach and cut of the frozen stroke at 1, 4, 8, 16 and 32 worlds, three fresh processes each (GPU)
.venv/bin/python -m newton_demo.earth_hole.cli benchmark --worlds 1,4,8,16,32 --repeats 3 --output results/earth_hole/benchmark

# Batch 8: two-cycle open-loop plans, heuristic against direct Newton CEM from one saved bed (GPU). Pair scene seeds
# across methods with --override; --seed is the optimizer seed.
.venv/bin/python -m newton_demo.earth_hole.cli compare --methods heuristic,cem_open --config configs/earth_hole/search_pilot.json \
  --seed 0 --override '{"simulation": {"seed": 1}}' --output results/earth_hole/search/seed_1

# Batch 9: transitions from branched worlds (half perturbed heuristic, half random, 8 cycles each, 16 worlds), one run per
# scene seed kept apart from the pilot and study scenes, then the ensemble on all three files (CPU)
for scene in 101 102 103; do
  .venv/bin/python -m newton_demo.earth_hole.cli collect --config configs/earth_hole/dataset_pilot.json --runs 1 --seed $scene \
    --override "{\"simulation\": {\"seed\": $scene}}" --output results/earth_hole/dataset/scene_$scene
done
.venv/bin/python -m newton_demo.earth_hole.cli train --seed 7 --output results/earth_hole/surrogate/pilot \
  --dataset results/earth_hole/dataset/scene_101/transitions.npz --dataset results/earth_hole/dataset/scene_102/transitions.npz \
  --dataset results/earth_hole/dataset/scene_103/transitions.npz
# Its checks: spread against error, error by cycle index, learning curve and leave one bed out, each refit on the
# CPU, with a size-matched control per bed; writes checks.json and surrogate_checks.png into the training folder (about 10 minutes)
.venv/bin/python -m newton_demo.earth_hole.cli validate --check surrogate --output results/earth_hole/surrogate/pilot

# Batch 10: surrogate search verified in Newton (open loop), paired with the heuristic on the same bed
.venv/bin/python -m newton_demo.earth_hole.cli compare --methods heuristic,surrogate_open --config configs/earth_hole/mpc_pilot.json \
  --seed 0 --override '{"simulation": {"seed": 42}}' --output results/earth_hole/search/surrogate_seed_42

# Batch 11: whole episodes under the same rules, one process per method; `reexecute` runs an episode's executed
# actions again with particle snapshots for recording
for method in heuristic_episode surrogate_mpc cem_mpc; do
  .venv/bin/python -m newton_demo.earth_hole.cli compare --methods $method --config configs/earth_hole/mpc_pilot.json --seed 0 \
    --override '{"simulation": {"seed": 42}}' --output results/earth_hole/mpc/pilot_42
done
.venv/bin/python -m newton_demo.earth_hole.cli reexecute --run results/earth_hole/mpc/pilot_42/cem_mpc --output results/earth_hole/mpc/pilot_42/cem_mpc_recorded
# One video of the whole re-executed episode, every saved cycle in order
.venv/bin/python -m newton_demo.earth_hole.cli replay --run results/earth_hole/mpc/pilot_42/cem_mpc_recorded \
  --output results/earth_hole/mpc/pilot_42/cem_mpc_recorded/video --record

# Batch 12: the frozen study (one process per episode, resumable), every episode re-executed open loop at the refined
# setting (one process each), and the tables and figures (study.png, study_progress.png, study_prediction.png,
# study_sections.png) from what has finished
.venv/bin/python -m newton_demo.earth_hole.cli study --config configs/earth_hole/study.json --output results/earth_hole/study
.venv/bin/python -m newton_demo.earth_hole.cli study --refined --output results/earth_hole/study
.venv/bin/python -m newton_demo.earth_hole.cli study --report-only --output results/earth_hole/study

# Batch 13: every results path that earth_hole_report.md cites exists, and every cited video decodes to its recorded frames
.venv/bin/python -m newton_demo.earth_hole.cli validate --check artifacts --document earth_hole_report.md --output results/earth_hole/artifacts

# Tests: CPU only, then the GPU checks (two contact runs, one soil cycle, two heuristic cycles, continuation, planner)
.venv/bin/python -m pytest -q tests/test_earth_hole_target.py tests/test_earth_hole_robot.py tests/test_earth_hole_contact.py tests/test_earth_hole_episode.py tests/test_earth_hole_dig.py tests/test_earth_hole_numerics.py tests/test_earth_hole_planning.py tests/test_earth_hole_surrogate.py tests/test_earth_hole_mpc.py -k "not gpu"
.venv/bin/python -m pytest -q tests/test_earth_hole_contact.py tests/test_earth_hole_episode.py tests/test_earth_hole_dig.py tests/test_earth_hole_continuation.py tests/test_earth_hole_planning.py -k gpu
```

The `reproduce` stage needs the preserved runs under
`results/earth_articulated_corrected/`. The full `sweep` stage takes about 80
minutes on the A100 because its three fixed-cloud grid cases use a 1.25 ms
coupling step with 200 MPM iterations. Replay renders on the CPU through
software EGL device 1 and does not touch the GPU. For soil runs it draws only
the particles that can be seen (those with fewer than ten particles above them
in their own or a neighbouring column two spacings wide), and the saved
particle snapshots are rounded to 0.1 mm. Metrics never use the
snapshots. Every pilot writes the exact command it ran to
`results/earth_hole/pilot/<case>.log`.

### The study on a cluster (Narval, Alliance)

Several workers, one per GPU, share `results/earth_hole/study`. A worker takes
a task by creating its claim file (`<method>.claim`, `<method>_refined.claim`,
`<source>_recorded.claim/`), which only one process can create. Each worker
runs study episodes until none is left, then the recording re-executions, then
the refined re-executions. In the refined step it waits for episodes that
other workers are still running. Every ledger entry records the host, Slurm
job and GPU index of its episode. The report keeps timings from different
machines apart, because the same GPU model on another machine has a different
CPU and file system.

Narval compute nodes have no internet, so the environment is built on a login
node. Alliance's Python refuses manylinux wheels from PyPI, and its wheelhouse
has no Newton or MuJoCo-Warp and Warp only up to 1.14. `setup_env.sh` therefore
installs `uv` (static binary, checksum checked) and a standard CPython 3.12.3
into the repository's `.venv`, then the workstation's exact versions from
`scripts/narval/requirements.txt`. The only package left out is open3d, whose
wheel needs glibc 2.35 (Narval has 2.34) and which only Newton's examples use.
Job scripts load no Alliance Python module.

Results are not in git. Copy the three inputs from the workstation:
`results/earth_hole/study` (manifest, ledger and finished episodes),
`results/earth_hole/mpc/pilot_42` (recording sources) and
`results/earth_hole/surrogate/pilot/ensemble.pt` (the learned model). The
worker also renders `results/earth_hole/pilot/heuristic_fourth` if it is
copied. For `check.sbatch`, also copy
`results/earth_hole/pilot/nominal_40mm/scoop` (`config.json`,
`trajectory.npz`). A worker renders each recording re-execution with
`replay --run <source>_recorded --output <source>_recorded/video --record`, the
command shown above for the workstation, and the frozen heuristic episode with
`replay --run results/earth_hole/pilot/heuristic_fourth --output
results/earth_hole/pilot/heuristic_fourth/video --record`. Use the array job when episodes are
timed: in `node.sbatch` every worker renders through EGL device 0, which may be
another worker's GPU.

```bash
bash scripts/narval/setup_env.sh                                          # login node, once (.venv in the repository)
sbatch --account=<allocation> scripts/narval/check.sbatch                 # driver, Warp, tests, one GPU cycle, EGL replay
sbatch --account=<allocation> --array=1-4 scripts/narval/worker.sbatch    # four single-GPU workers
sbatch --account=<allocation> scripts/narval/node.sbatch                  # or: one job, one node, four GPUs
# After every worker has finished: the report (reads results only; a plain `study` run would restart unfinished episodes)
python -m newton_demo.earth_hole.cli study --report-only --output results/earth_hole/study
```

A job that ends before its task finishes leaves the claim behind. Delete that
claim before resubmitting (`rmdir` for the recording claim folders), and
cancel workers that are waiting on it. Warp's kernel cache is
`.venv/cache/warp`, shared by all jobs. Copy the workstation's
`.venv/cache/warp` there before the first job, so the first timed episode does
not include kernel compilation. Wall times and latencies are summarised and
paired only within one machine (`CC_CLUSTER`, else the host name). Replay
reads `EARTH_HOLE_EGL_DEVICE` to choose the EGL device on another machine.
`scripts/narval/requirements.txt` pins the workstation's exact package versions.

### Check of the cycle without dumping (second hole design, passed on Narval 2026-12-13, job 12287179)

Requirement R9 of the draft `SPECS/newton_earth_hole_v2_plan.md`. A cycle is
approach, cut and curl (`dig.cycle_without_dump`). The bucket's load is then
taken out of the simulation (`Episode.remove_particles`). The check runs two
worlds, two strokes each, and writes
`results/earth_hole_v2/removal_check/removal_check.json`. It needs no copied
results. `episode.py` changed, so Warp compiles that module again on the first
run.

```bash
sbatch --account=<allocation> scripts/narval/removal_check.sbatch   # Narval: CPU tests, the check, a video of world 0
# Or on a GPU workstation:
.venv/bin/python -m pytest -q tests/test_earth_hole_removal.py
.venv/bin/python -m newton_demo.earth_hole.cli validate --check removal \
  --config configs/earth_hole/removal_check.json --output results/earth_hole_v2/removal_check
```

The command exits 0 only if every check passes. The checks and their limits
are in `src/newton_demo/earth_hole/removal.py`.

### Check of the cylinder-fit rule on a CPU

Use a Python 3.12 environment with the repository dependencies. This command
moves synthetic particles by hand and runs no simulation. It writes
`results/earth_hole_v2/cylinder_check/cylinder_check.json`, including the fill
share across centre and bottom offsets for base depths of 0.05, 0.10, 0.15,
0.20 and 0.25 m. It uses the pilot's 13.33 mm particles on an off-grid surface.
The report separates round-edge error at zero and 6.67 mm wall clearance,
and includes a wider and deeper cone, a short hole, loose soil with a shallow
cut and a cut 90 mm below the cylinder bottom, removed soil and a known rim mass.

```bash
PYTHONPATH=src python -m newton_demo.earth_hole.cli validate --check cylinder \
  --config configs/earth_hole_v2/target.json --output results/earth_hole_v2/cylinder_check
```

The command exits 0 when all ten checks pass. Each base depth has 25 centre
and bottom offset combinations, except 0.25 m, where five offsets extend
below the bed floor and are recorded as skipped. The report records the
particle clearances used to construct empty cylinders. It separately records
cuts made by particle centre, which can leave real soil across the bottom
and do not measure the numerical floor. The particle reading counts every
particle not marked removed, including sparse soil above a deep floor. Cubes
are clipped to the cylinder's vertical interval before their volumes are spread
over metric columns. The resting-soil filter applies only to rim mass.
For an empty cylinder the round-edge error only raises the reading: a vertical wall at the radius
reads 0.75 to 1.46 % for zero true fill in this sweep, so a true fill of 1.5 to
1.9 % can fail the 2 % rule.
The score's energy reference is 5,000 J of quasi-static estimated energy. Its
fill penalty weight is provisional and is not connected to a planner yet.

## Articulated GPU throughput study

See `earth_throughput_report.md` for the complete protocol, timing scope and
reproduction commands. All GPU jobs must run sequentially for comparable timings.
The measurement driver freezes its resolved config, script and physics hashes;
reuse an output directory only to resume that exact protocol. Use a new directory
for a changed experiment. `requirements-throughput.txt` adds NVML/psutil/NVTX and
CuPy CUDA 12 reference tests inside .venv; the installed CPU-only PyTorch is retained.
The main sweep uses graph-enabled 1–256 worlds with graph, CPU-affinity and monitor
controls. Separate profiles use 1,32,40,48,128 worlds and are excluded from throughput.
Postprocessing and saved-artifact validation commands are in the report.
