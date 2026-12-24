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

The command exits 0 when all twelve checks pass. Each base depth has 25 centre
and bottom offset combinations, except 0.25 m, where five offsets extend
below the bed floor and are recorded as skipped. The report records the
particle clearances used to construct empty cylinders. It separately records
cuts made by particle centre, which can leave real soil across the bottom
and do not measure the numerical floor. The particle reading counts every
particle not marked removed, including sparse soil above a deep floor. Cubes
are clipped to the cylinder's vertical interval before their volumes are spread
over metric columns. Rim mass counts every particle not marked removed that
started within the cylinder and ends in the metric grid outside its footprint.
Soil left inside the hole and soil brought up from below the cylinder bottom
do not count as rim soil. No airborne filter is used for this metric.
For an empty cylinder the round-edge error only raises the reading: a vertical wall at the radius
reads 0.75 to 1.46 % for zero true fill in this sweep, so a true fill of 1.5 to
1.9 % can fail the 2 % rule.
The score's energy reference is 5,000 J of quasi-static estimated energy. Its
fill penalty weight is provisional and is not connected to a planner yet.

### Matched single-stroke lip pilot

`lip_pilot` runs blunt, chamfer and wedge lips in that order on the first study's
bed. The chamfer has zero extension and a 5 mm front edge, cut inside the blunt
outline. The wedge extends the plate underside 50 mm and has a 5 mm edge. It
makes a deeper and longer cut, so its adoption is left to the user. The chamfer
is smaller than the 40 mm grid and may show no effect.

Each lip runs eight untouched worlds: swing 0.0 and 0.3 rad at lip depths 75,
30, 45 and 60 mm, in that order. World 0 is the 75 mm stroke at zero swing. The
lip end radius is 0.81 m and the run is 0.23 m. All three lips use the blunt
run's settled surface heights to build identical references, with the same
seed. Two 0.5 s holds precede removal of soil more than 0.15 m above each
world's settled surface, followed by one 0.5 s hold.

The rim window is a cylinder 0.3 m in diameter and 0.20 m deep. Its bottom
includes the deepest reference outline of every lip and stays above the
metric grid floor. Rim soil counts particles originating inside that cylinder.
Each lip saves every world's initial settled particles in `settled_bed.npz`.
Together with the final particles in `cycle_04_rest_after_removal/trajectory.npz`,
these allow a different window to be measured without repeating the simulation.
Worlds do not settle to identical beds. World 0's bed is also in the replay files.

```bash
sbatch --account=<allocation> scripts/narval/lip_pilot.sbatch
# Or on a GPU workstation:
PYTHONPATH=src python -m newton_demo.earth_hole.cli validate --check lip \
  --config configs/earth_hole_v2/lip_pilot.json --output results/earth_hole_v2/lip_pilot
for lip in blunt chamfer wedge; do
  PYTHONPATH=src python -m newton_demo.earth_hole.cli replay \
    --run "results/earth_hole_v2/lip_pilot/$lip" --output "results/earth_hole_v2/lip_pilot/$lip/video" --record
done

# CPU code-path test only. Use a Python 3.12 environment with Newton and Warp.
# -O bypasses the CUDA assertion. This intentionally exits 1: it is not a GPU
# qualification and runs only the first two strokes, both 75 mm deep.
# The coarse blunt stroke can fail soil_below_floor; keep that failure and its limits.
PYTHONPATH=src python -O -m newton_demo.earth_hole.cli validate --check lip \
  --config configs/earth_hole_v2/lip_pilot.json \
  --override '{"simulation":{"device":"cpu","particle_spacing_m":0.04,"world_count":2,"mpm_iterations":10}}' \
  --output /tmp/earth_hole_lip_cpu
PYTHONPATH=src python -m pytest -q -p no:cacheprovider tests/test_earth_hole_v2_lip.py \
  tests/test_earth_hole_v2_cylinder.py tests/test_earth_hole_removal.py \
  tests/test_earth_hole_dig.py tests/test_earth_hole_robot.py
```

`lip_pilot.json` contains the three tables, means, limits and adoption decision.
Each completed lip is also written immediately to `lip_pilot_<lip>.json`, so a
later lip failure does not lose its rows. JSON calls the fill figure
`rim_window_fill_fraction`; the printed table labels it as the 0.20 m rim-window
fill. It is not the fill of the study's 0.10 m pass cylinder.
Every row reports the deepest outline reach along the reference and the radius
of its lowest point at the end of the level run. Radius is projected into the
stroke's arm plane. These are reference geometry, not simulated terrain.
Each row reports rim / (rim + bucket load); each lip reports the mean of those
stroke shares. Zero displacement gives null. Energy covers the dig cycle and
is a quasi-static estimate, not measured consumption.

`adopt_bevel` refers only to the chamfer. Adoption requires at least 30 % less
mean rim soil, less than 10 % mean bucket-load loss, all blunt and chamfer
strokes feasible and valid, and the chamfer's sampled solid-crossing gate.
`adopted_lip` is `chamfer` or `blunt`. The wedge reports the same two ratios in
`wedge_meets_ratios`, and its gate and table validity separately. It always
sets `wedge_needs_user_decision` to true. CPU and partial-table runs cannot
adopt the chamfer. The command exits 0 only for three complete, feasible and
valid GPU tables, regardless of adoption ratios or the sampled crossing gates.

The pilot repeats the existing wall-passage and floor-exit monitors in every
world at the 5 ms coupling cadence. It reports box-slab depth but does not
apply the first study's 6.25 mm penetration gate or rerun the full contact
qualification matrices. Rest momentum residuals are reported but do not gate
rest validity, as in `removal.py`. For chamfer rows,
`maximum_wall_slab_depth_m` still treats the cut-away triangle as wall. Its
roughly 8 mm reading must not be read as penetration of the chamfer solid.

For each bevel, `runs.<lip>.solid` reports the deepest particle centre inside
the solid, unique gated crossing mass and tip-pass mass from world 0's snapshots.
The tested solid runs from the tip at x = -t/2 - length to x = 0 in lip coordinates, across the
full plate width, between the underside and sloping top. For the chamfer this
is the plate's remaining front region. Depth is the perpendicular distance to
the nearest top, underside, tip or side face. The x = 0 plane only bounds the
sample region, so it is not a free face in the depth calculation.

A side change is sampled above the sloped top and then below the underside,
or the reverse, with only in-solid samples between. It is gated if both side
samples are at least 6.25 mm behind the tip face and at least 6.25 mm inside
both side faces. The side condition is `|y| <= width/2 + thick - 0.00625`.
It also gates if an intervening sample is more than 6.25 mm inside the solid.
One quarter-wall reference sets all three margins. Other side changes are
tip passes. Each category counts unique particles; separate events can put a
particle in both categories. State continues across the dig and rests.
Removed particles are excluded. A 65 ms sample can miss a fast crossing.
Snapshot positions are quantized to 0.1 mm. This does not qualify continuous
passage or other worlds.

The chamfer gate covers only the rear 6.25 mm of the 12.5 mm chamfer. A leak
through the front half reads zero gated mass and counts as a tip pass.
Synthetic chamfer leaks read 0 to 49 % of their true mass on the gate, and
1.3 to 40 % with a realistic exit under the plate. The low readings occur at
a 20 mm/s drift along the plate, and the measured median drift of soil there
is 14 to 18 mm/s. A passing gate therefore gives no upper bound on a chamfer
leak. Leaks that read 8 to 40 % are bounded at roughly 2.5 to 13 % of peak
cavity mass. The tip-pass comparison below has no limit and is not a complete
count either: 10 to 31 % of synthetic chamfer leaks are neither gated nor tip
passes. The wedge gate reads 79 to 84 % of a synthetic leak. On 2026-12-14
the user accepted chamfer adoption on the rear-half check. That was before the
range above was corrected (an earlier note said 8 to 48 %), so `adopt_bevel`
needs the user's confirmation: `chamfer_adoption_needs_user_confirmation` is
true in `lip_pilot.json`. The gate rule and adoption criteria stay unchanged.

The final chamfer check subtracts the blunt run's gated mass in the chamfer
region from the chamfer's gated mass. That excess must be at most 1 % of the
chamfer run's world-0 peak cavity mass over the dig and rests. A negative
excess passes. A missing mass fails. The control comes from the same pilot,
under `runs.blunt.bevel_region_controls.chamfer`. The wedge gate uses its
absolute mass and its own peak cavity mass. Its region is open space on the
blunt bucket, so the blunt wedge reading is not a baseline.
`wedge_needs_user_decision` stays true.

`comparisons.<lip>.solid_crossing` records the absolute mass and fraction,
peak cavity mass and 1 % limit. The chamfer entry also records the blunt
control's mass and fraction, the excess mass, and the excess divided by the
chamfer peak. The control fraction uses the blunt peak, which is also saved.
The per-lip JSON files are written as each run returns. Their solid summaries
and blunt controls contain absolute readings, tip passes and sample series,
without pass flags or limits. The excess check belongs to `lip_pilot.json`.

`limits.chamfer_gate_covered_length_m` is 0.00625 and `limits.chamfer_length_m`
is 0.0125. `limits.chamfer_gate_coverage_note` and the top-level
`chamfer_crossing_coverage_note` state the coverage and dated user decision.
Each per-lip solid summary's `note` states the chamfer and wedge coverage.

`comparisons.chamfer.solid_crossing` also reports `tip_pass_mass_kg`,
`blunt_control_tip_pass_mass_kg` and `tip_pass_excess_mass_kg`. The control is
the blunt run's tip-pass mass in the chamfer region. The excess is the
chamfer reading minus that control. Their fractions are
`tip_pass_fraction_of_peak_cavity_mass`,
`blunt_control_tip_pass_fraction_of_peak_cavity_mass` and
`tip_pass_excess_fraction_of_peak_cavity_mass`. All three use the chamfer
run's peak cavity mass. The wedge entry reports only its own `tip_pass_mass_kg`
and `tip_pass_fraction_of_peak_cavity_mass`, using its own peak cavity mass.
Missing readings give null. Both entries carry `tip_pass_note`: these readings
have no limit or pass flag and do not affect adoption.

The rule was fixed before any GPU run of this lip pilot. The old 2.5 mm
interior threshold and tip-only endpoint margin read 0.294 to 1.130 % on the
qualified blunt lip itself at the pilot resolution: 243,000 particles at
13.33 mm spacing. The chamfer region is inside that solid. Soil sliding down
past the front edge during curl reached 2.5 to 6.9 mm inside the outline;
some endpoints also lay within 6.25 mm of a side face. The coarse CPU runs
had centres only 1.1 to 2.2 mm deep and did not reveal this problem.

The table applies both rules to the first 8.5 s of cycle 1 in eight saved
first-study records. Peak cavity mass uses that same interval. The saved
records were read without changes. Counts match the reviewer's independent
`real_variants.py`, including its side margin. No new blunt reading exceeds
0.5 %. The maximum is 0.452 %.

| Record under `results/earth_hole/` | Peak cavity (kg) | Old particles | Old mass (kg) | Old / peak (%) | New particles | New mass (kg) | New / peak (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pilot/heuristic_fourth | 5.97940 | 12 | 0.044373 | 0.742 | 0 | 0.000000 | 0.000 |
| pilot/heuristic_offaxis | 6.19757 | 18 | 0.066560 | 1.074 | 2 | 0.007396 | 0.119 |
| study/round_medium/scene_7/heuristic_episode_recorded | 5.87586 | 15 | 0.055467 | 0.944 | 3 | 0.011093 | 0.189 |
| study/round_medium/scene_7/cem_mpc_recorded | 3.88271 | 6 | 0.022187 | 0.571 | 0 | 0.000000 | 0.000 |
| study/round_medium/scene_7/surrogate_mpc_recorded | 3.25407 | 8 | 0.029582 | 0.909 | 0 | 0.000000 | 0.000 |
| mpc/pilot_42/heuristic_episode_recorded | 5.96091 | 15 | 0.055467 | 0.931 | 1 | 0.003698 | 0.062 |
| mpc/pilot_42/cem_mpc_recorded | 3.76807 | 3 | 0.011093 | 0.294 | 0 | 0.000000 | 0.000 |
| mpc/pilot_42/surrogate_mpc_recorded | 3.27256 | 10 | 0.036978 | 1.130 | 4 | 0.014791 | 0.452 |

Replay draws the unchanged rigid boxes, saved particles and lip paths. Its green
bottom outline marks 0.20 m below the measured bed, its yellow outline marks
the inherited allowed top envelope, and its violet outline marks the inherited
spoil zone. All three are lifted 4 mm for visibility. These are legacy target
overlays, not a drawing of the bevel collider or
the study's pass cylinder. The pilot sets `target.overdepth_m` to 0 and
`site.floor_clearance_m` to 0.02 so the overlay target is valid with asserts on.
Only `target.make_target` reads those configuration keys; the pilot's physics
and rim measurements do not use them. The bevel changes the MPM collider only.
Inherited spoil metadata is retained because the shortened-reference builder
reads it; no dump or disposal metric is used. The Narval job requests one A100
for 1 h 30. Three videos have a 15 minute timeout each, reserving 45 minutes for tests and the three runs.
The job records CPU test failures and continues to the GPU pilot. Its final
exit status stays nonzero if tests or a later step fail. A local stub check
confirmed that a test exit of 7 still runs the pilot and three replay commands,
then exits 7. The lip tests gave 24 passed and 1 CUDA skip. The five-file command
above gave 58 passed, 3 CUDA skips and the known robot energy-sum failure at
`f9baf32` (2.50349785e-7 J at relative tolerance 1e-9).
The changed pilot completed a fresh two-world CPU run with 40 mm particles
and 10 MPM iterations under `codex/b2_fix3/cpu_dry_run/` in the delegated
scratch folder. It wrote all twelve cycle folders, three immediate per-lip
files and the final report with the excess fields. Both bevel masses and the
blunt chamfer control are zero. Both crossing gates pass. The overall command
exits 1 for the CPU device, partial tables and the existing coarse blunt
world-1 floor failure. All six rows' physical measurements match the prior
CPU run. Saved-array recomputation matches the crossing summaries and final
decisions. All twelve replay overlay checks pass with asserts on.
With `lip_bevel` absent, the first study's air and pilot configs match HEAD
exactly for collider meshes, outlines, references and floor-exit diagnostics.
GPU timing and MP4 rendering have not been checked for this pilot.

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

## Second hole design: fixed bed and full-cycle benchmark (Batch 4)

The fixed bed config is `configs/earth_hole_v2/scene.json`: 1.6 x 1.6 x 0.5 m,
floor -0.24 m, nominal surface 0.26 m. The original 40 mm benchmark used
547,200 particles per world. The current 30 mm nominal uses 1,280,000.
The machine and blunt bucket stay fixed. `PROGRESS.md` records the historical
floor/bounds audit. For the pending world-count measurement, use
`bed_grid30.sbatch` as documented under "30 mm nominal jobs before the freeze"
below. The following commands document the original full bed job; do not reuse
its populated `results/earth_hole_v2/bed` folder with the new config.

```bash
sbatch scripts/narval/bed_benchmark.sbatch
# Or each step in job order. Each floor case gets a fresh process.
PYTHONPATH=src python -m newton_demo.earth_hole.bed --check settled \
  --output results/earth_hole_v2/bed
PYTHONPATH=src python -m newton_demo.earth_hole.bed --check floor-base \
  --output results/earth_hole_v2/bed
PYTHONPATH=src python -m newton_demo.earth_hole.bed --check floor-lowered \
  --output results/earth_hole_v2/bed
PYTHONPATH=src python -m newton_demo.earth_hole.bed --check floor \
  --output results/earth_hole_v2/bed
PYTHONPATH=src python -m newton_demo.earth_hole.cli benchmark \
  --config configs/earth_hole_v2/scene.json --worlds 1,2,3,4,6,8 --repeats 3 \
  --output results/earth_hole_v2/bed/benchmark
```

Use a new output folder for a changed config/code/protocol. The benchmark
resumes case files already present. Its per-case JSON files contain the resolved
config. `benchmark.json` is updated after each case and records failures, total
seconds per cycle per world, stepping rates, and Warp GPU pool high-water GB.
The chosen count is the smallest within 5% of the best median total cycle cost.
Selection requires a complete CUDA-graph run with every world in every row
feasible and valid physics. The total includes copies, removal and metrics.
The stepping rate excludes them. Setup and initial settling are separate.
The no-dump benchmark is 10.5 simulated seconds (8.5 + 1 + 1). The first study's
config-free `benchmark` command still times its original 5.5 s approach/cut.

`settled.json` retains all raw first-study soil checks. Static momentum is
also checked against all collider impulse, since a resting empty arm has zero
soil impulse. The original 1% limit is used.

The floor check prepares already lowered ground. A level plate pushed down
vertically intruded 0.315 m into uncut soil and held the boom at its 2400 Nm
limit for about 30% of the CPU dig. That path has been removed. The normal
35-degree entry cannot reach the deepest cut from untouched soil.

After settling, the base case measures its original surface and freezes a box:
x = [-0.39, 1.10] m, y = [-0.45, 0.45] m, z = [surface - 0.20, surface + 0.10] m.
`Episode.remove_particles` takes out particles in that box. The lower case uses
the same saved bounds. Each rests in 1 s holds until the active soil's p99 speed
is at most 0.02 m/s, with a 10 s limit. Slumping is allowed. Ground is measured
on the existing 20 mm grid across the bucket width plus wall thickness, from
radius 0.61 to 1.64 m. The profile uses the highest supported ground across
that strip. The base case builds `dig.cycle_without_dump` from that measurement,
with end radius 0.81 m, run 0.23 m and requested lip depth 0.29 m below the
original surface. The lower case reuses the exact saved reference.

`floor_preparation.json` saves the bounds and base profile. `floor_reference.npz`
saves the reference. `floor_base.json` and `floor_lowered.json` are written when
each case ends. They report pit mass, rest speeds, the measured ground profile,
plate intrusion, tracking, torque saturation, energy, physics and the lowest
reference and actual bucket outline above the floor. Each stroke uses
`removal.dig_step`, including two 1 s holds. Plate intrusion is checked against
5 mm before running, including under `python -O`.

`--check floor` only reads the case files and writes `floor_check.json`. It
reports signed energy and each peak-torque change. A valid comparison requires
quiet prepared soil, feasible strokes, valid physics and a maximum pointwise
ground difference of at most 5 mm. GPU qualification also requires captured
graphs. Energy is a quasi-static estimate, not measured consumption.

Newton 1.8.0 requires `check_sparse_grid_rebuild_status()` after graph replay.
`bed.py` checks after settling, rests and the dig step. `benchmark.measure`
checks after its dig step. Newton retains failures until reset and raises on a
capacity or topology failure. The call synchronizes when it reads a status
buffer. The CPU behavior is recorded in `PROGRESS.md`.

The job runs CPU tests, the settled-bed check, the two floor processes, the
floor report, then the benchmark. A timeout during benchmark repeats leaves
the floor result intact. Every later step still runs after a failure. The final
nonzero status is saved in `exit_code.txt`. The job installs nothing and needs
no copied results.

The time estimate uses 36.02963 wall seconds per simulated second at eight
worlds. The benchmark costs 72 x 11.1 x 36.02963 / 8 = 3599.36 s. Each floor
case allows 0.6 + 10 + 10.5 = 21.1 simulated seconds. Scaling the lower bed by
47/38 particles gives 212.56 s for the pair. The settled check adds 7.21 s.
With 2.5 times that total and 1200 s for tests/compilation, the estimate is
10747.82 s, or 179.13 min. The request stays three hours. These are estimates.
GPU memory is estimated at 8.11 GB for eight worlds. This is not a bound.

CPU code-path checks use `python -O`, `simulation.device="cpu"`, a 0.04 m
grid and particle spacing, and 10 MPM iterations. Pin both spacings to retain
the original coarse fixture after the nominal scene changes to 30 mm:

```bash
--override '{"simulation":{"device":"cpu","grid_spacing_m":0.04,"particle_spacing_m":0.04,"mpm_iterations":10}}'
```

Use one world for the bed/floor, `--worlds 1,2 --repeats 1` for the benchmark,
and a scratch output folder. These are code-path tests, not GPU qualification
or timing results. The final floor report cannot pass GPU qualification on CPU.
The benchmark records CPU memory as null and chooses no GPU world count.

`removal.dig_step` uses 1 s holds before and after removal and returns records,
per-world metrics/checks and removed mass. Its `removed` argument is updated in
place. The original surface reading is frozen before pit removal. Pass the pit
mask into the dig step so that its mass accounting excludes all removed soil.
The legacy `validate --check removal` keeps its three 0.5 s holds and world-0
reference surface. `REST_S` and `rest`'s default remain 0.5 s for the frozen lip
pilot too. Repeating a particle-removal mask removes zero further mass. The
removal diagnostic also caps its p99.9 bed displacement at 1 mm absolutely.

The requested six-file CPU pytest run gives 67 passed, 3 CUDA skips and the
known HEAD robot energy-sum failure (2.50349785e-7 J). A separate focused run
passes 3 tests, including the added ground-difference rejection check. All ten
bed tests pass across these runs. The shell stub passes all-success and six
injected-failure cases. The CPU floor measurements are in `PROGRESS.md`.

The two CPU pit strokes are feasible with valid combined physics and 0 mm
plate intrusion. Their ground profiles differ by 16.379 mm, above the 5 mm
gate, so `floor_check.json` reports `valid_comparison=false`. The +0.136%
estimated-energy change is a code-path measurement. It does not establish
floor independence. The case commands exit 0; the report exits 1. Full-resolution
GPU ground agreement, physics, memory and timing remain unverified.

## Second hole design: cylinder heuristic episodes (Batch 5)

The current rule is recorded under "Three user decisions, 2026-12-14"
at the end of this entry. It supersedes the old 0.12 m load-gate step,
fixed 0.70 L m limit, 0.1 m episode centre and infeasible-cycle stop
described in the historical records below. Recorded GPU results stay
unchanged. The taper still uses 0.12 m as its reference depth.

Use the shallow 0.3 m by 0.10 m cylinder or deep 0.4 m by 0.25 m cylinder,
centred at [0.15, 0] m (swing radius 0.95 m), with the blunt lip. Budgets are 16 and 100 cycles.
The deep pit needs an estimated 213 to 287 kg including slopes and the
larger floor. The counts are provisional. No hole moves or shrinks itself.
The user confirmed the lip range on 2026-12-14: "from 1 cm under the surface down to 4 cm below the bottom, each bite at most 75 mm".

```bash
sbatch scripts/narval/heuristic_shallow.sbatch
sbatch scripts/narval/heuristic_deep.sbatch
# For a rerun of a commit whose tests already ran on Narval:
EARTH_HOLE_SKIP_TESTS=1 EARTH_HOLE_SKIP_VIDEO=1 sbatch scripts/narval/heuristic_deep.sbatch
# Manual runs also need a fresh output directory:
PYTHONPATH=src python -m newton_demo.earth_hole.cylinder_episode \
  --config configs/earth_hole_v2/heuristic_shallow.json \
  --output results/earth_hole_v2/heuristic_shallow_NEW_ID
```

Both skip switches default off. They independently skip CPU tests or video.
Scalar reporting always runs, before video, even after an episode timeout.
Later steps still run after a failed step, and the job retains nonzero status.
Each Slurm job uses a new job-id directory. Saved particles support offline
choice and metric recomputation, not an exact simulation restart.

The first shallow GPU episode ended at 5.39% fill after 16 feasible, valid
cycles. Its level cuts left 0.4 to 0.9%, then curl returned 200 to 300 mL.
About 75% came from the near heap, with 31 to 128 mm run-in. About 25% came
from the bucket sides. The deep episode left an unfinished repose cone with
33 to 34 degree lateral/far walls, 28 to 30 degree near walls and 27 degree
loose toes. Late lips skimmed 75 mm above median ground. The reported
cycle 60 missed its cut deadline at 35.2 mm against 30 mm. All 60 deep
ledgers and states are now on this Mac. PROGRESS.md records every executed
stroke and the load check from job 12358924.

The heuristic now works on the cylinder footprint swept 0.08 m toward the
machine and dilated by 0.05 m, all at cylinder-bottom depth. Near margin is
0.13 m; lateral and far margins are 0.05 m. Dense toes must stay within
15 to 35 mm of the cylinder edge for a 2% reading. Yaw ranking, runs and
volume score use the larger supported/occupied height over that floor,
clipped at original grade. The metric already returns both full-grid height
fields. Slopes outside the floor are left to slough. Every fill number and
the pass rule still come from the unchanged `metrics.cylinder_fill`.

`cylinder_actions` measures bite and ground depth from the clipped interior
median over the level run. The lip also stays at most 75 mm below the wide
band's clipped 90th percentile. Entry and plate checks use actual heights.
The 10 mm entry clearance, 5 mm plate gate, bottom minus 0.04 m floor,
ceiling and retry ladders retain their rules. A compact run also tries a
0.26 m run extended behind it at the same near endpoint, so a narrow apron
heap can build within the fixed curl template.

The taper remains `np.interp(depth, [0, 0.12], [0.075, 0.017])`, with
D = 0.12 m and B = 0.017 m. It bounds the bite on flat floor sweeps at 75,
46 and 17 mm for 0, 60 and 120 mm median ground depth. The fit behind it
is weak: 5.10 mm RMS error and 13.09 mm maximum underprediction. Median
bite and cut error correlate at 0.34 over the first 71 GPU strokes. Cycle
60 failed with its lip 28.93 mm above median ground. Job 12373525 executed
six strokes ending at 0.61 to 0.62 m, with lips 75 to 140 mm under grade and
cut errors 13.5 to 25.5 mm. Other near-range ends, and near-range lips deeper
than 140 mm, were not executed on the GPU.

The load gate supplies the empirical bound for cut-deadline control at
depth. For lips deeper than 0.12 m under the original grade, reject loads
above 0.70 L m with reason `load_at_depth`. Load is depth in metres times
soil litres above the plate underside, across the outer bucket width,
from end radius minus 0.05 m to the level-run start. The top is the larger
of final_surface and bottom plus cylinder_occupied_height. It includes
heaps above grade. The check covers all 60 deep and 16 shallow cycles.
All 42 feasible deep strokes past 0.12 m are at or below 0.698389 L m.
The failed stroke is 1.270564 L m at 35.212 mm error. Keep 0.70 L m,
which leaves 0.570564 L m below the failure. This separation holds inside
deep job 12358924 only. In shallow job 12373525, which ran before the gate,
cycles 6 and 7 had lips 140 mm under grade and loads 1.338 and 1.230 L m and
were feasible (25.1 and 25.5 mm). The gate rejects both, so it is
over-restrictive for runs ending near 0.61 m. The shallow pass of job
12373525 belongs to commit `c579a98`. PROGRESS.md contains the load tables.

When the taper or 75 mm guard sets a lip deeper than 0.12 m, the ladder
also tries lips 20 and 50 mm above median ground. Existing lower rungs
remain. The floor, ceiling, entry, plate and motion gates still apply.
A GPU rerun must check whether admitted strokes meet the 30 mm deadline.

Each saved-state row uses the preceding cycle's yaw as the starting yaw.
All nine cylinder fills recompute within 1e-12 of their ledgers. Every chosen
reference builds and passes the unchanged entry, plate, outline and motion
gates. All runs are 0.26 m long. These are offline geometric predictions,
not payloads, measured cylinder removal or executed deadline results.

| Saved state | Yaw (rad) | End radius (m) | Lip under grade (mm) | Load (L m) | Predicted cut (L) | Cylinder cut (L) | Cylinder share (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shallow 5 | +0.0620 | 0.61 | 75.00 | 0.557334 | 3.082 | 0.4250 | 13.79 |
| shallow 8 | -0.0620 | 0.61 | 75.00 | 0.502977 | 2.762 | 0.5010 | 18.14 |
| shallow 12 | -0.0000 | 0.62 | 82.34 | 0.516257 | 2.376 | 0.3664 | 15.43 |
| shallow 16 | -0.0000 | 0.62 | 90.33 | 0.589897 | 2.211 | 0.3049 | 13.79 |
| deep 20 | +0.0804 | 0.58 | 79.21 | 0.414491 | 2.416 | 0.0764 | 3.16 |
| deep 41 | +0.0000 | 0.59 | 126.17 | 0.560480 | 2.114 | 0.0997 | 4.71 |
| deep 50 | +0.0804 | 0.57 | 126.71 | 0.587784 | 1.712 | 0.0024 | 0.14 |
| deep 55 | +0.0000 | 0.65 | 191.71 | 0.694466 | 1.661 | 0.2702 | 16.27 |
| deep 60 | -0.0804 | 0.57 | 141.14 | 0.648883 | 1.748 | 0.0102 | 0.58 |

The four shallow choices match HEAD `c579a98` exactly in action, entry,
score and every reference array. Their lips are only 75.00 to 90.33 mm
under grade. Deeper alternatives are now load-gated, so build counts change
from 88/80/78/85 to 86/76/72/78. Load rejections are 30/60/74/94.
Deep states 20 and 41 also keep their choices. HEAD loads for states 41,
55 and 60 were 0.560480, 0.716293 and 1.235344 L m. State 60's HEAD lip
was 212.964 mm under grade with 5.800722 L above the plate underside.

The gate alone on state 60 chooses 0.802 L of floor coverage with only
0.002 L inside the cylinder. With the new rungs it chooses 1.748 L, including
0.0102 L of cylinder soil, at 0.648883 L m. The lip is 20 mm above median
ground. It remains mainly an apron cut. State 50 is also mainly apron work.
The repair bounds load; it has not established that these choices finish
the deep cylinder.

The reviewer's `laidback.py` variant lowers the near apron to the documented
reach envelope. Its second variant then relaxes the surface to 30 degrees.
The same edits were applied to saved states 41, 55 and 60, with starting
yaw zero as in that script. No particles were simulated or saved back.

Envelope only:

| Saved state | Yaw (rad) | End radius (m) | Lip under grade (mm) | Load (L m) | Predicted cut (L) | Cylinder cut (L) | Cylinder share (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deep 41 | +0.0804 | 0.71 | 210.69 | 0.672004 | 2.017 | 1.5213 | 75.41 |
| deep 55 | +0.1609 | 0.76 | 189.41 | 0.610563 | 1.395 | 0.3216 | 23.06 |
| deep 60 | +0.0000 | 0.68 | 228.76 | 0.689297 | 2.057 | 1.8260 | 88.78 |

Envelope followed by 30 degree relaxation:

| Saved state | Yaw (rad) | End radius (m) | Lip under grade (mm) | Load (L m) | Predicted cut (L) | Cylinder cut (L) | Cylinder share (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deep 41 | +0.1609 | 0.70 | 180.04 | 0.632251 | 2.022 | 0.5828 | 28.82 |
| deep 55 | -0.1609 | 0.71 | 174.90 | 0.391479 | 1.124 | 0.1952 | 17.36 |
| deep 60 | +0.1609 | 0.70 | 172.31 | 0.360561 | 1.069 | 0.1669 | 15.61 |

All six variants retain cylinder cuts under the load gate. State 60 covers
1.826 L of cylinder soil before relaxation and 0.167 L after it. These
synthetic terrain edits test available choices, not the terrain an episode
will actually leave.

The reach analysis puts a 0.26 m run's inner end at 0.46 m at grade, 0.57 m
at 0.10 m depth and 0.66 m at 0.24 m depth. Yaw does not improve this entry
transmission limit. Ideal-pit bottom runs reach 0.65 to 0.67 m; far toes can
be held at radius 1.14 m or more. The deep floor's desired near radius of
0.57 m may not be reachable at bottom height. The hole and gates stay fixed.

Each cycle uses `removal.dig_step`: 8.5 s approach/cut/curl, 1 s rest,
removal above grade plus 0.15 m, then 1 s rest. A settled true-cylinder fill
at or below 2% passes. Infeasible or invalid cycles stop with exit 1 and
`task_success=false`, even if fill passes. Budget, settling, zero-removal
and exhausted candidate stops keep their existing rules. A physically
invalid cycle is "a simulation validity failure, not a soil result".
A no-stroke stop is a reach limit only when reach/transmission rejections
exceed half the attempts. Otherwise its text names the dominant gate.

Cycle ledgers are saved before recording the next cycle. They retain fill,
removed mass, estimated energy, choice, rejections and validity checks.
Energy is a quasi-static estimate, not measured consumption. Report-only
rebuilds completed rows once; zero removal gives null J/kg:

```bash
run=results/earth_hole_v2/heuristic_deep_JOB_ID
PYTHONPATH=src python -m newton_demo.earth_hole.cylinder_episode --report-only --output "$run"
EARTH_HOLE_EGL_DEVICE=${EARTH_HOLE_EGL_DEVICE:-0} PYTHONPATH=src python -m newton_demo.earth_hole.cli replay \
  --run "$run" --output "$run/video" --record
```

The current jobs use the measured 30 mm rate of about 161 wall seconds per
cycle, retaining 20 shallow and 100 deep cycles. Episode caps are 4500 and
20700 s; video caps are 6000 and 30000 s for the denser particle recording.
Each keeps 9000 s for CPU tests, raised from 4500 s after shallow job
12816196 timed out in its tests, and 600 s for reporting and margin. Allocation
limits are 05:35:00 shallow and 18:40:00 deep (deep resized for the frozen
114-cycle budget: 23400 s episode, 34000 s video) on one A100, 12 CPUs and 60 GB
host RAM. The derivation and expected GPU hours are under "30 mm nominal jobs
before the freeze" below. These are estimates pending the new GPU runs.

The load gate repair passed all 56 heuristic tests in 1029.46 s. Both new
regressions fail against HEAD `c579a98`. All 64 first-study compatibility
cases match HEAD exactly. The four shallow rechoices retain their actions,
entries, scores and reference arrays. Every chosen deep lip past 0.12 m
meets the load gate. `git diff --check` passes.

The full seven-file pytest command in `heuristic_shallow.sbatch` returned
126 passed, 3 deselected and 1 known HEAD failure in 1681.75 s. It exits 1.
The failure at `tests/test_earth_hole_robot.py:166` is the actuator energy
sum: 2.50349785e-7 J absolute error, or 3.08270496e-9 relative, against 1e-9.
The isolated HEAD test reproduces it in 5.65 s. Those sources and the
acceptance tolerance are unchanged. No new test failure was introduced.

The repair's scripts, load rows, rechoices and test logs are under
`/private/tmp/claude-501/-Users-farhad-work-personal-cnstrction-rob/12ca5789-bd36-4f6c-99e4-72e513010395/scratchpad/codex/b5_fix4/`.
No full-resolution simulation ran. No remote machine was contacted or
package installed. Only the seven allowed files changed. The GPU still
must verify deadlines, physical validity, cylinder clearance and timing.
The running shallow GPU job uses HEAD and is unaffected by these local edits.

The following validation predates the load gate repair. Its scripts, taper
rows, fit, offline choices and artifacts live under
`/private/tmp/claude-501/-Users-farhad-work-personal-cnstrction-rob/12ca5789-bd36-4f6c-99e4-72e513010395/scratchpad/codex/b5_fix3/`.
The CPU runner changes only the CUDA assertion in memory. All other
assertions remain enabled. The coarse shallow episode uses:

```bash
--override '{"simulation":{"device":"cpu","particle_spacing_m":0.04,"mpm_iterations":10},"visualization":{"record_particles":false}}'
```

The requested seven-file CPU pytest command returned 124 passed, 3 deselected
and the one known HEAD failure in 1761.63 s. All 54 heuristic tests passed.
The failure is `test_controller_matches_the_cpu_reference_on_its_own_clock`
at `tests/test_earth_hole_robot.py:166`: the actuator energy sum differs by
2.5035e-7 J, or 3.0827e-9 relative, against a 1e-9 tolerance. That file and
the energy implementation are unchanged. The suite exits 1 for this failure.

All 64 first-study compatibility cases match HEAD `8966713` bit for bit.
The six first-study heuristic functions are textually unchanged. Both job
scripts pass separate `bash -n` checks. All 144 stub scenarios pass. These
cover both skip switches, two fresh job IDs, step failures and timeouts,
report execution and retained scalar output. `git diff --check` passes.
The final reporting-only adjustment passed two focused tests in 1.72 s.

The coarse shallow episode used 19200 particles, 40 mm spacing, 10 MPM
iterations and the unchanged 16-cycle budget. It stopped on `hole_passes`
after two cycles and exited 0. Both cycles were feasible and valid. This
is code-path evidence, not a full-resolution physical result.

| Coarse cycle | Fill (%) | Removed (kg) | Cut deadline (mm) | Peak tracking (mm) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 13.844002 | 5.653333 | 3.227 | 14.000 |
| 2 | 0.954079 | 3.733333 | 3.523 | 7.202 |

Total removal was 9.386667 kg. Both saved cylinder metrics recompute exactly.
Removal and energy ledgers, enlarged-floor scores and bite bounds all pass
recomputation. Report-only reconstruction exits 0 and retains the result.
The supplied CPU environment and caches were used, with all new scratch
writes redirected to `codex/b5_fix3/`. No full-resolution simulation ran.

The coarse episode is code-path evidence only. No full-resolution CPU cycle
was run. Heap return, deep toe clearance, task success, tracking/validity
through whole episodes, GPU timing and actual video remain for the GPU
rerun. No remote machine was contacted and no packages were installed.

#### Three user decisions, 2026-12-14

This is the current cylinder heuristic rule. It supersedes the earlier
0.12 m load-gate step and fixed 0.70 L m limit in this entry. The recorded
GPU results and offline choices above describe the old code and old centre.
They are preserved as historical evidence.

The 30 mm cut-deadline limit stays. Each episode starts with a load limit
of 0.70 L m. At every lip depth, `choose_stroke` rejects a larger load with
reason `load_limit`. `stroke_load_l_m` computes the load for both candidates
and the replay below. Load is lip depth under original grade in metres
times soil litres above the plate underside. The swath spans the outer
bucket width, from end radius minus 0.05 m to the level-run start. Its top
is the larger of final_surface and bottom plus cylinder_occupied_height.
It includes heaps above grade.

After an executed stroke with load L >= 0.15 L m and peak stick torque T,
the proposed limit is `L * (711 - 330) / max(T - 330, 1)`. A lower proposal
takes effect immediately. A higher proposal rises by at most 10% of the
current limit. Clip the result to [0.20, 1.40] L m. Ignore updates for
L < 0.15 L m. The measured torque is index 2 of
`motion.dig.peak_delivered_torque_nm`, ordered swing, boom, stick, bucket.
The target is 711 Nm, corresponding to 22 mm in the supplied deadline fit.
The taper remains `np.interp(depth, [0, 0.12], [0.075, 0.017])`.
The 75 mm guard, enlarged floor, ceiling, entry, plate and motion gates stay.
The 20 and 50 mm lips above median ground are now tried at every depth,
including when the floor or 75 mm guard raises the lip. All gates still apply.

Each cycle records `load_limit_l_m`, `load_l_m`, `peak_stick_torque_nm` and
`next_load_limit_l_m`. The summary's `load_limit_history_l_m` starts with
0.70, then holds the limit after each executed cycle. Historical ledgers
without these measurements have an empty history when reported again.

The second-study scene centre is [0.15, 0.0] m. It is 0.05 m farther from
the machine, at swing radius 0.95 m. Shallow and deep episode configs
inherit it. An infeasible cycle with valid physics is saved and the episode
continues. Invalid physics still stops immediately as `cycle_failed`, with
the wording "a simulation validity failure, not a soil result". Passing,
budget, no stroke, no soil removed and unsettled-soil stops retain their
rules. `task_success` still needs a pass and every cycle feasible and valid.
The summary records `infeasible_cycle_count` and `infeasible_cycles`.
A pass or budget stop after infeasible cycles names those cycles and says
the episode counts as failed. Its process exit remains nonzero.

#### Unloaded torque fit and replay

All 100 strokes from the five saved jobs were recomputed from their own
pre-stroke particle states and recorded configs at centre [0.1, 0.0] m.
The first stroke uses initial_state.npz. Each later stroke uses the previous
state_NNN.npz, including its removed mask. No saved result was changed.
The first 76 loads match the preceding load analysis exactly.

On all 87 strokes with L >= 0.15 L m, ordinary least squares gives
`T = 456.663841 * L + 329.318314` Nm. Correlation is 0.715386 and RMS
residual is 114.804 Nm. Use the intercept rounded to 10 Nm: **T0 = 330 Nm**.
The 250 Nm fallback was not used. This is an empirical baseline, not a
direct unloaded-stroke measurement. There are no zero-load strokes.
The 13 near-empty strokes all come from job 12358924. Their loads range
from 0.043687 to 0.148280 L m. Torque ranges from 116.3 to 541.9 Nm,
with mean 260.0 and median 207.1 Nm. This spread limits the physical meaning
of a single unloaded torque. The fitted slope and intercept still support
the requested linear feedback baseline without tuning it to replay outcomes.

Each job restarts the replay limit at 0.70 L m. Every recorded (L, T) pair
updates it, even if that stroke would have been rejected. These tables
test the update rule on measured sequences. They do not predict the soil,
torques or success of a different episode. No choices were recomputed on
old-centre soil with the new centre.

| Job | Inside / executed | Outside cycles |
| --- | ---: | --- |
| shallow 12358923 | 16 / 16 | none |
| deep 12358924 | 56 / 60 | 1, 30, 52, 60 |
| shallow 12373525 | 3 / 7 | 4, 5, 6, 7 |
| shallow 12377311 | 6 / 8 | 5, 6 |
| deep 12376486 | 3 / 9 | 1, 2, 6, 7, 8, 9 |

For deep job 12376486, the limit falls from 0.931700 to 0.627538 after
cycle 4. It is 0.401971 before cycle 9, which carried 0.689994 L m.
The requested reduction before cycle 9 occurs. Shallow job 12377311 loses
2 of 8 executed strokes, or 25%. That is a material share, so the replay
does not establish the requested small-share condition. The rule is unchanged.
Cycle 4's 865.2 Nm lowers its limit to 0.632787. The next two recorded
loads exceed the limit while it recovers by 10% per stroke.

The exact load recomputation also finds 0.704319 L m for cycle 3 of job
12376486, with a 137.053 mm lip depth. Its pre-cycle fill reproduces the
ledger exactly. Thus the earlier statement that every deep lip in that
job was within 0.70 needs this small exception. The current replay uses
the recomputed values without rounding at the gate.

Job 12358923. 16/16 executed strokes inside the replayed limit.

| Cycle | Limit before (L m) | Executed load (L m) | Stick torque (Nm) | Inside |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0.700000 | 0.657669 | 563.5 | yes |
| 2 | 0.770000 | 0.504841 | 482.1 | yes |
| 3 | 0.847000 | 0.393534 | 455.7 | yes |
| 4 | 0.931700 | 0.277292 | 422.4 | yes |
| 5 | 1.024870 | 0.237286 | 398.8 | yes |
| 6 | 1.127357 | 0.351520 | 444.6 | yes |
| 7 | 1.168986 | 0.295261 | 368.6 | yes |
| 8 | 1.285885 | 0.404862 | 441.6 | yes |
| 9 | 1.382258 | 0.382339 | 397.0 | yes |
| 10 | 1.400000 | 0.414575 | 396.4 | yes |
| 11 | 1.400000 | 0.401644 | 366.4 | yes |
| 12 | 1.400000 | 0.384143 | 306.0 | yes |
| 13 | 1.400000 | 0.216916 | 339.5 | yes |
| 14 | 1.400000 | 0.411364 | 370.7 | yes |
| 15 | 1.400000 | 0.620950 | 565.9 | yes |
| 16 | 1.002868 | 0.373369 | 270.2 | yes |

Job 12358924. 56/60 executed strokes inside the replayed limit.

| Cycle | Limit before (L m) | Executed load (L m) | Stick torque (Nm) | Inside |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0.700000 | 0.703233 | 607.4 | no |
| 2 | 0.770000 | 0.657811 | 501.3 | yes |
| 3 | 0.847000 | 0.427149 | 609.5 | yes |
| 4 | 0.582329 | 0.432421 | 545.3 | yes |
| 5 | 0.640562 | 0.391791 | 452.2 | yes |
| 6 | 0.704618 | 0.286218 | 532.6 | yes |
| 7 | 0.538292 | 0.313323 | 465.4 | yes |
| 8 | 0.592121 | 0.163642 | 385.4 | yes |
| 9 | 0.651333 | 0.563891 | 701.6 | yes |
| 10 | 0.578189 | 0.236717 | 443.0 | yes |
| 11 | 0.636008 | 0.382690 | 612.1 | yes |
| 12 | 0.516810 | 0.232981 | 418.7 | yes |
| 13 | 0.568491 | 0.126849 | 155.2 | yes |
| 14 | 0.568491 | 0.043687 | 207.1 | yes |
| 15 | 0.568491 | 0.202362 | 447.5 | yes |
| 16 | 0.625340 | 0.197203 | 495.4 | yes |
| 17 | 0.454303 | 0.215211 | 454.5 | yes |
| 18 | 0.499733 | 0.072095 | 195.3 | yes |
| 19 | 0.499733 | 0.413585 | 760.9 | yes |
| 20 | 0.365665 | 0.224505 | 485.1 | yes |
| 21 | 0.402231 | 0.148280 | 541.9 | yes |
| 22 | 0.402231 | 0.225521 | 432.7 | yes |
| 23 | 0.442455 | 0.215425 | 548.0 | yes |
| 24 | 0.376528 | 0.246766 | 417.3 | yes |
| 25 | 0.414181 | 0.109741 | 131.8 | yes |
| 26 | 0.414181 | 0.044808 | 116.3 | yes |
| 27 | 0.414181 | 0.071943 | 189.5 | yes |
| 28 | 0.414181 | 0.123935 | 500.2 | yes |
| 29 | 0.414181 | 0.144669 | 313.1 | yes |
| 30 | 0.414181 | 0.536015 | 801.0 | no |
| 31 | 0.433600 | 0.190558 | 456.8 | yes |
| 32 | 0.476960 | 0.349988 | 638.9 | yes |
| 33 | 0.431615 | 0.196414 | 360.9 | yes |
| 34 | 0.474777 | 0.464397 | 596.2 | yes |
| 35 | 0.522255 | 0.175009 | 323.4 | yes |
| 36 | 0.574480 | 0.174082 | 371.2 | yes |
| 37 | 0.631928 | 0.400358 | 496.0 | yes |
| 38 | 0.695121 | 0.146747 | 287.3 | yes |
| 39 | 0.695121 | 0.497016 | 775.5 | yes |
| 40 | 0.425051 | 0.183910 | 291.1 | yes |
| 41 | 0.467556 | 0.107491 | 258.5 | yes |
| 42 | 0.467556 | 0.263694 | 442.8 | yes |
| 43 | 0.514312 | 0.447889 | 760.4 | yes |
| 44 | 0.396437 | 0.259649 | 379.7 | yes |
| 45 | 0.436081 | 0.370678 | 602.0 | yes |
| 46 | 0.479689 | 0.105933 | 189.8 | yes |
| 47 | 0.479689 | 0.194086 | 311.7 | yes |
| 48 | 0.527658 | 0.396207 | 717.3 | yes |
| 49 | 0.389729 | 0.122582 | 294.6 | yes |
| 50 | 0.389729 | 0.280137 | 535.5 | yes |
| 51 | 0.428702 | 0.165188 | 403.4 | yes |
| 52 | 0.471573 | 0.548127 | 678.4 | no |
| 53 | 0.518730 | 0.209532 | 312.1 | yes |
| 54 | 0.570603 | 0.240752 | 483.7 | yes |
| 55 | 0.596644 | 0.323804 | 540.2 | yes |
| 56 | 0.586972 | 0.232283 | 393.3 | yes |
| 57 | 0.645669 | 0.289684 | 448.8 | yes |
| 58 | 0.710236 | 0.274340 | 403.2 | yes |
| 59 | 0.781259 | 0.698389 | 626.7 | yes |
| 60 | 0.859385 | 1.270564 | 975.4 | no |

Job 12373525. 3/7 executed strokes inside the replayed limit.

| Cycle | Limit before (L m) | Executed load (L m) | Stick torque (Nm) | Inside |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0.700000 | 0.698793 | 606.7 | yes |
| 2 | 0.770000 | 0.719379 | 502.3 | yes |
| 3 | 0.847000 | 0.454890 | 504.5 | yes |
| 4 | 0.931700 | 0.942466 | 776.3 | no |
| 5 | 0.804526 | 0.918531 | 717.9 | no |
| 6 | 0.884979 | 1.337703 | 814.8 | no |
| 7 | 0.973477 | 1.229917 | 805.3 | no |

Job 12377311. 6/8 executed strokes inside the replayed limit.

| Cycle | Limit before (L m) | Executed load (L m) | Stick torque (Nm) | Inside |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0.700000 | 0.698793 | 606.7 | yes |
| 2 | 0.770000 | 0.719379 | 501.2 | yes |
| 3 | 0.847000 | 0.451605 | 512.1 | yes |
| 4 | 0.931700 | 0.888833 | 865.2 | yes |
| 5 | 0.632787 | 0.828251 | 711.7 | no |
| 6 | 0.696066 | 0.805099 | 586.0 | no |
| 7 | 0.765672 | 0.740140 | 539.4 | yes |
| 8 | 0.842240 | 0.651886 | 493.0 | yes |

Job 12376486. 3/9 executed strokes inside the replayed limit.

| Cycle | Limit before (L m) | Executed load (L m) | Stick torque (Nm) | Inside |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0.700000 | 0.702400 | 569.2 | no |
| 2 | 0.770000 | 0.810437 | 610.9 | no |
| 3 | 0.847000 | 0.704319 | 564.6 | yes |
| 4 | 0.931700 | 0.592264 | 689.6 | yes |
| 5 | 0.627538 | 0.627257 | 725.6 | yes |
| 6 | 0.604131 | 0.666522 | 851.7 | no |
| 7 | 0.486740 | 0.588935 | 944.0 | no |
| 8 | 0.365428 | 0.693523 | 816.7 | no |
| 9 | 0.401971 | 0.689994 | 960.9 | no |

#### Centre dependencies and recorded results

Batch 4's bed benchmark and floor check were measured with centre
[0.1, 0.0] m. All five heuristic GPU jobs also used that centre:
12358923, 12358924, 12373525, 12377311 and 12376486. Their timing,
feasibility and fill results do not qualify episodes at the new centre.

The floor check in bed.py reads scene.json, but its preparation box,
ground profile and deepest stroke use the machine axis and fixed
END_RADIUS_M and RUN_M. The full-cycle benchmark in benchmark.py also
uses a fixed machine-relative action from removal.py. Moving the target
does not move those physical strokes. The pit bounds and every reference
array are identical at the two centres in the CPU audit, on the synthetic CPU
bed. On the GPU-settled bed the footprint's median surface differs by 0.12 mm
between the centres (review round 6), which is negligible. The stored
Batch 4 measurements retain their provenance. They do not test new-centre
heuristic paths. These modules were not edited.

The first-study pilot.json keeps [0.1, 0.0] m. The second-study lip_pilot.json
extends that pilot and deliberately keeps [0.1, 0.0] m too. Its existing
0.90 m swing-radius assertions remain correct. Another inheritance exception
is configs/earth_hole_v2/target.json. It extends the first-study target,
not scene.json, and still has [0.1, 0.0] m. It is outside the allowed edits.
Thus not every file under configs/earth_hole_v2 inherits the scene centre.

cylinder_check.py reads the centre from its supplied config and offsets
relative to it. It has no fixed 0.1 m centre. Its existing tests and documented
command use target.json and retain the old centre. All eight synthetic
scenario outcomes also match expectations when supplied the new shallow
config at [0.15, 0.0] m. This check constructs particles without simulating
soil. A full new-centre grid-offset sweep was not run. The heuristic tests
now pin both centres and shift the floor-boundary and runout assertions.

The GPU reruns still need to establish cylinder clearance, deep toe removal,
heap return during curl, feasibility, valid physics, 30 mm deadlines and
timing over whole episodes. The replay does not establish those results.
The coarse CPU episode below is code-path evidence only.

#### Coarse CPU episode at the new centre

The shallow episode at [0.15, 0.0] m ran to its own stop with the unchanged
16-cycle budget. It used 19,200 particles, 0.04 m spacing, 10 MPM iterations
and no particle video. It passed after 2 cycles at 1.887677% fill and exited
0. Both cycles were feasible with valid physics. Total removal was
9.386667 kg. This is code-path evidence only, not a physical qualification.

| Cycle | Fill (%) | Removed (kg) | Load (L m) | Limit before (L m) | Stick torque (Nm) | Limit after (L m) | Cut error (mm) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 15.629728 | 5.973333 | 0.691667 | 0.700000 | 244.930 | 0.770000 | 3.906 |
| 2 | 1.887677 | 3.413333 | 0.722623 | 0.770000 | 192.752 | 0.847000 | 3.337 |

The CPU runner bypasses only Episode's CUDA assertion in memory. No source
outside the allowed files was changed. All other assertions stay active.
The final-code candidates exactly match those used for both coarse strokes.
Every saved fill, load, torque-index reading, limit update and energy sum
recomputes exactly. Report-only preserves the summary and exits 0.
No full-resolution soil simulation ran. No new-centre choice was made on
old-centre GPU soil.

#### Validation of the three decisions

The requested seven-file pytest selection from heuristic_shallow.sbatch
returned 131 passed, 3 deselected and the one known HEAD failure in
1758.30 s. It exited 1. The failure is
`tests/test_earth_hole_robot.py::test_controller_matches_the_cpu_reference_on_its_own_clock`.
Its actuator energy sum differs by 2.50349785e-7 J, or 3.08270496e-9
relative, against the 1e-9 tolerance. That test and its implementation
are unchanged. No new test failure was introduced.

The final heuristic-only check, excluding its CPU episode test, passed
60 tests in 456.67 s. The full suite includes that CPU episode test too.
The focused rule, centre, ladder, stopping and stub-episode check passed
14 tests in 2.66 s. The stub executes an infeasible cycle followed by a
pass or budget stop. Both summaries retain failure, list cycle 1, record
the load history and exit 1 through the report-only CLI.

All 64 first-study compatibility cases match HEAD `15a7b53` bit for bit.
The six first-study functions in heuristic.py are unchanged. All 100
replay rows satisfy the specified update rule. No rounding is used at
the gate. `git diff --check` passes.

The supplied venv312 Python and cache-variable pattern were used.
The only pytest command addition was `--basetemp` under the scratch root.
The CPU-only standalone runner bypassed the CUDA assertion in memory;
this departure is described with the coarse result above. The requested
small-share replay condition is not established: 25% of job 12377311's
executed strokes are outside the limit. No rule was tuned to hide it.
The target.json inheritance exception is recorded in the centre audit.

Scripts, the fit, complete replay tables, centre checks, first-study
comparison files, CPU episode, test logs and reviewer prompt are under
`/private/tmp/claude-501/-Users-farhad-work-personal-cnstrction-rob/12ca5789-bd36-4f6c-99e4-72e513010395/scratchpad/codex/b5_fix5/`.
Only the eight allowed implementation, config, test and documentation
files changed in this work. The orchestrator's existing task and spec
edits were left alone. Results were read only. No remote machine was
contacted and no package was installed. Nothing was staged, committed
or pushed. Full-resolution GPU evidence remains outstanding as listed above.

#### Cylinder scoring, local loads and entry fallback, 2026-12-15

This entry supersedes the active rule above. Historical GPU measurements and their recorded centres remain unchanged. The scene centre is again [0.10, 0.0] m, swing radius 0.90 m. Shallow and deep budgets remain 16 and 100. The 2% cylinder-fill pass rule, 30 mm cut deadline, taper, validity checks and stop rules are unchanged.

`choose_stroke` maximizes predicted cut inside the true cylinder, using the existing supported/occupied heights clipped between bottom and original surface. Floor-region cut breaks cylinder-volume ties within 1e-12 m3; it cannot buy a loss of cylinder cut. The ledger records the primary value as `predicted_cut_volume_m3` and the secondary value as `predicted_floor_cut_volume_m3`. The swept/dilated floor still supplies candidates and the unchanged no-removal stop. Yaws are nine angles within the true angular span, including zero: shallow +/-0.167448079 rad, deep +/-0.224093092 rad.

`dig.py` owns the entry angle. The user approved its minimal scope extension: keyword-only `entry_rad` in `lip_track`, `cycle` and `cycle_without_dump`, default 35 degrees. Only a `motion.build` failure triggers 45 then 50 degrees. A buildable angle is retained; later plate or outline rejection does not trigger a steeper retry. Entry clearance is checked at every attempt. Each executed cycle records `entry_angle_deg`. The existing shallow-drop cap in the template remains. Every angle uses the same IK, transmission, cylinder speed, stroke, acceleration, plate and outline gates. `motion.py` is unchanged.

Load depth is maximum supported ground height across the outer bucket width over the level run minus lip height, clipped at zero. It includes heaps and does not refer to original grade. The litres term is unchanged, including loose soil and the 50 mm forward margin. A median supported-ground depth was zero for 200 of 221 recorded strokes, including the 975 Nm failure, so it misses narrow standing banks. The maximum retains those banks and is appropriate to the peak-torque response, but remains an empirical predictor.

All 221 strokes were recomputed from their own pre-stroke particles, masks and recorded configs: deep 12358924/12376486/12391942/12394505 contribute 60/9/14/100; shallow 12358923/12373525/12377311/12391940 contribute 16/7/8/7. Both centres are included. All 121 recorded old-load fields match within 3.4e-16 L m; the original 87-stroke fit is reproduced.

| New-load fit | n | Slope (Nm / L m) | Intercept (Nm) | r | RMS residual (Nm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All recorded | 221 | 220.563 | 436.797 | 0.431 | 151.368 |
| L >= 0.15 | 150 | 141.493 | 492.542 | 0.309 | 137.497 |
| 12394505 cycles 1 to 50 | 50 | 36.602 | 599.880 | 0.093 | 94.015 |
| 12394505 cycles 51 to 100 | 50 | 777.039 | 235.871 | 0.752 | 79.655 |

The active-fit residual 5th to 95th percentiles are -180.533 to +239.912 Nm. The separate late-half fit gives -125.650 to +111.835 Nm. Using the new pooled active fit on that late half still overpredicts by a median 131.910 Nm, versus 277.397 Nm for the old fit. The early-half correlation remains weak. These are recorded-sequence fits, not predictions of new episodes.

| Constant | Before | After | Basis |
| --- | ---: | ---: | --- |
| Starting limit (L m) | 0.70 | 0.70 | Flat first cuts still measure 0.658 to 0.704 and were feasible. |
| Clip range (L m) | [0.20, 1.40] | [0.20, 1.40] | Retain the original clip scale; the active unrounded fit reaches 711 Nm at L=1.544, above the cap. |
| Fitted baseline T0 (Nm) | 330 | 490 | Active-fit intercept 492.542 rounded to 10 Nm, same method as before. |
| Tiny-update threshold (L m) | 0.15 | 0.15 | Retain the near-empty exclusion; low-load torques remain scattered. |
| Target / rise cap / denominator floor | 711 Nm / 10% / 1 Nm | unchanged | Required update form. |
| Forward litres margin | 50 mm | 50 mm | Unchanged litres definition. |

The update is `clip(min(L*(711-490)/max(T-490,1), current_limit*1.10), 0.20, 1.40)`, ignored for L<0.15. The old deep feasible/failing separation no longer holds: cycle 3 of 12358924 is feasible at L=0.167455, but cycle 60 failed at L=0.155488. Thus the original largest-feasible-load reasoning cannot establish a separating threshold. The retained start and clips are empirical controls supported by the initial bite scale and fitted torque range, not a deadline guarantee. No gate was changed to hide this overlap.

At the cleared bottom z=0.010 m, a 1 mm reach sweep gives overlapping buildable level-run intervals covering r=0.659 to 1.122 m. The cylinder spans 0.700 to 1.100 m: near margin 41 mm, far margin 22 mm. At flat initial grade z=0.260 m, the deepest near-wall lip is z=0.089 m with 35 degrees (171 mm deep), and the deepest far-wall lip is z=0.048 m with 50 degrees (212 mm deep). Both pass the plate and outline gates. With the unchanged 75 mm bite guard, both walls build at z=0.185 m, using 35 degrees near and 45 degrees far. A full-depth initial-grade stroke is neither buildable nor a legal first bite.

Offline rechoice used the new config on every saved state of the four x=0.10 jobs: 84 post-cycle states plus four initial states, 88 choices. Each job replays the new load and measured torque history to set its adaptive limit. This does not simulate a counterfactual trajectory. Post-pass states were queried for comparison only. There are 87 selected 35 degree entries and one 45 degree entry.

Actions below are (yaw rad, end m, run m, lip z m); cut is inside-cylinder litres, loads are L m. State N is after cycle N. Rejections count failed attempts, including separate angles.

| Job/state | Action | Entry | Cut L | New L | Old L | Inside % | Rejected |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12358924/20 | (+0.0000, 0.67, 0.25, 0.12182) | 35 | 0.391052 | 0.377674 | 0.447180 | 26.61 | 915 |
| 12358924/41 | (+0.0000, 0.65, 0.26, 0.08173) | 35 | 0.340920 | 0.451553 | 0.650099 | 22.31 | 815 |
| 12358924/55 | (+0.0000, 0.65, 0.26, 0.05424) | 35 | 0.401203 | 0.443218 | 0.798324 | 23.31 | 1010 |
| 12358924/60 | (+0.2241, 0.70, 0.26, 0.12929) | 35 | 0.002241 | 0.186889 | 0.327142 | 1.17 | 1363 |
| 12376486/5 | (+0.0560, 0.67, 0.26, 0.09678) | 35 | 1.643717 | 0.662630 | 0.759311 | 65.12 | 547 |
| 12376486/9 | (+0.0000, 0.67, 0.26, 0.06116) | 35 | 1.302877 | 0.144728 | 0.713433 | 73.90 | 1120 |
| 12373525/7 | (-0.0419, 0.70, 0.26, 0.11323) | 35 | 0.117025 | 0.338734 | 1.001256 | 22.46 | 1450 |
| 12377311/8 | (+0.0419, 0.70, 0.26, 0.11323) | 35 | 0.097547 | 0.442211 | 0.973951 | 25.37 | 1606 |

Late deep choices do not put most predicted cut inside the cylinder: none of states 41 to 60 in 12358924 exceeds 50%. The required states 20/41/55/60 give 26.61/22.31/23.31/1.17%. States 5/9 of 12376486 give 65.12/73.90%. The new score cannot create a cylinder-heavy stroke when the candidate set and gates do not admit one. Full-resolution excavation success remains unverified.

Centre dependencies were searched across tracked files. Active centre literals were changed in scene.json, both heuristic notes and the heuristic centre/floor/apron/runout tests. target.py, metrics.py, heuristic.py, cylinder_episode.py, cylinder_check.py and recording.py derive their geometry from the supplied config. bed.py and benchmark.py retain machine-relative physical strokes. target.json and lip_pilot.json inherit first-study configs rather than scene.json and already remain at [0.1,0]. First-study planning, study, simulate, synthetic, validation and lip-pilot centre consumers are unchanged. Historical 0.15-centre records and unrelated 0.15 radii, depths and removal heights remain.

Full tables, exact rejection reasons, fits, scripts and centre searches are in:
`/private/tmp/claude-501/-Users-farhad-work-personal-cnstrction-rob/12ca5789-bd36-4f6c-99e4-72e513010395/scratchpad/codex/b5_fix6/`
Authoritative tables are `load_report.md`, `rechoice_report.md`, `reach_report.md` and `centre_dependencies.md`. `loads.json` contains all 221 measurements; `feedback_replay.json` contains the final measured-history limits. Intermediate diagnostic files are not final validation.

#### Final CPU and offline validation of the local-load rule, 2026-12-15

With the same candidates, terrain, adaptive limit and gates, cylinder-primary scoring increases predicted cylinder cut in nine of ten replay comparisons and ties in one. The ratios range from 1.000 to 31.671. At deep 12358924 states 20/41/55/60 the new versus floor-only inside-cylinder cuts are 0.391052/0.131673, 0.340920/0.099651, 0.401203/0.012668 and 0.002241/0.002177 litres. This supports an exact floor tie-breaker instead of a tunable secondary weight. It does not satisfy a majority-inside condition on late terrain. `score_report.md` and `score_ablation.json` contain the ten comparisons.

The final-code coarse shallow episode used centre [0.1,0], 19,200 particles, 40 mm particle spacing, 10 MPM iterations and the unchanged 16-cycle budget. The CPU harness bypasses only Episode's CUDA assertion in memory; all other assertions remain active. It stopped after two cycles:

| Cycle | Fill % | Removed kg | Entry degrees | Load L m | Limit before / after | Stick Nm | Cut error mm | Feasible / valid |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| 1 | 6.991479 | 5.866667 | 35 | 0.699667 | 0.700 / 0.770 | 278.043 | 3.588 | true / true |
| 2 | 0.119368 | 4.373333 | 35 | 0.724342 | 0.770 / 0.847 | 319.224 | 5.876 | true / false |

Cycle 2 fails `bucket_wall_passage`: 0.106666669 kg, one coarse particle, is 3.2258075% of peak cavity mass, above the unchanged 1% gate. The episode stops at `cycle_failed` with `task_success=false`, despite fill below 2%. This is a simulation validity failure, not a soil result. The raw empty-bucket post-removal momentum flag is also preserved; the pre-existing R9 rest rule excludes that zero-denominator diagnostic, so `rest_valid_physics` is true. No validity rule was altered. Total removed mass is 10.240000248 kg.

Fresh final-code rechoices exactly reproduce every chosen field and rejection row for both coarse cycles. Fill, angle, load, torque, feedback and energy ledgers recompute exactly; particle-count removal matches within 1e-9 kg. Report-only preserves the summary and exits 1. Evidence: `coarse_final/`, `coarse_validation.json`, `coarse_validation.out` and `coarse_report_only.out`. This verifies the code path and failure propagation, not full-resolution qualification. No new GPU episode ran.

The 64 first-study compatibility cases match HEAD 26580c5 bit for bit, including the optional entry defaults. Focused new-rule tests passed 12/12 in 1.66 s, and the saved-trench checks passed 2/2 in 30.72 s. The full CPU selection and final scope-check results follow below.

The exact seven-file Batch 5 CPU pytest selection completed: 1 failed, 140 passed, 3 deselected in 1943.87s (0:32:23). It exits 1 solely for the known HEAD failure `tests/test_earth_hole_robot.py::test_controller_matches_the_cpu_reference_on_its_own_clock`, an energy-sum difference of 2.50349785e-7 J against the unchanged 1e-9 tolerance. All 70 tests in `tests/test_earth_hole_v2_heuristic.py` passed within that selection, including the CPU CLI episode test. The added tests cover the true-cylinder yaw span, cylinder-primary scoring, the local-ground load and 35/45/50 entry-failure ordering. `test_cpu_final.out` is the complete log.

The final source/config/test hashes match the bytes used for this validation. The pre-existing SPECS edit is byte-identical to the initial snapshot. Original PROGRESS.md and RUNBOOK.md byte prefixes are unchanged; heuristic config edits affect only notes. The git index remains empty and `git diff --check` passes. The only modified paths are the authorized files and the untouched pre-existing SPECS edit. No remote machine, package installation, staging, commit or push was used. `final_checks.out` records the branch, HEAD, preservation checks and final `git status --short`.

#### Flow valves and elastic phase times, 2026-12-15

`simulation.execution` defaults to `pd_fixed_time`. Only
`configs/earth_hole_v2/heuristic_shallow.json` opts into `flow_elastic_time`;
`heuristic_deep.json` inherits it. `scene.json` retains PD because the bed,
floor and throughput diagnostics use it and must remain comparable.
`lip_pilot.json` inherits the first-study pilot and retains PD. `target.json`
is metric-only and has no simulation section. All first-study configs retain PD.
The chooser, load gate, soil, joints and numerical time steps are unchanged.

The new valve speed is interpolated planned joint speed times clock rate,
plus 400/s times joint position error. A speed servo with gains
[2400, 1905.255888, 779.422863, 103.923048] Nm s/rad supplies gravity-compensated
torque through the existing joint and pressure clamps. At the default
1.25 ms control and rigid periods its effective stick position stiffness is
311769 Nm/rad. A linear sampled rigid-arm check over 1364 poses from the
four replay strokes gives maximum pole magnitude 0.975219 at 400/s and
800/s, but 1.089995 at 1000/s. The selected position gain is half the tested
stable 800/s value. This is unloaded local stability evidence, not a proof
of coupled MPM stability. Actual 1000 Nm stick-load holds at rigid periods
1.25 and 0.625 ms settle to 2.322 mm lip lag, against PD's 20.107 mm at that
pose, with the PD joint lag matching 1000/36000 radians.

Before torque control, one common speed factor per world bounds requested
inlet flow to the pump's 0.0008 m3/s. The motor reserves its driving inlet
flow, which also bounds its smaller braking makeup flow. Pressures, work
and pump energy still use delivered torque and measured speed. Transient
measured flow exceedances remain visible as diagnostics; they do not add
`pump_flow` to the new mode's feasibility failures. PD retains that failure.

The device clock advances one row per control interval below 10 mm lip
error, decreases linearly to zero at 20 mm and interpolates joint references.
These thresholds leave 10 mm before the unchanged 30 mm arrival gate.
Arrival position and pitch are checked at each reached deadline, before
its dwell. Tracking uses the reference at the clock. A motion phase that
has not reached its deadline at twice nominal duration stops that world's
cycle and reports `deadline_missed`. The Episode duration cap also fails
an unfinished reference. Dwells retain their nominal wall duration.
`phase_durations` records nominal and actual motion duration, dwell, reached
status and timeout status in motion metrics and the cylinder cycle ledger.
An unstarted phase has null actual duration. Each world has its own clock
and finish state; a finished world holds while other worlds finish, and
its motion metrics stop at the coupling boundary containing its finish.
The last partial hold is charged to pump energy. Soil is still advanced on the
shared physical coupling cadence. Host completion checks occur between
captured coupling steps, with at most one coupling-step rounding interval.

The nine focused CPU checks cover loaded servo settling at both rigid
steps, nominal timing, a stalled world expiring at 2x while another finishes
at 1x, common pump scaling, multiple deadlines, the maximum-cycle cap, coupling-boundary energy accounting and
config scope. CPU graph requests take the uncaptured path and yield identical
histories. Warp CUDA graphs cannot run on CPU; actual capture remains a GPU
check. The clock and its updates are device arrays/kernels within `coupled_step`.

```bash
# Submit only after reviewing the implementation. No job was submitted here.
sbatch scripts/narval/replay_strokes.sbatch
# CPU tests may be skipped only when the same code was already tested:
EARTH_HOLE_SKIP_TESTS=1 sbatch scripts/narval/replay_strokes.sbatch
```

The replay uses the deep job's environment, A100 allocation, memory, EGL
device 0, 4500 s test cap and 14400 s GPU cap. Four strokes times two modes
at about two minutes each estimate 16 minutes of stroke stepping, plus setup
and rest; the job keeps the inherited conservative caps. It writes to
`results/earth_hole_v2/replay_strokes_${SLURM_JOB_ID}`. Cycles 6, 12, 51 and
light control 60 restart from states 005, 011, 050 and 059 respectively,
using their recorded actions and entry angles. The initial arm is parked
at the preceding cycle's yaw. All three ACTIVE flag arrays are restored,
and removed particles are not shifted a second time. The original settled
bed supplies the removal-height threshold. Each reconstructed state rests
for 1 s before digging, using the existing rest routine.

`replay.json` and each run's `metrics.json` explicitly label the restart
approximate: no particle velocities, MPM stress/history/warm starts or rigid
state were saved. The original and rerun cut errors are reported together,
with tracking, stick torque, phase times, removal, estimated energy,
feasibility, physics validity and pre-stroke rest diagnostics. A PD error
near the recorded 33 to 38 mm supports restart fairness; this has not been
measured yet. An infeasible stroke is an expected diagnostic result and
does not itself abort the replay CLI. Process/test failures retain nonzero
job status, and completed run ledgers survive interruption.

The 19,200-particle CPU stroke (40 mm particles, 10 MPM iterations) completed
with feasible, valid physics in both modes. The harness bypassed only the
Episode CUDA assertion in memory; other assertions remained active. It used
the saved first coarse action from the previous validation, without changing
the chooser. Approach/cut/curl took 2.5/3.0/3.0 s in both modes, plus the two
1 s removal holds. This is code-path evidence, not a physical qualification.

| CPU mode | Cut error mm | Max tracking mm | Peak stick Nm | Removed kg | Estimated energy J |
| --- | ---: | ---: | ---: | ---: | ---: |
| PD | 3.588368 | 13.841070 | 278.043213 | 5.866667 | 2259.885647 |
| Flow | 0.456062 | 2.035039 | 323.018280 | 5.440000 | 2255.311176 |

The PD coarse dig and post-removal particle/state/history arrays and all
metrics match HEAD ec6c36a bit for bit. The deterministic air test's 960-row
history, body arrays and metrics also match HEAD exactly, as do all 64
first-study compatibility cases. Final-code motion metrics recomputed from
both saved coarse histories match their original measured fields exactly.
No CUDA capture or full-resolution replay ran locally. Evidence is under
`/private/tmp/claude-501/-Users-farhad-work-personal-cnstrction-rob/12ca5789-bd36-4f6c-99e4-72e513010395/scratchpad/codex/b5_exec/`.

Integration status: the controller, timing and replay code are implemented,
but exporting a stretched cylinder cycle is still blocked by the authorized
file scope. `simulate.py::plot_cycle` assumes actual and nominal references
have the same length. The blocked-arm example produces 1601 actual samples
against 801 nominal samples and raises a broadcast error when saved.
A small, tested patch for `save_cycle` and `plot_cycle` is prepared as
`b5_exec/save_cycle.patch` in the evidence folder; it uses the executed clock
and records unreached deadline times as null. It passed in memory and has
not been applied to the out-of-scope source file. Do not treat the full
cylinder-episode integration as ready until that extension is authorized
and applied. The standalone replay module writes its own histories/metrics
and does not call these plotting functions.

The required seven-file Batch 5 CPU selection plus the seven execution tests
present at collection completed with 147 passed, 3 deselected and the known
controller energy-sum failure in 1954.88 s. Its absolute difference is
2.50349785e-7 J against the existing 1e-9 relative tolerance. No test or gate
was weakened. The final execution file has nine tests, including the later
maximum-cycle and coupling-boundary checks, and is verified separately.
The full suite's new-mode one-cycle CLI episode also produced the same
5.440000 kg removal and 2255.311176 J energy as the standalone coarse run,
with feasible/valid physics and matching nominal/actual phase times in its
ledger. Test logs, restart-flag checks, the reviewer prompt and preservation
checks are in the evidence folder above. Nothing was staged, committed or
pushed; no remote machine or package installation was used. Results remained
read-only. The export scope extension above is still pending.

The final execution-only run passed all 9 tests in 25.57 s. `unit_final.out`
is authoritative for that file. The proposed export patch also passes its
stretched-run save check in memory, including null metadata for an unreached
deadline; source application remains pending the scope extension.

#### Approved stretched-cycle export, 2026-12-15

This supersedes the pending export status above. The approved patch is now
applied only to `simulate.py::save_cycle` and `plot_cycle`. Flow-mode exports
use the recorded progress clock for reference times, poses and phase owners.
Reached deadline markers use actual arrival steps. Unreached deadlines keep
their position in the phase list as JSON null and are omitted from the plot.
The nominal reference passed by the caller is not modified.

Full `cylinder_episode` runs with `heuristic_deep.json` already export the dig,
rest before removal and rest after removal through `save_cycle`, which calls
`plot_cycle`. The replay job now uses that same path for all three stages,
under `cycle_NNN_MODE/dig`, `rest_before` and `rest_after`. Its existing root
comparison metrics, `history.npz` and incremental `replay.json` are retained.
This replaces the earlier statement that replay bypasses plotting. No job
was submitted, and the existing Slurm time/resource caps are unchanged.

All 12 execution tests pass in 30.35 s. The new blocked-arm record has 1601
executed samples against 801 nominal samples, a 2 s actual phase against
1 s nominal, and an unreached deadline. It saves and plots successfully.
Two caller tests also run the real cylinder/replay orchestration and real
exporter on this record and verify all six dig/hold exports. They use the
deep configuration with real CPU rigid dynamics, while stubbing soil and
stroke choice; they establish routing and export correctness, not GPU soil
physics. The full-resolution deep episode and replay job have not been run.

The 64 first-study cases were rerun against HEAD ec6c36a and remain exactly
equal. Fresh HEAD/worktree PD air runs again match all 960 history rows,
body arrays and metrics. Using that same saved PD record, HEAD's and the
new exporter produce byte-identical `trajectory.npz`, `cycle.png` and
`config.json`; their metrics JSON differs only in `provenance.created_utc`.
The earlier coarse physics comparisons remain valid: controller, episode
and mode-config sources were unchanged in this export follow-up. The
seven-file full CPU selection was not repeated; its previous result above
remains 147 passed, 3 deselected and the known energy-sum failure, including
the seven execution tests present when it was collected.

Authoritative new evidence in `b5_exec/`: `execution_export.out`,
`pytest_export_final/`, `compat_export_head.json`, `compat_export_worktree.json`,
`export_head_air.out`, `export_work_air.out`, `pd_comparison.json`,
`pd_export_comparison.json`, `pd_export/` and `export_checks.json`.
`reviewer_prompt.md` now describes the applied exporter and both entry points.

### Filtered early curl and flow load target, 2026-12-16

This supersedes the 711 Nm flow-mode load target and the 16-cycle shallow
budget above. Fixed-time PD retains its 711 Nm target and controller. Only
`heuristic_shallow.json` sets `motion.early_curl_stick_torque_nm: 1200`;
`heuristic_deep.json` inherits it. Their budgets are 20 and 100 cycles.
Idle power remains zero. Omitting the early-curl key disables branch building,
filtering and switching, including the additional cycle fields.

`episode.early_curl_update` filters the magnitude of joint 2's delivered
torque every control interval, on the device, using
`alpha = 1 - exp(-control_dt_s / 0.050)`. At 800 Hz alpha is 0.0246901.
The filter runs through approach but can switch only during the cut.
A 50 ms time constant passes 30.34% of a 10 Hz ripple and 17.43% at 18 Hz.
In the four saved flow replays, cut peaks of 992.38, 1097.57, 1202.32 and
453.49 Nm become 951.92, 1085.85, 1181.54 and 412.58 Nm. Cycle 51 has
20 raw samples above 1200 Nm and no filtered crossing. These are offline
signal measurements of the saved GPU histories, not new GPU runs.

`dig.early_curl_branches` samples candidate exits at no more than 10 mm of
lip path. Each uses the preceding cut track for heel pitch, the template's
50 degree rising arc, 0.12 m lift, blend to park and nominal 3 s curl.
Every branch passes `motion.build` with the exit joint configuration as its
IK seed. Failed branches are dropped and their reasons recorded. The lookup
selects the nearest earlier buildable exit. A crossing with no earlier
buildable exit leaves the cut running and records the first such time.
If torque is still above threshold once an exit becomes available, it can
then switch. Rejected exits can make a fallback jump exceed 10 mm; the actual
jump distance is recorded.

The four replay actions build 40, 42, 46 and 47 branches and reject 30, 32,
35 and 32. Candidate gaps are 9.80 to 9.97 mm. On this CPU, additional build
time is 0.283 to 0.304 s per stroke, against 0.013 to 0.017 s for the nominal
reference alone. Branch building occurs only for the selected stroke,
after the chooser. It does not change candidate generation or scoring.

Branch joint references are appended to each world's reference buffer.
Preflight grows the buffer and recaptures CUDA bindings if needed. Filtering,
lookup, the clock jump, cut arrival and the new curl clock all remain on the
device. Each world's curl gets its own nominal duration and 2x deadline.
The cut's 30 mm arrival and pitch checks use the selected exit, while the
curl arrival and 50 mm tracking checks use the executed branch. The filter
adds one controller interval of observation latency. CUDA capture with
these new bindings still requires GPU verification.

Cycle metrics and cylinder ledgers record the trip time, filtered torque,
exit sample and pose, nominal cut-path fraction, clock position, jump
distance, unavailable-exit time, rejected branches and build time.
`save_cycle` exports the executed reference and phase owners. `plot_cycle`
marks the exit and trip, and includes the filtered torque. The packed device
clock remains in `execution_history`; `reference_progress` remaps the selected
branch to the shortened reference. Recorded poses preserve the nominal cut
samples before the backward jump. Captured soil uses the usual removal path.

Early curls feed 1500 Nm into `update_load_limit`, giving
`L * (1200 - 490) / (1500 - 490) = 0.7029703 * L`, a 29.7% reduction from
the attempted stroke load before the unchanged clips and growth cap.
The 0.15 L m update threshold, [0.20, 1.40] L m clips and 1.10 growth cap
remain. The factor applies to the attempted load, not to the previous limit.

The CPU selection for this change adds both execution files to the existing
seven-file cylinder selection:

```bash
PYTHONPATH=src python -m pytest -q -p no:cacheprovider \
  tests/test_earth_hole_v2_heuristic.py tests/test_earth_hole_v2_bed.py \
  tests/test_earth_hole_removal.py tests/test_earth_hole_dig.py \
  tests/test_earth_hole_v2_cylinder.py tests/test_earth_hole_v2_lip.py \
  tests/test_earth_hole_robot.py tests/test_earth_hole_v2_execution.py \
  tests/test_earth_hole_v2_early_curl.py -k 'not gpu'
```

The new coarse integration tests replace only the CUDA assertion in memory;
all other assertions remain active. They are CPU diagnostics, not a numerical
qualification. The tests run one lowered-threshold early curl and one cycle
with the configured threshold, through the real chooser, MPM, removal,
cylinder ledger and exporter. Evidence for this implementation is under
`/private/tmp/claude-501/-Users-farhad-work-personal-cnstrction-rob/12ca5789-bd36-4f6c-99e4-72e513010395/scratchpad/codex/b5_curl/`.

Compatibility checks against HEAD e56a518 are exact: all 64 first-study
cases match; the 960 x 1 x 72 PD air history, nine saved arrays and movement
metrics match; the 6800 x 1 x 72 coarse flow history with the early-curl key
removed, 26 dig arrays, 27 post-removal arrays and all motion/soil metrics
match. Maximum history differences are zero. The PD control kernel's AST is
unchanged. `compatibility.json` contains the comparisons. The heel-pitch
construction optimization also preserves all 175 branch references across
the four replay actions, including 1750 reference arrays, bit for bit.

A CPU device-kernel check also holds the branched clock at appended row 50000.
With trip step 3197 and a 2400-step nominal curl, it expires at step 7997:
exactly 6 s after the trip for a nominal 3 s curl. Only the curl's expiry flag
is set. See `branch_timeout.py`, `branch_timeout.json` and `branch_timeout.out`.

The final all-assertions-active, 19200-particle early-curl test passes at a
260 Nm threshold. It trips at 3.99625 s and 260.9673 Nm, selects exit sample
3176 (nominal time 3.970 s), and completes 49.0507% of the nominal cut path.
The backward plan jump is 8.7046 mm. Cut arrival error is 6.6843 mm with
0.007715 rad pitch error; maximum tracking error is 7.0313 mm. The curl takes
3.000 s and arrives within 0.002032 mm. The cycle is feasible and valid,
removes 0.106667 kg, and estimates 2296.020903 J of pump energy. Attempted load
0.6996666 L m gives the next limit 0.4918448 L m. This is a deliberately lowered
threshold for CPU code-path validation, not a recommended operating threshold.

Its saved reference passes an exact check against the nominal cut for every
sample before the jump, then starts at the recorded exit. The PNG was rendered
and inspected. Saved source hashes match the final sources. See
`full_final/coarse_2600/` and `trip_validation.json` in the evidence folder.

The configured 1200 Nm coarse cycle also passes, without an early curl. It
removes 5.440000 kg, estimates 2255.311176 J over 10.5 s including rests,
and remains feasible and valid. Maximum dig tracking error is 2.0350 mm.
Its 34 buildable branches take an extra 0.2047 s to construct. The ledger and
exports are in `full_final/coarse_12000/`.

The final nine-file CPU selection reports 157 passed, 2 failed and 3 GPU
tests deselected in 3116.17 s. All six new early-curl cases and all twelve
existing execution cases pass. The failures are the known controller
energy-sum difference of 2.50349785e-7 J and the existing heuristic gate
expectation, which omitted the unchanged 1.10 growth cap now reached with the
1200 Nm target. It expected 1.039024 L m instead of the correct 0.77 L m. The
orchestrator applied the one-line correction to
`tests/test_earth_hole_v2_heuristic.py`, and the test now passes.

Notes for later readers. The gate target follows the execution mode, not the
early-curl key: any flow_elastic_time config runs the 1200 Nm gate, so a flow
config without the key matches HEAD at the Episode level but not at the
cylinder_episode level. After a trip, `execution_history[..., 0]` stays in
packed branch rows, while `reference_progress` is remapped to cut-path rows.

GPU smoke test of the early curl under graph replay (three shallow cycles with
the trip lowered to 600 Nm):

    EARTH_HOLE_CONFIG=configs/earth_hole_v2/early_curl_smoke.json EARTH_HOLE_RUN_NAME=early_curl_smoke \
      EARTH_HOLE_SKIP_TESTS=1 EARTH_HOLE_SKIP_VIDEO=1 sbatch --account=def-mmehride_gpu scripts/narval/heuristic_shallow.sbatch
See `full_final.out`, `full_final.xml`, `final_validation.json` and
`gate_patch_test.out`. GPU capture, full-resolution early curls and the full
20/100-cycle episodes remain unverified. `git diff --check` passes.


### Early curl escape repair, 2026-12-17

`dig.early_curl_branches` now prefers the original outward arc at each exit
when it passes unchanged `motion.build` gates and the underside/back check
against the rasterized cut so far, with `PLATE_INTRUSION_LIMIT_M` unchanged
at 5 mm. The arc explicitly allows at most 10 mm of inward lip travel below
the stroke top, but no travel past the cut's inner end below that top.
Otherwise it uses the vertical lift, searching closing fractions in 5% steps
at the entry height, 0.12 m higher and 0.24 m higher. The lift keeps the
greatest passing closing fraction, breaks ties with the lowest height, and
retains its 50 degree bank guard and zero inward travel below the top.
Both shapes use one common curl duration per stroke. Retry at 4/3 duration
only when a rate rejection leaves an exit unavailable or reduces the best
fallback lift's closing fraction. A rejected arc whose fallback retains that fraction,
or a rejected lift option matched by another height, does not trigger retry.
Each branch records `shape`; cycle metrics and the cylinder ledger record
the branch actually taken as `early_curl_shape` (`arc`, `lift`, or null for
no trip). Nominal references, controllers and the existing 2x deadline stay
unchanged. These are two candidate families, not a global trajectory optimum.

The following measurements describe the preceding lift-only implementation
at commit `79ce896`. The hybrid measurements are recorded in the latest
PROGRESS.md entry.

All 65 recorded strokes and all 4,029 exits were measured using each saved
`ground_profile_m`, with the nominal cut prefix and every controller sample.
Coverage minimum / median / maximum is 100 / 100 / 100%. No stroke exceeds
the 5 mm body limit: worst complete-path intrusion is 3.299948 mm, equal to
the nominal-cut maximum; worst branch-only intrusion is 3.166611 mm. Median
per-stroke maximum is 0 mm. Lip overrun past the inner end and inward travel
below the stroke top are zero within roundoff. Maximum inward travel below
saved local ground is 0.764825 mm, entirely above the stroke top where local
ground is higher. These are planned-geometry measurements, not loaded
execution of every exit.

The lift adds closing at 2,941 exits. Interpolating pitch between controller samples at the first
stroke-top crossing, its minimum / median / maximum is
-0.831664 / -0.425338 / +0.348567 rad. Only
637 of 4,029 exits (15.81%) are
level or closed upward then. The 839 exits already above top are measured
at their starting pose; among 3,190 exits that cross from below,
637 are
level. The level-at-top aim remains unmet for most exits. Per-exit pitch,
level flag and closing fraction are retained in the validation ledger.
Short lifts and constrained early exits can retain zero added closing.

28 strokes use 3 s branches and
37 use 4 s branches.
Rate/acceleration failures retry the entire stroke at 4/3 duration, rounded
to controller steps; geometry failures try less closing. Every exit in one
stroke has the same duration, exposed as `early_curl_duration_s`, with the
existing 2x execution deadline. Nominal references and controllers are
unchanged. `early_curl_peak_stick_before_trip_nm` includes the observation
that triggers the trip, through sample `trip_step - 1`, and excludes the
first branch command. The full-cycle stick peak still includes its 1500 Nm
switch transient; the pre-trip field is null when there is no trip.

The 19,200-particle CPU diagnostics use 40 mm spacing and ten MPM iterations.
Both tripped cycles are feasible and physically valid. The natural 260 Nm
early trip at 3.99625 s and 49.0507% of the cut removes
0.533333 kg, compared with 0 kg for the fixed-pitch lift. Peak tracking
error is 7.031 mm and pre-trip stick peak is
323.018 Nm. The controlled late trip at
5.20000 s and 98.1066% of the cut removes
5.333333 kg, compared with 5.013333 kg fixed-pitch. Its tracking peak
is 4.843 mm and pre-trip stick peak is
323.018 Nm. The late harness delays eligibility
to 90% of nominal cut time, then applies the real 80 Nm threshold. It is
not a naturally late overload. Both executed branches last 3 s. The 1200 Nm
nominal cycle does not trip, removes 5.440000 kg, and has
2.035 mm maximum tracking error.

`cylinder_episode.stop_reason` now receives the cycle's early-curl flag and
skips `no_soil_removed` for a trip. Physics, settling, hole-pass and budget
stops remain active. The real 260 Nm fixture completes two feasible, valid
cycles. Its load limit falls to 0.491845 L m; cycle 2's selected load is
0.486256 L m versus 0.699667 L m initially, and it removes 3.733333 kg.
A separate zero-mass
fixture uses the real chooser and ledger with stubbed physics/removal:
cycle 1 removes 0 kg, continues, and reduces the limit from 0.700 to
0.459743 L m. The next selected stroke's load falls from 0.654 to 0.327 L m,
with its lip 25 mm shallower. Both zero-mass cycles count toward the budget.

`simulate.plot_cycle` fixes the production rest-after crash. At yaw zero
an empty bucket can have a plan-view world-y span near 1e-24 m. Equal aspect
collapses that axes transform, and `tight_layout` fails while inverting it.
Before layout, any axis span below 1 mm is widened to its centre plus or
minus 1 mm. The saved empty yaw-zero rest renders without a monkeypatch,
and the regression test exercises that span directly. Plot pixels change
where padding is applied; physical export arrays are unchanged.

The smoke config keeps 550 Nm. Rechecking recorded smoke 12572201 cycle 1
against the final branch set gives 106 samples above threshold and a
predicted trip at 3.91125 s, exit 3107, 43.8271% of cut length, and an
8.8103 mm backward jump. This is an offline trace check, not a new GPU run.

Exact comparisons to the preceding repair match 650 nominal reference
arrays, 64 first-study cases, 9 PD air arrays, 26 no-key flow arrays,
27 post-removal arrays and 121 non-timing non-trip export/state arrays.
Physical metrics match; non-trip ledger comparisons exclude only branch
build timing, count, rejections and duration. All 31 unique cases in the
two v2 execution/early-curl test files pass across partitioned CPU runs.
`git diff --check` passes. No nominal reference, PD control, first-study
source or motion/config limit changed.

GPU graph replay, full-resolution curls, naturally late overloads, loaded
clearance at every exit and full 20/100-cycle episodes remain unverified.
Results are read-only; nothing is staged, committed or pushed.


To rerun the early-curl checks on CPU (about 20 minutes; the two coarse
soil cases dominate):

```bash
PYTHONPATH=src python -m pytest -q -p no:cacheprovider \
  tests/test_earth_hole_v2_early_curl.py tests/test_earth_hole_v2_execution.py
git diff --check
```

The coarse fixture bypasses only the CUDA assertion in memory. Building the
escape curls takes 2.7 to 7.9 s per stroke on CPU against about 0.5 s for the
earlier arc, which adds 5 to 13 minutes of host time to a 100-cycle deep run.

### Second-design numerical sensitivity, frozen stroke and shallow episode

Submit once from the Narval repository, using its existing environment:

```bash
sbatch scripts/narval/numerics_v2.sbatch
# Print all ten indices, settings, cell capacities and runtime caps:
PYTHONPATH=src python -m newton_demo.earth_hole.numerics_v2 --list-cases
# Report even when some tasks timed out or failed:
PYTHONPATH=src python -m newton_demo.earth_hole.numerics_v2 --report-only \
  --output results/earth_hole_v2/numerics_<array_job_id>
```

Each A100 array task runs one frozen stroke and an independent shallow episode
in fresh processes, with removal, flow mode, early curl at 1,200 Nm, and a
20-cycle budget stopping on pass. The frozen config includes the first action
and reference from shallow job 12572202; historical results are not needed.
The ten cases are nominal, identical nominal repeat, half coupling step,
100 iterations, 30 mm grid, 64 particles per cell, seeds 1 and 2, graphs off,
and the first study's refined setting (including its 0.625 ms rigid step).
No tests, particle recordings or videos run in this job. Final particles are saved.

The script creates `$SCRATCH/earth_hole_v2/numerics_<array_job_id>` and links it
at `results/earth_hole_v2/numerics_<array_job_id>`, keeping large outputs off the
home quota. It refuses a results path pointing elsewhere. Use a new array
folder for reruns. Cell capacity rounds
`prod(ceil([1.6, 1.6, 0.5] / grid_spacing) + 4)` up to a power of two:
two support cells on each face, 32,912 cells at 40 mm or 70,644 at 30 mm,
giving 65,536 or 131,072. Runtime sparse-grid checks still detect overflow.

Timing uses deep job 12588938's 7,001 s / 57 cycles and first-study numerics
`summary.json` cost ratios (refined 3.338x; graphs off 3.138x). Shallow job
12572202's `episode.log` records 14 cycles but no elapsed time. Each runtime
cap rounds `21 * (7001/57) * ratio * 1.30 + 300` seconds up to five minutes.
Estimated total is **11.75 GPU hours** at twenty cycles, or **8.39 hours** at
fourteen. These are cross-study estimates. Per-case caps total 16.75 hours.
Slurm arrays have one common allocation limit, so every task requests 3 h
20 min; Linux `timeout` enforces the individual 65 to 195 minute caps.

The report writes one table, `numerics.md`, plus its data in `numerics.json`.
Use `--report-path output/numerics.md` to write elsewhere while reading case
folders only. Missing values remain `NA`. Fill changes above two percentage
points are flagged beside the repeated nominal's absolute spread. Conclusions
require feasible, valid, settled strokes or complete episodes; valid-setting
spans also catch differences on opposite sides of nominal. Surface differences
compare lowering from each settled start within the nominal hole footprint.
The `metric_10mm` row remeasures nominal particles without simulation; its pass
is the saved endpoint, not a new choice or stopping history. Its surface
difference is unavailable across grids. This report makes no freeze decision.

For the 30 mm check before the freeze, select the six-case `grid30` set and
override Slurm's default ten-task range. The original ten-case set remains
`default`, including when re-reporting job 12614390.

```bash
sbatch --array=0-5 --time=02:20:00 --export=ALL,EARTH_HOLE_CASE_SET=grid30 scripts/narval/numerics_v2.sbatch
PYTHONPATH=src python -m newton_demo.earth_hole.numerics_v2 --case-set grid30 --list-cases
PYTHONPATH=src python -m newton_demo.earth_hole.numerics_v2 --case-set grid30 --report-only \
  --output results/earth_hole_v2/numerics_<array_job_id>
```

The script requires exactly indices 0 through 5 for `grid30`, or 0 through 9
for `default`, and keeps the same scratch symlink checks. Each task still runs
one independent frozen stroke and a shallow episode with a 20-cycle cap,
stopping on pass. All six cases use 27 particles per cell and 50 iterations.
The rigid step remains 1.25 ms, including for `grid30_dt_2p5ms`, matching the
original `dt_2p5ms` override. Both case sets explicitly retain their numerical
settings when the nominal scene changes; selecting a set makes no freeze decision.

| Index | Case | Grid mm | Coupling ms | Cells | Limit min | GPU h at 8 cycles | GPU h at 20 cycles |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | grid30_nominal | 30 | 5 | 131072 | 80 | 0.402 | 0.945 |
| 1 | grid30_repeat | 30 | 5 | 131072 | 80 | 0.402 | 0.945 |
| 2 | grid30_seed_1 | 30 | 5 | 131072 | 80 | 0.402 | 0.945 |
| 3 | grid30_seed_2 | 30 | 5 | 131072 | 80 | 0.402 | 0.945 |
| 4 | grid30_dt_2p5ms | 30 | 2.5 | 131072 | 115 | 0.606 | 1.409 |
| 5 | grid_25mm | 25 | 5 | 131072 | 135 | 0.696 | 1.633 |

Timing comes from job 12614390's per-case `timings.json`: the 30 mm stroke
took 146.952 s and its eight-cycle episode took 1302.038 s. The half-step
estimate scales these by the measured `dt_2p5ms` to `nominal_40mm` ratios:
1.719 for the stroke and 1.481 for episode seconds per cycle (14 versus 13
cycles). The 25 mm estimate scales by its particle-count ratio,
2,211,840 / 1,280,000 = 1.728. Its bed formula needs 110,976 cells and rounds
up to 131,072. These are estimates, not measured 30 mm half-step or 25 mm
timings. Each cap rounds `(stroke_s + 20 * cycle_s) * 1.30 + 300` seconds up
to five minutes. Total expected work is **2.91 GPU hours at eight cycles**,
or **6.82 GPU hours at twenty cycles**, including six frozen strokes.
The per-case caps sum to 9.50 hours; each array task requests 2 h 20 min.

The new report compares against `grid30_nominal` and uses `grid30_repeat`
for spread; `metric_10mm` remeasures the 30 mm nominal particles. Both sets
show early curl and its cut fraction beside stroke cut error, since a
tripped stroke exits the frozen cut early. Closing lines name every
unqualified case and its reason, including missing or partial measurements.
Job 12614390's `ppc_64` is explicitly listed for `bucket_wall_passage` in
both stroke and episode. Reports can still be redirected with `--report-path`
without writing to the case folders.

### 30 mm nominal jobs before the freeze

The second-study scene now sets a 30 mm MPM grid, 10 mm particles (27 per
cell), and 131072 sparse cells per world. Its 160 x 160 x 50 lattice has
1,280,000 particles, 2.33918 times the former 547,200. All configs extending
this scene inherit those settings. Other numerical settings and the 20/100
cycle budgets stay fixed. The `numerics_v2` default set explicitly pins its
original 40 mm settings, including the exact 0.0133333 m particle spacing;
its finer cases keep their own overrides. Full stroke and episode config
resolution is identical before and after for all 10 default and 6 grid30
cases. Historical results are not rerun. No world count or freeze is decided
by this change.

Submit these three independent jobs from the Narval checkout with its existing
environment. Each reserves one A100, 12 CPUs and 60 GB host RAM:

```bash
sbatch scripts/narval/bed_grid30.sbatch       # 03:30:00
sbatch scripts/narval/heuristic_shallow.sbatch # 05:35:00, tests and world-0 video on
sbatch scripts/narval/heuristic_deep.sbatch    # 18:40:00, tests and world-0 video on
```

| Job | Expected episode/benchmark GPU h | Expected whole allocation GPU h | Allocation limit |
| --- | ---: | ---: | --- |
| World counts, 18 measurements | 2.52 | 2.52 | 03:30:00 |
| Shallow, 8 cycles / all 20 | 0.36 / 0.89 | 1.65 / 2.69 | 05:35:00 |
| Deep, 57 cycles / all 100 | 2.55 / 4.47 | 5.87 / 9.57 | 18:40:00 |

Heuristic whole-allocation estimates include CPU tests while the GPU is reserved
(3471 s measured at 40 mm; job 12816196 needed more than 4500 s, so the
9000 s cap may be used) and video. Shallow's eight cycles were measured
at 30 mm. Deep's 57 cycles are the old 40 mm result, a timing scenario rather
than a prediction of the new stopping count. Video estimates retain 163 frames
per cycle and scale the measured 51 s / 294 frames by 1280000/243000 particles.
Recording and rendering costs at the new grid still need measurement.

The original world-count job 12317451 ran its benchmark from 05:19:52 to
06:24:25, or 3873 s, excluding its tests and floor cases. Its 18 rows total
3409.24 s of dig wall time, 140.98 s setup and 190.96 s initial settling.
The 40 mm table in `results/earth_hole_v2/bed/benchmark/benchmark.json`
records 42-47 s per world-cycle from four worlds onward, indicating GPU
saturation. Scale this workload by the particle ratio, `1280000 / 547200`,
rounded to 2.339. The one-world heuristic per-cycle ratio does not capture
the saturated cost. Expected benchmark time is `3873 * 2.339 = 9058.95` s,
or 2.52 GPU h. With a 30% margin and 600 s allowance, the new limit rounds
`3873 * 2.339 * 1.30 + 600 = 12376.63` s up to the next five minutes: 03:30:00.

`bed_grid30.sbatch` runs only `bed --check world-count`: counts 1, 2, 3, 4,
6 and 8, three fresh-process repeats each, finishing a smaller count before
growing. It calls the existing `benchmark.measure` with the scene config,
preserving the original full `dig_step` workload: approach, cut, curl, two
one-second holds and removal. No heuristic, floor-depth cases or CPU tests
run in this job. CUDA graphs are enabled and particle recording is disabled.

Output lives at `$SCRATCH/earth_hole_v2/bed_grid30_<jobid>`, linked from
`results/earth_hole_v2/bed_grid30_<jobid>`. The script uses the numerics job's
symlink checks and refuses a results path pointing elsewhere. Use a new job
folder for each run. Inspect:

- `benchmark/benchmark.json`: table of median wall seconds per cycle per
  world, stepping rates, peak Warp GPU pool GB per count, and failures.
- `benchmark/wNNN_graph_rR.json` and `.log`: each measurement's config,
  particles, setup/settling times, feasibility and physics checks.
- `benchmark/config.json`, `benchmark.log`, `gpu.txt` and `exit_code.txt`.

The table is saved after every measurement. CUDA allocation exhaustion records
`stop_reason: out_of_memory`, the failed count/repeat and its log, then returns
normally without trying larger counts. Earlier measurements survive and
`complete` remains false; no count is selected from that partial sweep.
Other measurement failures are saved and produce a nonzero exit. The existing
selection rule still requires a complete sweep with captured graphs and every
world feasible and physically valid. Even a selected count remains a benchmark
recommendation for the later freeze.

The heuristic scripts retain their commands and defaults, including shallow
tests and world-0 video. At 161 s/cycle, shallow's full budget needs 3220 s;
`20 * 161 * 1.25 + 300 = 4325` s rounds to a 4500 s episode cap. Deep job
12588938 took 7001 s for 57 cycles at 40 mm. Scaling by 161/123 gives
9163.91 s for 57 cycles, or 16077.04 s for 100. The conservative
`100 * 161 * 1.25 + 300 = 20425` s rounds to a 20700 s episode cap, so the
full unchanged budget fits. Estimated video times are 2978.82 s shallow and
14894.10 s deep at full budgets; doubling and rounding gives 6000 and 30000 s
caps. Adding 9000 s tests and 600 s reporting gives the allocation limits above.
Heuristic outputs remain `results/earth_hole_v2/heuristic_shallow_<jobid>` and
`results/earth_hole_v2/heuristic_deep_<jobid>`.

### Frozen deep-hole centre check, 2026-12-20

After the freeze tests, the orchestrator submits the 0.4 x 0.25 m hole at
centre [0.25, 0.0] m (1.05 m swing radius), with its 114-cycle budget:

```bash
EARTH_HOLE_SKIP_TESTS=1 EARTH_HOLE_SKIP_VIDEO=1 sbatch --time=07:00:00 scripts/narval/heuristic_deep.sbatch
```

This uses one A100 and one heuristic world. The script's episode cap is now
23,400 s, sized for the 114-cycle budget, which leaves 1,800 s within the
seven-hour allocation for setup and reporting.
The CPU planning-only check on a synthetic flat settled surface at z=0.254 m
returned a stroke at the new centre in 10.2 s, with clear floor/wall checks;
it did not simulate soil or verify full-depth reach. Inspect the new run's
`summary.json` / `terrain` for machine-side wall contact and gap, plus its
per-cycle feasibility, physics validity and terminal stop. This submission
command was recorded, not run as part of the freeze.

### Cylinder CEM pilot and removed-soil continuation

`configs/earth_hole_v2/cem_shallow.json` inherits the frozen shallow scene:
0.3 m diameter, 0.10 m depth, centre [0.1, 0], 8 worlds and 20 executed cycles.
Its `search.cylinder_fill_penalty_weight` is 100, the user's provisional choice
of 2026-12-21 for this Batch 7 development episode: one fill point is worth
5000 J. The pilot sets the study value. The CEM entry point and job preflight
refuse null; the inherited provisional 1.0 is never used. Energy is a quasi-static estimate, not measured consumption.

Population is 8 (one candidate per study world). The first-study CEM settings
retained from `configs/earth_hole/search_pilot.json` are 3 generations, 2 elites,
minimum unit standard deviation 0.05 and horizon 2. Execute one, then replan;
the last decision uses horizon 1. Candidate cycles use their own terrain and
removed flags, the dump-free stroke, flow valves, early curl, and both removal
holds. The score is estimated joules / 5000 plus the configured weight times
cylinder fill. Failed plans cannot be selected. An infeasible executed cycle
counts as a failure even if the episode continues and later clears the hole.

```bash
source ~/.venvs/newton312/env.sh
PYTHONPATH=src ~/.venvs/newton312/bin/python -m pytest -q tests/test_earth_hole_v2_branching.py

# GPU workstation or Narval allocation; continuation does not need a score weight.
PYTHONPATH=src python -m newton_demo.earth_hole.cli validate --check continuation --cycle removed \
  --config configs/earth_hole_v2/cem_shallow.json --output tmp/cem_continuation
PYTHONPATH=src python -m newton_demo.earth_hole.cli compare --methods cem_mpc \
  --config configs/earth_hole_v2/cem_shallow.json --seed 0 --output tmp/cem_shallow
PYTHONPATH=src python -m newton_demo.earth_hole.cli compare --methods cem_mpc --report-only \
  --config configs/earth_hole_v2/cem_shallow.json --output tmp/cem_shallow
# Submit only when authorized; implementation does not submit this job.
sbatch scripts/narval/cem_shallow.sbatch
```

The continuation case removes different bed particles in each world, saves,
removes more, restores and branches. It checks all three flag arrays, parked
positions, unchanged array addresses, and bit-identical continuation of the
source world against its unbranched run. Restore is checked in every world.
Destination worlds have exact copied particles and flags at the branch, but
their later trajectories can drift because Newton resets their warm starts.
The CPU test bypasses only the existing CUDA device assertion, retaining all
numerical assertions; its coarse simulation does not qualify the study physics.
The job runs the full-resolution GPU case before the episode and blocks CEM
if it fails. The legacy continuation command without `--cycle removed` is unchanged.

`cem_shallow.sbatch` links its results path to
`$SCRATCH/earth_hole_v2/cem_shallow_<jobid>` and requests 44:25:00. At the measured
90 s/world-cycle (benchmark 12816194), candidates cost
`3*8*(19*2+1) = 936` world-cycles and execution costs `20*8 = 160`, including
idle companion worlds. Total is `1096*90 = 98640 s` (27.4 h). A 25% margin and
600 s setup give the 123900 s episode cap. The allocation also includes 9000 s
tests, 1800 s continuation, 18600 s separately counted recording re-execution,
6000 s video and 600 s scalar report/margin. These are timing estimates, not
measurements of the new planner; stretched cycles and CPU reference building
may cost more. `EARTH_HOLE_SKIP_TESTS=1` and `EARTH_HOLE_SKIP_VIDEO=1` are optional.
Scalar reporting always precedes recording/video, including after a timeout.

Inspect `continuation/continuation_removed.json`, `cem_mpc/summary.json`,
`cem_mpc/decisions/*.json` (all candidates and the executed action),
`cem_mpc/planning_ledger.json` and `exit_code.txt`. The ledger counts every
simulated world-cycle, including held/rejected slots and execution companions;
setup, stepping, metrics, save/load/branch and final-rest times are separate.
After interruption the scalar report retains completed decisions and the latest
completed simulation charge. Recording re-executes only committed actions with
the original 8 worlds, saves dig and both holds, and compares their scalar
results exactly before allowing video. Its compute is in
`recorded/reexecution.json`, separate from planning compute.

### Replay an existing cylinder CEM run on Narval

From the Narval checkout, run:
`sbatch scripts/narval/cem_replay.sbatch /scratch/fjavid/earth_hole_v2/cem_shallow_12897406`.
This uses the same venv and GPU account as `cem_shallow.sbatch`, reads the existing
`cem_mpc/`, and writes `recorded/`, `video/` and logs under a fresh
`$SCRATCH/earth_hole_v2/cem_replay_<jobid>/`. The 7-hour allocation covers
18600 s re-execution, 6000 s video and 600 s margin. Video runs only after the
exact scalar comparison passes. Re-execution keeps all eight worlds, the
24 s cycle capacity and the configured 15 fps particle recording (370 frames).
`Planner.commit` already executes horizon one; the search config is unchanged.

Job 12897406 ran out of GPU memory in `Planner.commit` while saving a new
checkpoint: two 7.31 GB checkpoints coexisted alongside the 5.68 GB recording
buffer. The fix drops the old checkpoint before saving the new one, after
`run()` has restored from it. Physics and RNG are unchanged. The corrected
peak has not been measured yet; `recorded/reexecution.json` now records
`pool_high_bytes`, Warp's measured GPU pool high-water mark. Full-resolution
GPU validation is still required. The source run and planning outputs are unchanged.

### Cylinder transition collection (reduced second study)

From the Narval checkout, submit the pilot, inspect its counts and timing, then
submit the array on the same tested code:

```bash
sbatch scripts/narval/collect_pilot.sbatch
sbatch scripts/narval/collect_array.sbatch
```

The pilot uses the 0.3 x 0.10 m hole and scene/action seed 100. Array tasks
0–5 use depths 0.05, 0.05, 0.10, 0.10, 0.15 and 0.15 m with seeds 101 to
106; task 6 adds seed 107 at 0.10 m. Each task has its own scene and action seed. Each runs 8 worlds for 20 collection cycles: four
independent cylinder heuristics with Gaussian action noise (standard deviation
0.15 of each search range, clipped to its bounds), four uniform random
policies. Rejections and infeasibility continue; invalid physics stops that
world. Held rejections use removal's resting-bucket exception for the momentum
ratio (zero moving-body impulse); the raw check remains in the cycle ledger.
The frozen episode budgets remain 20/20/30; collection uses its own
20-cycle horizon. No CEM source is used.

Outputs go directly to `$SCRATCH/earth_hole_v2/collect_pilot_<jobid>/` and
`collect_<arrayid>_<task>_<hole>_s<seed>/`. Inspect `data/collection.json`
(elapsed seconds per recorded transition, full compute ledger, per-world
cycles and source hashes), `data/transitions.npz`, `check/collection_check.json`
and the logs. Transitions are saved after every completed cycle. CPU tests run
first in the pilot only. Particle recording is off.

At the benchmark 12816194 rate of about 90 s/world-cycle, one 8-world cycle
takes 12 minutes. Each 160-transition job costs about 4 A100 hours, or 5 hours
with the 1.25 margin. The pilot requests 07:50:00 (9000 s CPU tests, 18600 s
collection including setup, 600 s check/margin); each array task requests
05:20:00. Seven array tasks cost about 28 A100 hours before margin; with the
pilot, 32 hours, or 40 hours with margin. Total requested allocation including
tests/setup/checks is 45 h 10 min. These are estimates; stretched cycles and
heuristic reference building may change the pilot's measured rate.

There are 1120 attempted transitions in the array and 160 in the pilot.
Rejected holds and invalid runs can reduce the usable count; 1000 valid action
transitions are an acceptance target, not guaranteed by the job dimensions.
Check all files together (repeat `--dataset` for every file):

```bash
PYTHONPATH=src python -m newton_demo.earth_hole.cli validate --check collection \
  --dataset "$SCRATCH/earth_hole_v2/collect_pilot_<jobid>/data/transitions.npz" \
  --dataset "$SCRATCH/earth_hole_v2/collect_<arrayid>_0_d05_s101/data/transitions.npz" \
  --output tmp/collection_check
```

The check prints valid action counts per source, depth and zero-based cycle
index, plus valid-physics and held counts. Here a valid action transition has
valid physics, an executed (not held) action, and finite action parameters;
infeasible executions remain useful negative feasibility examples. It reports
whether the 1000-transition target was met. Splits use whole `(file, run,
world)` trajectories, shuffled with `--seed` (default 0), at 70/15/15 with
integer rounding, and assert disjointness and complete coverage. The split
manifest is also written when `--output` is given. Use the combined manifest
for training, rather than combining the individual jobs' split manifests.

The cylinder NPZ reuses the first study's absolute `surface_before/after` and
mass-equivalent `thickness_before/after` maps. New `height_before/after` maps
are supported-surface height minus the settled bed's supported surface, in
metres, without pooling or smoothing. All six maps have shape `(N, 80, 80)`,
axes `(transition, x, y)`, at 20 mm spacing over x=[-0.5, 1.1], y=[-0.8, 0.8].
This measurement grid is independent of the frozen 30 mm MPM grid.
`action` has shape `(N, 5)`: yaw radians, end radius, run length, bottom height,
and terrain-derived entry top height (the last four in metres). A rejected
action retains its four requested parameters with a NaN entry top; no chosen
action is five NaNs. `held` distinguishes holds from executed actions.

`labels` has shape `(N, 9)`, with `label_names`: estimated pump energy J, peak
boom/stick/bucket torques Nm, removed mass kg for this cycle, cylinder fill
before/after, feasibility and valid physics. Energy and torques include both
removal holds; energy is a quasi-static estimate, not measured consumption.
`source`, `run`, `world`, `cycle`, `held`, `scene_seed`, `hole_depth_m` each have
shape `(N,)`. File metadata are `grid_lo` `(3,)`, `grid_spacing` scalar,
`settled_surface` and `settled_thickness` `(80,80)`, and scalar `energy_kind`.
The first study keeps its original transition fields and labels.

## Cylinder height model (Batch 9, CPU)

Once the Narval Batch 8 NPZ files are copied locally, pass every file together
in the same order to both commands. Training needs no Newton rollout or GPU.
The local venv has torch 2.16.0; Narval's venv has CPU torch 2.9.1. The code
uses APIs available in both. `--device cpu` is the default; another torch device
can be selected when available.

```bash
source ~/.venvs/newton312/env.sh
source ~/.venvs/newton312/bin/activate
PYTHONPATH=src python -m newton_demo.earth_hole.cli train --model heightnet \
  --dataset /path/to/A/transitions.npz --dataset /path/to/B/transitions.npz \
  --output tmp/heightnet --seed 0
PYTHONPATH=src python -m newton_demo.earth_hole.cli validate --check heightnet \
  --dataset /path/to/A/transitions.npz --dataset /path/to/B/transitions.npz \
  --output tmp/heightnet
```

`train` writes `ensemble.pt` and `training.json`. `validate` loads that model
(or trains one if absent), refits the pooled MLP reference, fits the 25/50/100%
learning curve, and writes `checks.json`, `errors_by_cycle.png` and
`learning_curve.png`. Reuse the original dataset order: the saved SHA-256 list
must match. Validation uses the checkpoint's training settings; `--seed` and
`--epochs` apply only when training a new checkpoint. Use a new output folder
for a different experiment. Default training is three members, at most 80
epochs each, patience 12, batches of 32, and four CPU threads. Checking costs
additional fits for the reference and the two smaller training sets.

The encoder-decoder has 80/40/20-cell resolutions and 6/12/24 channels,
skip connections, smooth SiLU activations and action FiLM at the bottleneck:
15,037 parameters per member (45,111 across three members). Inputs are the
height change from the settled bed, the settled surface, five action values,
and fixed coordinate planes. The settled surface recovers absolute terrain z
because the bottom and entry heights are absolute. No target, cylinder fill,
cycle, thickness or future image enters the model. Action normalization uses
one fixed union of the three frozen search boxes, at nominal bed surface
z=0.26 m; entry top uses the bed's vertical extent. Values are not clipped.

Splits match `check_collection` at seed 0: whole `(file, run, world)`
trajectories, 70/15/15. Bootstraps also sample whole training trajectories.
Feasibility uses every non-held valid-physics row; image and scalar regression
use only feasible rows. Input scales use training rows, target scales use
feasible training rows. The MLP reuses the first study's two-layer, width-256
network, with 4x4 pooling to cover the entire image and bilinear upsampling.
All three methods are scored on identical feasible rows and all 80x80 cells;
the changed-cell diagnostic selects actual changes greater than 1 micrometre.
No-change's scalar/feasibility references predict training means. Acceptance
requires strictly lower full-image RMSE than both references at every test
cycle index. A missing score fails acceptance. `checks.json` says plainly
when the model is not accurate enough. The gradient check compares autograd
with central differences of the model in float64; it tests a dimensionless
sum of predicted scalar heads, not a simulator gradient or planner objective.

Synthetic smoke data (1,120 transitions, 56 trajectories, 20 cycles) and timing:

```bash
PYTHONPATH=src python -m newton_demo.earth_hole.heightnet_synthetic \
  --output /tmp/heightnet_smoke/transitions.npz
PYTHONPATH=src python -m newton_demo.earth_hole.cli train --model heightnet \
  --dataset /tmp/heightnet_smoke/transitions.npz --output /tmp/heightnet_smoke/model
PYTHONPATH=src python -m newton_demo.earth_hole.cli validate --check heightnet \
  --dataset /tmp/heightnet_smoke/transitions.npz --output /tmp/heightnet_smoke/model
```

Tests pass outside the sandbox (13 passed); `train` on the 1,120-transition
synthetic set took 452 s wall on the Mac CPU (3 members).

## Cylinder HeightNet planner pilot (Batch 10)

`heightnet_shallow.json` plans one cycle, verifies at most eight distinct actions
in the eight Newton worlds, executes the best completed candidate by true
`energy / 5000 + 100 * fill`, then replans. Fewer distinct candidates leave held
slots; every slot is charged. Weight 100 is provisional, as in the CEM reference.
**Seed correction:** the saved configs for CEM 12897406 and heuristic 12816196
use **scene seed 42**. CEM's **search seed is 0**. This pilot matches both;
the task prompt called the scene seed 0. The old configs/results are unchanged.

The model adds its cycle delta to the current absolute surface. For each member,
fill is the footprint-weighted height clipped between cylinder bottom and top,
divided by depth. Clipping uses `w * (softplus((z-bottom)/w) -
softplus((z-top)/w))`, `w=0.0005 m`, with the metric's fractional XY coverage.
The bound against sharp height-field fill is `w*log(2)/depth`: 0.003466 at
0.10 m depth (tests allow 0.0035 absolute fill). Loose soil above an unsupported
gap is absent from this approximation; Newton's particle metric remains decisive.

The searched score is `mean(E)/5000 + 100*mean(F) +
10*mean(softplus(-logit)) + 100*(sqrt(mean((F-mean(F))^2)+1e-12)-1e-6)`.
Adam uses 32 interior uniform starts, 60 steps, learning rate 0.08 and sigmoid
unit coordinates. Starts and endpoints compete for a shortlist with pairwise
maximum coordinate distance >0.05. Entry top is recomputed from the current
terrain using the cylinder stroke's wide bucket profile. Its grid-bin maximum
is locally constant in action, with discontinuities at bin/mask boundaries.
Horizon one avoids composing unverified images beyond the one-cycle training.

`summary.json/ranking_gate` compares only completed, finite candidates in
shortlists with at least two such candidates. Lowest predicted full score wins
if it has the lowest verified cylinder score. Predicted ties choose the first
shortlist member; tied verified minima all win, with chance expectation
`number_of_tied_minima / eligible_count`. Spearman uses average ranks; constant
ranks contribute zero. **Pass: win count strictly exceeds summed chance AND
mean Spearman > 0.** No eligible shortlists fails. `pilot_gate_passed` additionally
requires a terminal report. Each decision saves both scores for every candidate.

```bash
# Orchestrator: run outside the torch-crashing sandbox, CPU only, before submission.
PYTHONPATH=src ~/.venvs/newton312/bin/python -m pytest -q -rs --durations=10 \
  tests/test_earth_hole_v2_heightnet_planning.py tests/test_earth_hole_v2_heightnet.py

# On a GPU workstation/allocation with the copied, validated model folder:
PYTHONPATH=src python -m newton_demo.earth_hole.cli compare --methods heightnet_mpc \
  --model-dir /path/to/model --config configs/earth_hole_v2/heightnet_shallow.json \
  --seed 0 --output tmp/heightnet_shallow
PYTHONPATH=src python -m newton_demo.earth_hole.cli compare --methods heightnet_mpc --report-only \
  --config configs/earth_hole_v2/heightnet_shallow.json --output tmp/heightnet_shallow
PYTHONPATH=src python -m newton_demo.earth_hole.cli reexecute \
  --run tmp/heightnet_shallow/heightnet_mpc --output tmp/heightnet_recorded

# Narval is offline until 2027-01-05. Ready to submit then; not submitted during implementation.
sbatch scripts/narval/heightnet_shallow.sbatch /path/to/copied/model
```

At 90 s/world-cycle, verification costs `8*90=720 s`. `Planner.commit` executes
world 0 but also simulates seven held companions, costing another 720 s, not
90 s. Twenty decisions cost 320 world-cycles / 28,800 s / **8 A100 hours**,
plus CPU search and setup. With eight shortlisted actions, one decision evaluates
the ensemble `32*61+8=1960` times (5880 member evaluations for three members).
Model timings remain unmeasured. The ledger includes `online_search_seconds`,
`model_plan_evaluations`, `model_member_evaluations`, `model_load_seconds`,
`newton_verification_seconds`, and CEM's existing Newton timing/world-cycle fields.
Verification wall time overlaps those component timings; do not add it twice.

The job requests **20:10:00**: 9000 s CPU tests, 1800 s GPU continuation,
36,600 s episode (25% Newton margin + 600 s setup/model allowance), 18,600 s
recording re-execution, 6000 s video and 600 s reporting. Tests fail before any
episode; the copied model must include an accepted `checks.json`. An EXIT trap
writes `exit_code.txt`. Outputs go to
`$SCRATCH/earth_hole_v2/heightnet_shallow_<jobid>/`; scalar reporting runs after
an episode timeout and before replay/video. Replay compute is separate, and
video requires exact scalar reproduction. Inspect the gate even if exit code
is zero. The real pilot, measured cost, and final study manifest remain pending;
CPU/synthetic tests cannot establish the learned model's planning gate.
