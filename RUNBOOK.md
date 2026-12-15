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
floor -0.24 m, nominal surface 0.26 m, 547,200 particles per world. The machine
and blunt bucket stay fixed. The lip decision is separate. `PROGRESS.md` records
the floor/bounds audit, the exact lattice and the resource arithmetic.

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

CPU code-path checks use `python -O`, `simulation.device="cpu"`, 0.04 m
particle spacing and 10 MPM iterations. Add this to the simulation commands:

```bash
--override '{"simulation":{"device":"cpu","particle_spacing_m":0.04,"mpm_iterations":10}}'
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

Use the shallow 0.3 m by 0.10 m cylinder or deep 0.4 m by 0.25 m cylinder,
centred at [0.1, 0] m, with the blunt lip. Budgets are 16 and 100 cycles.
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

Use 115 wall seconds per cycle from the GPU episode, which ran 60 cycles
between minutes 55 and 170, including choice and recording. The old bare
benchmark's 77.3 s understates that work. With a 1.25 margin, estimates are
2300 s shallow and 14375 s deep. Episode caps are 2400 and 14400 s.
At 163 frames/cycle and `51/294 * 547200/243000` seconds/frame, video
estimates are 1018.76 and 6367.23 s. Caps of 2400 and 13200 s exceed twice
the estimates. Keep 4500 s for CPU tests and 600 s for report/margin.
Totals are 9900 s (02:45:00) and 32700 s (09:05:00). Each job uses one A100,
12 CPUs and 60 GB RAM. These revised caps still need a measured rerun.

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
