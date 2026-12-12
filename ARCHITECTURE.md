# Architecture

How the simulation, control, analysis and result artifacts fit together.

## Overview

<!-- What the system does, and the path a request or run takes through it. -->

The Python package `src/newton_demo/` builds and runs Newton physics models.
Newton uses Warp arrays and kernels on the requested CPU or CUDA device.
Simulation output flows to `results/` and is read by the plotting command.

## Modules

<!-- The handful of files or packages that matter, and what each owns. -->

- `common.py` loads configuration, checks devices, records provenance, and writes results.
- `validation.py` compares a physical pendulum to the small-angle analytical solution.
- `ur10.py` implements fixed-rate sinusoidal joint control and replicated-world timing.
- `_cable_scene.py` adapts the Newton 1.8.0 Franka example with configurable materials.
- `cable.py` records trajectories and measures placement, lift, settling, and tracking.
- `benchmark.py` runs isolated cases sequentially and records every case's status.
- `plot.py` produces figures and cable animations from saved results.
- `newton_earth/` adds a separate implicit MPM bucket–soil study. `scene.py`
  builds world-local colliders and particles; `trajectory.py` defines continuous
  poses/velocities; `rollout.py` owns reset, GPU graphs and physical metrics.
  `benchmark.py` runs isolated GPU cases; `dataset.py` collects labeled rollouts;
  `surrogate.py` trains a terminal-metric MLP; `optimize.py` compares CEM,
  Newton finite differences and surrogate autograd; `validate.py` rechecks
  selected trajectories with a common refined numerical setup. `plots.py`
  renders the recorded data. Implementation status is in
  `PROGRESS.md` and the source specification is `SPECS/newton_earth_plan.md`.

## Data and artifacts

<!-- Datasets, generated outputs, checkpoints, schemas. Which are inputs, which
are derived, and which must never be edited by hand. -->

JSON files in `configs/` contain the baseline parameters. Each run saves effective
configuration, software versions, source hashes, and hardware in `metrics.json`.
Compressed NumPy trajectories retain state samples at the control frequency.
CSV files provide scalar measurements and benchmark summaries. `results/final/`
holds the main experiment suite. Logs and independent reviews are also under
`results/`. Downloaded robot assets and compiled kernels are cached in `.venv/cache/`.

## Invariants

<!-- Properties that must hold, and what breaks if they do not. This is the most
useful section for an agent: it is where subtle logic gets documented before
someone "simplifies" it. -->

Control stays at 50 Hz for UR10 and 60 Hz for the cable during time-step sweeps.
Timing excludes setup, compilation, graph capture, warm-up, and host trajectory copies.
Graph replay supports both odd and even substep counts through alternating buffers.
The cable baseline preserves the upstream scene and bidirectional proxy feedback.
Simulation completion and manipulation success are recorded independently.

NewtonEarth gradients pass through the learned surrogate, not the implicit MPM
solver. Bucket motion is prescribed; recorded reaction impulses do not drive a
rigid-body controller. All MPM history and collider caches reset before complete
settling is recreated. Independent particles are contiguous by world, with
`separate_worlds=True`; no bucket or side boundary is global. Solver iterations
are fixed to prevent global convergence stopping from coupling world runtimes.

## Articulated NewtonEarth extension

`earth_articulated/` is separate from the preserved bucket-only `newton_earth/`.
Its fixed-base three-joint MuJoCo/Warp machine receives actual MPM body wrenches;
its dynamic state is never prescribed during a rollout. `scene.py`, `kinematics.py`
and `trajectory.py` define the original procedural machine and tool references.
`hydraulics.py` and Warp `kernels.py` compute delivered efforts and quasi-static
pump estimates. `environment.py` owns both solver states, full/selective reset,
explicit partitioned coupling and GPU logging; `metrics.py` validates actual
motion, strict cavity retention and hydraulic limits. `leakage.py` monitors
closed-wall passage during the hold; `reconciliation.py` separates cavity,
contact-skin and other mass and measures terminal wall penetration.
`viewer.py` records Newton
native GL/particle replay; rendering is separate from headless benchmarks.

`dataset.py` collects complete-cycle labels; `surrogate.py` fits one smooth
ensemble per spline dimension; `optimize.py` performs CEM, true-solver finite
differences and surrogate-only autograd, with charged single-world rechecks.
`benchmark.py` and `plots.py` summarize actual measured artifacts. Configuration
is under `configs/earth_articulated/`, corrected output under
`results/earth_articulated_corrected/`. The original `results/earth_articulated/`
study is retained as superseded diagnostics after a missing proxy rewind was fixed.
The formulas and limitations are in `docs/earth_articulated_physics.md`.

Invariants: MPM impulses are applied exactly once over the coupling interval;
soil torque and velocity use the same COM reference. MPM's velocity proxy rewinds the previous
applied reaction with the same effective mass/inertia it supplies to contact;
actual rigid velocities are not overwritten. Near-inner-wall skin is a reported
mass covariate, not part of the strict cavity objective. Only delivered actuator
work enters hydraulic accounting. Flow violations reject a trajectory; pressure
clipping is not a flow governor. Native model-state logging alone does not save
separate-model MPM particles, so soil snapshots are explicitly recorded. No
Newton solver/contact/cavity-count derivative is claimed. The earlier paragraph
about prescribed bucket motion applies only to `newton_earth/`, not this module.

## Hole excavation study

`earth_hole/` is the multi-cycle hole study specified in
`SPECS/newton_earth_hole_plan.md`. It imports generic functions from
`earth_articulated/` and changes none of that package's sources, configurations
or results; `scripts/validate_articulated_delivery.py --sources-only` checks the
preserved hashes. Status and measurements are in `PROGRESS.md`.

`target.py` defines the required removal, the allowed removal envelope and the
spoil zone from a plan-view footprint. `metrics.py` measures a final particle
state on a metric grid that is independent of the MPM grid: supported terrain
height, missing and excess volume, spoil placement and a mass ledger by origin
and final location. `synthetic.py` builds hand-made particle scenes with known
answers and `validation.py` checks the metrics against them.

`contact.py` runs the preserved 3R environment through a subclass that adds
logging: wall passage over the whole path, particle depth in the wall slabs,
floor exits, total soil momentum and total collider impulse. For the candidate
repairs the same subclass can replace the soil's collider set with watertight
surfaces or call `project_outside`; a default run changes nothing. Its stages
reproduce the preserved fine-grid failures, repeat paths over particle
samplings at two numerical references, change one numerical factor at a time
and test candidate changes. `contact_report.py` turns the saved runs into the
tables, figures and checks of `validate --check contact`.

The installed implicit MPM solver concatenates the boxes of a body, and all
static shapes of a world, into one collider mesh. Faces where two boxes touch
stay inside the solid, and the sign of the collider distance is undefined
along them. Particles crossed the bucket walls and the ground there. So in
the new scene (`scene.make_soil`) the soil never reads the rigid model's
shapes. The `contact.py` stages keep the preserved boxes unless
`watertight_colliders` is set. `scene.union_mesh`
builds one closed surface per body from the same boxes, `scene.collider_model`
puts those surfaces in a second, shape-only model, and the MPM collider setup
reads that model for shapes while poses, centres of mass and contact inertia
still come from the rigid model. MuJoCo and the viewer keep the boxes.

`machine.py` puts a swing joint about world +Z under the preserved planar arm
and gives forward and inverse kinematics in task coordinates (r, z, pitch,
yaw). `motion.py` builds a cycle from phases of clamped B-splines (cubic from four control points up) with
deadlines. `actuation.py` adds a quasi-static swing motor to the three
cylinders on one shared pump. `scene.py` builds the Newton models and
`episode.py` owns the persistent state, the controller kernel and the logs.
`simulate.py` saves actual states and `recording.py` replays them in Newton's
viewer.

`dig.py` turns a dig action (swing angle, end radius, level-run length, lip
height) into the phases of one cycle through a fixed stroke template.
`heuristic.py` chooses the next action from the measured terrain;
`simulate --method heuristic` runs it cycle after cycle without resetting the
soil. `pilot_report.py` reads the saved single-cycle and single-stroke pilots.
`soils.py` holds the friction presets and the soil-only slump, drag and press
benchmarks; `numerics.py` runs one frozen stroke with one numerical factor
changed per case, each case in its own process.

`branching.py` saves and restores every Warp array the episode owns (rigid
states, MuJoCo-Warp data, the soil state with its per-particle history, the MPM
solver's warm starts and grid status); views into the solver's pooled per-step
temporaries are rebuilt every step and skipped. `branch` copies one world's
execution state into the others through an allowlist of per-world arrays and
then the solver's own warm-start reset; `check_branch` reports anything else
that changed. `continuation.py` checks that a restore continues bit for bit and
measures how far a branched world drifts from its source. `planning.py` runs
direct Newton CEM over open-loop plans of dig cycles: candidates run in branched
worlds from one saved bed, and the selected plan and the heuristic run again in
world 0 from that bed, which restores exactly. Its `Planner` also records one
transition per world and cycle (mass map before and after, action, labels) and
can commit one cycle in world 0 as the next decision state.

`surrogate.py` fits a three-member MLP ensemble (torch, CPU) from transitions:
pooled mass-map change and action in, the next map change, cycle labels and a
feasibility probability out, with splits by whole trajectory. Its `check`
refits the ensemble on subsets (fractions of the training trajectories, and
all data but one bed) and compares the ensemble spread with the error.
`surrogate_planning.py` searches plans on that model by gradient and by CEM with
the same number of model evaluations, and verifies the shortlists in Newton.
`mpc.py` runs whole episodes under one set of rules for the heuristic, CEM-MPC
and surrogate MPC (plan two cycles, execute one, shorten the horizon near the
cycle budget, final settle), and re-executes an episode with particle snapshots
for recordings, or under overridden settings for a sensitivity check. `study.py` runs the frozen
manifest one process per episode and builds the paired tables, the per-cycle
progress figure, the replanning summary (how far each executed action moved
from the previous decision's plan, also as a fraction of its search range) and
the surrogate MPC's predicted against verified merit, and the settled terrain
sections through the hole centre (`study_sections.png`). With `--worker`, several
processes (one per GPU, on a cluster) share the study folder. Each takes a task
by creating its claim file, and the ledger records the host of each episode so
that timings from different machines are reported apart. `benchmark.py`
times stepping against the number of worlds. `artifacts.py` (`validate --check
artifacts`) checks that every results path a report cites exists and that every
cited video decodes to its recorded frame count; a video of a re-execution must
also come from one that reproduced its episode. None of these differentiate
through Newton MPM; gradients are the learned model's.

Invariants of this module:

- Hole metrics come from the supported surface, not from cell-by-cell mass
  differences, which turn millimetres of particle motion into volume.
- Diagnostic logging must not change a run. The reproduction stage compares a
  logged run with the preserved result and fails above 1e-6 relative difference.
- Acceptance limits live in code (`contact_report.LIMITS`, the `tolerances`
  section of the configuration). Six of the eight contact limits were set before
  the runs they judge. The other two are marked in `contact_report.LIMITS`.
- In the four-joint episode the controller samples and holds at
  `control_dt_s`. Changing `rigid_dt_s` does not change the controller. The
  `contact.py` stages inherit the preserved controller, which runs every rigid
  step.
- In the new scene soil collides with watertight surfaces only: one closed mesh per body and one
  for the statics, with a floor slab in place of the infinite ground plane. A
  body added to the rigid model must also be added to the collider model, in
  the same order, or the soil will not see it.
- An episode never resets, deletes or moves soil between cycles.
- A phase deadline is checked at the end of the motion, before any dwell.
- Pump energy is a quasi-static estimate with no regeneration. No derivative
  through Newton MPM is computed or claimed.
- A world's result does not depend on what the other worlds run, but two worlds
  given the same input drift apart at the particle level. Execution therefore
  restores the saved state into world 0; candidate worlds are approximate copies.
- Candidate evaluations never change the execution state: every evaluation
  starts from a restored snapshot, and the execution runs from the same snapshot.
- Comparison and episode outputs (`comparison.json`, `mpc.json`) record the
  SHA-256 of every `earth_hole` source when the run starts, after importing
  the learned-model modules (`planning.source_hashes`). The study report lists
  every episode whose hashes differ from the first episode's.

