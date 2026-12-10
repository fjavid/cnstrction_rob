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
