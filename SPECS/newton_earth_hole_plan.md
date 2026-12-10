# NewtonEarth: shape-constrained 3D excavation research plan

Date: 2026-12-10. Status: research and implementation specification; no new
experiments have been run for this plan. Style contract: MVP.

This document defines the next study requested in the conversation. It takes
priority for this extension over `SPECS/newton_earth_articulated_plan.md` and
`SPECS/newton_earth_plan.md`. Those studies and their working commands/results
remain intact. Implementation batches are in `TASKS/newton_earth_hole.md`.

## 1. Research question and scope

Can a differentiable learned model reduce the total planning cost of excavating
a specified, stable 3D hole while meeting machine and hydraulic constraints,
compared with direct Newton CEM search and receding-horizon planning?

The target is a hole with a required bottom footprint and depth, an allowed
side-slope region, and a separate spoil destination. An episode contains multiple
dig, lift, swing, dump and return cycles. The soil evolves throughout the episode.
Finishing with a full bucket is not task success. Neither is moving soil to an
unapproved part of the site or compressing it instead of removing it.

Required scope:

- Four actuated joints: base yaw, boom, stick and bucket, with fixed chassis.
- Existing Newton MuJoCo/Warp rigid dynamics and two-way implicit MPM coupling.
- Configurable spatial cubic B-splines, pressure-limited actuation and estimated
  hydraulic energy, including the swing motor.
- A terrain-conditioned differentiable surrogate, direct CEM baselines, and
  cycle-level MPC with explicit timing and state-continuation validation.
- Different soil parameters and hole shapes, numerical sensitivity experiments,
  A100 throughput measurements, actual recordings and reproducible comparisons.

Non-goals: tracks/vehicle relocation, arbitrary bucket roll, full hydraulic
circuits, pore-water physics, a new differentiable MPM solver, and immediate
real-time control or commercial-machine calibration. Physical experiments are a
valuable later validation stage, not a result promised by this simulation study.

## 2. Related work and proposed contribution

The following works were identified in the preceding survey. This is a focused
starting bibliography, not an exhaustive novelty assessment.

| Work | Relevant overlap | Consequence for this study |
| --- | --- | --- |
| Terenzi and Hutter, *Toward Autonomous Excavation Planning*, IEEE T-FR, 2024; DOI `10.1109/TFR.2024.3485037`, arXiv `2308.11478` | User-defined excavation geometry, repeated digging, disposal and machine placement | Defining a target hole and adding yaw are not research contributions alone. |
| *DDBot: Differentiable Physics-Based Digging Robot for Unknown Granular Materials*, IEEE T-RO, 2026; DOI `10.1109/TRO.2025.3636815`, arXiv `2510.17335` | Differentiable MPM, material identification, target hole shapes and robot experiments | Differentiable digging and shape matching already exist; our gradients run through a surrogate instead. |
| Xue et al., *Neural Field Dynamics Model for Granular Object Piles Manipulation*, CoRL 2023, PMLR 229:2821–2837; `https://proceedings.mlr.press/v229/xue23a.html` | Learned granular fields and gradient-based trajectory optimization | A learned terrain predictor alone is insufficient novelty. |
| Yang et al., *Optimization-Based Framework for Excavation Trajectory Generation*, RA-L 2021; DOI `10.1109/LRA.2021.3058071`, arXiv `2010.14038` | Spline trajectories, task constraints and optimized timing | Include timing/feasibility explicitly; do not claim spline optimization is new. |
| *Differentiable skill optimisation for long-horizon manipulation of granular materials*, IJRR, published 2026-12-03; DOI `10.1177/02783649261510087` | Long-horizon granular transport, regional objectives, real-robot validation | Multi-cycle regional objectives also have close precedents. Only publisher metadata/abstract were available in the survey. |

The DDBot publication year is 2026 although its DOI and preprint contain 2025.
Source material from the survey is cached in `.venv/cache/literature/`; retain
durable citation metadata and reading notes with the eventual report.

Testable hypotheses, not claims of achieved results:

1. Surrogate gradients reach a specified shape/constraint success rate with less
   total computation, including data collection and training, than direct CEM.
2. Replanning from the changed terrain improves completion under material
   mismatch relative to a plan fixed at the beginning of the episode.
3. Numerical screening and uncertainty margins reduce false-feasible optimized
   trajectories at a finer numerical reference.

A publishable outcome needs a convincing advantage or a useful, reproducible
negative result against strong baselines. Newton use, GPU batching and added yaw
alone do not establish novelty. Reassess the claim after the pilot; refresh the
literature before submission. Without physical validation, describe conclusions
as simulation evidence, with corresponding limits on venue and claim strength.

## 3. Starting evidence and dependencies

The current `earth_articulated/` model is an original planar three-joint prototype
with assumed 0.75/0.55 m links and 35/18/8 kg link/bucket masses. It is not a
manufacturer-calibrated excavator. Its soil already is three-dimensional.

Reuse its geometry, cylinder calculations, controller, corrected proxy rewind,
wrench accounting, world isolation, provenance, plots and native replay where
appropriate. Several arrays/kernels assume exactly three joints/bodies; audit
these before introducing yaw. Do not silently reinterpret old checkpoints.

Current limitations must remain visible:

- All four previously selected optimized paths fail at least one finer-reference
  constraint; the finer nominal baseline passes. Numerical robustness is open.
- The old terminal-metric surrogate cannot predict evolving terrain or support
  multi-cycle MPC without new inputs, outputs and training data.
- Reset recreates settling; public particle archives are not proven complete
  restart checkpoints because solver caches/history matter.
- The present soil preset uses very large stiffness/yield-pressure values for
  a granular limit. These are not measured elastic properties of real soil.
- The previous 40-world peak of 0.6962 rollouts/s applies to the old workload;
  a larger bed, swing, dumping and longer episodes require new measurements.

First inspect pinned Newton/Warp APIs and installed official granular/two-way
MPM examples. Record which material, solver-state and collider-mobility features
are public and supported. Numerical diagnosis precedes broad data collection.

## 4. Hole definition and success metrics

Use world Z up and a settled initial terrain observation. Each task config gives
the bottom footprint, bottom elevation/depth, allowed top footprint, protected
ground, spoil zone, workspace/floor clearance and numerical-independent physical
tolerances. Hole dimensions must fit the machine and the soil domain.

Represent the task by a required removal region C and an allowed removal region
A, with C contained in A. For a round hole, C contains the vertical column above
the required bottom disk down to its specified elevation. A is a wider envelope
allowing soil-dependent wall slopes. Within the bottom footprint, require the
final surface to lie within a stated tolerance of the bottom elevation. Outside
A protect the original terrain. Side slopes between the bottom and top boundaries
are allowed to emerge from the soil; do not grade against one arbitrary slope.

Other initial shapes: elliptical bottom and rounded rectangular pit/short trench.
Use the same region representation for all. An exact prescribed slope/profile is
a separate optional task, not an implicit requirement for the flexible-slope task.
Reserve a fourth family, such as an L-shaped bottom formed from two rectangles,
for the shape-family holdout; exclude its episodes from training and tuning.

Compute geometry on a common evaluation grid, independent of the MPM grid. Use
a mass-aware particle reconstruction to obtain occupied fraction f(x) in [0,1]
and a supported terrain surface, excluding robot geometry. Validate the density
threshold/kernel on synthetic filled, empty and partly filled cells. Do not use
the single highest flying particle in a column as the terrain surface. Refine the
evaluation grid separately to quantify measurement error.

For evaluation cells of volume dv, record at least:

- Remaining required material: `V_miss = sum_C f_final * dv`.
- Unwanted excavation: `V_over = sum_(initial soil outside A)
  max(f_initial - f_final, 0) * dv`.
- Bottom depth error, bottom footprint coverage/diameter error, and side-slope/
  maximum top-footprint measurements. Use area/axis errors for non-round shapes.
- Material deposited outside the approved spoil zone, and ground raised in
  protected areas. The spoil pile's footprint and settling must also be measured.
- Estimated pump energy, actual elapsed simulated time, planning wall time,
  cycle count, peak loads and all hydraulic/tracking constraint utilizations.

Geometry alone cannot distinguish excavation from compaction. Track particle mass
by initial origin and final location: excavation area, spoil, bucket, other ground
and escaped/unclassified material. Report target-origin material delivered to the
spoil zone and the complete mass ledger. Limit compaction in the retained bed;
do not accept an apparent hole made primarily by crushing/compressing material.
No particle deletion, mass creation or soil reset is permitted within an episode.

Score the terminal state only after the last dump, with the bucket away from the
hole and spoil, and terrain motion below configured speed/kinetic-energy and
surface-change thresholds for a dwell window. All methods use the same rule.
Reaching the maximum settling timeout is an unsettled failure, not success.
Evaluate extra dwell durations to expose subsequent slump/refill.

An episode succeeds only if it is numerically valid, all physical constraints pass,
the hole and disposal tolerances pass, and settling finishes within the cycle/time
budget. Keep these flags separate. Emptying the wrong area, transiently exposing
the target, or carrying the last load in the bucket cannot pass.

## 5. Machine, trajectory and hydraulic changes

Add a positive-inertia rotating upper structure and a vertical swing joint above
the fixed chassis. Transform the existing three-joint arm with that yaw. Validate
the new inertia, COM, frames, joint directions, FK and continuous-branch IK against
Newton. Swing and all contacting links participate in two-way coupling. Resize
the bed and place a physically reachable spoil area without boundary interference.

Use four independent task coordinates `(r, z, pitch, yaw)`, with
`x = base_x + r*cos(yaw)` and `y = base_y + r*sin(yaw)`. Pitch is relative to the
arm's yaw plane. Bucket orientation is `Rz(yaw) Ry(pitch)`; arbitrary independent
roll or heading is unavailable. Reject singular r near zero and unwrap yaw.

Each motion phase uses clamped cubic B-splines in its path parameter. With K
control points and fixed endpoints, a phase has `4*(K-2)` interior variables
(K=6 gives 16), plus any explicitly variable endpoint or timing parameters.
Keep pitch independent of the path tangent. Derive qdot from the spatial tool
Jacobian and path derivatives; interior controls are not interpolated waypoints.

Start with a simple phase sequence: approach, dig/curl, lift, swing-to-spoil,
dump, return and settle. Stop-to-stop segments can reuse the quintic time mapping.
MPC initially replans only at complete-cycle boundaries, when the arm has returned
to a common park pose. A later mid-motion variant must match actual pose and
velocity at the splice; it cannot reuse a zero-velocity endpoint indiscriminately.
Deterministic transfer/dump segments are identical across methods; optimize dig
location, yaw, depth/path/pitch and, in a separate timing experiment, bounded phase
durations. Report the full variable count for each configuration.

Keep effort-based PD plus gravity compensation and hydraulic clipping. Add a
quasi-static swing motor with displacement D in m^3/rad:
`|tau| <= eta_mech * D * delta_p`, `Q_in ~= D*|yaw_dot|/eta_vol` during driven
motion. Handle braking/overrunning motion explicitly with no recovered energy by
default. Include its flow and inlet pressure in the shared pump approximation;
do not double-count cylinder/motor efficiencies or omit swing energy.

Joint effort/speed, cylinder stroke/speed/pressure, motor pressure/speed, shared
flow, contact load, tracking and collision limits are required. Pressure clipping
does not ensure flow feasibility; measured flow exceedances reject candidates
unless a separately tested flow limiter is introduced. Gains and limits are fixed
across a comparison and labeled as assumptions until calibrated.

Start with fixed phase durations. Later allow bounded durations as surrogate
inputs/optimization variables and include actual cycle time in the objective.
Verify actual arrival at each motion deadline before its explicit dump/settle
dwell. Extra hold time must not rescue a missed motion deadline silently. Maximum
episode duration/cycles are hard limits. Scaling torque alone cannot impose time.

## 6. Objective and feasibility

Task success is geometry/disposal plus physical feasibility. Estimated energy
and time distinguish successful solutions. A search merit can use normalized
remaining-volume, over-excavation, depth, spill, energy and time terms, plus
smoothness and constraint penalties. Freeze weights/scales after a validation
pilot; log each term. Do not rank a failed hole as better merely because it used
little energy. Report success rate first and energy/time conditional on success,
alongside the failures and geometry errors for all episodes.

For a concrete starting merit, use:

```text
L = w_m*V_miss/V_required + w_o*V_over/V_required + w_d*depth_error/depth_tol
  + w_s*spill_mass/mass_ref + w_E*E/E_ref + w_t*T/T_ref + w_R*R + P
```

Here R is the spline regularizer and P penalizes predicted physical violations.
All weights/scales are explicit configuration values. Hard checks still govern
acceptance. In short-horizon MPC, terminal remaining volume is a progress cost;
an intermediate cycle need not finish the entire hole. Final task success is
checked at episode completion, independently of intermediate physical feasibility.

Analytic reference screening checks reachability, conditioning, swept clearances,
stroke and reference speed/acceleration. Bounded parameterization and smooth
penalties help the optimizers satisfy these; final checks remain necessary.
They cannot guarantee loaded tracking or soil reaction limits.

Numerically valid but physically infeasible simulations remain useful training
examples, with their violations. Invalid simulations keep failure metadata but
do not provide regression targets. During optimization, predict/penalize
constraints and uncertainty, then verify shortlisted candidates in Newton.
Unverified predictions never establish physical feasibility. If no candidate
passes, stop/hold safely and report a planning failure; do not execute the least
bad invalid action. Any analytic rejection and failed physical call is counted.

## 7. Stateful simulation and learned surrogate

An episode keeps the actual rigid, soil and controller state across cycles.
Candidate evaluation for MPC branches from that same decision state without
modifying the execution world. Required state includes MPM deformation/plastic
history, APIC fields, warm starts, collider caches, previous coupling wrench,
buffer parity and controller clocks, not just particle positions/velocities.

Prefer a supported complete copy/restart path, validated by continuing the same
action both uninterrupted and after branching. If the installed API cannot do
this, recreate the initial episode and replay the accepted action prefix in each
candidate world. Include this cost. Check continuation against repeatability
tolerances. Never rebuild a stress-free particle bed from a heightmap and call it
an exact state clone. If neither approach reproduces continuation adequately,
block the direct-Newton MPC claim and resolve the state issue before comparison.

Replace the old trajectory-only terminal surrogate for the new study. Start with
a small three-member network ensemble taking a fixed site grid covering the hole
and spoil area (surface, column mass and motion summaries), actual arm/bucket
state, known soil parameters,
action spline/timing variables and spoil/workspace context. It predicts the next
cycle's terrain/mass-field change and aggregate energy, elapsed time, force,
tracking and hydraulic metrics. Include final bucket contents and state deviations
needed for feasibility. The target hole enters the loss, not necessarily the
physical predictor; the same physical outcome can be scored for several tasks.

Use a small MLP first; introduce a compact convolutional encoder only if held-out
evidence shows the MLP is inadequate. Compare predicted and actual field changes,
mass balance and constraints. Settled surface/mass fields may alias different
subsurface histories: test states with similar surfaces after different digging
histories. Add a compact history/state feature or shorten the planning horizon if
needed; do not assume the heightmap is a complete Markov state.

Train on transitions sampled from evolving episodes, including late-cycle and
constraint-violating states. Split complete episodes/initial beds, not neighboring
transitions, into train/validation/test. Hold out material parameters and shape
families as separate generalization tests. Any active data collection uses only
the training/validation pool. Retrain for changed physics/configuration support;
old articulated checkpoints are incompatible with the new inputs/outputs.

Validate MAE in physical units, field error, false-feasible rate, multi-cycle
prediction drift, ensemble uncertainty calibration, and gradients against finite
differences of the surrogate itself. These are not Newton MPM gradients.

## 8. CEM and MPC comparison protocol

CEM is an optimizer; MPC is a feedback/replanning structure. Compare them as
separate choices, with the same low-level PD/hydraulic controller throughout.

| Method | Prediction/search | Execution |
| --- | --- | --- |
| Geometric heuristic | Fixed layer/sector coverage and a feasible scoop template | Recompute remaining coverage each cycle; no numerical search |
| Newton CEM, open loop | CEM evaluates action sequences in Newton | Plan once, execute the sequence |
| Surrogate gradient, open loop | Autograd/Adam over the ensemble, Newton verification | Plan once, execute the sequence |
| Newton CEM-MPC | CEM predicts from the current full simulation state | Execute one cycle, observe and replan |
| Surrogate gradient MPC | Differentiable sequence prediction with uncertainty margins and Newton verification | Execute one cycle, observe and replan |

Also run CEM on the same learned predictor as gradient search on a focused paired
subset. That comparison isolates search method from forward-model cost/error.
An offline best-training-sample reference checks whether optimization adds value.

Cycle-level MPC initially predicts two complete cycles and executes one, reducing
the horizon near the episode limit. It is not within-stroke or real-time MPC.
For a small matched-horizon subset use the entire remaining allowed cycle count
in both open-loop and shrinking-horizon variants; use this subset to attribute
feedback benefits. Otherwise report horizon differences as a confound. All
methods get the same target, initial scene, actuator limits and allowed actions.

Nominal comparisons provide the same known soil parameters. In separate mismatch
tests all planners receive the same incorrect nominal parameters or estimate.
Execution uses the true material. Prediction worlds must use the assumed model;
direct Newton MPC must not quietly inspect unknown true material parameters.
Define and test how physical history transfers between different constitutive
models, or restrict the mismatch test to the common learned predictor until a
consistent transfer exists. State when a Newton predictor has privileged internal
MPM state unavailable to a robot; it is a simulator-oracle baseline, not a sensor
deployment result. Keep this separate from model-matched search comparisons.

Freeze populations, elite fractions, restarts, stopping rules, horizon, candidate
verification count and budgets before the test set. A pilot starting point is
CEM population 24, elite fraction 0.25 and five generations; tune on validation
scenes within an equal tuning allowance. Give every method equal initial feasible
templates. Report all seeds, failed searches and timeouts.

Two required cost views:

1. Online quality versus wall time and charged physics work, including prefix
   replay, resets, rejected simulated candidates and Newton verification. Report
   world-steps/simulated seconds as well as calls, because horizons differ.
2. Total cost including dataset collection, failed runs and training. Show the
   amortization curve as the number of solved tasks increases; no free surrogate
   dataset when claiming overall speedup.

Evaluation-only finer-reference runs are accounted separately and use the same
selection policy for every method. For synchronous MPC, say the simulated world
is paused during planning and report decision latency; do not infer real-time
operation. A later deadline test must simulate holding while planning and include
that elapsed time and changing terrain.

## 9. Soil, shape and robustness experiments

Use constitutive features confirmed in the installed Newton source. Begin with
three idealized cohesionless parameter sets spanning friction and bulk response;
call them low-, medium- and high-friction granular presets, not measured sand,
clay or wet soil. Vary density/packing only with a consistent mass/volume and
settling procedure. Add a weakly cohesive set only after its yield/tensile behavior
is verified. Do not emulate wet clay by renaming a friction coefficient.

For every set run settling, angle-of-repose/slump, compression and controlled
tool penetration/drag tests. Record supported units/mapping, mass balance,
response curves and source/assumption for each value. These checks establish
internally distinct behavior; without experiments they do not calibrate real soil.

| Stage | Cases | Purpose |
| --- | --- | --- |
| Physics pilot | One small round target, then one off-axis target; conservative paths | Establish reachable geometry, dumping, settling and numerical validity |
| Core study | 3 soil presets x 3 bottom shapes x 2 size/depth settings x 5 paired seeds = 90 episodes per method | Nominal shape success, effort, time and planning cost |
| Generalization | Unseen dimensions/rotations/positions, held-out material values, and the fourth, held-out shape family | Distinguish interpolation from extrapolation |
| Robustness | Shared soil-model mismatch; separate noisy terrain observations | Test replanning and uncertainty margins |
| Ablations | Same-model CEM versus gradients; no replanning; no uncertainty; fixed versus variable duration | Attribute performance gains |

The core five methods imply 450 evaluation episodes before ablations, candidate
search and refinement. This is a proposed workload, not a promise of overnight
completion. Pilot performance determines a documented budget before the freeze.
Begin with two seeds/smaller cases for engineering checks; do not present that
pilot as the completed core study. Use distinct scene and optimizer seeds; pair
scene seeds across methods. Add optimizer-seed repeats on a fixed subset.

Report success counts/confidence intervals, distributions of shape errors, cost
versus quality, failure categories and paired differences. Use scene-level
resampling, not particles or successive timesteps as independent samples. With
few seeds report uncertainty rather than declaring small differences meaningful.

## 10. Numerical sensitivity: diagnosis, repair and acceptance

This work must resolve or bound the existing sensitivity before broad training
and comparison. Finer grids alone are not a repair. Keep physical geometry,
material, action duration, controller update rate/gains and evaluation tolerances
fixed while changing numerical settings. Specify a controller clock independent
of integration dt so a timestep sweep does not retune the controller implicitly.

Use small diagnostic scenes first: gravity/static hold, single-face contact,
bucket containment, drag, loaded swing, dump and post-dig collapse. Test the old
finer-reference failures as preserved diagnostics as well as new yaw trajectories.

| Factor | Initial investigation | What it separates |
| --- | --- | --- |
| MPM grid h | 40, 30, 20 mm; smaller only if required and affordable | Spatial/contact resolution at fixed physical particle density first |
| Particle sampling | Fixed particle cloud across grid tests, then 8 versus 27 particles/cell at fixed h | Particle quadrature versus grid error; save mass/volume convention |
| Coupling interval | 5, 2.5, 1.25 ms, using one fixed sufficiently small rigid step | Explicit coupling lag and proxy/contact response |
| Rigid step | Halve independently at fixed coupling and control cadence | Articulation integration error |
| MPM/rigid solve effort | MPM 50/100/200 iterations; separately sweep rigid iterations | Incomplete iterative solves; no residual convergence claim if API lacks residuals |
| Domain and boundaries | Larger bed/margins and shifted walls with unchanged task | Artificial container/floor influence |
| Evaluation and settling | Finer metric grid, additional dwell windows | Measurement error versus delayed physical collapse |
| Execution | Graph on/off, N=1 versus replicated worlds, reset/branch continuation | Execution artifacts and isolation |

Choose stable dt for each spatial test; then confirm joint space/time/particle
refinement. A fixed-cloud sweep diagnoses factors but is not alone a complete
spatial convergence study. Use repeat initial samplings to estimate variability;
particle-identity divergence is not by itself proof of wrong aggregate physics.

Repairs must follow evidence: audit impulse sign/COM/frame/time accounting;
extend closed-wall passage/penetration checks through digging, swing and dumping;
check proxy rewind and effective mobility as yaw/pose changes; then try smaller
coupling dt, adequate solve effort and finer contact resolution. Do not thicken
the bucket, change material, relax load limits or alter controller gains and call
that numerical convergence. If a physical redesign is needed, label it separately
and recollect all compared data with that design.

Measure impulse consistency, mass ledger, numerical wall passage, penetration,
tracking, shape, force and energy. Account for dissipation and gravity when using
energy checks; do not demand energy conservation from frictional/plastic soil or
claim a complete energy residual from quantities the API does not expose.

Freeze pilot tolerances before optimization. Initial acceptance targets are:
mass accounting within floating-point accumulation error; no detected closed-wall
passage above the declared detection floor; inter-reference volume differences
below 5% of required removal volume; bottom/surface differences below the task's
physical height tolerance; and energy/peak-load differences below 10%. All hard
constraints must pass at both accepted presets with a reported margin. These are
engineering acceptance targets, not convergence theorems or measured results.
Check that single-particle volume and metric uncertainty are smaller than the
chosen thresholds. Penetration limits stay physical and cannot grow to hide error.

Gate data collection on at least one conservative valid multi-cycle trajectory
per core soil/shape family plus the diagnostic checks. For final selections
re-evaluate every method/seed at the accepted finer reference, with equal rules,
and a stratified subset at a third setting. Preserve failure rates and any ranking
reversals. Two agreeing presets indicate tested sensitivity bounds, not proven
asymptotic convergence. If sensitivity remains larger than the claimed benefit,
narrow the claim, improve the method or report the unresolved limitation.

## 11. A100 execution, artifacts and completion

Use `.venv/`, one GPU physics process at a time, independent Newton worlds and
Warp CUDA graphs where validated. Keep CPU preparation, training, rendering and
profiling outside dedicated physics timings. Batched candidates share scene
layout and array sizes; different shapes/material layouts may require separate
batches. Check world isolation when material parameters differ.

Benchmark new cycles at 1, 4, 8, 16, 32 worlds, then expand near the peak if memory
allows. Report valid transitions/s, episode and MPC decision latency, simulated
world-seconds/s, peak device memory, CPU consumption and graph controls. Halving
h roughly multiplies 3D particle/grid work by eight at fixed particles/cell, before
any timestep changes; memory/throughput estimates require measurement. Reuse
the throughput instrumentation, not the old optimal world count. Do not equate
NVML activity or memory capacity with achieved compute/bandwidth utilization.

Keep the implementation in a small `earth_hole/` extension with plain functions
and explicit state, reusing existing utilities without building a generic simulator
framework. New configs and artifacts use separate directories. Save resolved
configs, seeds, source/package hashes, parameters, actual state recordings,
failure flags, data splits, checkpoints, cost ledgers and command/process status.

Expected new outputs under `results/earth_hole/`: numerical diagnostics and
sensitivity figures; soil response plots; datasets/model accuracy; method and
generalization tables; cost/amortization and throughput plots; settled-hole
cross-sections/maps; and actual Newton recordings of heuristic/CEM/MPC runs using
matched cameras and timestamps. Target overlays must be visually distinguished
from actual soil. Final report: `earth_hole_report.md`.

Update `PROGRESS.md` after each implementation batch. Use fresh independent reviews
and fix blockers; attempt up to four review/fix rounds before escalating unresolved
blockers, as previously requested. Prefer Claude when available, identify the
reviewer used, and preserve honest failed runs. Final completion requires a
reproducible end-to-end multi-cycle task, the frozen comparison matrix, numerical
qualification, actual videos/plots, preserved legacy tasks and a report that
distinguishes measured simulation results from assumptions and physical validation.

## 12. Open decisions and defaults

These do not block writing the plan. Resolve them in the stated implementation
gates before freezing experimental claims:

- Exact hole dimensions, bed/spoil layout, geometric tolerances and cycle budget:
  choose a reachable prototype-scale task after the geometry/physics pilot.
- Physical machine calibration: retain labeled procedural assumptions unless a
  licensed parameter source or measurements become available.
- Cohesive material and restart API support: inspect the installed implementation;
  do not promise either capability until validated.
- Training count/architecture, final batch size and full matrix runtime: establish
  learning curves and measured costs on the A100 pilot.
- Real hardware and publication venue: optional follow-on decisions; neither is
  required for the first honest simulation study.
