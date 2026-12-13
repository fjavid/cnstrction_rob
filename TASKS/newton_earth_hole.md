# Task: implement shape-constrained 3D NewtonEarth excavation

Date: 2026-12-10, updated 2026-12-11. Status: in progress on branch `feat/earth-hole`; see each batch.
Style contract: MVP. No simulation code is changed by creating this task plan.

## Source spec

`SPECS/newton_earth_hole_plan.md` is the primary specification. Read the prior
articulated/bucket specifications for context and preserve their working tasks.
Also read `ARCHITECTURE.md`, `RUNBOOK.md`, `docs/earth_articulated_physics.md`,
`earth_articulated_report.md` and `earth_throughput_report.md`.

## Overall goal

Excavate and settle specified 3D holes with a four-joint hydraulic prototype,
multiple physical scoop/dump cycles and two-way Newton MPM. Compare direct CEM,
surrogate gradients and cycle-level MPC across soils/shapes with measured
numerical sensitivity and fully accounted computation.

## Global constraints and affected areas

- Work incrementally; validate and review each vertical batch before dependent
  experiments. Do not implement later batches merely because their files exist.
- Use existing `.venv/`; preserve the installed physics versions unless a verified
  API blocker justifies a separately documented dependency change.
- No stage/commit/push. Keep existing `results/` trees immutable. Record progress,
  decisions, commands, actual outcomes and unresolved issues in `PROGRESS.md`.
- Reuse `earth_articulated/{scene,kinematics,hydraulics,environment,kernels,viewer}`
  and `common.py` where the mathematics/interfaces fit. Keep new behavior under
  `src/newton_demo/earth_hole/`, `configs/earth_hole/`, `tests/test_earth_hole*.py`
  and `results/earth_hole/`. Avoid a broad refactor or inheritance framework.
- Three-joint indexing is widespread; make only the shared changes necessary for
  explicit 3R/4R use and test both. Keep old commands/configs/checkpoints meaningful;
  reject use of an old surrogate with new features rather than reinterpret it.
- Extend existing numerical, leakage, reconciliation and throughput utilities
  when their assumptions hold. Artifacts must retain numerical-validity,
  physical-feasibility and task-success flags separately.
- Only learned-surrogate/analytic derivatives are claimed. Hydraulic energy is
  estimated. Original and finer-reference failures are never relabeled as success.
- Run GPU tasks sequentially. No training/rendering/profiling during timings.
- Per MVP batch: one small end-to-end path and focused checks of its scientific
  correctness claim. Add a test for a discovered realistic regression; avoid
  speculative interfaces, exhaustive malformed-input tests or hardening work.
- Fresh review/fix cycles for implementation, preferably Claude if available.
  Resolve blockers and repeat up to four rounds before escalating persistent
  blockers. Save reviewer identity/findings and fixes under this task's review
  history. Do not claim an unavailable reviewer was used.

## Interfaces and validation convention

Proposed local modules are small implementation targets, not existing upstream
APIs. A new `newton_demo.earth_hole.cli` will expose `simulate`, `validate`,
`collect`, `train`, `compare`, `benchmark`, `report` and `replay` as they become
implemented. `--config`, `--output` and `--run` follow current repository practice.
Use the existing JSON configuration convention with only needed parameters.

State contracts: an episode owns all dynamics; an action describes one complete
dig/dump/return cycle; an observation describes the decision boundary; a candidate
rollout is isolated from execution. A transition dataset stores source episode,
decision state/features, action, next fields/metrics, numerical and feasibility
flags, seed/config hashes and charged compute. Rendering archives are explicitly
different from validated restart state.

Commands below naming `earth_hole` or its tests are **planned acceptance commands**,
not currently available commands or completed checks. Each batch must implement
its named command or update this plan to the actual interface before handoff.
Saved reports include exact shell command, return status and artifact hashes.

Existing preservation checks, run before shared edits and again when affected:

```bash
.venv/bin/python scripts/validate_articulated_delivery.py --sources-only
.venv/bin/python -m pytest tests/test_smoke.py tests/test_newton_earth.py -q
.venv/bin/python -m pytest tests/test_earth_articulated.py tests/test_articulated_leakage.py tests/test_articulated_reconciliation.py -q
```

The saved-delivery source check freezes old source hashes. If an intentional shared
edit changes one, retain/report that difference and use regenerated regression
evidence; never rewrite historical provenance to make that check pass.

## Batches

### Batch 1: measure hole geometry from known particle scenes

Status: implemented and reviewed 2026-12-10 (round 1, no blockers; follow-ups applied). Depends on: none.

Scope: `earth_hole/target.py`, `metrics.py`, a minimal config/CLI and focused tests.
Deliver a usable target/measurement command before introducing new robot physics.

Implementation steps:

1. Record installed API/version findings and current failure evidence. Define C/A
   target regions, bottom tolerances, protected terrain and spoil zone in SI units.
2. Generate round, elliptical and rounded rectangular targets. Reject an empty
   removal volume or bottom extending below the physical floor clearance.
3. Reconstruct occupied fractions and supported surface on an independent metric
   grid. Compute remaining/over-excavated volume, bottom errors and mass ledger.
4. Add `validate --check target` to produce analytic/synthetic comparison plots.

Validation:

```bash
.venv/bin/python -m pytest tests/test_earth_hole_target.py -q
.venv/bin/python -m newton_demo.earth_hole.cli validate --check target --output results/earth_hole/target_validation
```

Acceptance: a filled target fails, the correct empty hole passes, and a wrong
hole/compacted bed/spoil outside the zone fail for the right reasons. Analytic
volumes and mass accounting agree within declared sampling error; metric-grid
refinement is reported. Flexible slopes are not penalized as an exact profile.

Out of scope: new actuation, learned models, broad MPM experiments.
Review focus: geometry sign/units, particle reconstruction bias, task degeneracy.

### Batch 2: diagnose and qualify a conservative coupled contact case

Status: implemented and validated 2026-12-10 (`validate --check contact` passes 8 of 8 checks); review round 1 found six blocking statements in the records, all corrected; round 2 approved with no blockers. Depends on: target measurement.

Scope: small diagnostic runner using the existing corrected 3R environment;
targeted shared fixes only if supported by evidence.

Implementation steps:

1. Inspect official installed granular/two-way MPM examples and public history,
   collider and mobility APIs. Reproduce the preserved fine-grid failures with
   their original configurations before interpreting them.
2. Instrument static load, contact/containment, drag and dump-like orientations;
   distinguish numerical wall passage from physical mouth/top spillage.
3. Separate coupling dt, rigid dt and controller cadence. Sweep one factor at a
   time, preserving physical parameters, then confirm combined refinement.
4. Audit proxy rewind/effective inertia and impulse accounting. Fix demonstrated
   bugs or choose supported stable numerical settings; preserve original results.

Validation: `validate --check contact` plus focused impulse/containment tests and
the affected articulated regression tests. Record `numerics/contact/` raw outputs
and a diagnosis table before/after each repair.

Acceptance: a conservative contact/retention case satisfies physical checks at
two numerical settings and has quantified metric variability; every old failure
is reproduced, explained or left explicitly unresolved. A valid seed case permits
development but does not certify all trajectories. If no credible coupled case
exists, block large data collection and resolve the physics first.

Out of scope: tuning objective weights or relaxing limits to erase failures.
Review focus: impulse applied once, frame/COM correctness, physical versus
numerical changes, controller-rate confounds and unsupported convergence claims.

### Batch 3: run a four-joint excavator in air with swing energy

Status: implemented and reviewed 2026-12-10 (7 tests, GPU air run, two recordings; round 1 approved, no blockers; follow-ups applied). Depends on: conservative contact diagnosis.

Scope: four-joint scene/kinematics, spatial trajectory, controller and motor
actuation; native recording of an unloaded off-axis path.

Implementation steps:

1. Add yaw body/joint with explicit positive inertia and assumptions. Inspect and
   replace necessary hard-coded three-joint/body indexing without changing 3R
   behavior. Keep chassis fixed and implicit drives disabled.
2. Implement `(r,z,pitch,yaw)` cubic splines, continuous IK, analytic derivatives,
   singularity/clearance screening and phase deadline checks.
3. Extend gravity compensation/PD to 4R and implement pressure-limited swing motor
   plus shared pump accounting, including braking and flow feasibility.
4. Run air motion with different yaw/pitch paths and record actual Newton states.

Validation: `tests/test_earth_hole_robot.py`; FK versus Newton, Jacobian finite
differences, cylinder virtual work, motor power/efficiency and shared-flow checks;
`simulate --config configs/earth_hole/air.json` and `replay --viewer gl --record`.

Acceptance: bounded actual tracking, correct yaw/pitch frames, deadline detection,
nonnegative estimated pump input with declared non-regeneration convention, and
an actual air-motion video. Existing 3R tests still pass.

Out of scope: full fluid circuit, moving chassis and new external robot assets.
Review focus: yaw inertia/torque signs, variable count, velocity continuity and
energy omitted or counted twice.

### Batch 4: one physical scoop, swing, dump and return

Status: implemented and validated 2026-12-10 (eight-case pilot matrix, recording). `validate --check pilot`
passes 6 of 7 and fails on the final surface between the two settings (16.1 mm against a 15 mm tolerance),
which stays open for Batch 6. Review round 2 approved with no blockers.

Depends on: conservative contact settings and four-joint air run.

Scope: off-axis two-way MPM episode with one cycle, a reachable physical spoil
area and continuous-phase validity monitoring.

Implementation steps:

1. Build the widened soil domain and dump area with physical boundaries clear of
   the task. Couple all potentially contacting links with consistent proxy/body
   mappings and tested mobility handling as configuration changes.
2. Implement persistent cycle phases; do not reset soil between dig and dump.
   Physically release the particles; do not delete or teleport bucket contents.
3. Track mass by origin/location, all-time wall passage/penetration, actuator
   limits, actual phase arrival and post-dump settling/timeout.
4. Produce actual trajectory/terrain recordings, shape cross-sections and the
   first `valid_physics`, `feasible`, `task_success` summary.

Validation: `tests/test_earth_hole_episode.py`; `simulate --config
configs/earth_hole/single_cycle.json`; isolated-world comparison for this new
scene; `replay` and decoded recording integrity.

Acceptance: an actual valid off-axis scoop/dump deposits material in the spoil
area, closes the mass ledger and returns without soil reset. A too-short motion
deadline fails even if a later dwell could correct tracking. A single small task
passes at two tested settings, or the numerical blocker is resolved before
dependent dataset work.

Out of scope: optimizing the cycle or claiming one cycle solves all target sizes.
Review focus: material destination, persistent history, load feedback during yaw.

### Batch 5: complete a small hole with multiple heuristic cycles

Status: implemented and reviewed 2026-12-10; acceptance not met. Four eight-cycle heuristic episodes
(three level variants and one off-axis) are valid, feasible and settled, but none passes: missing
8.8 to 15.9 % of required, over-excavation 9.0 to 23.6 %, 7.3 to 10.7 kg outside the spoil zone
against a 1.13 kg limit. The fourth heuristic is frozen as the baseline; tolerances are unchanged.
Review round 1 blockers (stale soils run, friction labels) addressed. Depends on: valid single physical cycle.

Scope: deterministic layer/sector coverage using measured remaining target,
cycle/episode budgets and final settled-hole metrics.

Implementation steps:

1. Choose reachable prototype hole sizes, allowable slopes, spoil layout and
   task tolerances from the physical pilot; save the reasons and assumptions.
2. Select the next local dig from remaining required material and use the common
   feasible template. Reuse the same lift/transfer/dump/return phases.
3. Continue actual soil history for several cycles. Finish only when settled
   geometry and disposal criteria pass or the budget/feasibility fails.
4. Save one complete round-hole episode and one non-round/off-axis episode.

Validation: multi-cycle end-to-end test; `simulate --method heuristic --config
configs/earth_hole/pilot.json`; plots before/after each cycle and additional
settling-window checks.

Acceptance: target geometry, mass destination and all constraints pass in at least
one multi-cycle task; difficult targets retain explicit failures. The heuristic
is executable as a frozen baseline and does not get free resets or extra cycles.

Out of scope: surrogate training and CEM/MPC.
Review focus: success cannot be achieved by digging elsewhere, compaction or
leaving the last load in the bucket; no hidden time extension.

### Batch 6: qualify soil presets and freeze numerical operating ranges

Status: implemented and reviewed 2026-12-10; several declared targets not met. The presets order by
friction in slump, drag and press force; press force differs by up to 39 % between settings and the
compression check cannot resolve 2 %. The numerics sweep (seeds, grid, particles, coupling step,
graphs) does not converge for peak stick and bucket torque, raised ground, spoil volume and the
per-cell bottom surface; the nominal settings are frozen with those sensitivities stated, and claims
are limited to differences larger than them. Depends on: persistent multi-cycle baseline.

Scope: material microbenchmarks, core task configurations and factorized numerical
sensitivity runner; this gates large datasets.

Implementation steps:

1. Verify material mapping against installed code. Define three idealized
   granular presets and measure repose/slump, compression and penetration/drag.
   Introduce cohesion only if supported and separately verified.
2. Run the specification's grid/particle/time/iteration/domain/evaluation sweeps
   on representative contact, dump and hole cases. Keep control cadence fixed.
3. Test graph parity, batching/isolation and repeated particle samplings. Freeze
   practical and finer-reference presets, physical tolerances and failure rules.
4. Qualify conservative multi-cycle paths for each soil/shape family, including
   floor/boundary margins and settling; produce a go/no-go matrix.

Validation: `validate --check soils`, `validate --check numerics` and synthetic
metric regression tests. Report force/energy/shape curves, validity rates and
uncertainty, including a third numerical setting on representative cases.

Acceptance: all supported core families have a conservative valid path; differences
meet the predeclared sensitivity targets or scope is explicitly reduced before
experimental freeze. No training labels come from numerical failures. Do not
freeze a favorable tolerance after inspecting optimized test results.

Out of scope: physical calibration without measurements; claiming convergence
from two settings or hiding old selected-path failures.
Review focus: fixed physics, distinct numerical factors, task resolution and
measurement uncertainty, and genuine soil-response differences.

### Batch 7: branch the current episode and reproduce continuation

Status: implemented, validated and reviewed 2026-12-10. `validate --check continuation` passes all
seven checks: restore is bit-identical with and without CUDA graphs, world 0 is isolated and
unchanged by a branch, a branch changes only execution state and the solver's warm starts, and
branched worlds agree with the source within the declared targets after one cycle. Review round 1
blocker (branch copied constants) fixed; round 2 found no remaining code blockers and two
misstatements in the records, corrected. Depends on: persistent episodes and numerical qualification.

Scope: candidate-world continuation for direct Newton planning.

Implementation steps:

1. Inventory public rigid/MPM state and caches, previous impulse/proxy state,
   buffers, clocks and controller history required to continue a decision state.
2. Implement complete branching only when supported. Otherwise replay the full
   accepted action prefix after a clean initial reset in candidate worlds.
3. Charge all copying/replay/setup and simulated-prefix work. Keep execution
   state untouched by candidate evaluations, including failed ones.
4. Compare continuation after different digging histories, after dumping, with
   graphs on/off and at different world counts. Retain label-level differences
   alongside aggregate acceptance; use frozen repeatability tolerances.

Validation: `tests/test_earth_hole_continuation.py` and `validate --check
continuation`; compare identical future actions from uninterrupted and branched
states using actual terrain, loads, actuation and validity metrics.

Acceptance: continuation agrees within the qualified variability and candidate
worlds are isolated. The artifact states whether copying or replay is used.
If both fail, direct-Newton MPC is blocked; do not replace soil history with a
stress-free heightmap reconstruction or quietly omit the requested comparison.

Out of scope: arbitrary checkpoint file portability or private-cache API wrappers.
Review focus: missing MPM history, buffer parity, execution-world mutation, cost.

### Batch 8: direct CEM open-loop planning with charged budgets

Status: implemented, validated and reviewed 2026-12-10. On two paired scenes the heuristic's two-cycle
merit (0.990, 0.978) beats CEM with 18 Newton candidates (1.028, 1.013); execution in world 0
reproduced the selected plans within 2.1 % of the required volume; budgets reconcile (60
world-cycles per scene). Review rounds 1 and 2 done. Depends on: multi-cycle metrics and candidate continuation.

Scope: direct Newton CEM over bounded cycle sequences and a frozen heuristic
comparison on small qualified cases.

Implementation steps:

1. Represent spatial dig actions plus common deterministic transfer phases.
   Implement bound handling, analytic screens, normalized merit and hard final
   feasibility checks. Keep durations fixed for this first comparison.
2. Reuse the existing CEM update pattern with explicit candidate/population,
   simulated-world-step and wall-time budgets; account for all failed candidates.
3. Verify the selected complete sequence in Newton and execute from the original
   initial condition. Save proposal history, metrics and source/config hashes.

Validation: `tests/test_earth_hole_planning.py`; deterministic simple-objective
CEM check and `compare --methods heuristic,cem_open --config
configs/earth_hole/search_pilot.json` on at least two paired seeds.

Acceptance: the optimizer returns a verified feasible sequence or an honest
failure, budget counts reconcile, and execution reproduces selected metrics within
qualified variability. No requirement that CEM beat the heuristic in the pilot.

Out of scope: surrogate or receding-horizon claims.
Review focus: plan/execute mismatch, constraint handling, best-of-seed selection.

### Batch 9: collect state-conditioned transitions and train the surrogate

Status: implemented and validated 2026-12-11; acceptance partly met. 384 transitions from three scenes
(356 usable, all feasible), a three-member ensemble and `validate --check surrogate` (4 of 4 checks pass).
Test map error 2.0 mm against 3.3 mm for no change; from cycle 4 on the model is level with no change.
The remaining-volume spread is close to calibrated; the map spread is about 1.6 times too small. No shape or soil holdout was collected, and with no
infeasible example the false-feasible rate is unmeasured. Reviewed with Batches 10 to 12.
Depends on: qualified soils/numerics and working candidate actions.

Scope: transition dataset, grouped splits and a small learned field/metric model.

Implementation steps:

1. Collect a costed pilot (initially about 256 transitions) from distinct evolving
   episodes, using heuristic/CEM/perturbed actions and varied late-cycle states.
   Retain physically infeasible valid examples and excluded-invalid metadata.
2. Define fixed terrain/mass/motion features, robot/material/action inputs and
   next-field/energy/load/time/constraint outputs. Save units and schema with
   each model; do not reuse old 31-output articulated weights.
3. Freeze episode-level splits and soil/shape holdouts before fitting. Train a
   three-member small MLP ensemble; use learning curves to decide whether more
   data or a compact convolutional encoder is justified. The three core shape
   families have training coverage; reserve the fourth family for held-out
   evaluation and keep its episodes out of both training and tuning.
4. Measure field/metric MAE, false-feasible rates, calibration, mass prediction
   error, multi-cycle drift and same-surface/different-history errors. Add history
   features only for an observed failure. Check surrogate gradients numerically.

Validation: `tests/test_earth_hole_surrogate.py`; `collect --config
configs/earth_hole/dataset_pilot.json`, `train --dataset <pilot path>`; split
integrity, gradient checks and held-out physical-unit accuracy plots.

Acceptance: model outputs and error bounds are documented, leakage checks pass,
and uncertainty margins are chosen using validation data. If prediction errors
cannot support task tolerances, expand data/change minimal features before using
the model for claimed optimization benefits. Pilot training count is not a
guarantee of adequate accuracy.

Out of scope: test-set adaptation, differentiating through Newton MPM.
Review focus: field dynamics versus old terminal labels, hidden state, split
leakage, units, feasibility errors and omitted collection/training cost.

### Batch 10: verified surrogate optimization and same-model CEM comparison

Status: implemented and piloted 2026-12-11 on scenes 42 and 1. Verified two-cycle merit: gradient 0.851
and 0.848, model CEM 0.840 and 0.851, heuristic 0.990 and 0.978. The model plans win by digging less;
the model's order of the shortlist does not match the verified order. Step 4 (bounded phase timing) and
the finer-reference recheck of these open-loop selections were not done. Depends on: validated surrogate
and direct CEM pilot.

Scope: gradient-based sequence search and comparison against CEM on the same
predictor, plus bounded-duration ablation after fixed-duration validation.

Implementation steps:

1. Optimize bounded spline/endpoint parameters using ensemble gradients, shape
   loss and constraint/uncertainty margins. Check predicted state composition.
2. Verify shortlisted candidates with actual Newton; choose only verified feasible
   candidates. Log disagreements and all costs. Do not modify frozen test data.
3. Run CEM against the identical predictor/input/horizon and compare equal online
   wall-time budgets. Include the best offline sample as a reference.
4. Add bounded phase timing as inputs/variables with matching training coverage.
   Compare against fixed durations and enforce actual phase deadlines.

Validation: gradient/physical-unit merit tests; `compare --methods
cem_open,surrogate_open --config configs/earth_hole/search_pilot.json` and the
same-model optimizer ablation. Recheck selections at the finer reference.

Acceptance: improvement claims use verified outcomes, false-feasible proposals
remain visible and offline amortization is calculated. Failure to outperform is
a valid study result, not a reason to adjust the held-out targets or constraints.

Out of scope: MPC or real-time claims.
Review focus: optimizer exploiting surrogate/metric errors; new duration features
actually covered by training; dataset cost and paired comparison fairness.

### Batch 11: cycle-level CEM-MPC and surrogate MPC

Status: implemented and piloted 2026-12-11 on scene 42. All three episodes ran 8 feasible cycles and
none passes; the final geometry and disposal score is 0.942 (heuristic), 0.898 (surrogate MPC) and 0.831
(CEM-MPC). Surrogate MPC stalls at about 40 % missing. Replanning changed every comparable decision.
Not done: the material-mismatch arm (step 4) and the matched full-remaining-horizon subset.
Depends on: continuation, both optimizers and qualified surrogate.

Scope: two-cycle receding-horizon planning with one-cycle execution, plus a small
matched full-remaining-horizon comparison.

Implementation steps:

1. Observe the actual terrain and machine after each complete dig/dump/return/
   settle cycle; plan from that state, execute one verified cycle and repeat.
2. Implement both direct Newton CEM and surrogate-gradient predictors with the
   same horizon, actions, objective, observations and low-level controller.
   Intermediate candidates require physical feasibility and use remaining-hole
   error as terminal cost; full-hole success is an episode-level test.
3. Bound decision budgets; record holds/failures when no feasible action exists.
   Synchronous experiments pause physics during planning and report latency.
4. Test changing terrain and shared material mismatch. Newton prediction must use
   assumed material, not truth; validate history transfer or scope this mismatch
   arm to the common surrogate and mark the Newton-oracle comparison separately.

Validation: `tests/test_earth_hole_mpc.py`; `compare --methods
cem_open,surrogate_open,cem_mpc,surrogate_mpc --config
configs/earth_hole/mpc_pilot.json`; compare replan decisions after an actual terrain
change and reconcile all prefix/verification/online costs.

Acceptance: both MPC methods run a persistent multi-cycle episode from actual
decision states; replanning changes decisions when relevant; results distinguish
feedback, predictor and horizon effects. No high-frequency or real-time claim.

Out of scope: within-dig replanning and asynchronous real-time execution.
Review focus: continuation validity, information leakage, observation equality,
horizon confounds and uncharged prefix replay.

### Batch 12: freeze and run the soil/shape comparison and throughput study

Status: done 2026-12-12; acceptance not met (no method meets the task). Throughput benchmark done; the
reduced matrix (round hole, medium soil, nominal numerics, scenes 7 to 9, three episode methods, refined
re-execution of each) frozen in `configs/earth_hole/study.json` and run: five episodes on the workstation,
the rest on four Narval A100s. 0 of 9 episodes succeed at either setting; CEM-MPC has the lowest final
score on every scene; the order of the other two changes on 2 of 3 scenes at the refined setting.
Holdouts, mismatch and timing ablations and the third setting are out of the reduced scope. Depends on:
all methods qualified on pilot cases.

Scope: preregistered experiment manifest, 3 soils x 3 shapes x 2 settings x 5 paired
scene seeds per core method, plus focused holdouts/ablations/refinement.

Implementation steps:

1. Measure pilot episode/candidate/decision cost and memory on the A100. Freeze
   the feasible matrix, seeds, budgets, tolerances and statistical procedure;
   document any reduction before reading test outcomes.
2. Run methods in seeded randomized blocks with separate outputs and one GPU
   physics process. Preserve failed attempts and exceptions in the cost ledger.
3. Run held-out material/shape, mismatch, timing/uncertainty and same-model search
   ablations; do not train or tune on these final test outcomes.
4. Re-evaluate every selected method/seed at the finer reference with equal rules;
   use a stratified third-setting subset and report ranking/feasibility changes.
5. Reuse throughput instrumentation for the new workload: begin at 1/4/8/16/32
   worlds, expand near the measured peak, use three process repetitions and
   graph controls. Profile separately if needed; account for CPU and device
   memory without claiming measured FLOPS from utilization percentages.

Validation: `compare --config configs/earth_hole/study.json`, `validate --check
selected`, `benchmark --config configs/earth_hole/benchmark.json`; schema/cost
ledger checks and independent verification of table calculations.

Acceptance: every planned case has an outcome, completion counts match the
manifest, failures are in denominators, costs include all stages, and numerical
qualification supports the stated comparisons. Report incomplete matrices as
incomplete rather than extrapolating from the pilot.

Out of scope: new methods or tuning after test-set results without a new protocol.
Review focus: unfair budgets, pseudoreplication, resolution ranking reversals,
surrogate training amortization and throughput timing scope.

### Batch 13: native recordings, paper-quality figures and final handoff

Status: done 2026-12-12. Settled-section figure in the study report; artifact check
(`validate --check artifacts`: cited paths, whole decoding, re-execution videos reproduce their
episodes); whole-episode videos of the scene 42 pilots, the scene 7 episodes and the frozen heuristic
episode, rendered on Narval; study results in `earth_hole_report.md`, README, ARCHITECTURE, RUNBOOK and
PROGRESS. Full suite 88 passed. The physics document was checked for stale status text and left unchanged. Not done: force and soil-response
figures beyond the existing per-batch ones, and a related-work refresh beyond the five surveyed works.
Depends on: completed, qualified comparison artifacts.

Scope: artifact-based report, reproducible figures/videos, docs and final review.

Implementation steps:

1. Generate settled-hole maps/cross-sections, per-cycle progress, force/energy,
   soil-response, prediction-error, success/cost, sensitivity and throughput
   figures from saved data. Show limits/failures and physical units.
2. Render representative actual Newton heuristic/CEM/MPC recordings with matched
   cameras/time axes and visible target overlays. Pick examples by a declared
   rule; include a representative failure rather than only favorable videos.
3. Write `earth_hole_report.md` and `docs/earth_hole_physics.md`; update README,
   RUNBOOK, ARCHITECTURE and PROGRESS with actual commands and limitations.
   Refresh related-work comparison and assess the supported research claim.
4. Validate artifacts/video decoding and targeted plus preserved regression tests.
   Obtain a fresh scoped final review and fix blockers within the requested
   review/fix process. Do not rewrite historical results or stage files.

Validation: `report --run results/earth_hole/<study>`, `replay --record`, artifact
validator, `.venv/bin/python -m pytest -q` with no concurrent GPU jobs. Inspect
generated figures and videos rather than treating file existence as success.

Acceptance: a reader can reproduce one multi-cycle hole, train/use a surrogate,
run each comparison, interpret numerical limitations and regenerate figures from
documented commands. Every reported number is traceable to actual data.

Out of scope: claiming hardware transfer or publishability has been demonstrated.
Review focus: evidence versus claims, preserved tasks, misleading graphics and
missing reproduction inputs.

## Risks and decision gates

- Contact sensitivity: qualify conservative paths before costly new datasets;
  recheck optimized paths because optimization can exploit numerical error.
- Persistent MPM history: validate full continuation before direct MPC. Replay
  is acceptable if faithful and honestly costed; positions-only restart is not.
- Terrain representation: surface-only state can miss compaction/history. Test
  this explicitly; do not grow model complexity without evidence.
- Fixed-base reach and spoil constraints: choose pilot dimensions from actual
  kinematics; reduce task scope openly rather than teleporting material.
- Compute: new longer episodes and finer grids may reduce useful batching. Use
  measured pilot costs to schedule the study; no overnight guarantee.
- Publication: prior work overlaps strongly. Report benefits only when paired
  cost/success/sensitivity evidence supports them; a simulation benchmark may
  need additional novelty or physical validation for a strong robotics paper.

## Review history

- 2026-12-10: research specification and task plan created from the conversation,
  installed-workflow guidance, current source/docs, prior corrected results and
  cached literature. Documentation consistency checks only; no implementation
  batch or new physics experiment is marked complete.
- 2026-12-10: author review using the MVP/review checklists clarified intermediate
  MPC feasibility, explicit objective terms, terrain coverage of the spoil area,
  and a fourth shape family excluded from training. Checked batch numbering,
  code fences and referenced existing paths. No independent review or physics
  validation is claimed for this documentation-only change.
- 2026-12-10, Batch 1, round 1. Scope: `earth_hole/{config,target,metrics,synthetic,
  validation,cli}.py`, `configs/earth_hole/target.json`, `tests/test_earth_hole_target.py`
  and the Batch 1 claims in `PROGRESS.md`. Reviewer: fresh independent Claude
  sub-agent, read-only. Blockers: none. Non-blocking findings and repairs: a held
  load with no bucket mask passed above the spoil zone (repaired with an airborne
  ledger location and limit, two new scenes); rotation sign and envelope flare were
  untested (three tests added); four statements in `PROGRESS.md` corrected; a missing
  preserved recording reported true (now "skipped"). Left open for Batch 4 and 5 with
  measured numbers in `PROGRESS.md`: dead band and stack rule on disturbed soil,
  compaction limit against uniform settlement. Evidence after repair: 6 tests pass,
  `validate --check target` exits 0. Full text: `results/earth_hole/reviews/batch01_round1.md`.
  The repair diff is included in the scope of the Batch 2 review.
- 2026-12-10, Batch 2, round 1. Scope: `earth_hole/{contact,contact_report}.py`,
  `scene.union_mesh` and `collider_model`, `tests/test_earth_hole_contact.py`, the
  `diagnose` and `validate --check contact` paths, the Batch 2 entry in `PROGRESS.md`
  against the saved outputs, the hole sections of `ARCHITECTURE.md` and `RUNBOOK.md`,
  and the Batch 1 repair diff. Reviewer: fresh independent Claude sub-agent, read-only,
  CPU only. No code bug; every table reproduced. Blockers: six statements the data or
  code contradict (wall depth at 27 particles per cell not reported, two force ranges,
  "slump, not floor distance", "limits set before the runs", "only adds logging").
  Repairs: all six corrected, eight further unsupported statements corrected, the
  check that could not fail removed (eight checks now), momentum test extended, `sweep.png`
  retitled. Evidence after repair: 6 CPU contact tests pass, `validate --check contact`
  exits 0 with 8 of 8. Full text: `results/earth_hole/reviews/batch02_round1.md`.
- 2026-12-10, Batch 2, round 2. Scope: the round 1 findings, the repaired statements against
  the saved tables, the code edits after round 1 and the hashes in `contact_validation.json`.
  Reviewer: a second fresh independent Claude sub-agent, CPU only. Verdict: approve, no
  blockers. It corrupted each of the eight checks' inputs on a scratch copy and each turned
  false alone. Wording follow-ups applied (three report strings, three sentences, three
  comments). It ran `validate_articulated_delivery.py --sources-only`, which rewrites one
  hash file in a preserved results tree with unchanged content; recorded in `PROGRESS.md`.
  Full text: `results/earth_hole/reviews/batch02_round2.md`.
- 2026-12-10, Batch 3, round 1. Scope: `earth_hole/{machine,motion,actuation,recording}.py`,
  the air path of `episode.py` and `simulate.py`, `scene.make_machine`,
  `configs/earth_hole/air.json`, `tests/test_earth_hole_robot.py` and the Batch 3 entry
  in `PROGRESS.md` against `results/earth_hole/air/`. Reviewer: fresh independent Claude
  sub-agent, read-only, CPU only. Verdict: approve, no blockers. Corrections applied: the
  upper-structure inertia was quoted about the wrong axis, "cubic" phases are cubic only
  from four control points, `motion.build` now asserts the lip acceleration limit its
  docstring claimed, two test tolerances tightened (inertia to 0.2 %, arm sag to 3e-4 rad),
  swing braking draw stated. Evidence after repair: 7 tests pass. Full text:
  `results/earth_hole/reviews/batch03_round1.md`.
- 2026-12-10, Batch 4, round 1. Scope: the soil path of `earth_hole/{episode,simulate,recording}.py`,
  `make_soil` and friends in `scene.py`, `pilot_report.py`, `configs/earth_hole/single_cycle.json`,
  `tests/test_earth_hole_episode.py`, the pilot outputs and the Batch 4 claims in `PROGRESS.md`.
  Reviewer: fresh independent Claude sub-agent, read-only, CPU only. Verdict: request changes.
  Blockers and repairs: (1) the wall-depth paragraph paired snapshots with body poses at the wrong
  times; rewritten from the per-step monitor (0.14 kg deeper than a quarter wall at most, not
  0.70 kg) and runs now save `particle_snapshot_times`; (2) the surface difference between settings
  was a signed mean; now reported as signed and absolute (16.1 mm absolute in the bottom footprint),
  the spec target is stated as failing and `validate --check pilot` checks it; (3) four pilot logs had
  no command; commands added, the two rejected strokes kept as `configs/earth_hole/scoop_free_pitch.json`
  and `scoop_path_pitch.json`, and `nominal_40mm` rerun with today's code bit-identically;
  (4) replay culling hid the ground under the carried load; `surface_shell` now splits columns at
  vertical gaps and a CPU test covers it. Non-blocking record errors corrected. The pilot check now
  recomputes hole metrics from saved particles with the current metric code. Full text:
  `results/earth_hole/reviews/batch04_round1.md`.
- 2026-12-10, Batch 4, round 2. Same scope plus the compaction and protected-ground metric definitions.
  Reviewer: fresh independent Claude sub-agent, read-only, CPU only. Verdict: approve, no blockers; all
  round 1 blockers verified fixed. Non-blocking repairs: soil from the required region left in the ring
  around the hole now counts as material outside the spoil zone; missing volume is the larger of the
  supported-surface and occupied-fraction readings; stale validation files refreshed; record details
  corrected. Evidence: target validation 10 of 10, pilot check 6 of 7 (surface between settings open),
  GPU soil test passed in 84 s, CPU tests of the hole study pass. Full text:
  `results/earth_hole/reviews/batch04_round2.md`.
- 2026-12-10, Batches 5 and 6, round 1. Scope: `heuristic.py`, the missing-volume, protected-ground
  and ring-origin rules in `metrics.py`, `dig.py`, the stroke report in `pilot_report.py`, `soils.py`,
  `numerics.py`, their configurations and three test files. Reviewer: fresh Claude sub-agent, read-only,
  CPU only. Blockers: the press force sign in the first soil run (old run moved to
  `results/earth_hole/soils_sign_error_run`, sweep rerun with +impulse/dt) and outputs that called the
  cone slope tan(phi) (relabelled). A net loss of other ground no longer offsets soil left in the ring.
  Full text: `results/earth_hole/reviews/batch05_06_round1.md`.
- 2026-12-10, Batches 7 and 8, round 1. Scope: `branching.py`, `continuation.py`, the Batch 8 parts of
  `planning.py`, `search_pilot.json` and their tests. Reviewer: fresh Claude sub-agent, read-only, CPU
  only. Blockers: `branch` copied per-world constants and index maps (now an explicit list of execution
  state, with `check_branch` reporting anything else that changed); one row per world instead of per plan;
  the sign of plan against execution. All fixed before any continuation or planning run. Full text:
  `results/earth_hole/reviews/batch07_08_round1.md`.
- 2026-12-10, Batches 5 to 8, round 2. Scope: the round 1 fixes, the soils and continuation results,
  the Batch 5 to 7 entries in `PROGRESS.md` and `docs/earth_hole_physics.md`. Reviewer: fresh Claude
  sub-agent, read-only, no GPU and no pytest (a benchmark was being timed). All round 1 blockers fixed.
  New blockers: the surface-check statement (resampling passes at 13.1 to 14.7 mm; the refined and third
  settings fail) and an overstated "index maps are never copied". Both corrected in the records; the
  code is unchanged because Newton rebuilds those indices every step. Full text:
  `results/earth_hole/reviews/batch05_08_round2.md`.
- 2026-12-10, Batches 9 to 12, round 1. Scope: `surrogate.py`, `surrogate_planning.py`, `mpc.py`,
  `study.py`, `benchmark.py`, the recording overlays, the new CLI commands, `search_pilot.json`,
  `mpc_pilot.json` and the surrogate and MPC tests. Reviewer: fresh Claude sub-agent, read-only, CPU
  only. Blockers: near-zero map normalization scales, no over-excavation term in the predicted merit,
  study cost medians over failed episodes. All fixed before any transition was collected. Full text:
  `results/earth_hole/reviews/batch09_12_round1.md`.
- 2026-12-11, Batches 9 to 12, round 2. Same scope plus the round 1 fixes. Reviewer: fresh Claude
  sub-agent, read-only, CPU only, while the collection ran on the GPU. No blockers; three targeted tests
  added from its probes. Full text: `results/earth_hole/reviews/batch09_12_round2.md`.
- 2026-12-11, Batches 9 to 12, round 3. Scope: the surrogate checks, study progress and replanning
  report, start-of-run source hashes and their tests, added after round 2. Reviewer: fresh Claude
  sub-agent, read-only, CPU only, during the first study episode. Blockers: the spread-to-error ratio
  read against the wrong reference (population standard deviation of 3 members, so a calibrated
  ensemble reads 1.41), and the leave-one-bed-out comparison confounded with training size. Repairs:
  scaled sample spread with a stated calibrated reference and a Monte Carlo test; a size-matched
  control per bed; checks regenerated. Suggestions taken: field cells masked on the predicted change,
  replanning measured against the action ranges, hashes after the model imports. Full text:
  `results/earth_hole/reviews/batch09_12_round3.md`.
- 2026-12-11, Batches 9 to 12, round 4. Scope: the round 3 repairs and the new provenance and
  prediction summaries. Reviewer: fresh Claude sub-agent, read-only, CPU only. No blockers. Suggestions
  taken: hash the learned-model module and the ensemble file, rank only shortlists with two or more
  completed plans and report the chance count, state that the bed effect is within single-refit noise.
  Evidence: 16 CPU tests pass; `validate --check surrogate` 4 of 4. Full text:
  `results/earth_hole/reviews/batch09_12_round4.md`.
- 2026-12-11, Batch 12 cluster workers, rounds 1 and 2. Scope: `study --worker` (claim files,
  waiting refined runs, machine in the ledger and report), `scripts/narval/`, and the stub tests of
  `reexecute` and `record_episode`. Reviewer: fresh Claude sub-agent each round, read-only, CPU only.
  Round 1 blockers:
  - wall times and latencies from different machines were pooled in medians, pairs and figures;
  - the docs said to build the report with a plain `study` run, which restarts unfinished episodes.

  Repairs: timings summarised and paired per machine, with machines marked in the timing panels, and
  `--report-only` documented. Suggestions taken: input checks, a per-process wait in the node job, and
  no `WARP_CACHE_PATH` (the code sets the cache). Round 2 blocker: the same plain-run advice remained
  in the `--worker` help and in PROGRESS. Repaired, and the job time limit raised to 14 h. Evidence:
  22 CPU tests pass in the affected files, and two shell workers with stand-in commands split the
  recording tasks with none run twice.
- 2026-12-12, Batches 12 and 13 final, rounds 1 and 2. Scope: the study results in the report,
  PROGRESS, README and RUNBOOK, `artifacts.py`, `plot_sections`, and `scripts/narval/`. Reviewer: fresh
  Claude sub-agent each round, read-only, CPU only. Round 1 blockers:
  - the surrogate MPC stall was described as falling only in the last cycle (it also fell in cycle 7 on
    scene 8);
  - the recording re-executions were said to show that the source edits and the machine change left
    episodes unchanged, but they replay fixed actions and do not re-run the planners.

  Repairs: both statements corrected against the per-cycle data and narrowed to the physics and
  measurement of fixed actions. Suggestions taken: "lowest final score" in place of "best final state",
  "no better than chance", the node job's rendering limit and the missing input documented, and the
  artifact check now requires each re-execution video to reproduce its episode. Round 2: no blockers.
  Taken: a narrower docstring, the frozen heuristic render command, "Python source of 4a8f12d". Not
  taken: its 88 % and 44 % (the exact split of the final score gives 87.45 % and 43.1 %). Evidence:
  13 CPU tests in the affected files, the full suite (88 passed, exit 0) and `validate --check
  artifacts` (33 patterns, 62 files, 10 videos whole, 6 reproduce). Full text:
  `results/earth_hole/reviews/batch12_13_final_round{1,2}.md`.
- Future entries must identify scope, reviewer, blockers, repair and validation
  evidence. A clean review can complete a batch; do not manufacture four rounds
  when there are no remaining blockers.

## Final acceptance criteria

- Persistent 4R, two-way MPM excavation produces specified settled holes and real
  spoil piles with documented assumptions, mass accounting and actual recordings.
- CEM/open-loop, surrogate/open-loop and both MPC variants have paired comparisons
  across the frozen soils/shapes, with same-model and horizon controls.
- New surrogate accuracy, false-feasible rate, field drift and gradients are
  checked without claiming differentiation through Newton MPM.
- Numerical sensitivity is bounded within declared tolerances for reported
  feasible outcomes, or unresolved failures explicitly limit the conclusions.
- A100 throughput, planning latency and offline/online cost are measured and
  distinguished; selected results receive symmetric finer-reference checks.
- Existing tasks/results remain usable, all new claims trace to artifacts, and
  PROGRESS/report/reproduction commands accurately state completion and limits.

## Recommended next prompt

All thirteen batches are done; no method meets the task. The next step is a new specification, not a
batch of this plan: use grill to specify a stroke or bucket design that can meet the 1.13 kg disposal
limit, labelled as a separate physical design with its own data collection, before planners are
compared again.

A draft of that specification is in `SPECS/newton_earth_hole_v2_plan.md` (2026-12-13). It records a
changed task rule, a deeper cut range, a bevelled bucket lip and a convolutional learned model. It
is not approved: answer its open questions with grill first, then use plan.
