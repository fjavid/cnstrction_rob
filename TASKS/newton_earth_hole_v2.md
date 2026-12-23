# Task: hole excavation, second design

Date: 2026-12-13. Status: planned on branch `feat/earth-hole`; Batch 1 is built, see each batch.
Style contract: `mvp`. Writing this plan changed no code.

## Source spec

`SPECS/newton_earth_hole_v2_plan.md`, approved by the user on 2026-12-13. Read it first. Also read
`earth_hole_report.md` (the first study's result), `RUNBOOK.md` and the "Second hole design" section
of `PROGRESS.md`.

## Overall goal

Run the first hole study's three planners again under new rules: the terrain-reading heuristic,
Newton CEM with replanning every cycle, and a learned model with replanning every cycle. The hole
passes when a cylinder fits in it. A cycle is approach, dig and lift, and the bucket's soil is taken
out of the simulation. The learned model is a convolutional network on a 2D height image. The
question is the same as before: does the learned model plan a hole with less total compute than
Newton CEM.

## Global constraints

- Do not stage, commit or push. The user commits and pushes.
- The first study keeps working: its commands, tests, configs and `results/earth_hole/` stay as they
  are. `results/` is read-only except for new folders under `results/earth_hole_v2/`.
- New code goes in `src/newton_demo/earth_hole/` as new functions or small new modules, as
  `removal.py` did. A shared function changes only where both studies need the same behavior, and
  then with a default that keeps the first study's behavior.
- New configs go in `configs/earth_hole_v2/` and extend the first study's files with `"extends"`.
  New tests are `tests/test_earth_hole_v2_*.py`. The report is `earth_hole_v2_report.md`.
- No change to the soil model, the MPM numerics or the machine's joints. The controller changes
  only as the user decided on 2026-12-15 (flow-controlled valves, stretching phase times). No
  differentiation through Newton. No gradient method on the simulator (deferred by the user).
- GPU runs go to Narval, one A100 per job, allocation `def-mmehride_gpu`, through a job script in
  `scripts/narval/` modelled on `removal_check.sbatch`. The Mac runs CPU tests only. GPU jobs run one
  at a time when a timing is being measured.
- Every limit and every adoption rule is written into the config or the code before the run that
  tests it. A result that misses its acceptance is recorded as not met, never relabeled.
- Energy is a quasi-static estimate, not measured consumption. Say so wherever it is reported.
- Rest between steps with a hold reference (`removal.rest`), not `Episode.settle`, which replays
  the start of the last cycle.
- Per batch: one test of the happy path end to end, plus tests of the batch's correctness claim.
  Record what ran, the numbers and what is not done in `PROGRESS.md`.
- One review round per batch before the next batch builds on it.

## Batches

### Batch 1: cycle without dumping and removal of the bucket's soil

Status: done 2026-12-13. The GPU check passed all eight checks on Narval (job 12287179). Review
round 1 found no blockers.

Scope: `dig.cycle_without_dump`, `Episode.remove_particles`, `Episode.active_particles`,
`removal.check_removal`, `simulate.soil_checks(removed_mass_kg=...)`, `validate --check removal`,
`configs/earth_hole/removal_check.json`, `scripts/narval/removal_check.sbatch`,
`tests/test_earth_hole_removal.py`.

Implementation steps: done.

Validation: done. CPU tests pass (2 passed, 1 GPU test skipped). Results are in
`results/earth_hole_v2/removal_check/`.

Review notes: round 1, a fresh Claude reviewer on commit `59bb67a`, no blockers. It checked the
flag mechanism against the Newton 1.8.0 source and with a CPU probe. Findings carried into later
batches:

- The 10 m shift is required, not cosmetic. With `collider_basis="pic27"` the collision nodes come
  from all binned particles without a flag check, and the shift is what takes a removed particle
  out of that set.
- `Episode.remove_particles` is not idempotent. A particle passed twice is shifted again and its
  mass counted again. Batch 4 fixes this.
- `bed_does_not_move_on_removal` compares with the drift before removal only, so it passes for any
  disturbance when that drift is large. Batch 4 adds an absolute cap.
- `branching.load` restores the solver's two flag copies and skips `soil_model.particle_flags`, and
  `branching.branch` copies no flags. Batch 7 covers both.
- The GPU test `test_removal_check_gpu_run_passes_at_8_particles_per_cell` had never run. It ran on
  Narval after the review, see `PROGRESS.md`.

### Batch 2: bevelled lip, single-stroke pilot

Status: GPU run done 2026-12-14 (Narval job 12335535, 16 min, exit 0, commit `08b53ec`). Five
review rounds. All 24 strokes are feasible and valid. The chamfer is not adopted: rim soil fell by
6.3 % (30 % required) and bucket load fell by 5.3 %. The blunt lip stays. The weak coverage of the
chamfer's crossing check (review rounds 4 and 5) does not affect this, because the rim check fails
on its own. The wedge loads 59.6 % more soil and leaves 12.4 % more on the rim, because it digs a
bigger cut. It fails the rim rule. The user decided on 2026-12-14 to keep the blunt lip. Batch 2 is done.

Scope: one config key for a bevelled front edge on the bucket's bottom plate, and a paired table of
single strokes with three lips. Uses the first study's bed, so the lip is the only change.

Out of scope: the new bed, the new pass rule, any planner.

Implementation steps:

1. Add the bevel to the bucket's collider mesh. `scene.union_mesh` builds the bucket from
   axis-aligned boxes only, so the bevel is made after it, by moving vertices of the bottom plate's
   front face. The mesh keeps its topology (52 vertices, 100 triangles, 150 edges) and stays
   watertight. The key is `excavator.lip_bevel = {"length_m", "edge_height_m"}`. Absent means the
   blunt lip, and the first study's meshes are then unchanged vertex for vertex.
2. Three lips, because the review showed that a wedge added in front also digs a bigger cut:
   - blunt: the first study's lip, volume 0.0062775 m3.
   - chamfer: `length_m` 0. Only the top front edge drops, to 5 mm above the underside. The outline
     equals the blunt one, so both dig the same cut. Volume 0.0062400 m3, four vertices move.
   - wedge: `length_m` 0.05. The tip is 50 mm ahead of the old front face and 5 mm tall, with a flat
     underside. Volume 0.0064650 m3, eight vertices move. It reaches about 25 mm deeper and its
     trench ends at radius 0.749 m against 0.799 m.
3. All lips follow the same path: the lip reference point does not move. `machine.bucket_corners`
   includes the wedge's tip, so every clearance check that uses the outline sees it.
4. `lip_pilot.py` (`validate --check lip`): 8 worlds, one stroke each on untouched ground, swing
   angles 0.0 and 0.3 rad, lip depths 0.03, 0.045, 0.06 and 0.075 m. Each stroke is
   `dig.cycle_without_dump`, a rest, and `Episode.remove_particles`. Rim soil is measured with
   `cylinder_fill` against a 0.20 m deep cylinder centred under each stroke, deep enough to hold
   every stroke (deepest reach 131.5 mm). Per stroke it reports bucket load, rim soil, rim share
   (rim soil over rim soil plus load), estimated energy, peak torques, reach, feasibility and
   validity. From the review of Batch 3, done first in this batch: rim soil counts every particle
   that is not removed, and the unused `cylinder_weights` field is deleted.
5. The lips are thinner than the 40 mm grid, so the pilot tests whether soil passes through the
   bevel's solid, from world 0's particle snapshots (65 ms apart). A particle counts as a crossing
   if it goes from above the solid to below it, or back, with only in-solid samples between, and
   either both side samples lie at least 6.25 mm behind the tip face and inside the side faces, or
   a sample between was more than 6.25 mm inside the solid. Other side changes are counted as tip
   passes and are reported without a limit. The blunt run reports the same count in each
   bevel's region as a control.
6. The adoption rule, written into the code before any GPU run. The chamfer is adopted if mean rim
   soil falls by 30 % or more, mean bucket load falls by less than 10 %, every stroke of both
   tables is feasible and valid, and its crossing mass exceeds the blunt control's by at most 1 % of
   the stroke's peak cavity mass. The wedge is never adopted by the code. Its ratios and its own
   crossing reading are reported, and the user decides.

Validation: CPU tests of the meshes (closed, volumes equal to the analytic values), the outline,
the crossing rule and the adoption arithmetic. One Narval job, `scripts/narval/lip_pilot.sbatch`,
writes `results/earth_hole_v2/lip_pilot/lip_pilot.json`, one JSON per lip, and three videos.

Acceptance criteria: all three lips have a full table. The decision on the chamfer (adopt or keep
the blunt lip) is recorded in `PROGRESS.md` and in the spec, with the numbers. The wedge's numbers
go to the user.

Review focus: the mesh stays watertight, and the runs differ only in the lip.

Risk: the MPM grid is 40 mm and the chamfer is 12.5 mm by 20 mm. The solver may not resolve it,
and the lips may then give the same result. That is a valid outcome and means the blunt lip stays.

### Batch 3: the cylinder-fit rule, measured on known particle scenes

Status: done 2026-12-13. Three review rounds, the third with no blockers. 31 CPU tests pass and
`validate --check cylinder` passed ten of ten checks. Batch 2 added two checks, twelve in all.

Scope: the new pass rule and the new planner score as plain functions, tested on synthetic
particle scenes. No simulation.

Implementation steps:

1. Add `cylinder_fill(initial_points, final_points, masses, config, removed=None)` next to
   `metrics.evaluate_hole`.
   It returns the share of the cylinder's volume that holds soil, measured from the supported
   surface on the 20 mm grid, plus the hole's passed flag at the 2 % tolerance. Removed particles
   are left out of the terrain, as `evaluate_hole` does with its `in_bucket` mask.
2. Report next to it, without limits: volume removed beyond the cylinder, rim soil, removed mass,
   and energy per kg removed.
3. Add the planner score: estimated energy plus a penalty that grows with the fill share. The
   penalty weight is a config value, set in Batch 6.
4. Target config `configs/earth_hole_v2/target.json`: cylinder diameter and depth, tolerance 0.02.
   No spoil zone and no disposal limit.

Validation: tests with `synthetic.py` scenes. A perfect cylinder reads under 2 % at several grid
offsets. A cone wider and deeper than the cylinder passes. A hole short by a known volume reads
that share within the grid's resolution. A removed particle parked 10 m up changes nothing.

Acceptance criteria: the tests pass, and a table of the fill share against the grid offset shows
the measurement floor (the spec expects about 0.9 %).

Review focus: the fill share on cells cut by the cylinder's edge.

Review notes: see the review history. Result: an empty cylinder reads 0.2 to 0.5 % with a little
clearance and 0.75 to 1.46 % with a vertical wall exactly at the radius, at the 13.33 mm particle
spacing. So the round edge can use up to 73 % of the 2 % tolerance. On 70 cylinders cut from the first
study's settled states the reading is within 0.5 percentage points of a grid-free reference.

### Batch 4: the new bed, with a benchmark

Status: done 2026-12-14. Two review rounds, the second with no blockers. The GPU job passed on
Narval (job 12317451, 1 h 32 min). Measured: 42.5 to 47 s per cycle per world at 3 to 8 worlds,
77 s with one world, 7.8 GB at 8 worlds, 4 worlds chosen. Floor check at the deepest cut: energy
changes by 1.4 % and peak boom torque by 11.2 % with the floor 0.12 m lower, more than the first
study's 0.2 % and 5 %. See `PROGRESS.md`. Depends on Batch 1.

Scope: the fixed bed of the spec in a new scene config, one dig step shared by everything that
follows, and the measured cost per cycle.

Implementation steps:

1. `configs/earth_hole_v2/scene.json`: bed 0.5 m deep with the floor lowered to z = -0.24 m, so the
   surface and the machine stay at the first study's height. Starting bounds x from -0.5 to 1.1 m
   and y from -0.8 to 0.8 m (1.6 by 1.6 m, the machine-side wall unmoved). About 555,000 particles
   per world.
2. Add `dig_step(episode, references, removed)`: run the cycle, rest 1 s, remove every particle more
   than 0.15 m above the settled surface, rest again, and return the record, the metrics, the
   checks and the removed mass. `removal.check_removal` calls it too, so there is one copy.
   From the review of Batch 1: `Episode.remove_particles` ignores particles that are already
   removed (`mask &= self.active_particles()`), `bed_does_not_move_on_removal` gets an absolute cap
   next to its relative one, and a CPU test covers `soil_checks(removed_mass_kg=...)`.
3. Run the world-count benchmark on the new bed (1, 2, 3, 4, 6, 8 worlds) with `benchmark.py`, and
   note the GPU memory at each count.
4. Floor check: one stroke at the deepest allowed cut, repeated with the floor 0.12 m lower.
   The stroke template cannot reach that depth from untouched ground (the deepest that builds is
   0.20 m). So both floor cases first remove the same pit, 1.49 by 0.90 by 0.20 m, rest until the
   soil is quiet, and then run one normal stroke with the lip 0.29 m below the original surface.
   Both use the identical saved reference. The comparison is valid only if both strokes are
   feasible with valid physics and the ground under the stroke differs by at most 5 mm.
   From the second review, for whoever changes this later: the 5 mm limit passes because the pit
   takes exactly 15 particle layers in both beds. Recheck it if the pit depth, the bed height or
   the particle spacing changes. The measured strip starts where the slumped pit wall ends
   (x = -0.20 m); starting it at `END_RADIUS_M - 0.10` would remove that coincidence.

Validation: one Narval job. The settled bed passes the first study's physics checks. A CPU test
runs `dig_step` on a coarse bed.

Acceptance criteria: a benchmark table with seconds per cycle per world, the world count chosen
from it, and the floor check's change in energy and peak torques (the first study saw 0.2 % and at
most 5 %). The measured seconds per cycle replace the spec's 50 s estimate.

Review focus: `dig_step` removes only bucket soil, and the first study's scene is untouched.

### Batch 5: the heuristic under the new rule, one shallow and one deep hole

Status: in progress. First GPU episodes done 2026-12-14 (Narval jobs 12358923 and 12358924): all
but one cycle feasible, neither hole passed (5.39 % and about 8 to 12 % fill). The stroke choice
was redesigned from the diagnosis (see the review history and `PROGRESS.md`). Review round 4
cleared the shallow job and blocked the deep job on a missing load bound at depth. The shallow
rerun passed on the GPU (Narval job 12373525, commit `c579a98`): 7 feasible cycles, 1.74 % fill,
412 J per kg. A load gate at depth was then added. Review round 5 found the code sound and the
records wrong: the gate also rejects the last two strokes of that passing shallow episode, so
the pass does not describe the committed code. Records corrected. Reruns on the committed code:
the shallow hole passed again (job 12377311, 8 feasible cycles, 1.88 % fill, 419 J per kg). The
deep hole stopped at cycle 9 on a missed cut deadline (job 12376486, 31.5 mm against 30 mm) with
27.66 % fill, digging 6.3 kg per stroke. Over all 92 GPU strokes the cut-deadline error follows
the peak stick torque (0.0313 mm per Nm, correlation 0.955), so the 30 mm limit acts as a stick
torque limit near 966 Nm of 1,500. The user decided on 2026-12-14: keep the limit and let the
heuristic react to its measured stick torque, move the hole centre to radius 0.95 m, and let an
episode continue after an infeasible cycle. Implemented in `f12b5c5`; review round 6 found no
blockers. Shallow hole at the new centre passed (job 12391940): 7 feasible cycles, 1.93 % fill,
468 J per kg. Deep hole at the new centre: job 12391942 stopped after 14 feasible cycles on Narval's
home disk quota, not on soil; rerun as job 12394505 with output on scratch. That rerun used
all 100 cycles, every one feasible and valid, and stalled near 6 % fill (5.27 % at best). The
diagnosis found the far bottom corner out of reach of the stroke template at centre x = 0.15, and
the chooser scoring soil outside the cylinder. The user moved the centre back to x = 0.10 and
approved the chooser and entry repairs (`f847e79`, review round 7 no blockers). Reruns: shallow
passed (job 12430169, 14 cycles, 1.89 %, 638 J per kg); deep reached 1.66 % at cycle 79 (job
12430170) but cycles 6, 12 and 51 missed the cut deadline, so the episode failed. The load
number measured from local ground reads those strokes light. The user chose flow-controlled
valves and stretching phase times for this study (`0744db3`, review round 8 no blockers). The
GPU replay (job 12466462) restarted cycles 6, 12, 51 and 60 from saved soil. PD reproduced the
recorded cut errors (33.1, 31.7, 35.4 and 14.7 mm against 33.1, 34.1, 37.5 and 14.4 mm) and
failed the same three strokes. Flow mode cut errors were 3.6, 4.4, 4.7 and 1.5 mm, all feasible
and valid, at nominal phase times. Full episodes in flow mode (jobs 12474212 and 12474213):
every cycle feasible and valid. Shallow used all 16 cycles and ended at 2.04 %, just short of
2 %. Deep stopped at cycle 42 with 8.64 % fill because the load gate, still tuned to the PD lag
(711 Nm target), rejected every candidate. Under flow mode the cut error is 0.0036 mm per Nm.
The user raised the gate target to 1,200 Nm, added the early curl and set the shallow budget
to 20 (`aebf4c7`). GPU reruns: shallow passed (job 12572202, 14 cycles, 1.36 %, 589 J per kg),
deep passed (job 12572203, 66 cycles, 1.77 %, 683 J per kg), every cycle feasible and valid, four
natural early curls in the deep run. The escape curl was then repaired so it builds along the whole
cut (review rounds 10 to 13), then made a hybrid (round 14): the original arc where it builds
and passes the body and lip checks, a vertical lift elsewhere (`b4b702f`). GPU reruns: smoke
job 12588937 tripped at 44 % of the cut with the lift (0.41 kg kept, feasible and valid) and
continued; deep job 12588938 passed at cycle 57 (1.92 %, 608 J per kg), every cycle feasible and
valid, four late arc trips keeping 4.2 to 6.5 kg. The shallow pass (job 12572202) had no trips,
so the escape change does not touch it. Neither deep run recorded a video.

Scope: the terrain-reading heuristic adapted to the cylinder-fit rule and the deeper cut range, run
as full episodes.

Implementation steps:

1. Depth range (user decision, 2026-12-14): the lip may go from 1 cm under the original surface
   down to 4 cm below the target bottom. `search.lip_above_bottom_m` is `[-0.04, depth - 0.01]`,
   so `[-0.04, 0.09]` for the 0.10 m hole and `[-0.04, 0.24]` for the 0.25 m hole. The upper end is
   a ceiling. Each bite is at most 75 mm under the highest ground along the stroke's level run.
2. Adapt `heuristic.next_actions` to dig until the cylinder is empty, with no spoil zone. It stops
   when the fill share is at or under 2 % or the cycle budget runs out.
3. Run one episode on the 0.3 m by 0.10 m hole and one on the largest hole, 0.4 m by 0.25 m. Each
   cycle is a `dig_step`. Save the fill share, removed mass and energy after every cycle.
4. From the deep episode measure how far the cone runs out, and whether it meets the machine-side
   wall. If it does, move the hole outward or shrink the largest hole, as the spec says.
5. Execution model (user decision, 2026-12-15, see the spec): flow-controlled valves and phase
   times that stretch when the lip falls behind, for this study only. The first study keeps its
   PD controller and fixed times, bit for bit. Before the full episodes, a short GPU job restarts
   from saved states of job 12430170 and runs its overloaded strokes (cycles 6, 12 and 51) under
   the old and the new execution, to show the change does what it claims.
6. Gate retune and early curl (user decision, 2026-12-16, see the spec): stick torque target
   1,200 Nm, early curl from the current lip position when the stick torque reaches 1,200 Nm
   during the cut, shallow budget 20 cycles, no idle power cost. Then rerun both holes.

Validation: one Narval job per episode, with a video of world 0. The deep episode is long (23 to
41 cycles expected), so its job gets its own time limit from Batch 4's timing.

Acceptance criteria: every cycle of both episodes is feasible and valid. The report gives the fill
share per cycle, whether each hole passed, the cycles used against the spec's table, the cone's
run-out, and the smallest soil depth left under the bucket's path. The heuristic not passing is a
result, not a failed batch.

Review focus: the stopping rule, and that nothing but soil limited the bucket.

### Batch 6: numerical sensitivity of the pass rule, then the freeze

Status: step 1 done (Narval 12614390 at 40 mm, 12624038 at 30 mm; the user chose the 30 mm
grid). The 30 mm shallow, deep and world-count runs are recorded in PROGRESS.md (2026-12-20).
Step 2, the freeze, is done (`5d09038`, configs/earth_hole_v2/freeze.json); the deep check at
the moved centre passed (Narval 12858572). Status: done. Depends on Batch 5.

Scope: how much the numerical settings move the quantities the new rule uses, and the freeze of
everything the comparison depends on.

Implementation steps:

1. Rerun one frozen stroke and the shallow heuristic episode with one numerical factor changed per
   case, reusing `numerics.py`. Report the change in fill share, removed mass and energy.
2. Freeze in `configs/earth_hole_v2/`: bed size, depth range, lip, heuristic constants, penalty
   weight of the planner score, world count, and the cycle budget per hole size.

Validation: one Narval job for the sensitivity cases.

Acceptance criteria: a sensitivity table. If the fill share moves by more than the 2 % tolerance
between valid settings, the report says the pass rule is not resolved at that tolerance, and the
user decides before Batch 7.

Review focus: nothing is frozen from a result it will later be tested on.

### Batch 7: planners that branch with removed soil, and Newton CEM under the new score

Status: done 2026-12-22. Continuation with removed soil passed; CEM job 12897406 ran 20 feasible, valid cycles to 4.84 % (fail); replay 13003143 identical. See PROGRESS.

Scope: candidate plans that start from a saved state after soil was removed, and Newton CEM with
replanning every cycle on the new rule.

Implementation steps:

1. `branching.save`, `load` and `branch` also carry the three particle flag arrays
   (`soil_model.particle_flags` and the solver's two private copies). Parked positions already
   travel with the particle positions. As the code stands, `load` restores the solver's two copies
   and skips `soil_model.particle_flags`, so `Episode.active_particles` would hit its assert, and
   `branch` copies no flags at all.
2. Each candidate world runs `dig_step`, so it removes its own bucket soil.
3. `planning.Planner` gets the new score and the dump-free cycle through the new config. The first
   study's merit stays for the first study's configs.
4. One CEM episode on the 0.3 m by 0.10 m hole.

Validation: extend `validate --check continuation` with a case that removes soil, branches and
compares with the unbranched run. One Narval job for the CEM episode.

Acceptance criteria: the branched run reproduces the unbranched one bit for bit, flags included.
The CEM episode runs with every executed cycle feasible and valid, and its compute is fully counted.

Review focus: a restored state has the right particles switched off in all three arrays.

### Reduced plan, user decision 2026-12-23

The user wants the study finished in about a week, and the question is the learned model, not
Newton CEM. Batches 8 to 11 below replace the earlier versions. Changes: holes 0.05, 0.10 and
0.15 m deep only (diameter 0.3 m); about 1,000 transitions from the noisy heuristic and random
actions, with no CEM source; no new CEM runs. The finished CEM episode (job 12897406, 0.10 m hole,
20 cycles, 4.84 %, about 28 GPU-hours) is the single reference for planning in the full simulator.
The report states what was dropped: the 0.20 and 0.25 m holes, the 0.4 m holes, a tuned CEM and
CEM on more than one hole.

### Batch 8: data collection

Status: not started. Depends on Batch 7.

Scope: about 1,000 transitions on the frozen bed, on the 0.05, 0.10 and 0.15 m holes.

Implementation steps:

1. Cylinder-mode collection. `cylinder_planning.run_plans` records one transition per world and
   cycle, as the first study's `Planner.run` does: the height image before and after (80 by 80
   cells at 20 mm, as change from the settled bed), the action, estimated energy, three peak
   torques, removed mass, cylinder fill before and after, feasibility and validity, scene seed,
   hole, run, world and cycle index.
2. Sources: half the worlds run the cylinder heuristic with noise on its action, half run uniform
   random actions inside the search box. A world keeps digging after a rejected or infeasible
   cycle and stops only on invalid physics, so late cycle indices are represented.
3. A 100-transition pilot first (one hole, 8 worlds), to measure seconds per transition. Then a
   Narval job array, one task per hole and seed, 8 worlds and 20 cycles each.

Validation: a CPU test that a saved transition reloads to the same arrays, and a check script that
counts valid transitions per source, hole and cycle index.

Acceptance criteria: at least 1,000 valid transitions, split by trajectory (run and world) into
train, validation and test. A cost table in A100 hours.

Review focus: no trajectory is in two splits, and late cycle indices are represented.

### Batch 9: the convolutional model

Status: not started. Depends on Batch 8.

Scope: the height-image model, trained and checked against two references. No planning yet.

Implementation steps:

1. New module `heightnet.py`: a convolutional encoder and decoder on the 80 by 80 image, with the
   action vector conditioning the features. It predicts the image of height change, and scalar
   outputs for energy, three peak torques, removed mass and feasibility. The model never sees the
   target.
2. Three members on bootstrap samples, as `surrogate.fit_ensemble` does now.
3. Checks on held-out trajectories: image error against predicting no change, at every cycle index;
   the same against the first study's MLP (`surrogate.py`) refitted on this data; the model's
   gradient against finite differences of the model; a learning curve.

Validation: a CPU test that trains a tiny model on synthetic transitions and reduces its loss.
Training runs on one Narval GPU.

Acceptance criteria: the model beats both references on held-out trajectories at every cycle
index. If it does not, the batch records that and the study stops there; the report says the
model was not accurate enough and where it failed.

Review focus: the split, and that the references are scored on the same cells.

### Batch 10: the learned-model planner, with a pilot

Status: not started. Depends on Batch 9.

Scope: the learned-model planner under the cylinder score, and one pilot episode.

Implementation steps:

1. The planner searches actions on the model. Its score is predicted energy plus the penalty on the
   fill share, computed from the predicted height image with Batch 3's function in a differentiable
   form. A shortlist is verified in Newton before a cycle is executed, as in the first study.
2. One pilot episode on the 0.3 m by 0.10 m hole, the same scene as CEM job 12897406 and heuristic
   job 12816196.
3. Gate from the spec: the model is used in the study only if it ranks verified shortlists better
   than chance in the pilot.
4. Freeze the manifest: 3 holes, 3 scenes per hole, heuristic and learned model; shortlist size.

Validation: one Narval job with video.

Acceptance criteria: a complete pilot episode with all compute counted (model search and Newton
verification), the gate's result, and a frozen manifest.

Review focus: verification compute is charged to the model.

### Batch 11: study and report

Status: not started. Depends on Batch 10.

Scope: the reduced study and its report.

Implementation steps:

1. Run the manifest: the heuristic and the learned model on the 0.05, 0.10 and 0.15 m holes, 3
   scenes each, one Narval job per episode.
2. `earth_hole_v2_report.md`: the model's prediction error by cycle index against both references;
   pass rate by the cylinder-fit rule, final fill, energy per kg removed and GPU-hours per method
   and hole; CEM job 12897406 as the full-simulator reference on the 0.10 m hole; the sensitivity
   table of Batch 6; the list of what was dropped.

Validation: the study's ledger accounts for every case. The first study's artifact check is reused
for the new results folder.

Acceptance criteria: every case in the manifest has a result or a recorded failure, and the report
states plainly whether the learned model reached the task, and with how much compute against the
CEM reference.

Review focus: claims against the sensitivity table, and nothing compared number for number with
the first study.

## Open questions


1. Closed, 2026-12-14: the user keeps the blunt lip. The wedge loaded 7.80 against 4.89 kg per
   stroke and left 7.11 against 6.33 kg on the rim, because it digs about 25 mm deeper and 50 mm
   further. It fails the adoption rule (rim soil must fall by 30 %).
2. Closed, 2026-12-14: the user keeps the 0.5 m bed. Batch 4 measured that it raises peak boom
   torque by about 11 % at the deepest cut (energy by 1.4 %). The report states this limit.
3. Scenes per hole and which diameters enter the frozen study. The first study ran three scenes
   per method. Batch 10 freezes this from the measured cost per episode.
4. Closed, 2026-12-14: the 30 mm cut-deadline limit stays, and the heuristic reacts to the stick
   torque it measured on its last stroke. The limit is reached at about 966 Nm of the stick's
   1,500 Nm (see Batch 5).
5. Closed, 2026-12-14: the hole centre moves to swing radius 0.95 m (x = 0.15 m).
6. Closed, 2026-12-14: an episode continues after an infeasible cycle, records it and counts as
   failed. It still stops on invalid physics.


## Review history

- Batch 1, round 1, 2026-12-13, fresh Claude reviewer, commit `59bb67a`: no blockers. Three
  suggestions and three missing tests, all placed in Batches 4 and 7 or run since (see Batch 1).
- Batch 3, round 1, 2026-12-13, fresh Claude reviewer, code by Codex: blocked. In grid cells cut by
  the cylinder's bottom plane the cell's cylinder fraction was multiplied by its soil fraction, so an
  empty 0.10 m hole read 3.96 % and failed. The check used 20 mm particles aligned with the grid,
  which hid it. Fixed by a fresh Codex agent.
- Batch 3, round 2, fresh Claude reviewer: blocked. Loose soil resting more than 60 mm above the
  firm ground was dropped as airborne. On the first study's settled states the code read up to 12.4
  points low and passed 6 cylinders holding 3.5 to 12 % soil. Fixed by a fresh Codex agent.
- Batch 3, round 3, fresh Claude reviewer: no blockers. 20 of 24 mutations of the function are
  caught by the tests. Suggestions carried into Batch 2.
- Batch 2, round 1, 2026-12-13, fresh Claude reviewer, code by Codex: blocked. Rim soil was measured
  in a 0.10 m window that the strokes dig below, only world 0's settled bed was saved, and the wedge
  digs about 25 mm deeper and 50 mm further than the blunt lip, so the comparison was not fair.
  Fixed by a fresh Codex agent: 0.20 m window, all beds saved, the chamfer as a third lip.
- Batch 2, round 2, fresh Claude reviewer: blocked. The three video steps of the job would crash in
  `target.make_target`, and the crossing count included soil sliding past the tip (2.7 to 8 % on
  the blunt lip). Fixed by a fresh Codex agent.
- Batch 2, round 3, fresh Claude reviewer: blocked on one finding. On eight saved records of the
  first study at full resolution the blunt lip itself read 0.29 to 1.13 % on the chamfer's crossing
  gate, against a 1 % limit. The coarse CPU runs could not show it. Everything else in the job's
  path ran clean with asserts on. Repair by a fresh Codex agent: 6.25 mm thresholds, and the chamfer
  is gated on its excess over the blunt control from the same pilot.
- Batch 2, round 4, fresh Claude reviewer: blocked on one finding, escalated to the user. The
  repaired rule reads 0 to 0.45 % on the blunt lip, as intended. But the chamfer is 12.5 mm long, so
  the 6.25 mm margins leave only its rear half covered. A synthetic leak through the chamfer reads
  8 to 48 % of its true mass, and a leak through the front half reads zero and is counted as a tip
  pass. A pass therefore bounds a leak at roughly 2.5 to 13 % of peak cavity mass, not 1 %. The wedge
  reads 79 to 84 % of a leak and is fine. Open: whether the chamfer may be adopted with this
  coverage stated, and the notes in the code and docs that state it. The user agreed on
  2026-12-14: adopt on the rear-half check, with the coverage stated in the output.
- Batch 2, round 5, 2026-12-14, fresh Claude reviewer, notes and tip-pass comparison by Codex:
  blocked on wording only. The range "8 to 48 %" above was wrong. Round 4's own tables give 0 to
  49 % for idealised leaks and 1.3 to 40 % with a realistic exit under the plate, and the low
  readings occur at an ordinary soil drift of 20 mm/s. A passing gate therefore gives no upper
  bound on a chamfer leak. The orchestrator corrected the text in the code notes, `RUNBOOK.md` and
  `PROGRESS.md`. The code, arithmetic, tests and job script were clean. Because the user's
  agreement rested on the wrong range, `adopt_bevel` needs the user's confirmation after the GPU
  run, together with the tip-pass comparison.

- Batch 4, round 1, 2026-12-13, fresh Claude reviewer, code by Codex: blocked on one finding. The
  floor check pushed a level bucket plate straight down 0.35 m into uncut soil (plate intrusion
  0.315 m against a 0.005 m limit, boom at its 2,400 Nm limit), so the comparison could not be
  valid. The new bed, `dig_step`, the benchmark and the job script passed. Fixed by a fresh Codex
  agent with the pit route.
- Batch 4, round 2, 2026-12-14, fresh Claude reviewer: no blockers. A full-resolution CPU preview
  of the floor step through the job's own commands gave two feasible strokes and a valid
  comparison (ground difference 2.6 mm at most). Preview only, not a GPU result: energy -1.35 %,
  peak boom torque -12.3 %, peak stick torque -7.9 % with the floor 0.12 m lower. The floor effect
  on the new bed may be larger than the first study's 0.2 % and 5 %.
- Batch 5, round 1, 2026-12-14, fresh Claude reviewer, code by Codex: blocked on two findings.
  `heuristic.cylinder_actions` forced the lip to 0.09 m above the hole bottom, so the deep hole's
  first cut was 0.160 m under untouched ground. At full resolution on the CPU that stroke was
  infeasible (tracking error 67.2 mm against 50 mm), and afterwards all 81 candidates failed the
  reach or moment-arm gates. With shallower bites 36 of 50 strokes build on the same terrain, so
  the candidate set was the limit, not the soil or the machine. The docs and one test presented
  the deep stop as a soil result. The shallow hole ran three feasible cycles at full resolution
  but with 3.6 mm of tracking margin, and its fill was still 27.4 % after three cycles (the coarse
  run passed in two). Repair by a fresh Codex agent: bite bounded at 75 mm under the highest
  ground along the stroke, shallower retries, and a reach-limit label on stops with no stroke.
- Batch 5, round 2, 2026-12-14, fresh Claude reviewer: blocked on four findings. (1) Both job
  scripts rendered the video on EGL device 1, which is several times slower than device 0, so the
  video step would time out. (2) The 2,700 s cap on the CPU tests was sized from the Mac; Narval
  needs about 3,400 s. (3) The bite bound read the machine's own spoil heap (50 to 75 mm above
  grade) as ground, so the deep hole's second cut was 26.9 mm and removed 3.37 kg. With the ground
  clipped at grade the same cycle cut 75 mm and removed 5.98 kg, feasible, at full resolution.
  (4) In a 0.15 m deep hole-shaped pit a bite 51 mm under the pit floor missed the cut deadline
  (31.9 mm against 30 mm) at full resolution, and the episode would stop there. A bite 29 mm under
  the floor of a 0.20 m pit was feasible (22.4 mm). Repair by a fresh Codex agent: device 0, a
  4,500 s test cap, ground clipped at grade, and a largest bite that falls from 75 mm at grade to
  30 mm at 0.12 m under grade. Budgets raised to 16 cycles (shallow) and 60 (deep).
- Batch 5, round 3, 2026-12-14, fresh Claude reviewer: no blockers. 120 CPU tests pass. The 20 %
  wall passage that stopped a coarse test episode was one 40 mm particle out of five; 15
  full-resolution dig records show zero crossings. Risk carried into the GPU run: the tapered bite
  is measured from the highest cell along the run, so on dug ground the deep hole may skim
  (under 1.5 kg per cycle). If the GPU run shows that, change the reference before the taper.
- Batch 5, GPU episodes, 2026-12-14 (Narval jobs 12358923 and 12358924): neither hole passed.
  Shallow: 16 feasible cycles, 5.39 % fill. Deep: 59 feasible cycles, 8 to 12 % fill from cycle
  41, cycle 60 missed the cut deadline. Diagnosis and a reach map are in `PROGRESS.md`. No hole of
  the approved range is out of reach. Codex redesigned the stroke choice: a floor region 0.13 m
  past the near edge and 0.05 m past the other edges, and a bite measured from the run's median
  ground.
- Batch 5, round 4, 2026-12-14, fresh Claude reviewer, on the redesign: blocked for the deep job
  only. Nothing bounds the soil a stroke meets at depth. On the saved deep state 60 the new rule
  picks a stroke with a load number of 1.24 L m (lip depth times litres in its path); the 42
  feasible deep strokes are at or under 0.70 and the one that missed the deadline is at 1.27. The
  shallow job was cleared and rerun. Repair by a fresh Codex agent: a load gate at depth and
  lighter retry rungs.
- Batch 5, round 5, 2026-12-14, fresh Claude reviewer, on the load gate: blocked on the records,
  not the code. Two strokes of the passing shallow rerun (job 12373525, cycles 6 and 7) had lips
  140 mm under grade and loads 1.338 and 1.230 L m and were feasible; the gate rejects both. So
  the 0.70 limit separates the deep job's strokes only, is over-restrictive for runs ending near
  0.61 m, and the shallow pass belongs to the commit before the gate. Several sentences in the
  docs, two code comments and both config notes were wrong after the rerun. The orchestrator
  corrected the text and queued the shallow hole on the committed code.
- Batch 5, round 6, 2026-12-15, fresh Claude reviewer, on the three user decisions (torque
  feedback on the load limit, hole centre at radius 0.95 m, continue after an infeasible cycle):
  no blockers. The rule is implemented as decided and reproduces the shallow GPU ledger bit for
  bit. T0 = 330 Nm is conservative above the 711 Nm target. Replayed over the five earlier
  episodes, the limit never falls below 0.365 and is below the executed load before all three
  strokes that exceeded 900 Nm. Two stale doc lines corrected by the orchestrator.
- Batch 5, round 7, 2026-12-15, fresh Claude reviewer, on the user decisions after the deep stall
  (centre back to x = 0.10, chooser scores cut inside the cylinder with yaws in its span, load
  number from local ground with T0 = 490 Nm, 45 and 50 degree entry fallback): no blockers. The
  reviewer reproduced four chooser replays and six recomputed loads exactly. Risk noted: with the
  new load number, 88 of 221 recorded strokes read below the 0.20 floor and 71 below the 0.15
  update threshold, including the one deep deadline failure at x = 0.10 (975 Nm, L 0.155). So
  the gate cannot block some heavy thin-layer strokes. Also, late deep replays still put only 12
  to 29 % of their predicted cut inside the cylinder. Both to check in the GPU reruns.
- Batch 5, round 8, 2026-12-15, fresh Claude reviewer, on the execution model the user chose
  (flow-controlled valves, stretching phase times, second study only): no blockers. The PD path
  is unchanged; the replay references for cycles 6, 12, 51 and 60 match job 12430170 exactly.
  Notes: stability was checked on the rigid model only, so the GPU replay must look for chatter
  under soil load; after an expired phase the rest drives straight to park; stretched cycles may
  push the deep run against its 14,400 s cap.
- Batch 5, round 9, 2026-12-16 (1,200 Nm gate target, early curl, shallow budget 20): no
  blockers. A two-world CPU check tripped both worlds at different times and stayed independent
  across two cycles. Applied suggestions: recapture inside `wp.ScopedDevice`, stale doc lines,
  a GPU smoke config with the trip at 600 Nm. Not verified on the Mac: GPU graph recapture.
- Batch 5, rounds 10 to 13, 2026-12-17 (escape curl repair after the GPU smoke run found no
  buildable exits in the first half of the cut): round 10 blocked a pin rotation that drove the lip
  past the cut's inner end; round 11 blocked a rotation about the lip that swung the heel up to
  110 mm into the floor; round 12 blocked a fixed-pitch lift that lost its soil, stopped the
  episode on a 0 kg trip and crashed the yaw-0 rest plot; round 13 no blockers (vertical lift with
  the most closing that keeps the body and lip out of the soil, coverage 100 %). Its recommendation,
  approved by the user and done in round 14: use the original arc where it builds and the new lift only for early exits.
- Batch 5, round 14, 2026-12-17 (hybrid escape: original arc where it builds and passes the body
  and lip checks, else the lift): no blockers. 65 % of exits use the arc, coverage 100 %, worst body
  intrusion 3.3 mm. The 4 s retry is correct but eager (36 of 65 strokes, often for one 5 % closing
  step). A mid-cut coarse A/B (arc 0.107 kg, lift 0.533 kg) is one against five 40 mm particles;
  compare retention by shape and cut fraction in the next GPU deep run.

## Final acceptance criteria

- The frozen study ran as its manifest says, with every case accounted for.
- The report answers the question of the overall goal, with the pass rate, energy per kg and total
  compute of each method.
- The first study's tests and commands still pass.
