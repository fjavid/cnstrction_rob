# PRD: Hole excavation, second design

Status: approved by the user on 2026-12-13. Every open question was answered in
the conversation of that day, and the answers are listed at the end. Task plan:
`TASKS/newton_earth_hole_v2.md`. Style contract: `mvp`. Passages that say "the
draft" record which numbers the draft proposed and the user accepted.

## Goal

Test again whether a learned differentiable model plans a multi-cycle hole
excavation with less total compute than direct Newton CEM, after changing four
things the first hole study (`earth_hole_report.md`) showed were limiting: the
task rule, the cut depth range, the bucket lip, and the learned model's
architecture and data.

This is a separate task and a separate physical design. Its results do not
replace the first hole study and are not compared with it number for number. The
first study's tolerances, code paths and results stay as reported.

## Motivation

Measured in the first hole study:

- No episode passed (0 of 9). Soil outside the spoil zone was 5.7 to 8.1 kg
  against a 1.13 kg limit (10 % of the hole's soil).
- Every single stroke left 3.7 to 6.8 kg of the hole's soil on the rim. The log
  names the 25 mm front of the bucket's bottom plate as part of the cause. This
  was never isolated.
- The search could not put the bucket lip lower than 2 cm above the target bottom
  (`lip_above_bottom_m` in `configs/earth_hole/search_pilot.json`), and
  over-excavated volume was penalized. Plans that dug less scored better.
- From the fifth cycle of an episode on, the learned model's soil map error was no
  better than predicting no change. It picked the verified best plan of its own
  shortlist 5 times in 24, where chance gives 8.5.
- The learned model is a plain MLP on a flattened soil map of 600 cells (60 mm
  cells), fitted on 254 training transitions.

## User-facing behavior

One new study with its own configs, results directory and report. The three
planners of the first study run again under the new rules: the terrain-reading
heuristic, Newton CEM with replanning every cycle, and the learned model with
replanning every cycle.

## Requirements

### R1. Task rule (decided by the user, 2026-12-13)

- Pass rule: after the bed settles, a cylinder of the specified diameter and
  depth fits in the hole without touching soil. This replaces the first study's
  missing-volume limit, bottom coverage limit and bottom height tolerance.
- Tolerance (the user left this to the draft, 2026-12-13): the hole passes if
  soil fills at most 2 % of the cylinder's volume. Particles are about 13 mm
  apart, and a perfectly dug synthetic hole can read 0.9 % filled when its
  bottom lies on a measurement cell boundary, so zero is not measurable.
- Planner score: estimated energy plus a penalty that grows with the share of
  the cylinder's volume still holding soil. A graded penalty gives the search
  something to follow before the hole passes. The penalty weight is set in the
  pilot and frozen.
- Removing more soil than the cylinder is reported and is neither a failure nor
  a penalty. It costs energy, and energy is the cost to minimize.
- Dry soil does not hold a vertical wall, so the dug hole is a cone around the
  cylinder. In the first study's settled sections the far wall runs out about
  0.2 m for 0.1 m of depth. The soil to remove is therefore about 2 to 3 times
  the cylinder's volume for a 0.1 m hole and 6 to 8 times for a 0.25 m hole
  (R8), and the cycle budget must allow for that.
- Validity limits stay: numerical validity and feasibility of every cycle.
  These protect the simulation, not the task.
- User decisions, 2026-12-14, after the first GPU episodes of the heuristic:
  - The 30 mm limit on the position error at the cut deadline stays. Over 92
    GPU strokes that error follows the peak stick torque (0.0313 mm per Nm,
    correlation 0.955), so the limit acts as a stick torque limit near 966 Nm
    of 1,500 Nm. The heuristic reacts to the stick torque it measured on its
    last stroke and takes a lighter bite. Later planners need the same
    knowledge, because the height model does not predict tracking error.
  - An episode continues after an infeasible cycle. The cycle is recorded and
    the episode counts as failed. An episode still stops on invalid physics.
  - The hole centre moves 0.05 m away from the machine, from swing radius 0.90
    to 0.95 m (x = 0.15 m). A reach map found this the best position for the
    deepest holes; only the 0.4 m by 0.25 m hole stays 30 to 45 mm short of
    full reach on the near side. Reversed on 2026-12-15, see below.
- User decisions, 2026-12-15, after the deep hole stalled near 6 % fill at
  x = 0.15 (Narval job 12394505):
  - The hole centre moves back to swing radius 0.90 m (x = 0.10 m). A full
    stroke at the bottom can start no farther out than about 1.11 m, so the far
    bottom corner at 1.15 m was out of reach. The earlier reach map checked lip
    poses, not full strokes. At the bottom, strokes cover end radius 0.66 m to
    start radius 1.11 m, which fits the 0.40 m cylinder with about 25 mm to
    spare per side.
  - The stroke chooser scores predicted cut inside the cylinder and keeps its
    yaws within the cylinder's span. The load number measures lip depth below
    the local ground, not the original surface.
  - A steeper entry (45 and 50 degrees) is tried when the 35 degree entry fails
    to build, so strokes can come in over a bank.
- User decisions, 2026-12-15, after three deep strokes at x = 0.10 missed the
  cut deadline (Narval job 12430170) with the stick at about 1,000 to 1,040 Nm
  of its 1,500 Nm limit and no torque, pressure or flow limit reached. The PD
  joint controller acts as a spring (lag = soil torque / kp, about 0.031 mm of
  lip error per Nm of stick torque), which is softer than a real hydraulic arm.
  Planners keep choosing the 4-number stroke path. How the machine executes it
  changes, for this study only (the first study keeps its PD controller and
  fixed phase times):
  - Flow-controlled valves. Each actuator follows the planned speed with a
    position correction, like a valve that meters flow. It holds that speed
    under load until its pressure reaches the relief limit, so tracking stays
    stiff until the actuator truly runs out of force. When the shared pump
    flow limit is reached, all actuator speeds are scaled down together.
  - Phase times may stretch. When the lip falls behind the plan, the plan's
    clock slows and waits for the arm instead of running ahead. Each cycle
    records its actual phase times. Energy comes from the simulation as before,
    so a slower, heavier cut costs what it costs.
  - The 30 mm arrival check and the 50 mm tracking limit stay, now applied at
    the stretched phase ends. A phase that cannot finish within its stretch
    limit misses its deadline and the cycle is infeasible.
- User decisions, 2026-12-16, after the first flow-mode episodes (Narval jobs
  12474212 and 12474213). Every cycle was feasible and valid. The shallow hole
  ended at 2.04 % after 16 cycles. The deep hole stopped at 8.64 % because the
  load gate rejected every stroke. Under flow valves the cut error grows by
  0.0036 mm per Nm of stick torque (4.3 mm at 1,118 Nm), so the gate's 711 Nm
  target, set for the PD lag, no longer protects the arrival check.
  - The load gate's stick torque target rises from 711 to 1,200 Nm, 80 % of
    the 1,500 Nm stick limit. The gate now keeps strokes away from stalling
    the stick, not from a tracking lag.
  - Early curl. During the cut, when the stick torque reaches 1,200 Nm, the
    bucket stops cutting and curls out from where it is. The bite is shorter
    but the cycle stays feasible and counts. The cycle records that it curled
    early, when, and how much of the cut it completed. A stroke that curled
    early tells the gate it was too heavy.
  - The shallow hole's cycle budget rises from 16 to 20.
  - Time is still reported and not charged: no idle power cost.
- User decision, 2026-12-17, after the numerical sensitivity job (Narval
  12614390). Every valid setting passed the 2 % rule on the shallow hole
  (final fill 0.98 to 1.83 %). The grid changed the cost: 8 or 9 cycles at
  408 to 430 J per kg on a 30 mm grid, 11 to 14 cycles at 536 to 616 J per kg
  on the 40 mm grid. A 30 mm grid costs 1.3x per cycle.
  - The study's nominal grid becomes 30 mm with 27 particles per cell
    (10 mm particles), the other settings unchanged.
  - Before the freeze, a short GPU check at 30 mm: a repeat, seeds 1 and 2, a
    2.5 ms coupling step and a 25 mm grid, to show 30 mm is close to
    converged.
- User decision, 2026-12-20, after the deep 30 mm run (Narval 12816200):
  the episode stopped after cycle 26 because the load limit was 0.3314 L m
  and the smallest candidate load was 0.332 L m. The limit only grew after
  an executed stroke, so the planner could not recover. Grow and retry in
  the same cycle: when no stroke is chosen with `no_feasible_stroke` and
  at least one rejection is `load_limit`, raise the limit to
  `min(limit*LOAD_LIMIT_GROWTH, MAX_LOAD_LIMIT_L_M)` and choose again.
  Repeat until a stroke is chosen, the cap has been tried, or no load-limit
  rejection remains. Feedback after a stroke starts from the raised limit.
  Record `load_limit_retries` and `planned_load_limit_l_m` in each cycle and
  the terminal record; runs without a stall keep their choices and limits.
- No disposal rule and no dumping (user decisions, 2026-12-13). Dumping is
  treated as a separate problem and is not simulated. A cycle is approach, dig,
  lift. The soil in the lifted bucket is taken out of the simulation (R9).
- Known consequence: pushing soil onto the rim costs less energy than lifting
  it out, so an energy-only cost can favor it. Soil that slides back into the
  cylinder still fails the pass rule. Soil left on the rim and soil removed in
  the bucket are both reported.

### R2. Cut depth range

- The search and the heuristic may place the lip below the target bottom.
- Fact to design around: after a level run the settled ground reads 36 to 49 mm
  below the lip path (`GROUND_BELOW_LIP_M` in `heuristic.py`). The current range
  already reaches the specified bottom. A deeper range only helps together with
  R1.
- Proposed range for the pilot: lip from 4 cm below to 9 cm above the target
  bottom, so the settled ground can end up to about 9 cm below the target
  bottom. Torque limits and tracking decide feasibility as before. The final
  range is frozen after the pilot.
- Nothing but soil may limit the bucket's reach inside this range. R7 sets the
  bed depth for that.
- User decision, 2026-12-14: the range reads "from 1 cm under the original
  surface down to 4 cm below the target bottom". The upper end is a ceiling at
  hole depth minus 0.01 m (0.09 m above the bottom for the 0.10 m hole, 0.24 m
  for the 0.25 m hole), not a depth every stroke must reach. Each bite is at
  most 75 mm under the highest ground along the stroke's level run
  (`LIP_DEPTH_MAX_M`, the first study's measured limit). Reason: at full
  resolution a first cut 0.16 m under untouched ground was infeasible (tracking
  error 67 mm against 50 mm). The same range is the planners' search range.

### R3. Bucket lip

- Add a bevelled cutting edge to the front of the bottom plate. The walls stay
  25 mm thick: thinner walls would have to be resolved by the 40 mm grid and the
  wall penetration limit is 6.25 mm.
- The bucket still collides as one watertight surface.
- First experiment, before anything else: the same single strokes with the blunt
  and the bevelled lip, measuring the hole's soil left on the rim and the soil
  removed in the bucket.
- The wall-crossing and floor-leak checks that qualified the current bucket are
  repeated for the new one.
- The bevel is adopted only if the soil left on the rim falls by 30 % or more
  and the bucket load falls by less than 10 % (user decision, 2026-12-13). If
  it does not, the study keeps the current bucket and says so.
- Result, 2026-12-14 (Narval job 12335535): a chamfer of the top front edge
  cut rim soil by 6.3 % and bucket load by 5.3 %. It is not adopted. A 50 mm
  wedge added in front raised bucket load by 59.6 % and rim soil by 12.4 %,
  because it digs a bigger cut. It fails the rule too. User decision,
  2026-12-14: the study keeps the blunt lip.

### R4. Learned model architecture

- Input: the soil surface as a 2D height image at the 20 mm measurement grid, as
  the change from the settled bed, without pooling. The dig parameters are a
  separate vector.
- Network: a convolutional encoder and decoder that predicts the image of height
  change over one cycle. The dig parameters condition the network as a vector,
  so the output stays differentiable with respect to them.
- Scalar outputs: estimated energy, three peak torques, soil removed in the
  bucket, and feasibility.
- The model does not see the target (user decision, 2026-12-13). The planner
  score computes the share of the cylinder holding soil from the predicted
  height image, so one model serves every hole size.
- Three members fitted on bootstrap samples, as now, for the uncertainty penalty.
- No smoothing of any map used for measurement. Light smoothing of the input
  image is allowed only if it lowers the held-out error.
- References it must beat on held-out trajectories: predicting no change, at
  every cycle index, and the current MLP refitted on the same data.
- It is used for planning only if it ranks verified shortlists better than
  chance on pilot episodes.

### R5. Data

- A new collection with the new bucket and depth range. Old transitions are not
  reused, because the physics differs.
- Part of the data comes from planner-driven episodes, so that the terrains the
  planners produce are covered. The first study used only a noisy heuristic and
  random actions.
- Cost to plan with: the first study took about 42 s of A100 time per
  transition (15,871 s for 384 transitions). With the larger bed of R7 and the
  shorter cycle of R9 the estimate was about 50 s. Measured on 2026-12-14
  (Narval job 12317451): 42.5 s per cycle per world at 4 worlds, 44 to 47 s at
  3, 6 and 8 worlds, 77 s with one world. Size: about 1,500 transitions (user
  decision, 2026-12-13).

### R6. Comparison

- Same budget rules, replanning scheme and refined re-execution as the first
  study. Newton CEM runs only on hole depths up to 0.15 m (see the resolved
  questions).
- The cycle budget is set per hole from the soil to remove (R8), not fixed at
  eight. The number of worlds is set from a benchmark on the new bed (R7).
- The heuristic is adapted to the new rule and bucket, then frozen before the
  study scenes run.

#### Freeze decisions, 2026-12-20

These decisions supersede the earlier centre and provisional budget decisions
where stated. `configs/earth_hole_v2/freeze.json` pins the values and gives a
one-line source for each. It is a decision record, not a configuration loader.

- Both deep heuristic runs, 12588938 and
  12826045, record in `summary.json` / `terrain` that the 0.4 m diameter,
  0.25 m deep hole's cone reaches the machine-side bed wall: wall x = -0.5 m,
  gap 0 m, machine-side runout 0.40 m. That runout is clipped by the wall; the
  unclipped maximum runout was 0.43 to 0.45 m. Only that hole moves 0.15 m away from
  the machine, from centre [0.1, 0.0] to [0.25, 0.0] m, increasing swing
  radius from 0.90 to 1.05 m. Its machine-side rim is then 0.55 m from the
  wall, so the expected margin is about 0.10 m. All other holes stay at
  [0.1, 0.0] m.
  `heuristic_deep.json` carries the override. The yaw span, end-radius
  search, floor sweep and terrain diagnostics already use the configured
  centre; no heuristic source change is needed. An initial-stroke planning
  check does not establish full-depth reach or wall clearance of the final
  cone. The orchestrator will submit a GPU deep episode at the new centre.
- `cylinder_fill_penalty_weight` is not frozen
  now. Its freeze entry is null; the config's 1.0 remains provisional. Set
  and freeze the weight in the pilot once the planners exist, as R1 says.
  At `energy_reference_j = 5000`, weight 1.0 values one percentage point of
  fill at 50 J, while the heuristic spent about 200 J per point on the
  0.10 m hole (12816196) and 1,150 J per point on the deepest hole
  (12826045). Thus 1.0 is too low to reward excavation at those observed
  costs. These are quasi-static energy estimates, not measured consumption.
- Study jobs use 8 worlds. Benchmark 12816194 measured about
  90 s per cycle per world from 2 to 8 worlds (individual medians 90 to
  96 s), and 17.5 GB at 8 worlds on an A100. This is the user's selection;
  the benchmark's automatic smallest-within-5% rule recommended 2. Heuristic
  episodes stay at one world. The study-world value is recorded for the
  future planner configs; the current scene and episode configs remain at 1.
- Each hole gets
  `max(20, 2 * ceil(upper soil mass from the R8 table / 5 kg))` cycles.
  The budget comes from the R8 upper mass estimate, not the cycle at which
  an observed episode passed. Shallow stays at 20; deep changes to 114.

  | Diameter (m) | Depth (m) | R8 upper mass (kg) | Maximum cycles |
  | --- | --- | --- | --- |
  | 0.3 | 0.05 | 10 | 20 |
  | 0.3 | 0.10 | 33 | 20 |
  | 0.3 | 0.15 | 74 | 30 |
  | 0.3 | 0.20 | 137 | 56 |
  | 0.3 | 0.25 | 227 | 92 |
  | 0.4 | 0.05 | 16 | 20 |
  | 0.4 | 0.25 | 281 | 114 |

- Bed 1.6 x 1.6 x 0.5 m at the
  existing `scene.json` bounds and floor; 30 mm grid / 10 mm particles;
  lip from 0.04 m below the bottom to 0.01 m under the original surface;
  blunt lip; 2% cylinder-fill rule. The load gate retains 1,200 Nm target,
  490 Nm fitted baseline, initial/minimum/maximum limits 0.70/0.20/1.40 L m,
  minimum update load 0.15 L m, growth 1.10 and forward margin 0.05 m.
  Early curl retains 1,200 Nm, 50 ms filtering, 10 mm exit spacing before
  build rejections and 1,500 Nm feedback to the gate. The same-cycle grow
  and retry rule decided above on 2026-12-20 is pinned unchanged. The
  heuristic retains its 75 mm bite guard, taper to 17 mm at 0.12 m ground
  depth, 0.08 m floor sweep, 0.05 m dilation and existing radial search
  constants. No controller, acceptance limit or heuristic constant changes.

Provenance for the comparison: heuristic pilot episodes informed the centre
(12394505, then 12588938 and 12826045), the floor sweep/dilation and bite
taper, the fitted 490 Nm baseline and empirical load limits, the 1,200 Nm
gate/early-curl decision (12474212/12474213), and grow-and-retry (12816200).
The 30 mm choice also used shallow heuristic episodes in numerical pilots
12614390 and 12624038. The R8 cone estimates use the first study's settled
heuristic sections; the new budgets apply the stated formula to those estimates.
Bed and blunt-lip decisions used separate floor and single-stroke pilots;
8 worlds comes from a throughput benchmark. The energy-per-fill observations
explain deferral of the penalty and do not set a frozen weight.

Those tuning runs are development evidence, not independent tests of the
frozen heuristic. Do not reuse their outcomes as held-out comparison results.
Later comparisons must use fresh runs with the freeze and must disclose that
these hole sizes were used in development: a fresh run alone does not make a
previously tuned hole size held out. No later planner comparison result has
been used to set this freeze. The new-centre GPU run is a geometry check,
not permission to retune from an eventual comparison result.

### R7. Soil bed (user decision, 2026-12-13)

- The bucket must never come near the rigid tray floor under the soil, and
  nothing but soil may limit its reach.
- One bed for every simulation: fixed depth, length and width. This replaces
  the earlier rule `max(1.5 h, 0.4 m)`.
- Depth: the user gave 0.45 or 0.5 m. The draft takes 0.5 m. With the deepest
  hole (0.25 m) and the deepest cut of R2 (ground up to 9 cm below the bottom),
  0.16 m of soil stays under the lowest ground the bucket can leave. The first
  study left about 0.13 m.
- User decision, 2026-12-14: the bed stays 0.5 m deep. Measured on Narval (job
  12317451) at the deepest cut, lowering the floor by 0.12 m changed the
  estimated energy by 1.4 % and the peak boom torque by 11.2 %. The floor
  effect on peak torque is a stated limit of the study.
- The floor is lowered, not the surface raised, so the soil surface and the
  machine stay at the first study's height.
- Length and width (the draft's proposal, frozen after the pilot): about 1.6 by
  1.6 m, against 1.2 by 1.8 m in the first study. The cone of the deepest,
  widest hole is up to 1.4 m across (R8), and the first study's hole centre is
  0.5 to 0.6 m from three of the bed's walls. The proposal leaves 0.1 m between
  that cone and a wall. No dump area is needed (R9).
- Cost (estimate): about 2.3 times the first study's soil volume, so about
  555,000 particles per world against 243,000. The world-count benchmark is
  rerun on the new bed. The first study's throughput stopped growing at 8
  worlds, so about 3 to 4 worlds are expected here.
- What one bed buys: worlds simulated together can hold different holes, and
  the learned model sees one image size, 80 by 80 cells at 20 mm.
- Check: one stroke at the deepest allowed cut, repeated with the floor lowered,
  as the first study did. There a floor 0.12 m lower changed the estimated
  energy by 0.2 % and the peak torques by at most 5 %.
- The bed is built as now: a jittered lattice of particles filling the box,
  with the jitter set by the scene seed, then settled under gravity. Only the
  size of the box changes.

### R8. Hole size range (user decision, 2026-12-13)

- Depth: 0.05 to 0.25 m. The machine stays as in the first study: boom 0.75 m,
  stick 0.55 m, a bucket 0.25 m wide that carries about 7 kg. The user first
  asked for 0.2 to 0.6 m and dropped it, because a 0.6 m hole needs about 1,300
  to 2,100 kg of soil removed and a cone 2.1 to 2.7 m across.
- Diameter: the user asked for a reasonable range. The draft takes 0.3 to
  0.4 m. A cylinder narrower than the 0.25 m bucket is cut by a single pass, and
  a wider one makes the deepest hole's cone too wide for the arm.
- Because the hole is a cone, the soil to remove grows with about the cube of
  the depth. With walls running out 1.5 to 2 times the depth, soil at
  1,600 kg/m3 and a full 7 kg bucket every cycle:

  | Diameter | Depth | Soil to remove | Top of the cone | Dig cycles, at least |
  | --- | --- | --- | --- | --- |
  | 0.3 m | 0.05 m | 9 to 10 kg | 0.45 to 0.5 m | 2 |
  | 0.3 m | 0.10 m (first study) | 26 to 33 kg | 0.6 to 0.7 m | 4 to 5 |
  | 0.3 m | 0.15 m | 55 to 74 kg | 0.75 to 0.9 m | 8 to 11 |
  | 0.3 m | 0.20 m | 98 to 137 kg | 0.9 to 1.1 m | 14 to 20 |
  | 0.3 m | 0.25 m | 158 to 227 kg | 1.05 to 1.3 m | 23 to 33 |
  | 0.4 m | 0.05 m | 14 to 16 kg | 0.55 to 0.6 m | 2 to 3 |
  | 0.4 m | 0.25 m | 203 to 281 kg | 1.15 to 1.4 m | 29 to 41 |

- The run-out of 1.5 to 2 times the depth is read from the first study's
  settled sections of a 0.1 m hole. One heuristic episode on the deepest hole
  measures it before the bed size and the cycle budgets are frozen.
- To check in that episode: with the hole centre 0.9 m from the swing axis, the
  cone of the deepest, widest hole reaches to 0.2 m from the swing axis on the
  machine's side, where the bed ends at 0.3 m. If the cone meets that wall, the
  hole moves outward as far as the arm allows or the largest hole shrinks.

### R9. Cycle without dumping (user decision, 2026-12-13)

- A cycle is approach, dig and lift. The swing, dump and return phases of the
  first study's cycle are dropped. The reference cycle in
  `configs/earth_hole/air.json` lasts 17.5 s with them and about 9 s without.
- When the bucket is parked clear of the ground, the soil it holds is taken out
  of the simulation. Soil that spills during the lift falls back and stays.
- Rule for "the soil it holds", as coded in
  `src/newton_demo/earth_hole/removal.py`: after a 1 s rest at the park pose,
  every particle more than 0.15 m above the settled surface. Only the bucket
  holds soil that high. The parked bucket's lowest corner is 0.22 m above the
  surface, and the first study's berms stayed under 0.07 m. This also takes
  soil heaped above the bucket's rim, which a box test in the bucket frame
  would leave behind.
- How, in Newton 1.8.0 (read from the installed package's source, not run): the
  MPM solver skips every particle whose `ParticleFlags.ACTIVE` bit is cleared.
  Such a particle carries no mass to the grid, opens no grid cells and is not
  moved. `SolverImplicitMPM` keeps its own copies of the flags
  (`_mpm_model.particle_flags` and `_mpm_model.material_particle_flags`), made
  from `model.particle_flags` on the host. Its public refresh,
  `notify_model_changed(MODEL_PROPERTIES)`, replaces those arrays, which a
  captured CUDA graph does not follow. So a small Warp kernel clears the bit in
  place in the model's array and in both copies. These two attributes are
  private to Newton and can change between versions.
- Arrays keep their size, so memory does not shrink. Compute per step falls a
  little as soil leaves.
- Run on a CPU, 2026-12-13, Newton 1.8.0 (`tests/test_earth_hole_removal.py`):
  three walled soil columns in three worlds. With the lower half of one column
  switched off, its upper half fell. With the upper half of another switched
  off, its lower half moved less than 1 mm in 0.2 s, as did the untouched third
  column. So the mechanism works without a captured graph.
- GPU check: `validate --check removal` with
  `configs/earth_hole/removal_check.json`
  (`scripts/narval/removal_check.sbatch`). Two worlds dig two strokes each.
  After every stroke the soil force on the resting bucket must equal the
  removed weight within 15 %, the force on the emptied bucket must be under
  2 % of it, the bed must not move more than 1 mm beyond its own drift, the
  removed particles must stay parked, and every cycle must stay feasible and
  valid through the captured graph.
- Run on Narval, 2026-12-13, job 12287179, one A100, commit `59bb67a`, the
  first study's resolution (243,000 particles per world): all eight checks
  passed through the captured graph
  (`results/earth_hole_v2/removal_check/removal_check.json`). The four strokes
  removed 6.03, 6.01, 6.56 and 6.46 kg. The soil force on the resting bucket
  differed from the removed weight by 0.03 to 0.16 %, and was 0 N after
  removal. The bed's 99.9th-percentile displacement in the 0.5 s after removal
  was 0.23 to 0.48 mm, against 0.42 to 0.64 mm in the 0.5 s before. Single
  particles still moved up to 0.10 m after removal, against up to 0.42 m
  before. Where those particles are was not checked. One 8.5 s cycle of two
  worlds took 68 s of wall time. The limits were written before the run.
- The momentum check of the first study leaves removed soil out of the gravity
  term (`simulate.soil_checks`, argument `removed_mass_kg`).
- Not built yet: the planners save and restore the soil state between
  candidate plans (`branching.py`). The three flag arrays and the parked
  positions must be saved and restored with it.
- Cost (estimate): half the simulated time per cycle and 2.3 times the
  particles (R7) give about 50 s of A100 time per dig cycle, against 42 s in
  the first study. Measured: 42.5 s at 4 worlds (see R4).

### R10. Gradient search on the simulator itself (explored 2026-12-13, deferred by the user)

Decision, 2026-12-13: no new differentiable controller or optimizer for now.
The study keeps three methods: the heuristic, Newton CEM and the learned model.
The findings below stay as a record.

The user asked whether Newton can be differentiated by automatic
differentiation, so that gradient descent on the simulator becomes a fourth
method next to the heuristic, Newton CEM and the learned model.

- Automatic differentiation of the current simulation is not available. Read
  from the installed source, Newton 1.8.0 and MuJoCo-Warp 3.17.0:
  - Implicit MPM: `rheology_solver_kernels.py`, `contact_solver_kernels.py`
    and `particle_surface_colliders.py` set `enable_backward` to false. The
    soil's stress comes from an iterative Gauss-Seidel solve on a sparse grid
    that is rebuilt every step. Warp's tape has no adjoint for that solve.
  - MuJoCo-Warp: `forward.py`, `smooth.py`, `solver.py`, `constraint.py`,
    `passive.py` and the collision modules all set `enable_backward` to false.
    Its README says differentiability is not yet available.
  - Turning the flags on would not be enough. The implicit solve needs a
    hand-written adjoint, which is a research project of its own.
- Option A, finite differences on Newton as it is. The action has four numbers
  per cycle. One central-difference gradient takes 9 worlds (8 perturbed, 1
  nominal), which is one batch on an A100. Same simulator, same checks and
  same cost accounting as Newton CEM, so the comparison at an equal number of
  simulated cycles is fair. Effort: days. Risk: the response may be too rough
  for a local gradient. The first study's numerics moved the missing volume by
  3.4 % of the required volume between settings, and particles are 13.3 mm
  apart, so steps under about 1 cm in depth probably measure particle
  discreteness, not slope. A horizon of H cycles needs 8 H + 1 worlds per
  gradient.
- Option B, a second, differentiable soil simulator. DDBot (IEEE T-RO 2026,
  arXiv 2510.17335) does this for digging with explicit MLS-MPM and Taichi's
  automatic differentiation, on a laboratory arm, and needs gradient clipping
  and a line search against exploding gradients. Here it would mean an
  explicit MPM written in Warp with a prescribed bucket path. Effort: weeks.
  Its soil would differ from Newton's implicit MPM, so every plan would still
  be verified in Newton, as the learned model's plans are. An explicit step is
  far shorter than the 5 ms coupling step used now, and a tape over one 8.5 s
  cycle at 243,000 particles does not fit in 40 GB without checkpointing
  (estimate). Both non-goals below would have to change.
- Draft recommendation: option A as the fourth method, after a pre-check. The
  pre-check sweeps each of the four action numbers alone around one stroke, 16
  values each, and looks at how smooth the objective is at the step size a
  finite difference would use. Four batches of 16 worlds. Option B is a
  separate study.

## Non-goals

- No change to the soil model, the MPM numerics or the machine's joints. The
  controller changes only as the user decided on 2026-12-15 (flow-controlled
  valves and stretching phase times, this study only).
- No differentiation through Newton.
- No held-out soils or hole shapes, and no hardware.
- The first study is not re-scored under the new rule as a headline result.

## Inputs and outputs

New configs, results directory and report, separate from `configs/earth_hole/`
and `results/earth_hole/`. The existing results stay read-only.

## Edge cases

- A deeper cut that exceeds a torque limit or the tracking limit is infeasible
  and is counted, not hidden.
- Loose soil that slides back into the cylinder after the last cycle fails the
  pass rule, because the rule is measured after the bed settles.

## Compatibility constraints

The first study's commands and tests keep working. Shared code is changed only
where both studies need the same behavior.

## Testing and validation

- Contact checks for the new bucket surface.
- A table of single strokes, blunt against bevelled lip.
- The learned model's held-out checks listed in R4.
- Numerical sensitivity of every quantity the new rule uses for pass or fail.

## Rollout plan

Batches in this order, each with its own acceptance:

1. Bevelled lip: single-stroke pilot and contact checks.
2. Task rule, bed depth and depth range in the metrics, the scene, the search box and the heuristic;
   one heuristic episode.
3. Data collection.
4. Convolutional model, checked against the MLP and against no change.
5. Pilot episodes on one scene with the three planners.
6. Frozen study and report.

## Open questions

None. The last one was answered on 2026-12-13.

Resolved on 2026-12-13, first round: no disposal rule; the hole may be wider
and deeper than the cylinder; cylinder tolerance 2 % of its volume with a
graded penalty in the planner score; hole depth 0.05 to 0.25 m with the first
study's machine; one fixed bed for every simulation; no dumping, the bucket's
soil is taken out of the simulation; no gradient method on the simulator for
now (R10).

Resolved on 2026-12-13, second round (the user accepted the draft's
recommendations):

- Holes and planning budget. All three methods are compared on hole depths
  0.05, 0.10 and 0.15 m (2 to 11 cycles by R8). Depths 0.20 and 0.25 m run
  with the heuristic and the learned model only, because one Newton CEM
  episode there costs 12 to 22 GPU hours (see the concerns).
- Data. About 1,500 transitions, roughly 21 A100 hours at 50 s each, on
  Narval. The first study had 384, and its learning curve had not flattened.
- Energy. Compared across all episodes as energy per kg of soil removed, with
  success reported next to it. The first study compared cost only among
  successes and had none.
- One learned model for every hole size. It does not take the target as an
  input. It predicts the height image from the terrain and the action, and the
  planner score computes the share of the cylinder holding soil from that
  image. This replaces the scalar output "change in the share of the cylinder
  holding soil" of R4.
- Bevelled lip (R3). It is adopted if, in the single-stroke pilot, the soil
  left on the rim falls by 30 % or more and the bucket load falls by less than
  10 %, both against the blunt lip on the same strokes. Reason for 30 %: rim
  soil averaged about 5 kg per stroke in the first study, and its numerics
  moved the raised-ground figure by about 1.1 kg between valid settings, so a
  smaller change could be numerical. Otherwise the study keeps the blunt
  bucket and says so.
- Bed 0.5 m deep and 1.6 by 1.6 m, cylinder diameter 0.3 to 0.4 m. These were
  listed for confirmation with the recommendations. The user's agreement is
  read as covering them, and the bed's length and width are still frozen only
  after the pilot (R7).

## Concerns recorded while drafting

- Changing the rule after seeing results is only sound because this is a new,
  separately labelled study.
- Without a disposal rule and without an over-excavation penalty, the heuristic
  may win outright. In the first study it already left only 8 to 11 % of the
  cylinder's volume in place. That would be a valid result, and it would leave
  little for the planners to show.
- Cost of the deepest hole. A Newton CEM episode took 3.7 h for 8 cycles in the
  first study. With about 1.2 times the compute per cycle (R9) and 23 to 41
  cycles (R8), the same planning budget gives roughly 12 to 22 GPU hours for
  one episode. With dumping simulated on a 1.6 by 2.8 m bed it would have been
  40 to 75. Ways to cut it further: fewer candidate plans per decision,
  replanning every few cycles, or a shallower deepest hole.
- Found while writing the R9 check, 2026-12-13: `Episode.settle` resets the
  controller's clock and keeps the last cycle's reference. Called after a
  cycle, as the first study's final settle of 1.0 s is
  (`simulate.simulate_heuristic`, `planning.finish`), it replays the first
  second of that cycle's approach. In an air run on a CPU the lip moved from
  the park pose (radius 0.62 m, height 0.72 m) to radius 0.805 m, height
  0.636 m. The bucket's lowest corner stayed at 0.53 m, above the 0.26 m bed,
  so it did not touch soil. The first study's wording "with the machine
  parked" is therefore not exact. The code is left as it is, so the first
  study still reproduces. The second design rests with a hold reference
  (`removal.rest`).
- Removing the bucket's soil relies on two private Newton attributes (R9).
  The GPU check passed on Newton 1.8.0. A Newton upgrade can break it, and the
  check must be rerun after one. The fallback is to keep the dump motion and
  the larger bed.
- The bevelled lip is a hypothesis. Part of the soil on the rim is soil the
  bucket pushes without carrying, which a sharper lip may not change.
