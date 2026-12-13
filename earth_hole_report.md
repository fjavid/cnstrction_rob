# Hole excavation study

A four-joint machine digs a round hole 0.3 m across and 0.1 m deep in a bed of
Newton implicit-MPM soil, carries the soil to a spoil zone and dumps it, cycle
after cycle, on the same particles. Three planners run under one set of rules: a
terrain-reading heuristic, direct Newton CEM over two-cycle plans, and a learned
cycle model searched by gradient. The two planners also run as receding-horizon
controllers (plan two cycles, execute one, replan from the actual state).

No method finished the hole within every tolerance in any episode. The binding
limit is soil outside the spoil zone: every eight-cycle episode leaves 5.6 to
10.7 kg there against a limit of 1.13 kg (10 % of the required mass). Part of it
is soil from the hole that the bucket drags toward the machine and leaves in a
berm inside the allowed ring; the rest is pushed onto other ground. Bottom
coverage (0.20 to 0.77 against 0.9) also fails in every episode.

On the scene 42 pilot episodes the final geometry and disposal score (missing
plus over-excavated volume over the required volume, plus soil outside the spoil
zone over the required mass; lower is better) was 0.831 for CEM-MPC, 0.898 for
surrogate MPC and 0.942 for the heuristic. Surrogate MPC stopped making progress
after its second cycle and ended with 39.7 % of the required volume still in
place.

The frozen study repeats this on three further scenes (seeds 7, 8 and 9), nine
episodes in all, each re-executed at a finer numerical setting. No episode met
the task. CEM-MPC had the lowest score on every scene, at both settings: 0.79
to 0.82, against 0.93 to 0.98 for the heuristic and 0.93 to 0.97 for
surrogate MPC. Paired by scene, CEM-MPC left 0.94 kg less soil outside the
spoil zone than the heuristic, but 6.9 percentage points more of the required
volume in place. Surrogate MPC stalled again on all three scenes. At the
finer setting every score fell by 0.12 to 0.23. In total 87 % of that fall
came from less soil counted outside the spoil zone (0.65 to 2.76 kg less). The heuristic and surrogate MPC
swapped places on two of the three scenes.

The learned model predicts the next soil map better than "nothing moves" on
held-out trajectories (2.0 mm against 3.3 mm mean error per 60 mm cell). That
advantage is gone from the fifth cycle of an episode on, which is where the
receding-horizon episodes spend most of their decisions. Its ensemble spread is
close to its error for the change in remaining volume and about 1.6 times too
small for the soil map.

Energy is a quasi-static estimate from an assumed hydraulic model, not measured
consumption. Gradients come from the learned model only; nothing differentiates
through Newton MPM. The machine and soil are assumed miniature values, not a
calibrated excavator or soil, and nothing was compared with hardware. Measured
records, commands and decisions are in [PROGRESS.md](PROGRESS.md); the model and
its equations are in [the physics document](docs/earth_hole_physics.md).

## Task and success rule

The target (`target.py`, `configs/earth_hole/target.json`) has three regions:

- C, the required removal: the column above a round bottom 0.3 m across, centred
  at (0.1, 0), down to 0.1 m below the settled surface. 0.00709 m3, 11.34 kg.
- A, the allowed removal: C grown by 0.03 m at the bottom and 0.2 m at the
  surface. Any wall slope inside A is allowed.
- The spoil zone, a 0.7 m circle centred at (0.1, 0.85).

An episode succeeds only if every cycle is numerically valid and feasible, the
bed settles (99th-percentile particle speed below 0.02 m/s after a 1 s dwell) and
the final state passes every hole and disposal limit. The limits were declared
in Batch 1 and never changed: missing and over-excavated volume 10 % of the
required volume each, soil outside the spoil zone 10 % of the required mass,
bottom coverage 0.9, bottom height 15 mm, compaction 5 %. Soil from C that ends
in the ring of A outside the bottom footprint counts as outside the spoil zone.

Metrics come from particles on a 20 mm evaluation grid that is independent of
the MPM grid. The missing volume is the larger of the supported-surface reading
and the occupied fraction of resting particles in C, so loose soil left in the
hole counts as missing. `validate --check target` passes 10 of 10 checks on
synthetic particle scenes with known answers.

## Model

The machine is the preserved planar boom, stick and bucket (0.75 and 0.55 m;
35, 18 and 8 kg) on a swing joint carrying a 150 kg upper structure, with a fixed
chassis. A dig action is four numbers (swing angle, end radius of the level run,
run length and lip height) turned into a cycle of clamped B-spline phases:
approach, level run, curl, swing, dump and return. PD control with gravity
compensation drives the joints, clipped by the torque limit and by what the
shared pump can deliver.

The soil is cohesionless and rigid-plastic, with a Drucker-Prager-type cone
slope of 0.68. The coupling is the preserved explicit partitioned scheme with a
5 ms interval. The working numerics are a 40 mm MPM grid, 27 particles per cell
and 50 MPM iterations, with CUDA graphs on.

Batch 2 found that box colliders let soil cross closed bucket walls and the tray
floor, because the installed solver joins a body's boxes into one mesh whose
inside faces have no defined sign. Every body now collides with the soil as one
watertight surface built from the same boxes. That stopped the crossings in all
48 repaired runs, with carried load and estimated energy within 0.2 % of the box
version.

## Numerical sensitivity

One frozen stroke was rerun with one numerical factor changed per case (Batch 6,
`results/earth_hole/numerics/`). CUDA graphs change nothing (bit-identical).

| Quantity | Largest change between settings | Target | Resolved |
| --- | --- | --- | --- |
| Estimated energy | 1.3 % | 10 % | yes |
| Missing volume | 3.4 % of required | 5 % | yes |
| Over-excavation | 2.6 % of required | 5 % | yes |
| Peak stick and bucket torque | 14.4 % | 10 % | no |
| Raised ground | 10 % of required (refined), 21 % (64 per cell) | 5 % | no |
| Spoil pile volume | 11 % | 5 % | no |
| Mean bottom-surface difference | 13.1 to 14.5 mm between samplings; 23 and 25 mm refined and third | 15 mm | only at the resampling floor |

The 64-particles-per-cell case failed the wall-passage limit and carried 22 %
more soil at peak. Re-measuring the nominal case on a 10 mm evaluation grid moved
the missing volume by 9.7 % of the required volume, as much as the tolerance
itself, so a pass or fail near the missing-volume limit is not resolved. Paired
differences between methods on the same grid are less affected. The settings do
not agree on the per-cell bottom surface, and nothing here shows convergence.
Differences between methods smaller than these sensitivities are not claimed.

## Heuristic baseline

The heuristic (`heuristic.py`) reads the measured terrain and digs the far end of
the hole first, with level runs of 0.06 to 0.26 m and the lip at most 7.5 cm below
the mean surface of the run. It was frozen after four pilot episodes (Batch 5) and not
changed afterwards.

| Episode (8 cycles) | Missing | Over-excavated | Outside spoil zone | Bottom coverage | Estimated energy |
| --- | --- | --- | --- | --- | --- |
| frozen heuristic, scene of Batch 5 | 8.8 % | 20.5 % | 8.30 kg | 0.77 | 36.5 kJ |
| same heuristic, off-axis ellipse | 8.9 % | 23.6 % | 7.31 kg | 0.75 | 36.4 kJ |
| same heuristic, scene 42, MPC loop | 7.9 % | 19.5 % | 7.58 kg | 0.68 | 36.5 kJ |

It meets the missing-volume limit and fails over-excavation, disposal, raised
protected ground and coverage. Once C is nearly empty it keeps cutting cells
still above the bottom tolerance and lowers ground outside A. Single-stroke
pilots show the mechanism behind the disposal failure: every stroke leaves 3.7 to
6.8 kg of C's soil in the ring, pushed ahead of the 25 mm bucket plate.

## Saving, restoring and branching an episode

`branching.save` clones every array the episode owns, including the MPM solver's
warm starts and per-particle history; `load` restores it, and the next cycle is
bit-identical with and without CUDA graphs. `branch` copies world 0's execution
state into the other worlds through an explicit list of arrays and the solver's
own warm-start reset. `validate --check continuation` passes all seven checks.

Branched worlds agree with world 0 after one cycle within 0.1 % in energy, 5.3 %
in peak stick torque and 0.6 % of the required volume in missing and
over-excavated volume. Two worlds given the same inputs still drift apart at the
particle level: after three cycles an unbranched copy differed by 5.1 % of the
required volume in missing volume. Every planner therefore re-executes its choice
in world 0 from the restored state, and differences between candidates evaluated
in different worlds count only above about 1 % of the required volume per cycle.

## GPU throughput

On the A100 40 GB, one scoop's stepping loop at 243,000 particles per world
(`results/earth_hole/benchmark/`, three fresh processes per count):

| Worlds | World-seconds per wall second | GPU pool (GB) |
| --- | --- | --- |
| 1 | 0.179 | 0.63 |
| 4 | 0.366 | 1.84 |
| 8 | 0.498 | 3.58 |
| 16 | 0.485 | 7.05 |
| 32 | 0.505 | 13.99 |

Throughput rises 2.8 times from 1 to 8 worlds and is flat from 8 to 32. More
worlds buy more candidates per batch, not more simulation per second. A 19 s
cycle costs about 255 s of wall time at the 6 worlds the planners use. No
profiler was run and no FLOPS figure is claimed.

## Open-loop two-cycle plans

From one saved bed, each method chooses two cycles; the choice is then executed in
world 0 and scored by the planning merit (the score above plus 0.05 times the
estimated energy over 5 kJ per cycle).

| Scene | Heuristic | Newton CEM, 18 plans | Learned model, gradient | Learned model, CEM |
| --- | --- | --- | --- | --- |
| 42 | 0.990 | 1.028 | 0.851 | 0.840 |
| 1 | 0.978 | 1.013 | 0.848 | 0.851 |

The learned-model columns are verified merits: the best three plans of each
search ran in Newton, and only a plan that completed every cycle could be
selected. Direct CEM with 18 Newton plans did not beat the heuristic; its best
plan was a random sample of its first generation on both scenes.

The model plans win by digging less. They use nearly the shortest run, remove 58
to 64 % of the required volume in two cycles against the heuristic's 77 to 78 %,
over-excavate nothing and leave 2.1 to 2.7 kg less soil outside the spoil zone.
The model's order of its own shortlist does not match the verified order: on
scene 42 the plan with the best predicted merit (0.888) verified worst in its
shortlist (0.929, and 0.944 on scene 1). Gradient search reached lower predicted
merit than CEM on the same model without a better verified result, which is what
an optimizer exploiting model error looks like.

## Learned cycle model

The model (`surrogate.py`) is three MLPs fitted on bootstrap samples of Newton
transitions. A transition is one world and one cycle of an evolving episode: the
soil mass map before the cycle (pooled to 60 mm cells), the action, the map after
and eight labels (estimated energy, three peak torques, spoil gain and the
changes in remaining, over-excavated and misplaced material). Collection
branched one settled bed to 16 worlds per scene and let each world dig the full
eight-cycle budget, half with a noisy heuristic and half with random actions, on
scenes 101 to 103 (15,871 s of GPU time, 384 transitions, 356 usable). Splits
hold out whole trajectories.

| Held-out test quantity | Model | Baseline |
| --- | --- | --- |
| Map change, mean error per cell | 2.0 mm | 3.3 mm (no change) |
| Same, cells where soil moved more than 5 mm | 8.2 mm | |
| Remaining-volume change | 0.25 of baseline error | training mean |
| Over-excavation change | 0.59 of baseline error | training mean |
| Mass balance per cycle | 0.05 kg | |
| Autograd against central differences | 6e-11 relative | |

`validate --check surrogate` refits the model on subsets and passes its four
checks (`results/earth_hole/surrogate/pilot/checks.json`, `surrogate_checks.png`):

- By cycle index, the model's error is 1.8 mm against 7.5 mm for no change at
  cycle 0, and level with no change from cycle 4 on (1.4 to 1.8 mm against 1.3 to
  2.0 mm). Late cycles move less soil, so "nothing moves" is already a good guess
  there, and the model adds nothing to it.
- The validation error falls from 3.0 to 2.4 to 2.1 mm with 25, 50 and 100 % of
  the training trajectories. More data would likely help.
- A model refitted without one bed scores 2.04 to 2.71 mm on that bed's test
  rows. A control refitted on as many rows drawn from every bed scores 2.48 to
  2.54 mm, so a never-seen bed costs -0.44 to +0.17 mm against the same amount
  of data. With one refit per model and 13 to 24 test rows per bed that is
  within noise: the check neither shows nor excludes a bed effect. The beds
  differ only in scene seed, so this tests a new particle layout, not a new soil
  or shape.
- Spread against error, with the spread scaled so that a calibrated ensemble
  reads 1: the remaining-volume change reads 1.03 on validation and 1.17 on test
  rows, close to calibrated; map cells whose predicted change exceeds 5 mm read
  1.61 and 1.56, so there the spread is too small.

Every executed transition was feasible, so the feasibility output never saw a
negative example and its false-feasible rate cannot be measured. Rolled on its
own predictions, the map error passes the one-cycle no-change error after 2 to 3
cycles.

## Receding-horizon episodes: pilots on scene 42

Each decision plans two cycles from world 0's actual state (one at the last
decision), executes the first in world 0 and replans. Physics is paused during
planning, and the planning time is reported as decision latency. All methods use
6 worlds, the same action box, stroke template, controller and 8-cycle budget.

| Method | Missing | Over-excavated | Outside spoil zone | Bottom coverage | Score | Newton world-cycles | End to end |
| --- | --- | --- | --- | --- | --- | --- | --- |
| heuristic | 7.9 % | 19.5 % | 7.58 kg | 0.68 | 0.942 | 48 | 2,097 s |
| surrogate MPC | 39.7 % | 1.0 % | 5.57 kg | 0.23 | 0.898 | 138 | 6,028 s |
| CEM-MPC | 16.8 % | 4.2 % | 7.03 kg | 0.63 | 0.831 | 318 | 13,845 s |

Remaining required volume after each cycle (% of required):

| Method | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| heuristic | 43.0 | 22.7 | 12.5 | 10.9 | 10.6 | 11.4 | 9.7 | 7.9 |
| surrogate MPC | 44.9 | 40.5 | 48.9 | 42.3 | 40.9 | 41.6 | 46.7 | 39.7 |
| CEM-MPC | 77.2 | 49.8 | 31.4 | 27.1 | 26.4 | 26.3 | 18.1 | 16.8 |

- Every executed cycle of every method was feasible; every episode stopped at the
  cycle budget and none passed.
- Surrogate MPC chose short strokes throughout (run 0.06 to 0.08 m, against 0.16
  to 0.26 m for the heuristic), and from its second decision on also shallow ones
  (lip 0.236 to 0.244 m against 0.195 m). They push soil from C into the ring
  (4.8 kg) and lift little out (3.4 kg reached the spoil zone in 8 cycles).
- CEM-MPC uses the same merit, horizon and budget and kept removing soil, so the
  stall is not only a property of the merit and the two-cycle horizon. The model's
  lack of skill in late cycles is a likely cause; I have not isolated it.
- Replanning moved at least one action parameter by more than 5 % of its search
  range at every comparable decision (7 of 7 for both MPC methods). For CEM-MPC
  the median change from the previous decision's second planned cycle was 0.032
  rad of swing, 0.023 m of end radius, 0.039 m of run and 0.021 m of lip height
  (8, 8, 20 and 30 % of their ranges).
- Across the 8 surrogate MPC decisions the gradient search's best predicted plan
  never verified best in its shortlist of three (a random order gives 2.8 of 8);
  its third-ranked plan verified best every time. Gradient picks verified 0.056,
  0.042 and -0.011 worse than predicted for ranks 1 to 3; same-model CEM picks
  0.006, 0.002 and 0.005, with no pattern. The plans the gradient rates best are
  the ones that exploit model error most. Execution takes the best verified plan,
  so this costs shortlist quality, not the choice among the three.
- Decision latency: 521 to 529 s for surrogate MPC (3 s of model search, the rest
  verifying 6 plans in Newton) and 1,553 to 1,588 s for CEM-MPC.
- Surrogate MPC took 7,817 s less than CEM-MPC, so the 15,871 s dataset is repaid
  in time after about two episodes. It also left a worse final state on this scene,
  so that is not a like-for-like saving.

The final terrain figures (`results/earth_hole/mpc/pilot_42/<method>/final_terrain.png`)
show the disposal failure directly: a berm on the machine side of
the hole whose crest reaches 0.32 m elevation, about 6.5 cm above the original
surface at 0.254 m, inside the allowed ring, made of soil the bucket dragged toward the
machine.

## Frozen study

`configs/earth_hole/study.json` was frozen before any study scene ran and was not
changed after the pilots. The specification's matrix (3 soils x 3 shapes x 2
settings x 5 scenes) would take several hundred GPU hours at the measured costs.
It is reduced to one family: the round hole, the medium soil and the nominal
numerics, on scene seeds 7, 8 and 9, with the three episode methods in shuffled
order per scene. Every finished episode is re-executed open loop at the refined
setting (30 mm grid, 10 mm particles, 2.5 ms coupling, 100 iterations) in one
world.

The study started at 11:38 on 2026-12-11 on the workstation's A100. Five
episodes finished there before the queue was stopped for low host memory. The
other four, the nine refined re-executions and the recordings ran on four A100s
of the Narval cluster, from 00:36 to 06:26 UTC on 2026-12-12. The environment there
has the same package versions apart from open3d, which no hole code uses.

Score is (missing + over-excavated volume)/required volume + soil outside the
spoil zone/required mass; lower is better. Results:
`results/earth_hole/study/study_report.json`.

| Scene | Method | Missing | Outside spoil (kg) | Score | Refined score | Episode time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | Heuristic | 7.8 % | 7.76 | 0.978 | 0.760 | 2,070 |
| 7 | Surrogate MPC | 36.0 % | 6.27 | 0.927 | 0.810 | 5,929 |
| 7 | CEM-MPC | 15.9 % | 6.66 | 0.790 | 0.573 | 13,670 |
| 8 | Heuristic | 10.9 % | 7.34 | 0.932 | 0.735 | 1,960 |
| 8 | Surrogate MPC | 21.8 % | 8.07 | 0.970 | 0.841 | 5,853 |
| 8 | CEM-MPC | 16.8 % | 6.68 | 0.820 | 0.608 | 13,288 |
| 9 | Heuristic | 8.8 % | 7.79 | 0.971 | 0.742 | 2,041 |
| 9 | Surrogate MPC | 41.5 % | 5.71 | 0.941 | 0.811 | 5,874 |
| 9 | CEM-MPC | 15.4 % | 6.73 | 0.787 | 0.622 | 13,582 |

Scenes 7 and 8 except scene 8's CEM-MPC ran on the workstation, the rest on
Narval. The report keeps their timings apart.

- Success: 0 of 3 for every method (Wilson 95 % interval 0 to 0.56), at
  both settings. Every episode used its 8 cycles.
  - Soil outside the spoil zone and bottom coverage fail in all nine.
  - The heuristic meets the 10 % missing-volume limit on scenes 7 and 9, but
    over-excavates on all three scenes.
- Paired with the heuristic by scene (bootstrap 95 %; three scenes give only
  ten distinct resamples, so the intervals are rough):
  - CEM-MPC leaves 6.9 points more volume (5.9 to 8.1) and 0.94 kg less soil
    outside (-1.09 to -0.66);
  - surrogate MPC leaves 23.9 points more volume (10.9 to 32.7) and 0.95 kg
    less outside (-2.08 to +0.73).
- Surrogate MPC stalls as in the pilot. Its remaining volume rises from 0.40
  to 0.45 after cycle 1 or 2 to 0.55 to 0.62 by cycle 6 or 7, with
  dips of 0.07 to 0.08 on the way. It falls to 0.22 to 0.42 only at the end:
  in the last cycle on scenes 7 and 9, in the last two on scene 8
  (`study_progress.png`).
  - Its model picked the verified best of a shortlist 5 times in 24 (gradient)
    and 3 times in 24 (model CEM), where chance gives 8.5 and 8.0.
  - Its predicted merit was optimistic by 0.039 and 0.028 on average.
- Every one of the 21 compared decisions of each MPC method moved some
  parameter by more than 5 % of its range from the previous plan, so
  replanning did change the plan.
- Estimated pump energy is 35.5 to 36.6 kJ per episode, lowest for CEM-MPC.
  Energy and wall time are compared only over successful episodes, so there is
  no paired cost difference. Decision latency is about 0.3 s for the heuristic,
  510 s for surrogate MPC and 1,500 s for CEM-MPC (medians per machine in the
  report).
- Refined setting: every score falls, by 0.12 to 0.23, and 0.65 to 2.76 kg
  less soil is counted outside the spoil zone. That accounts for 87 % of the
  fall in total, but only 43 to 56 % for surrogate MPC on scenes 7 and 9,
  where less volume is also missing. CEM-MPC stays first on all three
  scenes. The heuristic and surrogate MPC, close in score, swap on scenes 7 and
  9. Neither setting is a converged reference: at 10 mm particles the
  measurement's grid uncertainty is as large as the tolerance (Batch 6).

The settled sections (`results/earth_hole/study/study_sections.png`) show where
the disposal limit is lost. Every hole has a berm 4.5 to 6.7 cm high on the
machine side, inside the allowed edge, made of soil the bucket drags back as it
leaves the cut.

Provenance. Source files changed during the study, for reporting, provenance
and the cluster workers. The report lists the changed files for each episode.
The Narval jobs ran the Python source of commit 4a8f12d. The recording re-executions there replayed
the saved actions of the scene 42 pilots (run before the study) and of the
scene 7 episodes (run on the workstation). All six ended with the same soil
masses and the same missing and over-excavated volumes to the last bits of a
float64 sum (at most 2.2e-19 m^3). So the physics and the measurement of a given action sequence
did not change with the edits or the machine. The planners were not re-run:
that the planner edits (`mpc.py`, `planning.py`, `surrogate.py`: a shared hash
helper and the ensemble hash in `mpc.json`) leave the chosen actions unchanged
rests on reading the diff.

## Hypotheses

The specification lists three hypotheses.

1. Surrogate gradients reach a specified success rate with less total computation
   than direct CEM. Not supported. No method reached success, so the success
   rate is zero for all. On the open-loop two-cycle merit the learned model
   beat Newton CEM at about one third of the online cost. In closed loop it
   stalled and had a higher (worse) final score than CEM-MPC on all four
   scenes it ran on (42, 7, 8 and 9).
2. Replanning improves completion under material mismatch. Not tested: every
   planner used the true material, and no mismatch arm ran.
3. Numerical screening and uncertainty margins reduce false-feasible trajectories
   at a finer reference. Not testable as run: no executed transition was
   infeasible, so the false-feasible rate is unmeasured. The uncertainty weight
   was fixed before training. At the finer reference all nine study
   episodes stay feasible: no false-feasible episode, and no arm without
   screening to compare against.

## Related work

The specification's survey (section 2) named five close works. Against them:

- Terenzi and Hutter (IEEE T-FR 2024) plan excavation of user-defined geometry
  with repeated digging and disposal on a real machine. This study adds nothing to
  task definition or yaw; its contribution would have to come from the planning
  comparison.
- DDBot (IEEE T-RO 2026) differentiates through MPM to dig target shapes in
  unknown granular materials, with robot experiments. Here gradients run through a
  learned model instead, and the results show the cost of that choice: from the
  fifth cycle on the model predicts no better than "nothing moves", and that is
  where the receding-horizon planner makes most of its decisions.
- Xue et al. (CoRL 2023) learn granular field dynamics and optimize trajectories
  by gradient. The model here is of the same kind and smaller; its learning curve
  had not flattened at 254 training transitions.
- Yang et al. (RA-L 2021) optimize excavation splines with timing and constraints.
  Phase timing was not made a decision variable here (Batch 10 step 4 not done).
- The IJRR 2026 work on differentiable skill optimisation for long-horizon granular
  transport has multi-cycle regional objectives and real-robot validation. This
  study has neither a full-hole success nor hardware.

As it stands this is simulation evidence with a negative main result: under these
tolerances neither the heuristic, direct Newton CEM-MPC nor the learned-model MPC
finishes the hole, on any of four scenes. Direct Newton CEM-MPC has the lowest
final score on all four, though it leaves more volume in place than the
heuristic, at about seven times the heuristic's run time, and the
learned model's open-loop advantage did not survive closed-loop use. A stronger claim would need a stroke or bucket design that can
meet the disposal limit, labelled and recollected as a separate physical design,
before comparing planners again.

## Figures and recordings

- Measurement: `results/earth_hole/target_validation/{scenarios,measurement_error}.png`.
- Contact diagnosis and repair: `results/earth_hole/numerics/contact/report/*.png`.
- Soil presets: `results/earth_hole/soils/soils.png`.
- Numerical sweep: `results/earth_hole/numerics/numerics.png`.
- Heuristic episodes and strokes: `results/earth_hole/pilot/{episodes,strokes,pilots}.png`.
- Continuation: `results/earth_hole/continuation/continuation.png`.
- Throughput: `results/earth_hole/benchmark/throughput.png`.
- Learned model: `results/earth_hole/surrogate/pilot/{surrogate,surrogate_checks}.png`.
- Pilot episodes: `results/earth_hole/mpc/pilot_42/*/final_terrain.png`.
- Study: `results/earth_hole/study/{study,study_progress,study_prediction,study_sections}.png`
  and `results/earth_hole/study/round_medium/scene_{7,8,9}/*/final_terrain.png`.
- Recordings: `results/earth_hole/air/*/recording/newton_machine.mp4` (machine in
  air) and `results/earth_hole/pilot/nominal_40mm/scoop/recording/newton_machine.mp4`
  (one cycle in soil).
- Whole episodes, every cycle in order, from saved particle snapshots (the
  first six re-executed for that, the last saved by the episode itself):
  - the three scene 42 pilots:
    `results/earth_hole/mpc/pilot_42/{heuristic_episode,surrogate_mpc,cem_mpc}_recorded/video/episode.mp4`;
  - the three episodes of the first study scene:
    `results/earth_hole/study/round_medium/scene_7/{heuristic_episode,surrogate_mpc,cem_mpc}_recorded/video/episode.mp4`;
  - the frozen heuristic episode: `results/earth_hole/pilot/heuristic_fourth/video/episode.mp4`.

  The episodes were chosen by rule before the study results were known: the
  pilot scene and the first study scene, every method. All seven are failures,
  as every episode is. They share one fixed camera and frame rate, and show the
  reference and actual lip paths and the target, allowed-top and spoil-zone
  outlines.

## Reproduction

Every command is in [RUNBOOK.md](RUNBOOK.md) under "Hole excavation study", in
batch order. Run one GPU physics process at a time. CPU tests are selected by name:

```bash
.venv/bin/python -m pytest -q tests/test_earth_hole_*.py -k "not gpu"
```
