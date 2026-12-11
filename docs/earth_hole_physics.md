# Hole excavation model

This study lives in `src/newton_demo/earth_hole/`. Its specification is
`SPECS/newton_earth_hole_plan.md` and its batch plan `TASKS/newton_earth_hole.md`.
The pendulum, UR10, cable, bucket-only and three-joint excavation tasks are separate
and unchanged. Every number below comes from a saved run named in `PROGRESS.md`.

## What is simulated

A four-joint machine (swing, boom, stick, bucket) digs a round hole 0.3 m across and
0.1 m deep in a 0.26 m soil bed, carries the soil to a spoil zone and dumps it, cycle
after cycle, on the same particles. Newton's GPU MuJoCo solver integrates the rigid
machine. Newton's implicit MPM solver integrates the soil. Several independent worlds
share one process, one per candidate plan or episode.

The machine and soil parameters are assumed miniature values. They are not measured
from a real excavator or a real soil, and nothing here has been compared with
hardware.

## Scene and target

World Z is up. The tray is a closed box (floor slab and four walls, 0.1 m thick) over
x -0.5 to 0.7 m and y -0.5 to 1.3 m, filled to 0.26 m. The bed settles for 0.6 s under
the parked machine; the settled surface is at about 0.255 m.

The target has three regions (`target.py`):

- C, the required removal: the vertical column above the round bottom footprint (0.3 m
  across, centred at (0.1, 0)), from the bottom elevation 0.1 m below the settled
  surface up.
- A, the allowed removal: the bottom footprint grown by 0.03 m at the bottom and by
  0.2 m at the original surface, extended 0.02 m below the bottom. Any wall slope
  inside that envelope is allowed.
- The spoil zone: a 0.7 m circle centred at (0.1, 0.85).

The required volume is 0.00709 m3, 11.34 kg at the bulk density of 1600 kg/m3.

## Machine and controller

A swing joint about world +Z at (-0.8, 0) carries a 150 kg upper structure and the
preserved planar arm: boom 0.75 m and 35 kg, stick 0.55 m and 18 kg, a box bucket
0.24 x 0.25 x 0.22 m with 25 mm walls and 8 kg. The chassis is fixed. Task coordinates
are the lip's radius from the swing axis, its height, the bucket pitch and the swing
angle (`machine.py`).

A cycle is a list of phases, each a clamped B-spline in task coordinates with a
quintic time map (`motion.py`). `motion.build` rejects a reference that breaks reach,
cylinder stroke, joint or cylinder speed, joint acceleration, tool speed or
acceleration, pitch rate or floor clearance before it runs.

The controller is PD plus gravity compensation on its own clock (`control_dt_s`),
clipped by the joint torque limit and by what the hydraulics can deliver. Newton's
implicit joint drives are off. Joint states are never overwritten during a rollout.

A dig action (`dig.py`) is four numbers in the arm plane of one swing angle: yaw, the
radius where the level run ends, the run length and the lip height on the run. The
stroke keeps the heel on the track the lip has cut, so the plate does not bear on
uncut soil, and then lifts the lip on a circle about the heel.

## Hydraulic energy is estimated

The three cylinders and the swing motor are quasi-static models that share one pump
(`actuation.py`): supply pressure is the highest moving inlet pressure plus a valve
margin, and pump input is supply pressure times total flow divided by pump efficiency
(0.85). There is no regeneration. A braking swing motor still draws its displacement
flow at the supply pressure. Every energy in this study is an estimate from this model,
not measured consumption.

## Soil

The soil is Newton 1.8.0's implicit MPM material with these settings (`soil` in the
configs): Young's modulus 1e15 Pa and yield pressure 1e12 Pa, which make it
rigid-plastic; yield stress 0 (cohesionless); no hardening or dilatancy; collider
friction 0.4. The solver bounds the deviatoric stress by `yield_stress + friction * p`
on a Drucker-Prager-type cone (`YieldParamVec` in
`implicit_mpm/rheology_solver_kernels.py`). `friction` is that cone's slope, not the
tangent of a Mohr-Coulomb friction angle.

Three presets change only the slope: 0.45, 0.68 (nominal) and 0.9. In the soil-only
benchmarks they order by slope in slump flank angle (7.6, 13.3 and 24.0 deg at the
nominal setting), plate drag and plate press force. They are idealized granular
presets, not calibrated sand or clay. Cohesion is supported by the solver but not used.

## Coupling

The coupling is the preserved explicit partitioned scheme. In each 5 ms coupling
interval MPM steps first against the current body poses and a velocity proxy. Its
collider impulses then act on the bodies as one wrench spread over exactly that
interval. The proxy has the previous soil reaction removed, using the same effective
mass and inertia as the contact solve.

Every body and the tray collide with the soil as one watertight surface built from
the boxes the rigid model shows. Box colliders let soil cross closed bucket walls and
the tray floor in the Batch 2 diagnosis; the watertight surfaces stopped that in all
48 repaired runs, with carried load and energy within 0.2 %.

Monitors run over every cycle: soil passing through closed walls, particles below the
floor, soil momentum against gravity plus harvested impulses, and a mass ledger by
origin and final place. Wall passage, the floor and the ledger are per world. Soil
momentum and harvested impulse are logged as sums over all worlds of a process, so in a
multi-world batch the momentum residual is a batch check: a fault in one world marks
every world invalid, and one world's fault is divided by the whole batch's impulse. A cycle has `valid_physics` when the state is finite, wall
passage and the momentum residual are within the Batch 2 limits, and nothing is below
the floor.

## Measurement

Hole metrics come from particles on a 0.02 m metric grid that is independent of the
MPM grid (`metrics.py`). Particle mass is spread over cells to give an occupied
fraction. The terrain is the top of the soil stack resting on the floor; soil above a
gap of two particle sizes does not set it. Over-excavation and raised ground come from
that supported surface. The missing volume is the larger of the surface reading and the
occupied fraction of resting particles in C, so loose soil left in the hole counts.
Mass movements are net balances of whole regions from the particle ledger, and surface
changes smaller than 1 cm are ignored. A run is evaluated after a final 1 s settle;
the 99th-percentile particle speed must then be below 0.02 m/s.

The evaluation grid itself is a source of error. A perfectly dug synthetic hole reads
0.86 % of the required volume as missing when the bottom lies on a cell boundary. In
the Batch 6 sweep, a 10 mm evaluation grid moved the missing volume by -9.7 % of the
required volume against the 20 mm grid.

## Continuing and branching an episode

The state is never reset between cycles. `branching.save` clones every array the
episode owns (rigid state, controller, MuJoCo-Warp data, soil particles and the MPM
solver's warm starts) and `load` copies them back. After a load the next cycle is
bit-identical to the original with and without CUDA graphs.

`branching.branch` copies one world's execution state to every other world: only an
allowlist of per-world arrays, then the solver's own reset of its warm starts for the
target worlds. Model constants, gains and the MuJoCo index maps are never copied.
Inside the soil state the per-world shape rule does copy a few solver index arrays
whose length equals the particle or world count (quadrature cell indices, partition
node indices, collider ids, the grid's per-world offsets). Newton rebuilds them at the
start of every step before reading them, so this has no effect with the current solver
settings; a setting that kept the grid geometry across steps would break it. `check_branch`
confirms that nothing outside the allowlist changes except the warm-start fields the
solver resets. World 0's next cycle is bit-identical whether or not other worlds were
branched or run different references.

Arrays that do not own their memory are views into the MPM solver's pooled per-step
temporaries. They are rebuilt every step and are not saved; cloning one crashed the
process.

Two worlds given identical inputs drift apart over a cycle, and a one-world process
differs from a two-world one. Branched worlds therefore agree with the source world
only within the run-to-run variability measured in Batch 7, not bit for bit.

## Learned model

The surrogate (`surrogate.py`) is an ensemble of three MLPs trained on Newton
transitions: the pooled change of the soil mass map from the settled bed plus an
action in, the next map change, estimated energy, peak joint torques, spoil gain,
volume changes and a feasibility probability out. Gradient search uses gradients of
that learned model. Nothing differentiates through Newton MPM. Every plan the
surrogate proposes is run in Newton before it can be selected or executed.

Its checks (`validate --check surrogate`) bound what it can be trusted with. On
held-out trajectories its one-cycle map error beats predicting no change early in an
episode and is level with it from the fifth cycle on. With the spread of its three
members scaled so that a calibrated ensemble reads 1, the change in remaining volume
reads 1.03 to 1.17 (close to calibrated) and the soil map 1.56 to 1.61 (spread too
small). Every training transition was feasible, so its feasibility output
was never tested on an infeasible example.

## Numerical sensitivity

The Batch 6 sweep changed one setting at a time from the nominal one (40 mm MPM grid,
27 particles per cell, 5 ms coupling, 50 MPM iterations). Estimated energy agreed
within 1.3 % and missing volume within 3.4 % of required. Peak stick and bucket torque
moved up to 14.4 %, raised ground up to 20.7 %, spoil pile volume up to 11 %. The
per-cell bottom surface differed by 13.1 to 14.5 mm on average between particle
samplings at the same setting, just inside the 15 mm tolerance, and by 23 and 25 mm at
the refined and third settings, which fail it. The nominal setting is frozen with these
sensitivities stated. Differences between methods smaller than them are not claimed.

## Limits

- No hardware comparison, calibrated soil or cohesive soil.
- The bucket's contact surfaces are watertight unions of boxes; teeth, edge wear and
  bucket compliance are not modelled.
- The hydraulic model is quasi-static and its energy is an estimate.
- Per-cell bottom height does not converge between settings at the 15 mm tolerance.
- The tolerances were declared in Batch 1 and are unchanged.
