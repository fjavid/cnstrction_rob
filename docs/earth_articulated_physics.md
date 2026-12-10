# Articulated NewtonEarth model

This extension lives in `src/newton_demo/earth_articulated/`. The previous
`newton_earth` bucket-only task and the pendulum, UR10 and cable tasks are separate.
The primary specification is `SPECS/newton_earth_articulated_plan.md`.

## Procedural machine and coordinates

The original procedural machine has a fixed chassis and three revolute joints:
boom, stick, bucket. World Z points up; all joints rotate about +Y. Positive
joint rotation sends a local +X link downward. There is no swing DOF or mobile
chassis. Nominal link lengths are0.75/0.55m and link/bucket masses35/18/8kg.
Link inertias are solid-box inertias; bucket inertia combines four disjoint
plates with the parallel-axis theorem. These are assumed miniature-machine
parameters, not measurements or values imported from a commercial excavator.

The bucket body origin is its rear upper pin. Its local cavity is
`x∈[-L,0], |y|≤W/2, z∈[-H,0]`. The cutting lip is `(-L,0,-H)` in this frame.
The mouth outward normal is local−X, with an additional open top along+Z.
The reference trajectory specifies the lip's world x,z and pitch about+Y.
Retained mass sums only particle centers inside the actual final cavity, after
a configured lifted hold. It excludes shell/outside-mouth particles, so all
supported material can weigh more than the reported cavity load. Retention
can depend on grid spacing, final angle and hold duration.

## Actual joint dynamics and control

Newton's GPU MuJoCo solver integrates the actual articulation:

`M(q) qdd + C(q,qd) qd + g(q) = tau_delivered + Σ J_COM(q)^T wrench_soil + tau_contact`.

The explicit controller requests
`tau_req = Kp(q_ref−q) + Kd(qd_ref−qd) + g(q)` when gravity compensation is enabled.
The configured joint effort limit and hydraulic pressure capacity determine the
delivered effort. Implicit joint drives, joint damping and armature are zero.
Dynamic positions/velocities are never replaced with reference states during a
rollout. Resetting the experiment and replaying recorded poses are distinct from
integration. This controller is PD with gravity compensation, not MPC.

Each independent hydraulic cylinder has parent/child pins. In joint-local
coordinates, `ell_i=|Ry(q_i)b_i−a_i|`, `Jc_i=dell_i/dq_i`,
`ell_dot_i=Jc_i qdot_i`, and `tau_i=Jc_i F_i`. Cylinder geometry is assumed and
independently checked by finite differences and virtual work. Near-toggle
transmissions are rejected. No hidden constant moment arm or real four-bar
bucket linkage is claimed.

## Partitioned two-way soil coupling

At the start of a coupling interval, MPM sees the actual rigid collider poses
and separate proxy COM velocities. It solves soil contact using Newton's public external
collider API and reference effective contact mass/inertia blocks supplied by
MuJoCo. The effective-mass endpoint is at COM (zero COM-relative offset).
These fitted, isotropic reference blocks approximate contact mobility; they do
not replace physical rigid masses and are not the complete configuration-dependent
articulated mobility matrix.

The corrected lagged proxy removes the previous soil reaction before the next
MPM contact solve: `v_proxy = v_actual − dt_c F_previous/m_eff` and
`omega_proxy = omega_actual − dt_c R I_eff_body^-1 R^T tau_previous`.
The same effective blocks are used in MPM and this rewind, matching the installed
Newton coupled proxy convention. This changes only a separate MPM velocity
buffer; actual MuJoCo positions and velocities are never overwritten. Without
rewind, a held finite-mass proxy admits fictitious wallward particle creep.
That defect invalidated the first study, preserved under
`results/earth_articulated/SUPERSEDED.md`. Corrected experiments use
`results/earth_articulated_corrected/` and `simulation.proxy_rewind=true`.
Rewind is disabled when feedback is disabled, because no previous wrench was
applied to the rigid state. That one-way diagnostic fails the containment checks
and is not an accepted digging simulation.

For collected soil-on-body impulses `I_k`, each body's applied wrench is
`F=ΣI_k/dt_c`, `tau_COM=Σ[(x_k−x_COM)×I_k]/dt_c`. Accumulation uses float64,
followed by one float32 cast per body. MuJoCo then advances rigid substeps
whose durations sum exactly to`dt_c`, holding this wrench over the interval.
Thus the integrated applied impulse is exactly one collected impulse. Forces
are cleared after preparing the next proxy from the old wrench. No additional
generalized soil force or correction to actual body velocity is applied.
Contact geometry and velocity lag the interval's
end state; coupling/time/grid sensitivity must be measured. This is explicit
partitioned coupling, not a monolithic exact coupled solve.

Soil uses installed Newton implicit MPM granular parameter mapping, sparse
independent grids, fixed iteration count and particle warm starts. Every rollout
recreates settling after resetting positions, velocities, stresses, elastic
strain, deformation, plastic history, APIC gradients, warm starts and collider
pose caches. MuJoCo/controller state is reset too. No ad hoc particle floor
projection changes momentum outside the recorded contact impulses. Solver
convergence residual is not exposed by this installed API; passing sparse-grid
capacity checks is not a convergence certificate.

A coupling-cadence containment guard marks particles inside the cavity at the
first final-hold sample. A passage beyond a closed outer wall before an observed
mouth/top exit rejects the run as numerically invalid (default permitted mass
zero). Per-world controller clocks and flags are reset selectively. The check
covers sampled initial-hold particles; it does not prove continuous containment
or detect every pre-hold passage. The offline `leakage` command provides lower-
cadence snapshot evidence for old recordings. Cavity mass loss is named as such;
it is not automatically attributed to physical spillage.

Terminal particle mass is also reconciled into cavity, wall and other classes,
with the initial-hold population tracked separately. A particle center more than
the configured 6.25 mm inside a closed wall box rejects the run. This is an
assumed end-state numerical tolerance (quarter nominal wall thickness), not a
calibrated contact accuracy bound or an all-time guard.

Per the primary specification, retained mass is strictly inside the cavity and
excludes wall centers. Centers resting near an inner contact surface may fall
just outside that boundary through numerical penetration. Report inner wall skin
separately: actual wall-box membership within 6.25 mm Euclidean distance of the
closed cavity AABB. The cavity-plus-skin value is a diagnostic, never an objective
term or a surrogate target. Both skin covariates appear in dataset CSV/metadata.
In nominal, 2.116923 kg is strictly inside, 0.787692 kg is inner skin and 0.012308 kg
is other wall material; the supported total is 2.916923 kg. Strict payload is a
conservative geometric measure, sensitive to micrometre-scale contact placement;
it is not the entire supported weight. See the recorded mass reconciliation plot.
The nominal and longer hold both contain 2.904615 kg under the expanded
cavity-plus-skin diagnostic, despite different strict counts; that difference
is boundary reclassification rather than measured spillage.

## Quasi-static hydraulic estimate

All pressures are gauge pressures. `Ac=pi D²/4`, `Ar=pi(D²−d²)/4`, and
`F=Ac pc−Ar pr`. Positive cylinder velocity extends the rod. In resistive
extension, outlet rod pressure equals configured return pressure; inlet cap
pressure follows force balance. Retraction reverses the chambers and uses the
smaller annular area for inlet flow. Under overrunning load, inlet pressure has
a makeup floor and outlet backpressure balances the load. Returned mechanical
energy is dissipated; regeneration is disabled.

Pressure clipping limits delivered cylinder force and joint torque. Near-zero
velocity (`|ell_dot|≤1e−8m/s`) is ideal closed-valve holding: pressure may remain
nonzero but modeled flow is zero. Actual inlet/return flows are computed from
actual cylinder velocity. There is no speed governor, dynamic valve model,
pressure-state ODE or fluid compressibility model. Exceeding actual individual
or total flow limits rejects the candidate; effort clipping alone does not
make a trajectory hydraulically feasible.

For a shared approximate load-sensing pump,
`p_supply=max(p_min+margin, max_active(p_inlet+margin))`,
`Q_supply=ΣQ_inlet`, and `E_pump=∫p_supply Q_supply/eta dt + P_idle T`.
Independent ideal circuits instead sum each circuit's own supply power.
The configured minimum inlet pressure and valve margin determine the minimum
active supply pressure. Default idle/leakage power is zero. Real holding loss,
pump dynamics, engine/fuel use, seal friction, hose loss and calibration are
absent. Pump energy is an estimated input under these assumptions, never an
experimentally measured energy-consumption claim.

Joint positive work, signed cylinder work and soil-only positive work are
reported separately. Soil work pairs each COM wrench with actual COM velocity
at every rigid substep; hydraulic and mechanical power use delivered effort
and actual velocity at that same cadence. These work quantities are comparisons,
not terms to add together into pump energy.

## Trajectories, constraints and differentiation

Clamped cubic B-splines use separate x,z,pitch controls. A quintic monotone time
map provides zero endpoint velocity/acceleration without reducing the
`3(K−2)` free interior-control dimension. Cubicity applies to spline parameter,
not physical time. Endpoints and nominal duration are fixed for an optimization
run. A five-parameter phase baseline is provided separately. The old task used
three parameters; the new five-parameter baseline does not silently replace it.

Continuous planar3R IK rejects unreachable/singular samples. Dense reference
checks cover joint position/speed/acceleration, tool speed/acceleration,
cylinder stroke/transmission, floor and containment boundaries. Configured
joint acceleration limits apply to the reference; actual acceleration is
reported but not constrained. Actual joint/cylinder speed, effort, pressure,
flow, transmission, clearance, tracking, terminal pose and lifted-load
constraints determine true feasibility. Numerical nonfinite/escape/floor-leakage
checks are separate from physical feasibility.

The dimensionless objective minimizes
`L=−wM M/Mref + wE E_pump/Eref + wF Fpeak/Fref + wR R`.
Scales and weights are frozen across a comparison; force is primarily a hard
constraint. A learned smooth surrogate may be differentiated through PyTorch.
Newton implicit MPM, MuJoCo contact, strict cavity counting and true feasibility
checks are not differentiated. Surrogate predictions must be verified by actual
coupled Newton rollouts. No true optimum or calibrated physical gradient is
claimed.

## Dataset, optimization and cost protocol

One physical simulation sample is a complete settle/dig/hold cycle, not a single
particle or time sample. The primary K6 study fixes the machine, soil material,
initial soil seed and 9.4 s cycle. A 32-sample pilot from Latin-hypercube proposals (with nominal-path insertion) extends to
128 trajectories; exact duplicates stay in the same split. Each K has its own
checkpoint. Normalization, bootstrap fitting and nearest-training distance cutoff
use only the training split. Numerical failures are excluded from physical
regression; actual constraint failures remain labeled. Small safe-domain datasets
cannot establish classifier performance at every failure boundary.

The smooth ensemble predicts 31 nonnegative physical metrics/constraint ratios.
Its disagreement is a heuristic, not calibrated confidence. Autograd optimizes
only this learned model and the exact analytic spline acceleration regularizer.
Central finite differences check those surrogate gradients. Candidate bounds,
a nearest-training distance cutoff, a 10% predicted constraint margin, and
analytic dense reference checks filter proposals. The cutoff is a weak heuristic
in a sparse high-dimensional box; it does not establish interpolation support
or reliable behavior between samples. Actual Newton feasibility is mandatory.

For K6 the frozen comparison charges 168 Newton world-rollout calls per search:
CEM uses seven populations of 24; central Newton finite differences use eight
initial samples and five iterations of 24 probes plus eight line-search trials.
The surrogate is charged 128 offline samples plus 40 new candidate simulations.
All three add eight common single-world finalist checks, including the unchanged
nominal path. The selected trajectory is copied from these recorded checks;
there is no uncounted rerun to produce its video. All simulated duplicates and
padded worlds count. Analytically rejected references consume host time but no
Newton call. A numerical failure is recorded, never invented as a valid label.

Search uses exact-sized batches capped at 32 worlds; data collection uses 32.
Offline setup/data/training and online setup/search/final verification times are
explicit. Dataset/model reuse
across search seeds is reported separately from the cold-start charge. Thus AD
is not assumed faster or cheaper once its data cost is included. Final N=1 checks
avoid comparing candidates solely through different world-index roundoff paths.
The common refined-resolution checks are extra validation calls, outside the
search budget. Numerical references are not experimental ground truth.

Wall-time tables use function-entry timers through completed physics/data work,
including setup and saved final-check artifacts where specified. Python process
startup/imports and subsequent report/figure generation are excluded. Videos
are rendered separately. The benchmark horizon is7.4s for throughput measurement;
training, optimization and final validation use9.4s. Throughput from one horizon
is not silently substituted for the other in optimizer cost accounting.

The corrected search caches exact-sized environments up to32worlds. CEM uses
24worlds, FD uses24probes then8line-search worlds, and40surrogate proposals
use32+8worlds. No padded world is simulated or hidden from the budget. Offline
data uses32worlds. Timing includes each newly created environment once; its
setup is reported separately. The measured comparison is specific to these
batching choices, not an intrinsic advantage of autodiff. A data-only best-sample reference is useful because neural search may
not improve on simply selecting from its charged offline simulations.

The superseded dataset collection overlapped CPU-only native replay work.
Corrected collection, scaling and online searches run without a concurrent
renderer or other physics job. Cold-start times sum the measured phase timers; they are not a single
isolated end-to-end execution of the complete pipeline. This and batch-size
choices limit interpretation of small wall-time differences.

Read each model's unit-box cutoff from its training.json file. Nearest-training
distances are not evidence that predictions are locally supported; the cutoff
can be broad at this sampling density. No claim is made that it excludes all
extrapolation inside the parameter box. Actual Newton validation, rather than
this heuristic or ensemble spread, determines final physical acceptance.

Surrogate proposals combine multi-start Adam iterates with512 supplemental
uniform points, all ranked by surrogate score and checked against the same
filters. Search seeds reuse one dataset and one trained ensemble per K; their
variation measures restart/search variation, not training-data/model uncertainty.
The Newton FD baseline uses0.08 unit-box probes and eight trial step lengths.
Its current iterate need not improve monotonically because the zero-step trial
is re-evaluated in a different batch slot; the best actually feasible observations
remain available for final N=1 selection. Nominal fallback guarantees a feasible
returned path while the nominal remains feasible; it is not an optimization
success rate. Strict improvement and fallback identity are reported separately.

Rendered cylinder barrels/rods are visual geometry driven by actual joint angles.
Actuation enters the rigid model through geometric virtual-work torques, not
separate simulated rod bodies. Separate cylinder inertia, collisions, compliance
and dynamic fluid pressure are omitted; the assumed link inertias are the entire
articulated rigid-body inertia model.
