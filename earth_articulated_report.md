# Corrected articulated NewtonEarth study

The articulated excavator, hydraulic estimate, spline search, GPU batching,
surrogate and native viewer are implemented. Corrected physics validation,
ten optimization comparisons and additional numerical-reference checks are
complete. **All four selected optimized paths fail a finer-reference constraint:**
K6 CEM and K8 fail tracking; K6 finite differences fail tracking and wall
penetration; K6 surrogate fails wall penetration. All seven native recordings
are complete. All 28 regression tests and artifact checks pass; independent
Claude review is approved within the documented research limits.

The nominal-preset K8 winner scores -1.122953, retaining 4.640 kg at 1,588 J
estimated pump input. CEM slightly beats the K6 surrogate's mean objective
and takes less time when data collection/training are included. **None of the four selected optimized paths passes every
constraint at the finer reference preset.** The implementation works as a
research workflow; these results do not establish resolution-robust excavation.

Final video inspection found a missing lagged proxy correction: finite-mass MPM
contact admitted particle creep through the walls of a held bucket. The first
study is therefore superseded, including its apparently feasible optimization
results and earlier empirical approval. Its unmodified measurements remain in
[the archived report](earth_articulated_report_pre_rewind.md) and
[diagnostic results](results/earth_articulated/SUPERSEDED.md).

The correction removes the previous contact impulse from a separate MPM velocity
proxy using the same effective COM mass/inertia blocks supplied to MPM. Actual
MuJoCo state is never overwritten. A new coupling-cadence guard rejects full
closed-wall passages during the final hold. This guard has a documented sampled
scope; it is not proof of all-time containment. See
[the equations](docs/earth_articulated_physics.md).

The corrected candidate passes configured limits with zero detected closed-wall
crossings. At 5 ms coupling, 50 iterations and retuned PD gains it retains
2.116923 kg after a 2.8 s hold, with estimated pump input 1214.883 J and maximum
tracking 38.260 mm. A separate 8.8 s hold retains 2.055385 kg, with zero crossings
and retained-particle RMS speed 0.262 mm/s. These are completed baseline validation measurements. They are not optimized
outcomes; iteration/grid sensitivity remains, as reported below.

All corrected data and comparisons are stored in
`results/earth_articulated_corrected/`. The configuration was frozen before new
training data. Old labels/checkpoints were not reused. Search methods retain
168 charged data/search rollouts plus 8 common N=1 checks; exact-size batches up
to 32 worlds avoid padded calls. K6 has three search seeds per method; K8 is an
exploratory separate-model surrogate comparison.

Hydraulic energy remains a quasi-static estimate, not measured consumption.
Differentiation is through the learned surrogate and spline regularizer only,
never through Newton MPM. Machine parameters are assumptions; public excavator
asset inspection and procedural selection are documented in
[asset sources](assets/ASSET_SOURCES.md). Existing robot and bucket-only tasks
remain preserved. [PROGRESS.md](PROGRESS.md) records the corrective work,
validation evidence and unresolved numerical limitations.

## Model and actual baselines

The original procedural fixed-base 3R machine uses Newton 1.8.0, Warp 1.20.0
and MuJoCo/Warp 3.17.0 on an NVIDIA A100-SXM4-40GB. Boom/stick lengths are
0.75/0.55 m, with link/bucket masses 35/18/8 kg. Geometry, inertias and virtual
cylinder mounting points are explicit engineering assumptions. Public assets
were inspected at pinned commits; incompatible licenses, missing meshes and
import complexity motivated the procedural model.

The controller is explicit joint PD plus gravity compensation, followed by
joint-torque and cylinder-pressure limits. Actual flows are checked and rejected
when excessive; no flow governor is claimed. Reference poses are converted by
continuous-branch inverse kinematics. They are not imposed on the actual state.
MPM returns soil COM wrenches, which act on dynamic joints once per coupling
interval. Contact uses approximate reference effective mass/inertia blocks,
not the full configuration-dependent articulated mobility matrix.

Each reported study cycle contains 0.6 s settling, 6 s motion and 2.8 s hold.
Retained mass counts particle centers strictly inside the actual lifted cavity
at the end of that hold. Cavity occupancy during cutting is not retained load.
MPM particles are numerical material samples, not individual real soil grains.

| Baseline | Feasible | Retained kg | Estimated pump J | Peak soil N | Objective |
|---|---:|---:|---:|---:|---:|
| Nominal K6 spline | yes | 2.116923 | 1214.883 | 1938.633 | -0.383851 |
| Five-parameter phase path | yes | 5.083077 | 1919.941 | 1644.080 | -1.048484 |
| Refined K6 numerical reference | yes | 2.950820 | 1288.585 | 2241.961 | -0.643391 |

The fixed objective is `L = -M/3 + 0.3 E_pump/1200 + 0 F_peak/2000 + 0.01 R`,
with SI units and dimensionless normalized acceleration regularization R.
Lower is better, subject to actual constraints. The phase baseline currently
outperforms the nominal spline despite using more estimated energy; a spline
representation does not itself guarantee a better path.

Nominal tracking is 9.622 mm RMS and 38.260 mm maximum, with terminal position
error 0.385 mm. The refined preset uses 30 mm grid, 2.5 ms coupling, 0.625 ms rigid
step and 100 MPM iterations, versus nominal 40 mm/5 ms/1.25 ms/50 iterations.
Its different payload and force demonstrate unresolved numerical sensitivity.
A finer simulation is not experimental ground truth.

Hydraulic estimates use unequal cylinder areas, non-regenerative meter-out
loads, a shared approximate load-sensing pump, 0.5 MPa valve margin and assumed
efficiency 0.85. Ideal zero-flow holding consumes zero modeled pumping energy;
real leakage and idle losses are omitted by default. Re-estimating the same
actual forces and velocities gives 1588.693 J at efficiency 0.65 and 1087.000 J
at 0.95. Valve margins 0/1 MPa give 904.750/1525.015 J. These are assumption
sensitivities, not new physical measurements; the checked force delivery stays
unchanged. See the [sensitivity plot](results/earth_articulated_corrected/baseline/hydraulic_sensitivity.png).

## Validation and limits

Corrected single-world full resets and graph/eager runs give identical particle
and joint trajectories in the tested conditions. The independent cylinder/joint
virtual-work error is below 0.001 W. Independent NumPy hydraulic equations agree
with GPU power within 0.01 W. The long static hold balances supported weight and
soil reaction with relative error 3.19e-6; supported mass includes material
outside the strict cavity. Turning off reaction feedback changes actual joints
by 0.03117 rad. A 1 MPa pressure-limited air run saturates actuation and is
correctly rejected for tracking/flow/lift violations.

Two identical overlapping worlds fail the original individual particle RMS
repeatability gate: 13.514 mm versus a 10 mm limit, with a maximum coordinate
difference of 546 mm for a spilled grain. Twenty of 14,625 particles contribute
91.6% of squared displacement. Changing the neighboring trajectory leaves the
unperturbed world's particles and complete joint/controller history identical.
Selective reset leaves its neighbor immediately unchanged; continuation differs
by 14.63 micrometres in particle coordinates.

After inspecting that failure, the protocol was explicitly amended to assess
aggregate geometry separately: directional nearest-neighbor RMS 3.00/2.29 mm
and mass-center difference 0.131 mm pass their 10/0.4 mm limits. Existing joint,
two-particle payload, 1% force/energy and intervention checks remain enforced.
Nearest-neighbor matching allows many-to-one correspondence; this does not prove
mass-distribution equivalence, deterministic trajectories or convergence.
The [original failed check](results/earth_articulated_corrected/validation/world_checks.json)
and [separate aggregate assessment](results/earth_articulated_corrected/validation/world_acceptance.json)
are both preserved. Common single-world optimization rechecks are mandatory.

The containment guard covers particles inside the cavity at hold start, sampled
at coupling cadence. It detects full passage beyond a closed wall before a
sampled mouth/top exit. Zero detected passages is not proof of continuous or
pre-hold containment. The longer hold retains 2.055385 kg, versus 2.116923 kg at
the nominal end time; finite cavity membership remains sensitive to sampling,
resolution and load arrangement. No particle projection or clamping is used.

The supported mass is fully reconciled. Nominal 2.916923 kg consists of
2.116923 kg strict cavity mass, 0.787692 kg near the inner wall surfaces and
0.012308 kg remaining wall material. Maximum center penetration is 1.746 mm
into a 25 mm wall. The new configurable end-state gate rejects depths above
6.25 mm. The phase/refined/long-hold maximum depths are 3.074/2.564/1.888 mm;
their mass partitions also have zero residual.

The primary specification excludes shell material from retained mass, so strict
cavity remains the objective and surrogate mass target. Inner contact skin and
cavity-plus-skin are diagnostic covariates, reported for every dataset trajectory.
Skin is 16–29% of the expanded mass in these reference runs. Strict counts depend
on which side of the numerical contact surface a particle center falls; neither
this geometric count nor the expanded count is calibrated machine payload.
The [mass reconciliation figure](results/earth_articulated_corrected/baseline/mass_reconciliation.png)
shows the contact surfaces and actual center-depth distribution.
Nominal and long-hold cavity-plus-inner-skin counts are both 2.904615 kg.
The longer hold's smaller strict count is therefore reclassification into the
shallow contact layer, rather than observed loss of supported material.

All 32 nominal worlds pass the full 9.4 s cycle. Strict payload spans
2.080–2.178 kg, with standard deviation 0.040 kg. Batched estimated energy is
1218.38–1218.81 J versus N=1 1214.88 J; force is 1941.75–1954.61 N versus
1938.63 N. These world-count/index effects are another reason to use common N=1
final checks and avoid interpreting tiny method differences as physical gains.

The corrected feedback-disabled diagnostic skips rewind of an unapplied wrench
and fails wall-crossing/penetration checks. Only its joint-deviation comparison
is used; it is not a feasible alternative physical model.

## GPU throughput

An extended study is now available in `earth_throughput_report.md` and
`results/earth_throughput/`: 42 new randomized runs through 256 worlds, resource
telemetry, graph/CPU controls, five CUDA profiles and hardware reference tests.
Its best tested batch is 40 worlds at 0.6962 rollouts/s. The table below remains
the original 1–64-world experiment; those timings are not pooled with the extension.

The study measures how many independent excavations one NVIDIA A100-SXM4-40GB
can advance together. Each world has its own machine and soil; increasing the
world count increases the number of independent rollouts, not the resolution
of one excavation. Scaling uses the same nominal trajectory in every world.
Dataset collection uses the same batching capability with different trajectories.

All 381 world rollouts in the scaling study are physically valid and feasible under
the configured checks. Each size has three repetitions, with CUDA graphs enabled.
The benchmark cycle is 7.4 s; training and optimization use 9.4 s, so these throughput
values are not substituted for measured optimizer costs. Synchronized simulation
timing includes reset, settling, control, physics and GPU logging. Setup, host
copies/metrics and writes are reported separately; no renderer or training job
ran concurrently. Cached-kernel setup ranged from 4.57 to 8.18 s.

For N worlds and median measured batch time T_N, completed rollouts per second
are N/T_N, speedup over sequential single-world runs is N*T_1/T_N, and parallel
efficiency relative to ideal linear scaling is T_1/T_N. A rollout contains
1,480 MPM/coupling steps and 5,920 rigid steps, so world-step throughput is
respectively 1,480*N/T_N and 5,920*N/T_N. These are application-throughput
measurements; GPU utilization percentage alone does not measure this rate.

| Worlds | Median batch s | Rollouts/s | Speedup | Whole-device peak MiB |
|---:|---:|---:|---:|---:|
| 1 | 17.282 | 0.0579 | 1.000 | 868 |
| 2 | 19.695 | 0.1015 | 1.755 | 868 |
| 4 | 21.829 | 0.1832 | 3.167 | 1028 |
| 8 | 25.327 | 0.3159 | 5.459 | 1348 |
| 16 | 34.064 | 0.4697 | 8.118 | 1924 |
| 32 | 50.314 | 0.6360 | 10.992 | 3108 |
| 64 | 110.247 | 0.5805 | 10.033 | 5380 |

Throughput shows diminishing returns, reaches its highest measured value at
32 worlds, and declines at 64. Doubling from 16 to 32 worlds improves throughput
by 35.4%, rather than doubling it. Doubling from 32 to 64 reduces throughput by
8.7%, from 0.6360 to 0.5805 rollouts/s. Parallel efficiency is 34.35% at 32 worlds
and 15.68% at 64. At 32 worlds the rates are 941.3 MPM world-steps/s and
3,765.1 rigid world-steps/s. Batch latency still rises: the 32-world batch takes
50.31 s, compared with 17.28 s for one world. The gain is in aggregate experiment
throughput.

This supports a throughput peak and decline for the tested settings, not a
demonstrated broad, flat plateau. Counts between 32 and 64, and above 64, were
not measured. Use 32 as the best tested batch size for this workload, rather
than a hardware-wide optimum. A follow-up sweep around 24/32/48/64 worlds and
kernel profiling would help locate the peak and explain the limiting resource.

The 64-world run fits in memory: sampled whole-device use peaks at 5,380 MiB,
about 13.1% of the A100's 40,960 MiB. Device-memory capacity was therefore not
exhausted in this run. This does not distinguish compute, memory-bandwidth,
cache, synchronization or host-launch limits; no kernel profile was collected
for this study. Peak memory is sampled every 200 ms and includes the CUDA
context/setup/host-metric stage, so it is not an exact instantaneous maximum.

The quantitative files, relative to `results/earth_articulated_corrected/`, are
`benchmark/scaling.png`, `benchmark/scaling.csv` and `benchmark/summary.json`.
Per-size `benchmark/worlds_N/records.json` retains all three repetitions and
their physical validity, timing and configuration; `gpu_memory.csv` retains
the memory samples. All 381 scaling world rollouts pass the configured
numerical and feasibility checks, which does not establish numerical convergence.

To reproduce just the scaling study with a new output directory:

```bash
.venv/bin/python -m newton_demo.earth_articulated.benchmark \
  --config configs/earth_articulated/benchmark.json \
  --mode scaling --world-counts 1,2,4,8,16,32,64 --repeats 3 \
  --output results/earth_articulated_corrected/throughput_check
```

Keep other GPU work and rendering out of this run. The measurements above use
CUDA graphs; this sweep does not compare graph-enabled and eager execution.

## Numerical sensitivity

The one-variable sensitivity tests expose substantial numerical limitations:

| Variation from benchmark preset | Accepted physics/feasibility | Strict payload kg | Estimated pump J |
|---|---|---:|---:|
| grid_60mm | yes | 0.189753 | 1202.827 |
| grid_40mm | yes | 2.129231 | 1214.857 |
| grid_30mm | no: soil_floor_leakage | — | — |
| coupling_10ms | no: soil_floor_leakage | — | — |
| coupling_2p5ms | no: bucket_wall_penetration | — | — |
| rigid_2p5ms | yes | 2.178462 | 1214.697 |
| rigid_0p625ms | yes | 2.166154 | 1214.204 |
| iterations_100 | yes | 2.326154 | 1223.695 |
| hold_2p8s | yes | 2.116923 | 1214.883 |

The 30 mm grid at nominal 5 ms/50 iterations and the 10 ms coupling case leak particles
through the floor. The 2.5 ms coupling case at 50 iterations exceeds the 6.25 mm
terminal wall-penetration limit (7.701 mm observed). All three retain raw diagnostics
but are excluded from accepted metric bars. Reducing timestep or grid spacing
alone is not a stability guarantee. The combined refined 30 mm/2.5 ms/100-iteration
reference passes; no resolution-independent result is established.
[Sensitivity figure and exclusions](results/earth_articulated_corrected/benchmark/sensitivity.png).

## Corrected datasets

Each spline dimension uses 128 actual Newton rollouts: a 32-trajectory pilot
(sampling seed 42) plus a separate 96-sample Latin-hypercube extension (seed 43).
Analytically invalid references are rejected before simulation. Both blocks
keep soil seed 42, the same machine/material, and the frozen trajectory bounds.
Each collection uses 32 simultaneous worlds. The pilot is reused and charged
once; no superseded labels or checkpoints enter this study.

| Dataset | Parameters | Physical validity | Full feasibility | Collection wall time |
|---|---:|---:|---:|---:|
| K6 | 12 | 102/128 | 94/128 | 305.32 s |
| K8 | 18 | 104/128 | 71/128 | 304.99 s |

K6 has 26 terminal wall-penetration and 11 tracking failures, with three overlaps.
K8 has 24 terminal penetration and 40 tracking failures, plus one monitored
closed-wall passage; categories overlap. The latter trajectory crosses one
particle (0.012308 kg) and is rejected. The correction and validated baseline do
not guarantee stable contact throughout the search box. Every mass partition
balances, and all valid regression labels are finite. Invalid physical runs stay
in the dataset for failure accounting but are excluded from regression fitting.
Physically valid runs with tracking violations remain useful physical labels.
See [the collection checks](results/earth_articulated_corrected/dataset_review.json).

## Surrogate validation

Separate three-member, three-layer SiLU ensembles predict 31 nonnegative terminal
metrics. Normalization, bootstrap samples and the distance cutoff use training
trajectories only; duplicate parameter vectors share a split. A fixed 70/15/15
trajectory split has 20 held-out examples per K, including invalid outcomes for
feasibility assessment. The physical regression subsets contain 18 K6 and 16 K8
examples. Training takes 8.00/6.14 s on CPU; no training overlaps timed physics.

| Model / held-out metric | MAE | RMSE | Training-mean predictor RMSE |
|---|---:|---:|---:|
| K6 payload, kg | 0.2461 | 0.3132 | 0.6864 |
| K6 estimated pump input, J | 39.55 | 58.12 | 168.50 |
| K6 peak soil force, N | 69.59 | 84.23 | 445.86 |
| K8 payload, kg | 0.2999 | 0.4003 | 0.7083 |
| K8 estimated pump input, J | 56.20 | 74.78 | 185.12 |
| K8 peak soil force, N | 103.14 | 123.73 | 483.22 |

These three heads improve on the constant predictor; some constraint heads do
not. Floor clearance (K6), final lift and escaped mass have no violating training
examples, so their heads provide no evidence of failure-detection ability.
Cylinder stroke prediction is worse than the constant predictor in both models,
though observed stroke utilization stays well below its limit. K8 floor-clearance
and ground-penetration heads also underperform their constant predictors. At the unmodified
limits, K6 incorrectly predicts feasibility for 2/18 predicted-feasible examples, or 2/4 actually infeasible examples. K8 gives 3/15
and 3/8 respectively. These are small local test sets, not reliable failure
detection. These rates mix learned-constraint errors and invalid physics without
prediction heads: 2/4 K6 and 4/8 K8 actual failures are numerically invalid runs.
Terminal wall penetration, hold-wall crossing, negative pump power and minimum
chamber pressure have no separate prediction head; they are always checked in
the true simulator. Optimization uses an additional 10% predicted constraint margin, but that does not establish
containment or real feasibility.

Autograd and central finite differences agree to maximum relative objective
errors 4.70e-11 (K6) and 1.05e-10 (K8); the normalized all-head Jacobians also
pass. This checks the learned function and analytic spline regularizer, **not**
Newton derivatives or true physical gradients. Ensemble spread is disagreement,
not a calibrated confidence bound. The nearest-training distance cutoffs are
1.006/1.349 in unit-box coordinates: a weak sparse-data heuristic, not proof
that proposals lie in well-supported interpolation regions. Real Newton
re-evaluation is required for every selected outcome.

See the [K6 held-out figure](results/earth_articulated_corrected/surrogate_k6/heldout_predictions.png),
[K8 figure](results/earth_articulated_corrected/surrogate_k8/heldout_predictions.png)
and the corresponding `training.json` / `heldout_errors.csv` files.

## Verified K6 comparison

All nine searches use the frozen 168-call data/search budget plus eight common
single-world checks. The selected winner per method fails at least one
finer-reference constraint (see the refined checks below). At the nominal
numerical preset, every final best is physically valid, fully feasible and
better than the nominal spline; none is merely the nominal fallback. All nine
nominal rechecks exactly reproduce its objective. Package source hashes match
the corrected dataset across all runs. These are results for the tested
numerical preset, not claims of converged physics or global optimization.

| Method | Search seed | Strict payload kg | Estimated pump J | Peak soil N | Verified objective | New wall s | With data/train s |
|---|---:|---:|---:|---:|---:|---:|---:|
| surrogate | 3 | 3.4954 | 1352.01 | 2055.51 | -0.805512 | 309.10 | 622.41 |
| surrogate | 7 | 3.3846 | 1473.83 | 2052.88 | -0.740500 | 305.58 | 618.90 |
| surrogate | 19 | 3.7908 | 1454.29 | 2030.37 | -0.879426 | 307.52 | 620.84 |
| cem | 3 | 3.2615 | 1292.10 | 1933.51 | -0.742244 | 605.25 | 605.25 |
| cem | 7 | 4.0123 | 1428.10 | 2289.28 | -0.966055 | 601.69 | 601.69 |
| cem | 19 | 3.3723 | 1345.45 | 2144.67 | -0.770093 | 601.54 | 601.54 |
| finite_difference | 3 | 3.1754 | 1389.73 | 2216.06 | -0.690296 | 692.92 | 692.92 |
| finite_difference | 7 | 3.4338 | 1597.01 | 2557.55 | -0.729063 | 693.57 | 693.57 |
| finite_difference | 19 | 3.2246 | 1371.41 | 2211.31 | -0.708965 | 689.00 | 689.00 |

| Method | Mean objective ± across-seed std | Mean strict kg | Mean estimated J | Mean new wall s | Mean with data/train s |
|---|---:|---:|---:|---:|---:|
| surrogate | -0.808480 ± 0.056755 | 3.5569 | 1426.71 | 307.40 | 620.72 |
| cem | -0.826131 ± 0.099592 | 3.5487 | 1355.22 | 602.83 | 602.83 |
| finite_difference | -0.709441 ± 0.015830 | 3.2779 | 1452.72 | 691.83 | 691.83 |

CEM has a slightly lower mean objective than surrogate-assisted search, with
nearly the same mean strict payload and about 5% less estimated pump input.
Its best seed also beats the best surrogate seed. The fixed phase baseline
(-1.048484) beats all nine optimized spline results at this preset. Different
prescribed trajectory families and local search bounds matter; using splines or
autograd does not itself establish superiority. Across-seed standard deviation
uses three preselected search seeds (population denominator), not a confidence
interval. Surrogate seeds share one dataset/checkpoint, so this is search
variation, not training uncertainty.

With existing data/model, surrogate search averages 307.40 s versus 602.83 s for
CEM and 691.83 s for finite differences. Including 305.32 s data collection and 8.00 s
training brings it to 620.72 s, slightly slower than CEM. Here “with data/train”
(the JSON field `cold_start_seconds`) means cold with respect to acquiring the
training data, **not** a fresh installation or empty compilation cache. Most
Warp kernels were cached. Timers include recorded setup, search, resets,
logging, verification and result writes, but exclude interpreter/import startup
and subsequent plot generation. Additional validation, tuning, scaling and
refined simulations are outside these method budgets and reported separately.

Surrogate search pays 128 offline calls plus 40 new proposals and 8 checks. CEM
uses 7 populations of 24; finite differences use 8 initial points and 5 iterations
of 24 central probes plus 8 line-search points, then 8 checks. Both direct methods
therefore use 168 new search calls and 8 checks. Batched feasible candidates can
fail common N=1 checks, and their ranking can change. Only the latter checks
determine saved best trajectories. The separate data-only reference below tests
what choosing an offline sample alone achieves at lower cost.

See [the independent cohort checks](results/earth_articulated_corrected/k6_cohort_review.json).

## Exploratory K8 comparison

The selected K8 winner passes the nominal preset but fails tracking at the
finer preset; its optimization result below is limited to the nominal setting.

The separate K8/18-parameter search uses its own 128-sample dataset and ensemble,
40 new proposals and 8 common N=1 checks: 176 charged calls. It is not the identical
K6 nominal curve with extra free parameters; the control polygon is resampled,
so the reference shape and local parameter box change. Only search seed 3 is
measured, so no across-seed K8 conclusion is supported.

Its nominal N=1 reference is **numerically invalid**: terminal wall penetration
8.685 mm exceeds 6.25 mm. Its objective is null; diagnostic mass and
energy are not an accepted baseline, and improvement relative to it is undefined.
The search nevertheless finds a feasible trajectory: strict payload
4.640000 kg, estimated pump input 1587.656 J, peak soil force
2341.257 N and objective -1.122953. Maximum tracking is
47.720 mm and terminal wall depth 5.312 mm, both below the configured limits.
Inner-skin mass is 1.070769 kg, reported separately.

34/40 new proposals are feasible, but only 4/8 N=1 checks pass, including the
failed nominal among the rejections. The verified best has the lowest objective
among the tested nominal-preset paths, including the fixed phase baseline.
This is an empirical result under the selected weights, not proof of a global
optimum, a pure effect of spline dimension, or resolution-independent superiority.
New wall time is 305.98 s; including its separate dataset/training costs
617.12 s. Its finer-reference failure is quantified below.

K8 wins the weighted objective, not the payload comparison: the phase path
retains more strict mass (5.083 versus 4.640 kg), but uses more estimated energy
and has a larger reference-acceleration penalty. The contributions are:

| Path | Mass term | Estimated energy term | Smoothness term | Total objective |
|---|---:|---:|---:|---:|
| Fixed phase | -1.694359 | 0.479985 | 0.165889 | -1.048484 |
| Selected K8 | -1.546667 | 0.396914 | 0.026800 | -1.122953 |

The smoothness term changes this ranking: without it, the phase path has the
lower mass-plus-energy score. The weights were fixed before training/search;
the result should be interpreted under those preferences.

## Data-only reference and proposal origins

Two extra single-world calls recheck the best feasible batched offline sample
per K. These reuse the 128-call datasets and are outside the 176-call method
budgets. K6's chosen sample fails terminal wall penetration (9.965 mm); its
objective remains undefined. This does not show that every offline sample would
fail, or that an offline-only policy with more verification calls would fail.
K8's chosen sample passes: 3.507692 kg, 1274.180 J estimated pump input and
objective -0.833538. The optimized K8 result improves the objective at greater
payload and energy cost. These single-candidate references cost 128+1 calls,
not the 176 calls allowed to the optimizers.

Seeded replay of the exact uniform-supplement draws attributes each selected
surrogate winner to the Adam iterate archive. K6 seeds 3/7/19 evaluate respectively
13/10/10 Adam-derived proposals and 27/30/30 uniform supplements; K8 evaluates
27 and 13. All four selected winners are new proposals, not offline samples.
This verifies that gradient-optimized trajectories were used successfully; it
is not a controlled ablation of gradients, uniform supplements or learned
ranking. The method remains surrogate-assisted search, and neither its training
nor its search differentiates Newton MPM.
See [origin attribution](results/earth_articulated_corrected/surrogate_candidate_origins.json)
and [data-only checks](results/earth_articulated_corrected/data_only_comparison.json).

## Actual proposal and verification failures

These counts use **new proposals only**, excluding the surrogate's offline
samples, so their denominators are comparable in meaning across methods. The
methods use different numbers of new calls because the surrogate pays for data.
Final checks include the unchanged nominal reference. A feasible final best
therefore does not imply that all proposals or all verification candidates pass.

| K | Method / seed | New valid physics | New fully feasible | N=1 checks feasible |
|---:|---|---:|---:|---:|
| 6 | cem / 19 | 116/168 | 115/168 | 5/8 |
| 6 | cem / 3 | 129/168 | 129/168 | 7/8 |
| 6 | cem / 7 | 127/168 | 124/168 | 7/8 |
| 6 | finite_difference / 19 | 145/168 | 140/168 | 7/8 |
| 6 | finite_difference / 3 | 143/168 | 140/168 | 7/8 |
| 6 | finite_difference / 7 | 131/168 | 55/168 | 5/8 |
| 6 | surrogate / 19 | 33/40 | 33/40 | 6/8 |
| 6 | surrogate / 3 | 30/40 | 30/40 | 6/8 |
| 6 | surrogate / 7 | 27/40 | 27/40 | 6/8 |
| 8 | surrogate / 3 | 34/40 | 34/40 | 4/8 |

Wall penetration, sampled closed-wall passage and tracking violations account
for the observed search rejections. Raw histories/metrics retain these failures;
no invalid or infeasible candidate is selected as the saved best.

## Refined validation: selected gains do not transfer reliably

Four extra calls replay the best nominal-preset trajectory per K/method using
30 mm grid, 2.5 ms coupling, 0.625 ms rigid steps and 100 MPM iterations. Machine,
soil, controls, trajectories and acceptance limits stay fixed. **None of the
four selected optimized paths is fully feasible at this finer preset.** The
separately tested finer nominal K6 path does pass, with objective -0.643391.
A finer run is a numerical reference, not experimental ground truth.

| Selected path | Physics valid | Fully feasible | Max tracking mm (limit 50) | Max wall depth mm (limit 6.25) | Accepted refined objective |
|---|---|---|---:|---:|---:|
| K6 cem, seed 7 | yes | no | 53.715 | 3.548 | — |
| K6 finite_difference, seed 7 | no | no | 60.991 | 10.913 | — |
| K6 surrogate, seed 19 | no | no | 49.222 | 10.918 | — |
| K8 surrogate, seed 3 | yes | no | 53.895 | 5.204 | — |

CEM and K8 fail tracking; finite differences fail tracking and wall penetration;
the K6 surrogate path fails wall penetration. All four have zero detected full
closed-wall passages during the monitored hold, illustrating that this one
check alone is insufficient. Rejected paths retain raw diagnostic mass, energy
and forces in the [refined CSV](results/earth_articulated_corrected/refined_optimization/comparison.csv),
but have no feasible objective and cannot establish a refined method ranking.
These checks select one winner per method, not every proposed trajectory; they
do not show that no feasible refined alternative exists. No controller retuning,
relaxed limit or new training data was used to rescue these outcomes.

The optimization results therefore apply to the nominal numerical preset.
They demonstrate a working forward-simulation/surrogate/search/verification
workflow, with a significant limitation: selected gains and feasibility do not
survive this resolution change. Stable contact across resolutions and retraining
on a validated finer configuration are needed before stronger physical claims.

## Payload interpretation and experiment accounting

The [payload-definition plot](results/earth_articulated_corrected/payload_definitions.png)
and [comparison CSV](results/earth_articulated_corrected/comparison.csv) expose
strict cavity and inner-wall skin separately. Nominal K6 cavity-plus-skin is
2.904615 kg; best K6 surrogate is 4.873846 kg, best K6 CEM 4.960000 kg, and selected
K8 5.710769 kg. These diagnostic increases show that the strict-mass gains are
not entirely boundary reclassification. However, the best K6 CEM versus surrogate
strict difference is 0.221538 kg, while their expanded-count difference is only
0.086154 kg. Close method comparisons remain sensitive to the payload definition.
The expanded count is neither the optimization target nor calibrated payload.

Across all three selected K6 seeds, boundary placement also affects the method
means. The near tie in strict mass conceals a larger surrogate skin count:

| Method | Mean strict kg | Mean inner-skin kg | Mean cavity-plus-skin kg |
|---|---:|---:|---:|
| Surrogate | 3.556923 | 1.062564 | 4.619487 |
| CEM | 3.548718 | 0.869744 | 4.418462 |
| Finite differences | 3.277949 | 0.791795 | 4.069744 |

These are descriptive diagnostics; changing the payload definition would change
the optimization problem and would require a separate study.


The ten comparisons sum to 1,760 cold-charged calls. Actual unique calls for this
cohort are 1,504: 256 distinct offline samples, 1,168 new search rollouts and 80 common
single-world checks. Dataset reuse across surrogate seeds explains the difference.
Two data-only checks, four refined selected-path checks and the earlier refined
baseline are additional calls. Scaling (381 calls), sensitivity (9 calls), baselines, tuning and
regression/physics validation are also separate experiments; these are not hidden
free search evaluations. See [accounting JSON](results/earth_articulated_corrected/optimization_accounting.json),
[per-proposal feasibility](results/earth_articulated_corrected/proposal_feasibility.csv)
and [objective components](results/earth_articulated_corrected/objective_components.csv).

## Deliverable validation

The opaque bucket walls hide the payload from these cameras during the lifted
hold. Retention is checked from the saved particle coordinates in the
[baseline reconciliation](results/earth_articulated_corrected/baseline/mass_reconciliation.png)
and [surrogate reconciliation](results/earth_articulated_corrected/optimized_surrogate/mass_reconciliation.png)
figures; the videos alone do not establish containment. The HUD `cavity=` value
is occupancy at the displayed time, including while digging, not necessarily
terminal retained mass. The surrogate shows about 3.85 kg at 9.0 s, while its
verified end-of-hold value is 3.791 kg at 9.4 s.

Corrected baseline recordings, isolated scaling measurements, K6/K8 datasets,
surrogate validation, all ten optimization comparisons and numerical-reference
checks and all seven native videos are complete. Full FFmpeg decoding verifies
189 frames at 20 FPS per movie; the resumed export exited normally. Native
Newton ViewerGL uses headless software EGL on this cloud host, separately from
A100 physics. No extra physics was run to produce the movies. The delivery
manifest identifies the selected runs; recording-side `source.json` files bind
them to saved physical states.

Open the [baseline versus K6 surrogate video](results/earth_articulated_corrected/baseline_vs_surrogate.mp4),
[optimized side view](results/earth_articulated_corrected/optimized_surrogate/side_view/newton_excavation.mp4),
[best K6 CEM recording](results/earth_articulated_corrected/optimized_best_k6/recording/newton_excavation.mp4),
or [exploratory K8 recording](results/earth_articulated_corrected/optimized_k8/recording/newton_excavation.mp4).
See [delivery metadata](results/earth_articulated_corrected/delivery.json) and
[reproducible commands](RUNBOOK.md). The full current CPU/GPU suite passes all
28 tests in 336.29 s, with zero skips/failures/errors and subprocess exit 0.
The delivery-validation command also exits 0. It rechecks source/test/config
hashes, all 20 preserved-task files, search budgets and failed-reference
semantics, all seven full video decodes, and exact copies of selected raw runs.
See [final validation](results/earth_articulated_corrected/final_validation.json).

Earlier simultaneous test/export attempts returned 143; their cause remains
unresolved. The first suite had passing assertions but was not accepted as a
clean process run. Both later export and isolated test/validation runs exited
normally; [the interrupted attempts](results/earth_articulated_corrected/interrupted_processes.json)
and original logs remain preserved. The
[final Claude review](results/earth_articulated_corrected/claude_final_closure_review.md)
finds no remaining correctness or misleading-claim blockers. It inspected
artifacts, source and representative frames; it did not itself run tests or
decode videos. Approval is for this research implementation and recorded study,
with the failed refined checks and other limitations preserved.
No optimization outcome from the superseded study is evidence for this model.
The [frozen protocol](results/earth_articulated_corrected/experiment_protocol.md)
records budgets, shared-data accounting, the world-validation amendment and
required reporting of failures before corrected training or search outcomes.
