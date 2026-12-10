> **Superseded physical results:** final video inspection found closed-wall
> particle leakage caused by missing lagged contact-proxy rewind. The tables
> below are preserved diagnostics, not validated excavation performance.
> Corrected coupling and a containment guard are being validated before all
> affected datasets and comparisons are regenerated. See PROGRESS.md and
> results/earth_articulated/SUPERSEDED.md.

# Articulated NewtonEarth study

The articulated simulation, datasets, optimization comparisons and staged
regression checks are complete. Native optimized recording export and final
media review are running. Results below are actual recorded simulations; see
`PROGRESS.md` and `results/earth_articulated/experiment_protocol.md` for the
protocol frozen before optimization outcomes.

## Implemented model

An original procedural fixed-base three-joint excavator uses Newton 1.8.0,
Warp 1.20.0 and the MuJoCo/Warp 3.17.0 GPU solver on one NVIDIA A100-SXM4-40GB.
The boom/stick lengths are 0.75/0.55 m; link/bucket masses 35/18/8 kg. Primitive
geometry, inertias and three independent geometric cylinder transmissions are
engineering assumptions. Public models were inspected at pinned commits and
were not imported because of licensing, missing dependencies or model complexity;
see [asset sources](assets/ASSET_SOURCES.md).

Actual joint motion follows explicit PD plus gravity compensation through
pressure-limited delivered torque. MPM sees actual articulated colliders and
returns COM contact wrenches, integrated once over each coupling interval.
Reference effective contact mobility is an approximation. No reference-state
position overwrite, duplicate impulse or unreported flow governor is used.
See [equations and assumptions](docs/earth_articulated_physics.md).

Hydraulic input energy uses unequal piston areas, non-regenerative meter-out
loads, a shared approximate load-sensing pump, valve pressure margin and assumed
efficiency 0.85. Default idle/leakage loss is zero. It is a quasi-static model
estimate, not measured hydraulic or fuel consumption. Joint positive work,
signed cylinder work and soil-only work are reported separately, not added to
pump energy. [Efficiency/margin sensitivity](results/earth_articulated/baseline/hydraulic_sensitivity.png)
uses the same recorded actual forces/velocities with changed estimation assumptions.

## Actual baselines

Both cycles include 0.6 s soil settling, 6 s motion and 2.8 s lifted hold. Cavity
occupancy during cutting is not payload; retention is measured inside the actual
lifted bucket cavity after holding. The force column is peak net soil reaction.

| Trajectory | True feasible | Retained kg | Estimated pump J | Peak force N | Objective |
|---|---:|---:|---:|---:|---:|
| Nominal K6 spline | yes | 0.295385 | 1003.456 | 349.953 | 0.170472 |
| Five-parameter phase baseline | yes | 0.713846 | 1596.362 | 453.356 | 0.327031 |

The phase path collects more material but has greater estimated energy and
acceleration regularization. The objective is
`L=-M/3kg +0.3 E_pump/1200J +0 Fpeak/2000N +0.01 R`, minimized subject to actual
constraints. Scales/weights were frozen before data and search. The nominal
tracking maximum is 22.55 mm, RMS 6.43 mm; terminal error 0.400 mm. Parameters are
configurable; changing machine/material parameters requires new surrogate data.

[Baseline oblique video](results/earth_articulated/baseline/recording/newton_excavation.mp4)
· [side video](results/earth_articulated/baseline/side_view/newton_excavation.mp4)
· [actual/desired path](results/earth_articulated/baseline/path_tracking.png)
· [pressure/flow](results/earth_articulated/baseline/hydraulics.png)
· [force/power/energy](results/earth_articulated/baseline/force_energy.png)
· [retention](results/earth_articulated/baseline/retention.png)

Native Newton ViewerGL renders saved actual rigid and explicitly logged MPM
states through headless software EGL; GPU physics is separate. Both baseline
views contain 189 frames at 20 FPS and decode correctly. Live GL, USD with verified
soil PointInstancer, and rigid ViewerFile plus explicit soil NPZ are supported.

## Numerical limitations

This coarse study is **not numerically converged**. The same nominal trajectory
with 30 mm grid, 5 ms coupling, 0.625 ms rigid step and 100 MPM iterations retains
1.848091 kg, versus 0.295385 kg with 40 mm/10 ms/1.25 ms/50 iterations. Its estimated
pump input is 1095.849 J, peak force 964.126 N and objective −0.323999. This is a
numerical reference, not experimental ground truth.

The 30 mm/10 ms sensitivity case had a particle leak through the floor; it was
rejected as numerically invalid, retained with failure diagnostics and excluded
from accepted metric curves. Reducing coupling step strongly changes contact
forces and retained mass. The 0.8 s hold initially retained 0.849 kg but continued
spilling, motivating the 2.8 s hold frozen before dataset collection. The final
strict cavity load excludes material supported outside the cavity.
It is retention at that finite hold time, not a guarantee of permanent retention;
the recorded mass curves still show late spillage and a longer hold may change it.

Reset runs are identical for tested single-world conditions. Identical overlapping
worlds show 5.52 mm particle RMS difference and rare 20.7 cm differences for spilled
particles, despite equal final cavity mass and small energy/force differences.
Perturbing another world leaves the neighbor unchanged; selective reset leaves
neighbor state exactly unchanged immediately, with submillimetre later numerical
differences. Independent world indices are not claimed bit-identical. Final
optimization comparisons use common single-world rechecks.

## GPU throughput

The separate benchmark preset uses 7.4 s cycles, so its rate is not substituted for
9.4 s optimizer costs. Headless synchronized timing includes full reset, settling,
control/physics and GPU logging; setup, host copies/metrics and writes are separate.
Three repeats were measured at each world count; all scaling cases were feasible.

| Worlds | Median seconds/batch | Rollouts/s | Speedup | Sampled peak GPU MiB |
|---:|---:|---:|---:|---:|
| 1 | 9.764 | 0.1024 | 1.000 | 870 |
| 2 | 11.087 | 0.1804 | 1.761 | 872 |
| 4 | 12.167 | 0.3288 | 3.210 | 1032 |
| 8 | 13.979 | 0.5723 | 5.588 | 1352 |
| 16 | 18.528 | 0.8635 | 8.432 | 1960 |
| 32 | 26.623 | 1.2020 | 11.736 | 3144 |
| 64 | 57.166 | 1.1195 | 10.931 | 5679 |

32 worlds gave best measured throughput; 64 worlds fit in memory but were slower.
[Scaling figure](results/earth_articulated/benchmark/scaling.png) and
[sensitivity figure](results/earth_articulated/benchmark/sensitivity.png) preserve
all raw case metadata, including the failed fine-grid case in the CSV.

## Surrogates and differentiation

Separate K6/12D and K8/18D ensembles each use 128 complete Newton trajectories,
all physically valid and feasible. Sampling uses seeded LHS proposals, analytic
rejection and nominal insertion, with a 32-case pilot followed by a 96-case block.
Exact duplicate trajectories stay together; the split is 89/19/20. Normalization,
bootstrap fitting and nearest-training distance cutoff use training data only.
Each ensemble has three 64-wide, three-hidden-layer SiLU networks with positive
physical outputs. Small models train on CPU; the A100 handles physics.

| Model | Test metric | MAE | RMSE | Training-mean predictor RMSE |
|---|---|---:|---:|---:|
| K6 | Mass kg | 0.03864 | 0.04500 | 0.04884 |
| K6 | Estimated pump J | 9.198 | 12.538 | 44.788 |
| K6 | Peak force N | 8.655 | 11.392 | 33.138 |
| K8 | Mass kg | 0.02785 | 0.03398 | 0.03996 |
| K8 | Estimated pump J | 24.140 | 29.654 | 55.184 |
| K8 | Peak force N | 22.628 | 31.082 | 42.322 |

Mass skill is not convincingly better than a mean predictor on 20 held-out cases.
K6 labels count only 16–35 particles at about 0.0123 kg each, so discontinuous
particle membership matters. Ensemble mass spread 0.0111 kg is much smaller than
actual error; disagreement is not a calibrated uncertainty bound. Energy/force
heads improve substantially over the mean predictor.

Observed false-safe predictions are 0/20, but **there are zero actually unsafe
test cases**. Failure recognition on unsafe trajectories is not estimable;
artifacts explicitly record that denominator and caveat. No claim is made that
unsampled points throughout the box are feasible. Bounds, predicted margins and a nearest-training cutoff filter proposals, but
the sparse sample does not establish interpolation support. The unit-box cutoffs
are 0.99816 (K6) and 1.32451 (K8); accepted K6 seed3 proposals are 0.82267–0.99588
from their nearest training point. This is a broad, weak heuristic, not a reliable
extrapolation or uncertainty guard. Actual Newton validation determines acceptance.

Autograd agrees with central differences of the learned objective/analytic spline
regularizer (K6 relative L2 error 2.79e-10; K8 5.95e-10). A separate Jacobian check
also covers all 31 normalized prediction heads, including constraints. These are
surrogate derivatives. Newton MPM, rigid/contact solves, cavity counting and
true feasibility are not differentiated. This is open-loop trajectory search,
not MPC, a calibrated digital twin or a novelty claim.

## Optimization and final validation

The nine K6 comparisons completed under the frozen
[protocol](results/earth_articulated/experiment_protocol.md). Each method uses
168 charged data/search rollouts plus eight common single-world checks. All
final values below come from those checks, not a surrogate prediction or a
batched search score. Lower objective is better.

| Method | Search seed | Objective | Retained kg | Estimated pump J | Peak soil N | Cold cost s |
|---|---:|---:|---:|---:|---:|---:|
| Surrogate | 3 | 0.122603 | 0.443077 | 1032.773 | 330.646 | 402.100 |
| Surrogate | 7 | 0.124173 | 0.443077 | 1038.882 | 327.231 | 402.374 |
| Surrogate | 19 | 0.116219 | 0.455385 | 1026.491 | 324.520 | 401.688 |
| CEM | 3 | 0.113073 | 0.430769 | 963.548 | 319.733 | 510.162 |
| CEM | 7 | 0.132095 | 0.381538 | 975.840 | 356.333 | 510.444 |
| CEM | 19 | 0.134638 | 0.393846 | 995.562 | 349.527 | 509.913 |
| Newton finite differences | 3 | 0.126639 | 0.406154 | 977.332 | 343.383 | 506.432 |
| Newton finite differences | 7 | 0.123705 | 0.443077 | 1019.834 | 359.725 | 510.326 |
| Newton finite differences | 19 | 0.131802 | 0.418462 | 1039.276 | 356.965 | 510.343 |

All nine results are feasible, improve strictly on nominal, and are not nominal
fallbacks. A feasible fallback is always included, so feasibility alone is not
an optimization success rate. Mean objective ± population standard deviation is
0.120999 ± 0.003440 (surrogate), 0.126602 ± 0.009623 (CEM), and
0.127382 ± 0.003347 (finite differences). Three seeds do not establish a reliable
method ranking. The surrogate seeds share one dataset and trained ensemble;
their variation measures search restarts, not training/data uncertainty.

The best surrogate path increases coarse-grid payload from 24 to 37 particles
(0.295 to 0.455 kg), while estimated energy increases 2.3%. Its objective improves
31.8%. CEM seed3 gives the lowest K6 objective, 0.113073. One particle contributes
about 0.00410 to the objective; the difference between these two best methods is
smaller than that. Batched versus single-world differences can exceed method
differences: CEM seed3's best batched score is 0.09869, versus 0.11307 after the
common checks. The nominal N=1 check repeats exactly across searches.

CEM uses seven populations of 24. Newton finite differences use eight initial
points followed by five iterations of 24 central probes and eight line-search
points. Its 0.08 unit-box perturbation is coarse relative to discontinuous mass
labels; the current iterate need not improve monotonically across different
world slots. All observed feasible points remain eligible for final checking.
Surrogate candidates combine multistart Adam iterates and 512 supplemental
uniform points, ranked with constraint and disagreement penalties. Only 40 new
Newton calls are allowed after charging the 128 training trajectories. This is
surrogate-assisted search, not evidence that every selected path came from AD.

Mean newly incurred search/verification time is 216.733 s for the surrogate;
charging its 179.189 s dataset collection and 6.132 s training gives 402.054 s.
CEM and finite differences average 510.173 and 509.034 s. Data collection uses
32 worlds and search uses eight; larger direct-search batches could change this
ranking. Offline collection overlapped CPU replay, whereas online comparisons
and scaling ran with a dedicated GPU. Cold costs sum measured phases, not one
isolated pipeline clock. Times include setup, search, logging and final checks;
Python startup and subsequent summary plotting are excluded. Reusing data does
not erase its cold-start cost.

All sampled and searched cases are feasible. The assumed 5000 N force cap is
well above observed loads, and minimum payload is zero. Thus these experiments
exercise a mass/energy trade with slack constraints, not successful identification
of an active feasibility boundary. The separate pressure-limited diagnostic
demonstrates rejection but is not a held-out safety classifier benchmark.

The extra data-only reference selects the best offline batched sample, then
checks that trajectory at N=1. It adds one call per spline count, outside the
method budgets; the 128 existing data calls are reused. It is a lower-cost
reference, not another 176-call optimizer.

| Common N=1 result | Objective | Retained kg | Estimated pump J | Peak soil N |
|---|---:|---:|---:|---:|
| K6 best offline sample | 0.129897 | 0.381538 | 980.212 | 300.442 |
| K6 best surrogate search | 0.116219 | 0.455385 | 1026.491 | 324.520 |
| K8 resampled nominal | 0.169668 | 0.320000 | 1032.945 | 349.289 |
| K8 best offline sample | 0.151457 | 0.480000 | 1182.818 | 774.723 |
| K8 surrogate search, seed3 | 0.117697 | 0.455385 | 1041.249 | 304.168 |

All three K6 surrogate searches improve on the data-only objective; K8 also
improves on it. These gains use additional surrogate-ranked Newton evaluations,
not AD alone. The K8 search takes 217.454 s newly incurred or 401.442 s with its
data/training charged. It uses separate 18D data/model and a resampled nominal
path/search box. One K8 seed versus three K6 seeds is exploratory and cannot
isolate spline capacity from those other differences.
The lower-cost K6 data-only reference also beats three of six direct-search
outcomes: CEM seeds7/19 and finite-difference seed19. Additional optimization
calls therefore do not guarantee a better result than a sampled trajectory.

The ten comparisons charge 1760 cold-start calls in total. The actual cohort
uses 1504 unique calls: 256 offline trajectories, 1168 new search rollouts and
80 final checks. K6 training data are physically generated once and charged to
each surrogate comparison. The two data-only rechecks, numerical references,
baselines, tuning, scaling and tests are additional experiments, not hidden
search calls. [Accounting JSON](results/earth_articulated/optimization_accounting.json),
[comparison CSV](results/earth_articulated/comparison.csv),
[method summaries](results/earth_articulated/method_summary.csv),
[convergence plot](results/earth_articulated/objective_convergence.png) and
[comparison plot](results/earth_articulated/optimization_comparison.png) contain
the full recorded results. Convergence lines show batched search scores; stars
show final N=1 values after eight additional checks.

Four additional refined runs replay the selected parameters with the same
30 mm/5 ms/0.625 ms/100-iteration numerical reference used for nominal. They
do not optimize again at that resolution. All four pass actual constraints.

| Refined result | Objective | Retained kg | Estimated pump J | Peak soil N |
|---|---:|---:|---:|---:|
| K6 nominal | −0.323999 | 1.848091 | 1095.849 | 964.126 |
| K6 CEM, selected seed3 | −0.341370 | 1.858302 | 1049.153 | 789.163 |
| K6 finite differences, selected seed7 | −0.398194 | 2.088037 | 1125.519 | 1186.524 |
| K6 surrogate, selected seed19 | −0.453669 | 2.251404 | 1141.632 | 979.222 |
| K8 surrogate, seed3 | −0.509388 | 2.430087 | 1165.844 | 1273.244 |

All three selected K6 paths still improve on refined nominal, but their order
changes from CEM/surrogate/FD at coarse resolution to surrogate/FD/CEM here.
This reinforces the absence of a resolution-independent winning method.
CEM's refined gain is mainly lower estimated energy (1049 versus 1096 J) at
nearly unchanged mass; FD and the surrogate gain about 0.24 and 0.40 kg.
K8 has no separate refined nominal check; its row is an additional trajectory
result, not a matched K8 refinement improvement. One finer setting does not
establish convergence. [Refinement CSV](results/earth_articulated/refined_optimization/comparison.csv)
and [raw validation summary](results/earth_articulated/refined_optimization/summary.json)
record all four extra calls and the earlier separate baseline call.

Optimized native recordings are being exported from the saved, accepted
coarse-grid trajectories; rendering adds no physics calls.

## Next experiments

Establish grid/coupling-step and hold-time convergence before comparing small
optimization gains. Collect trajectories near active constraints and test new
soil realizations; the present all-feasible, fixed-soil dataset cannot establish
failure recognition or generalization. Compare new datasets/training seeds and
larger direct-search batches before drawing method or speed conclusions.
Machine-specific work would require measured geometry, inertias, soil behavior,
cylinder pressures/flows, pump efficiency and leakage/idle losses, followed by
separate calibration and validation. A dynamic hydraulic model is future work,
not a feature of this quasi-static study.

## Reproduction and checks

Use `.venv/bin/python`, `requirements-articulated.txt`, the named JSON presets,
and commands in [RUNBOOK.md](RUNBOOK.md). All 22 tests passed in staged runs:
8 articulated checks (7 CPU and one full coupled GPU test) and 14 preserved-task
tests. The 20 original Python source/test hashes
remain unchanged; `pip check` found no broken requirements. Physics validation
includes FK/IK and cylinder Jacobian identities, hydraulic virtual work/holding/
overrunning limits, hand-applied torque/impulse integration, feedback deviation,
static supported-load agreement, independent worlds/reset and graph/eager checks.
A 1 MPa pressure-limited air run demonstrates delivered effort saturation and is
correctly rejected for tracking/flow/lift violations. Four independent review
rounds included geometry, coupling/hydraulics, surrogate labels and final search
accounting/results; identified blockers were fixed and rechecked. Claude Sonnet
approved the final source and quantitative claims. Media/file-integrity closure
is pending the recording export.
