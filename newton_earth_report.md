# NewtonEarth: excavation, GPU worlds, and surrogate optimization

This experiment implements a prescribed bucket digging granular soil with
Newton 1.8.0's implicit MPM solver, using Warp 1.20.0 on an NVIDIA A100-SXM4-40GB.
Independent GPU worlds support dataset collection and trajectory search. A small
learned model provides derivatives for optimizing three trajectory parameters;
every selected solution is checked again in Newton.

The experiment demonstrates working simulation and surrogate optimization.
Payload is **not grid-converged**, and the material is not calibrated to a soil
experiment. Improvements below are numerical results for this configuration,
not predictions of field excavation performance. The existing UR10, cable and
pendulum code and results are preserved.

## Physics and measurements

The initial bed is 0.60 × 0.30 × 0.20 m, with density 1600 kg/m³ and total mass
57.6 kg. At 25 mm grid spacing it contains 18,432 computational material points,
eight per cell. These points sample a continuum; they are not individual DEM
grains. Newton's particle volume convention is `(2*radius)^3`.

MPM transfers particle mass and momentum to a background grid, solves grid
motion with constitutive stresses and contact, then transfers the result back
to the particles and updates their internal state. The installed Newton
granular, two-way coupling, and pinch-carry examples informed the implementation;
the first two were executed headlessly before implementing the scene. See
[upstream attribution](licenses/newton_earth_attribution.md).

The bucket consists of four thin closed boxes: floor, back, and two side plates.
Its mouth and top remain open. Its nominal cavity is 0.18 × 0.15 × 0.12 m.
Motion is kinematic: quintic segments prescribe position, pitch, and consistent
linear/angular velocities through settling, penetration, drag, curl, lift, and
final settling. Soil reactions are recorded but do not change the motion.
There is no articulated excavator, hydraulic model, feedback controller, or MPC.

The three parameters and bounds are depth 0.07–0.12 m, cutting angle 5–20°,
and drag distance 0.12–0.24 m. Each rollout takes 4.2 simulated seconds, including
0.6 s initial settling. The baseline is [0.095 m, 12.5°, 0.18 m]. The nominal
step is 10 ms, with 50 fixed implicit iterations, `pic27` collider basis,
friction parameter 0.68, collider friction 0.4, and Young's modulus 10¹⁵ Pa
following the upstream granular setup. These are numerical material choices,
not a verified friction-angle conversion or measured soil properties.

For final bucket pose (R, p), a particle is retained if its center
`R.T @ (x - p)` lies in the strict cavity bounds. Retained mass is the sum of
its particle masses, not all lifted or displaced soil. Contact impulses are
reactions on the collider in world coordinates. For impulse I at position x,
`F = I / dt` and `tau = (x - p) × F`, summed over bucket contacts. We report:

- Peak force: maximum `||F||` during digging through final settling.
- Positive work on soil: `sum(max(0, -F·v - tau·omega) * dt)` over that interval.
  The torque and velocity use the same bucket-tip reference. This is not
  hydraulic energy and excludes negative work recovery.
- Final terrain: maximum particle-center height per horizontal bin, restricted
  to particles below the 0.30 m side-wall top, excluding the lifted load.
- Mass balance, escaped mass, finite states, maximum floor penetration, maximum
  speed, final load velocity, and sparse-grid capacity status.

No particle position projection is applied: such a correction would conceal
contact leakage and omit its impulse from the force/work measurements. A run
is rejected for nonfinite states, excessive escaped mass, floor penetration
greater than half a voxel, or sparse-grid capacity failure. Newton does not
expose a public residual/convergence result here; fixed iteration completion
does not establish solver convergence.

The nominal baseline retains **0.346875 kg**, requires **23.9996 J**, and reaches
**350.308 N**. Including material resting on the plates, the supported load is
0.5125 kg: its 5.0276 N weight agrees with the final mean 5.0386 N downward
reaction within 0.22%. Retained-particle RMS speed is 0.00146 m/s.

[Baseline animation](results/newton_earth/baseline/excavation.gif) ·
[force/work history](results/newton_earth/baseline/force_work.png) ·
[terrain](results/newton_earth/baseline/terrain.png)

The GIF renders recorded Newton particles and poses using Matplotlib. It does
not use Newton's interactive OpenGL viewer. No desktop is required.

## GPU parallelization and numerical sensitivity

Particles are contiguous by world and every collider is world-local.
`separate_worlds=True` isolates the MPM systems even though their coordinate
ranges overlap. Each rollout resets particle positions/velocities, internal
MPM history, contact caches, and output buffers, then recreates settling.
Perturbation tests in both directions leave the unmodified neighboring world's
particle positions exactly unchanged. Repeated reset runs agree within 2 µm.

Single-world and batched layouts use different numerical assembly ordering.
For the baseline at 2–64 worlds, mass differs by −5.41% to +3.60%, work by at
most 1.20%, and peak force by at most 1.06%. Individual particle paths can
diverge much more: a particle can remain in the bucket in one layout and fall
out in another. This is not evidence of inter-world coupling. All final method
comparisons therefore use the same single-world evaluation protocol.

All scaling measurements use CUDA graphs and three complete rollout repeats.
Timers synchronize the GPU and include reset, settling, digging, GPU recording,
and final settling. They exclude setup/JIT/capture, parameter upload, host
copies, and output serialization. A world-step is one physics step in one
independent world; every trajectory contains 420 world-steps.

| Worlds | Median batch time (s) | Trajectories/s | World-steps/s | Measured serial speedup |
|---:|---:|---:|---:|---:|
| 1 | 3.701 | 0.270 | 113.47 | 1.00× |
| 2 | 4.214 | 0.475 | 199.33 | 1.76× |
| 4 | 4.745 | 0.843 | 354.02 | 3.12× |
| 8 | 5.557 | 1.440 | 604.59 | 5.33× |
| 16 | 7.778 | 2.057 | 864.02 | 7.61× |
| 32 | 11.365 | 2.816 | 1182.56 | 10.42× |
| 64 | 27.680 | 2.312 | 971.09 | 8.56× |

Serial comparison actually executes 64 single-world rollouts three times and
uses their cumulative prefixes, in addition to the `N*T(1)/T(N)` estimate.
Setup costs are separately recorded (1.61–11.64 s for these cached cases).
Throughput peaks at 32 worlds. Sampled whole-device GPU memory peaks at
2308 MiB for 32 and 3716 MiB for 64 worlds; Warp pool high-water allocation is
also recorded. Memory sampling is every 200 ms, so it is not an exact peak.
The 64-world slowdown is measured; a kernel-level bottleneck has not been
established by profiling. There is no claim of linear scaling or exhausted
A100 memory. Dataset generation uses the measured best batch size of 32.

| Baseline setting | Retained mass (kg) | Work (J) | Peak force (N) |
|---|---:|---:|---:|
| 50 mm grid | 0.0000 | 22.466 | 473.809 |
| 25 mm grid, nominal | 0.3469 | 24.000 | 350.308 |
| 16.7 mm grid | 0.6704 | 23.875 | 385.202 |
| 5 ms step | 0.3656 | 26.353 | 436.819 |
| 100 solver iterations | 0.3781 | 24.757 | 370.745 |

The 20 ms step was **invalid**: one 3.125 g particle leaked through the floor
and fell 49.7 m. States remained finite, so a finite-only test would miss this
failure. The sensitivity figure marks its raw values as rejected.
Payload is underresolved at 50 mm and has not converged at finer grids; peak
forces are also step-sensitive. The strict cavity definition has another
resolution limitation: expanding all faces by 1 mm changes nominal retained
mass from 0.346875 to 0.493750 kg; 2.5 mm gives 0.500000 kg. The objective always
uses the original strict definition. Supported load is recorded separately.

[Scaling](results/newton_earth/benchmark/scaling.png) ·
[sensitivity](results/newton_earth/benchmark/sensitivity.png) ·
[raw summary](results/newton_earth/benchmark/summary.json)

## Learned model and differentiation

A seeded Latin hypercube pilot of 32 trajectories was inspected before adding
96 trajectories, retaining all pilot records. All **128/128** nominal runs were
valid. The fixed soil realization is seed 42; trajectory sample seeds are 42
and 43. Raw final particles, masses, velocities, and full wrench histories are
saved so labels can be independently recomputed. The dataset took 67.74 s,
including initialization, simulation, host processing, and writes.

A CPU PyTorch 2.9.1+cpu MLP has two 64-unit SiLU layers and predicts terminal
[mass, work, peak force]. Float64 training uses full-batch Adam, training-only
normalization, early stopping, and disjoint trajectory groups: 89 train,
19 validation, and 20 test. Best epoch is 53; training takes 1.30 s.

| Held-out metric | MAE | RMSE |
|---|---:|---:|
| Retained mass (kg) | 0.06934 | 0.08202 |
| Positive work (J) | 0.97495 | 1.24485 |
| Peak force (N) | 36.0138 | 44.1532 |

For comparison, predicting only the training-set mean gives test RMSE
[0.25623 kg, 13.02074 J, 233.80693 N]. Mass predictions remain imperfect.
[Held-out predictions](results/newton_earth/surrogate/heldout_predictions.png)
show prediction accuracy independently of the training loss.

The fixed dimensionless objective is

`J = M / 0.5 kg - 0.1 * W / 25 J - 0.1 * F / 400 N`.

Reference scales were rounded from the nominal baseline before collecting
optimization data. Weights prioritize payload; there is no hard actuator-force
constraint. Earlier baseline/scaling metadata retains unused preselection
scales; all reported comparison objectives use the common formula above.
With frozen network weights, autograd differentiates this objective
through the MLP to the three parameters. Central differences of the surrogate
agree with autograd to maximum relative error 2.91×10⁻¹¹ in the saved check.
This verifies the derivative implementation, not its fidelity to Newton.
Newton's implicit MPM solver itself is not differentiated. Direct Newton
finite differences are perturbation-sensitive: at the baseline, the normalized
drag derivative changes from -0.962 to +0.601 to -0.093 as the perturbation
changes from 0.01 to 0.03 to 0.10. These are finite-scale secants of a contact
simulation, not evidence of a unique smooth derivative.

## Optimization comparison

Every method uses 145 Newton rollouts: 144 data/search evaluations and one
common single-world final check. All methods use identical bounds, objective,
soil, and nominal solver settings. The fixed seeds constitute one experiment,
not a statistical claim that one algorithm generally dominates another.

- CEM uses 16 candidates per generation, nine generations, and four elites.
- Direct Newton finite differences use three normalized perturbation sizes
  (0.01, 0.03, 0.10), each with eight projected updates starting at the baseline.
  Each update costs six full rollouts. Plus/minus probes use the same world
  slot in paired three-world batches. Differences are central in the interior
  and one-sided at clipped boundaries. The returned candidate is the best
  evaluated probe, not an untested final iterate.
- Surrogate optimization uses 16 starts and 250 projected Adam iterations,
  then verifies 16 distinct candidates in Newton. Its budget includes the
  128 training-data calls. Selection considers all available valid Newton
  observations, including training data, before the common final check.

| Method | Mass (kg) | Work (J) | Peak force (N) | Verified J | Physics calls | End-to-end (s) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.346875 | 24.000 | 350.308 | 0.510175 | 1 | — |
| CEM | 0.953125 | 49.463 | 777.168 | 1.514105 | 145 | 91.05 |
| FD | 0.950000 | 54.633 | 858.311 | 1.466890 | 145 | 248.64 |
| Surrogate AD | 0.990625 | 63.060 | 1109.856 | 1.451544 | 145 | 89.08 |

CEM gives the highest verified objective in this run. Newton finite differences
finish second and the surrogate third; the surrogate has the lowest end-to-end
time here by about 2 s versus CEM, which is too small a single-run difference
to claim a reliable timing advantage. FD costs more wall time because its
paired perturbations require 48 successive batches of three worlds.

End-to-end cost includes setup, simulation and intermediate data writes;
surrogate cost also includes dataset generation and training. It excludes
interpreter startup and final plotting. With the existing trained model reused,
surrogate search plus Newton validation takes 20.05 s; the gradient loop alone
takes 0.234 s. These are different accounting questions: amortization is useful
only when the same surrogate and nominal domain can be reused.

The selected surrogate candidate predicts J=1.4795 and obtains J=1.4515 in
the common final Newton check. Its batch search observation was J=1.6541,
showing layout sensitivity beyond the nominal baseline test. Search curves
therefore show batch observations separately from the final single-world
markers. All selected trajectories increase work and force along with payload;
the weighted objective permits that tradeoff.

[Comparison](results/newton_earth/optimization/comparison.png) ·
[search curves](results/newton_earth/optimization/search_curves.png) ·
[optimized excavation](results/newton_earth/optimization/surrogate/best/excavation.gif)

## Additional refined checks

All four refined rollouts passed validity checks. **The method ranking changes:**
the surrogate-selected trajectory gives the highest objective in this setting,
followed by finite differences and CEM. This prevents a resolution-independent
claim that any optimizer is best. All three retain more mass and improve the
objective over the refined baseline, while requiring more work and force.

| Selected trajectory | Refined mass (kg) | Work (J) | Peak force (N) | Refined J |
|---|---:|---:|---:|---:|
| baseline | 0.824074 | 28.880 | 492.552 | 1.409488 |
| cem | 1.281481 | 58.338 | 1160.244 | 2.039548 |
| fd | 1.487037 | 67.731 | 1264.250 | 2.387087 |
| surrogate | 1.644444 | 78.011 | 1539.044 | 2.592083 |

The additional validation took 69.54 s including setup and data
writes; each rollout spends about 14.7 s in the timed physics section.
[Refined comparison](results/newton_earth/optimization/refined_comparison.png).

These four additional single-world rollouts are outside the matched nominal
search budget: one each for the baseline and three selected methods. They use
16.7 mm voxels, a 5 ms step and 100 iterations. They test numerical sensitivity
without retraining or re-optimizing. This is a numerical reference, not physical
ground truth or robustness to a different soil distribution.

## Reproduction, validation, and limits

Use the existing `.venv`; install `requirements-earth.txt` after the existing
`requirements-lock.txt`. The added dependency is CPU PyTorch and its pinned
dependencies; Newton/Warp were not upgraded. Python is 3.12.3, NumPy 2.5.5,
Matplotlib 3.11.2, and the GPU driver is 580.178.04. Configurations, seeds,
software versions, and source hashes accompany saved outputs.

From the repository root:

```bash
bash scripts/run_newton_earth.sh
```

Individual stage commands are in [README.md](README.md). The runner executes
GPU stages sequentially and replaces generated study outputs. Initial kernel
compilation can take longer than the reported cached setup. Generated large
datasets/checkpoints are ignored by Git. Original robot experiments retain
their separate runner and output directory.

The full suite passed: **14 tests in 150.66 s**, including the existing
pendulum/robot/cable tests, trajectory geometry and analytic velocities,
bucket-local mass and signed wrench work, nominal reset/world isolation and
supported-weight balance, graph/eager agreement, synthetic surrogate training
and gradients, and known interior/boundary optimizer solutions.
[Execution log](results/newton_earth/tests_final.log).

Four fresh independent Codex reviews checked physics, batching, dataset/model,
and final optimization/results. The preferred Claude CLI attempt ended with
exit 143 and no report, so Codex provided the independent fallback. Review
fixes corrected a stale terrain artifact and the baseline objective scale in
the report; no remaining blockers were found. Reviews are saved under
[`results/newton_earth/reviews/`](results/newton_earth/reviews/).
All nine original source/test files match their recorded SHA256 hashes.
Dependency consistency (`pip check`), Python compilation, runner shell syntax,
report links and rendered comparison figures were also checked.

This study does not deliver a calibrated excavator controller. Outstanding
research issues are contact/cavity resolution, material calibration, solver
convergence evidence, numerical layout sensitivity, repeated-seed optimization
statistics, and validation under varying soil. Speed/final-curl optimization,
dynamic force-limited bucket control and active learning remain extensions.
The current three-parameter study intentionally keeps physical durations fixed.

A terminal-output surrogate cannot perform MPC by itself. MPC would require a
state-transition model trained on short segments, measured state feedback,
multi-step validation, and receding-horizon execution. Soil stress/history is
latent, so a compact terrain/force observation would need its own sufficiency
study. That extension is not claimed here.
