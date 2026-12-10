# Newton/Warp robotics experiment report

Newton 1.8.0 and NVIDIA Warp 1.20.0 run both robot tasks in this repository.
UR10 reaches 2.19 million world physics steps per second at 1,024 worlds on an
A100 with CUDA graphs. The Franka cable baseline reaches the target while held
but loses placement during release. Changing contact friction from 1.0 to 0.2
reduces final midpoint error from about 109 mm to 1.24 mm in three identical-input
repeats. This is a simulation result; it does not establish a physical friction value.

## Reproduce

Follow [README.md](README.md) to install the pinned packages into `.venv/`.
The commands below run from the repository root. New output paths preserve the
recorded experiment suite.

```bash
# Baseline release failure and one-parameter improvement
.venv/bin/python -m newton_demo.cable --device cuda:0 --graph on --output results/reproduce/baseline
.venv/bin/python -m newton_demo.cable --device cuda:0 --graph on --friction 0.2 --output results/reproduce/friction_low

# Full repeated suite, figures, animations, and tests
bash scripts/run_experiments.sh results/reproduce/full
```

[demo.md](demo.md) gives a five-minute presentation. The saved
[baseline animation](results/final/plots/cable_failure.gif) and
[improved animation](results/final/plots/cable_success.gif) show cable centerlines
and the gripper TCP; they are trajectory visualizations, not photorealistic renders.

## Measurement conditions

The machine runs Linux x86-64 with 12 logical CPUs and an NVIDIA
A100-SXM4-40GB, driver 580.178.04. Packages are Python 3.12.3, Newton 1.8.0,
Warp 1.20.0, MuJoCo/MuJoCo Warp 3.17.0, NumPy 2.5.5, and Matplotlib 3.11.2.
Exact dependencies are in [requirements-lock.txt](requirements-lock.txt).
Robot assets use Newton's pinned revision
`ac1f172b6f53915f9b81aa9ccd765ae792cc264c`.

UR10 uses MuJoCo Warp on CPU and GPU, with contacts disabled. Every replicated
world gets the same initial state and joint reference. Seeds 0, 1, and 2 vary
reference phases between repeats. Control is fixed at 50 Hz, with 0.5 rad
sinusoids at 0.25 Hz and position gains 500/50. Each measurement covers four
simulated seconds after five warm-up control frames.

Franka uses a MuJoCo Warp arm, a VBD cable with 19 rod segments, IK, and
bidirectional lagged proxy coupling. Arm motion drives cable contacts; proxy
wrenches return to the arm on the next coupling step. Control stays at 60 Hz.
Each cable measurement covers eight simulated seconds after five warm-up frames,
including the seven-second approach/grasp/transfer/release/retract trajectory.
The last recorded state is at 8.083 s. Main sensitivity repeats have identical
inputs. Separate perturbation cases vary the initial cable Y offset with three
seeds while retaining the same trajectory.

All benchmark processes run sequentially. JIT compilation, graph capture, first
graph launches, and warm-up are outside measurement. GPU synchronization brackets
the timer. Timed work includes control, physics, and device trajectory recording;
host copies and disk writing follow timing. Latency means average wall time for
one control frame across the whole batch. A world-step is one physics substep
for one world. Reported GPU memory is the Warp pool high-water mark, including
setup; allocations outside that pool are excluded.

## Numerical validation and UR10 scaling

The Newton Featherstone pendulum's angle RMSE decreases from 4.55e-4 rad at a
20 ms step to 5.35e-5 rad at 2.5 ms. The intermediate errors at 10 and 5 ms are
2.23e-4 and 1.10e-4 rad. This is approximately first-order convergence against
the small-angle solution, including the bob's rotational inertia. It checks this
pendulum setup and measurement, not every solver used by the robot tasks.

UR10 scaling results below are medians of three repeats at a 2 ms physics step.

| Device | Worlds | Graph | World-steps/s | Control-frame latency (ms) | Warp pool (MiB) |
| --- | ---: | :---: | ---: | ---: | ---: |
| CPU | 1 | off | 208 | 48.02 | — |
| CPU | 4 | off | 833 | 48.01 | — |
| A100 | 1 | off | 163 | 61.50 | 37.83 |
| A100 | 1 | on | 2,934 | 3.41 | 37.83 |
| A100 | 16 | on | 46,019 | 3.48 | 38.40 |
| A100 | 64 | on | 172,058 | 3.72 | 40.24 |
| A100 | 256 | on | 591,209 | 4.33 | 51.10 |
| A100 | 1,024 | off | 163,900 | 62.48 | 95.82 |
| A100 | 1,024 | on | 2,191,807 | 4.67 | 95.82 |

Graph replay improves measured throughput by 18.0x at one world and 13.4x at
1,024 worlds. At 1,024 worlds the graph run advances every world at 4.28 simulated
seconds per wall second. Eager single-world GPU execution is slower than CPU
here. The large benefit of graph replay and nearly constant eager batch latency
indicate that dispatch overhead matters for these small per-world models.
See [the scaling figure](results/final/plots/ur10_scaling.png) for all world counts.

At one world, mean tracking RMSE across phases is 0.079388, 0.079192, and
0.078800 rad for 1, 2, and 4 ms physics steps, respectively. CPU and GPU results
agree to the reported precision. The smaller step does not improve this
tracking metric. The change across the sweep is less than 1%; these runs do not
separate integration error, finite control rate, gravity response, and controller
lag. GPU graph latency is 6.45, 3.41, and 1.86 ms per control frame, respectively.
The default 2 ms step is a useful demonstration setting; this sweep provides
no tracking-based reason to pay for 1 ms. The
[accuracy figure](results/final/plots/ur10_accuracy.png) shows mean and standard
deviation over reference phases, not confidence bounds on physical accuracy.

Nsight Systems 2025.1.3 captured a separate 256-world graph run for one simulated
second: 50 graph launches and 500 physics substeps. The captured CUDA API range
contains no graph instantiation/upload or host trajectory copies. The largest
kernel-time shares are kinematics (9.7%), composite-rigid-body accumulation
(9.5%), backward force accumulation (7.6%), subtree center-of-mass accumulation
(6.3%), and center-of-mass velocity (6.0%). Work is distributed across many small
rigid-body kernels. The profile supports investigating dispatch and articulated
dynamics before optimizing the small target-generation kernel. Node tracing adds
overhead; throughput numbers above come from the unprofiled suite.
The [trace](results/final/profile/ur10.nsys-rep) and
[kernel summary](results/final/profile/stats_cuda_gpu_kern_sum.csv) are saved.

```bash
nsys profile --trace=cuda --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
  --output=results/reproduce/profile \
  .venv/bin/python -m newton_demo.ur10 --device cuda:0 --graph on \
  --world-count 256 --duration 1 --profile --output results/reproduce/profile_run
```

## Cable placement and sensitivity

Success requires midpoint XY error at most 10 mm, at least 30 mm of observed
lift, completion of release/retraction plus 0.5 s, both finger joints open at
least 30 mm, TCP clearance at least 50 mm, midpoint resting height within 5 mm
of the surface plus cable radius, and every cable center moving at most 20 mm/s
over the last 0.5 s. Saved states must be finite. Simulation execution status
and manipulation success are separate fields.

All rows use the same trajectory and initial position. Values are medians of
three runs; the error range shows all repeats. Runtime covers eight simulated
seconds. Baseline uses 10 substeps and 20 VBD iterations. Stretch and bending
sweeps leave shear, twist, and damping fixed.

| Setting | Success | Final XY error (mm), range | Wall time (s) | Max joint gap / segment length (%) |
| --- | :---: | ---: | ---: | ---: |
| Baseline (friction 1.0) | 0/3 | 108.90 (106.80–109.08) | 13.24 | 14.19 |
| Half step (20 substeps) | 0/3 | 60.63 (60.29–60.90) | 25.39 | 14.26 |
| Double step (5 substeps) | 0/3 | 104.82 (73.12–111.22) | 7.15 | 12.74 |
| Friction 0.2 | 3/3 | 1.24 (1.24–1.24) | 13.03 | 13.46 |
| Friction 2.0 | 0/3 | 119.26 (118.65–119.51) | 13.28 | 15.26 |
| Stretch stiffness 0.5× | 0/3 | 97.50 (97.00–98.05) | 13.12 | 16.20 |
| Stretch stiffness 2× | 0/3 | 106.75 (70.80–107.84) | 13.23 | 12.93 |
| Bending stiffness 0.5× | 0/3 | 100.78 (98.49–103.87) | 13.30 | 13.96 |
| Bending stiffness 2× | 3/3 | 6.31 (6.11–6.88) | 13.00 | 14.02 |
| VBD iterations 10 | 0/3 | 53.79 (34.37–80.33) | 9.05 | 27.20 |
| VBD iterations 40 | 0/3 | 10.23 (10.11–51.73) | 21.65 | 13.39 |

Doubling bending stiffness also succeeds in all three repeats, with a median
6.31 mm error. Friction 0.2 gives the smallest error among the tested settings.
Halving the physics step roughly doubles runtime and reduces the placement miss,
but does not resolve it. Doubling the step lowers runtime while increasing the
largest sampled ground penetration from 0.190 to 0.845 mm across repeats.
Some identical-input GPU repeats diverge in their contact trajectories; seeded
inputs do not guarantee bitwise-identical contact outcomes. The figures retain
this variability. See [cable sensitivity](results/final/plots/cable_sensitivity.png).

In the first baseline repeat, the midpoint is 1.235 mm from the target at 5.5 s.
At 6.5 s it is 43.2 mm away. At 7 s its height is 0.350 m, about 94 mm above
resting height, during gripper retraction. It finally rests 108.9 mm from the
target. With friction 0.2 it stays near the target after release: 1.240 mm at
6.5 s and 1.241 mm at 8 s. End-effector tracking RMSE barely changes:
37.501 versus 37.465 mm. The same prescribed motion and nearly unchanged arm
tracking support contact retention during release as the explanation for the
placement degradation.

The unmodified Newton 1.8.0 example also passes its placement assertion at
330 frames (5.5 s, still held) and fails after 480 frames (8 s, after release),
missing by about 105 mm. The logs are linked in
[upstream_checks.json](results/upstream_checks.json). This preserves and diagnoses
an upstream baseline behavior instead of changing it invisibly.

Friction changes together on the cable, gripper, and working surface. The
experiment therefore does not identify which individual contact pair dominates.
The result recommends `--friction 0.2` for this simulated demo, while keeping
the original baseline in `configs/cable.json` for reproduction. It is not a
recommendation to assign 0.2 to an unmeasured physical cable.

Initial offsets sampled from ±2 mm were +0.548, +0.047, and −0.954 mm for
seeds 0, 1, and 2. Each friction setting used the same three offsets.

| Friction with seeded offsets | Success | Median final error (mm) | Observed range (mm) |
| --- | :---: | ---: | ---: |
| 1.0 | 0/3 | 105.844 | 104.360–108.147 |
| 0.2 | 3/3 | 1.232 | 1.228–1.251 |
| 2.0 | 0/3 | 118.877 | 118.063–119.946 |

Friction 0.2 succeeds in all six runs across the unperturbed and perturbed
groups. The tested offsets support the demonstration setting, but cover only a
small part of possible initial conditions. See the separate
[perturbation figure](results/final/plots/cable_perturbations.png).

## Evidence, limits, and follow-up

Benchmark JSON, CSV, logs, and trajectories are under [results/final](results/final).
Each run records configuration, hardware, versions, source hashes, and a replay
command. [Earlier replay commands](results/final/command_metadata_correction.json)
were corrected from Python file paths to
equivalent module invocations; those records retain the original field and are
marked `command_reconstructed`. The original numerical data and source hashes
are preserved. The only `common.py` change during the suite corrected invocation
metadata; plot edits changed labels and selected the baseline for the failure
animation. Simulation and measurement formulas remained fixed.

The metric named `maximum_relative_segment_stretch` is a sampled adjacent-rod
endpoint gap divided by rest segment length. It includes shear separation and
is not a measurement of pure axial material strain. Capsule-ground penetration
is computed from analytical geometry at recorded 60 Hz frames. Substep extrema
and gripper penetration are unavailable. These are numerical diagnostics, not
contact-force or physical-accuracy validation. Lagged proxy coupling can
introduce force-feedback delay; the study does not quantify its physical error.

The complete suite finished with 15 CPU UR10, 39 CUDA UR10, and 42 CUDA cable
runs, all finite, plus four pendulum time steps. Nine cable runs met the full
manipulation criteria; the other 33 recorded task failures. All seven tests passed,
including CPU execution, pendulum convergence, physical release criteria, and
CUDA graph/eager state and applied-target equivalence with odd substeps.
An independent calculation from all 96 saved trajectories verified the reported
metrics, timing numerators, and timestamps; see
[verification.json](results/final/verification.json). All five simulation and
benchmark module hashes match the current files. The seven PNG figures were
visually checked, and both saved GIFs contain 120 frames from their documented
source cases.
Four fresh Claude reviews are documented in [the review summary](results/reviews/summary.md).
The final review found no blockers and independently checked the numerical claims.

Linux CPU and CUDA headless paths were exercised. A short coupled CPU cable run
completed, but full cable CPU/GPU equivalence was not established. macOS and the
interactive OpenGL window were not tested on this machine. No real cable or robot
ground truth was available. Three offsets are a sensitivity check, not a robust
success-rate estimate.

For solver-maintainer follow-up, send the 480-frame upstream command and failure
log, pinned versions/assets, baseline and friction-0.2 trajectories, and saved
configuration. Isolate cable–gripper and cable–surface friction separately and
inspect contact impulses during 5.5–7 s before attributing the behavior to a
specific solver defect. Physical deployment additionally needs measured material,
friction, and robot tracking data.
