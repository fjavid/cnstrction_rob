# Articulated excavation: GPU throughput and hardware capacity

Measurements, validation and final independent review are complete.
This extends the historical scaling experiment in `earth_articulated_report.md`;
it does not pool those earlier timings into the new measurements.

## Measured throughput

All 42 runs completed successfully, with 2313/2313 world rollouts passing the
configured numerical and feasibility checks. Each point below has three fresh
process repetitions; values are medians and observed ranges. Measurements were
collected on 6 December 2026 UTC.

GPU memory values are sampled whole-device used memory, including the roughly
520 MiB idle allocation. Resource averages below are medians of the three
per-run time-weighted means.

| Worlds | Batch seconds (median; range) | Rollouts/s | MPM world-steps/s | Timed-window GPU GiB |
|---:|---:|---:|---:|---:|
| 1 | 17.327 (17.322–17.328) | 0.0577 | 85.4 | 1.36 |
| 16 | 34.111 (34.096–34.121) | 0.4691 | 694.2 | 2.39 |
| 24 | 42.579 (42.576–42.598) | 0.5637 | 834.2 | 2.92 |
| 32 | 50.369 (50.301–50.378) | 0.6353 | 940.3 | 3.54 |
| 40 | 57.452 (57.443–57.471) | 0.6962 | 1030.4 | 4.07 |
| 48 | 82.553 (82.520–82.558) | 0.5814 | 860.5 | 4.61 |
| 64 | 110.278 (110.274–110.308) | 0.5804 | 858.9 | 5.76 |
| 96 | 162.664 (162.664–162.706) | 0.5902 | 873.5 | 7.89 |
| 128 | 211.744 (211.709–211.744) | 0.6045 | 894.7 | 10.04 |
| 256 | 414.900 (414.813–414.919) | 0.6170 | 913.2 | 18.48 |

**40 worlds is the best tested batch size:** 0.6962 rollouts/s, 12.06× the
single-world throughput and 30.16% parallel efficiency. It is 9.59% faster than
32 worlds. The 40→48 transition loses 16.49% throughput; 48–256 worlds form a
lower, non-monotonic plateau around 0.58–0.62 rollouts/s. At 256 worlds, throughput
is 11.38% below the 40-world peak despite 6.4× as many worlds. This is an empirical
optimum among the tested sizes, not a universal Newton limit.

Higher throughput still increases latency: 40 worlds take 57.45 s as a batch,
versus 17.33 s for one world. Including trajectory preparation, host copies and
metrics gives 58.97 s and 0.6783 rollouts/s at 40 worlds. Environment construction
and process startup remain outside both figures. The 40-world primary rate is
1030.4 MPM world-steps/s and 4121.7 rigid world-steps/s.

Numerical acceptance remained stable across sizes: maximum tracking error 38.53 mm
(50 mm limit), maximum terminal wall penetration 2.00 mm (6.25 mm limit), and
zero recorded escaped mass or lifted-hold closed-wall crossing mass. Strict
terminal cavity mass ranges 2.129–2.338 kg across replicated worlds. These checks
do not resolve the previous study’s finer-grid or individual-particle-repeatability
limitations. See `physical_summary.csv` for the full per-case ranges.

## Controlled comparisons

| Comparison | Median simulation seconds | Finding |
|---|---:|---|
| 1 world, CUDA graphs on / off |17.327 /110.236| Graphs give 6.36× throughput |
| 32 worlds, CUDA graphs on / off |50.369 /127.665| Graphs give 2.53× throughput |
| 32 worlds, 12-vCPU / 1-vCPU affinity | 50.369 / 50.309 | Pinning changes latency by −0.12% |
| 1 world, monitored / unmonitored |17.327 /17.326| Monitoring changes latency by +0.005% |

The affinity result does not show a benefit from adding host cores. It does not
rule out serial host overhead: process CPU time includes driver wait, and the
loop itself is largely serial. The graph controls demonstrate a substantial
execution-overhead cost when graphs are disabled. Monitoring overhead is below
the observed run-to-run spread.

## Resource use relative to capacity

| Resource | At 40 worlds | Assigned capacity | Interpretation |
|---|---:|---:|---|
| Sampled peak whole-GPU used memory in timed window |4.074 GiB|40 GiB|10.18% used |
| Process CPU time |1.001 thread-equivalents|12 vCPUs|8.34% of assigned CPU-time capacity |
| Mean GPU electrical power |157.2 W|400 W limit|39.30% of power limit, not FLOPS utilization |
| NVML kernel activity |99.68%|100% of sampling time|Busy time, not occupied SM capacity |

At 256 worlds, timed-window GPU allocation is 18.48 GiB (46.20%); the largest
whole-process sampled allocation, including setup, is 18.73 GiB. Maximum process
RSS during the 256-world simulation window is 1.387 GiB, 1.66% of the VM’s 83.46 GiB
RAM. Thus the observed plateau is below GPU/host memory-capacity exhaustion. It
does not rule out a memory-traffic bottleneck. Graph-enabled mean SM clocks are
about 1407–1410 MHz against a 1410 MHz maximum; raw telemetry records clock-event
reasons for inspection.

Both idle baselines settle to 0% GPU activity, 42.827 W and 519.625 MiB allocated
(medians of their last 10 seconds). Whole-device electrical energy per rollout
falls from 1319 J at 1 world to 226 J at 40 worlds, including idle overhead. This
is estimated from GPU power telemetry and is unrelated to the simulated robot’s
hydraulic energy.

## Question and workload

How many independent articulated excavation worlds should share one A100 to
maximize completed simulations per second? Does scaling flatten because the
device runs out of memory, CPU capacity, or something else?

Each world contains the same procedural three-joint excavator, pressure-limited
actuation and two-way Newton MPM soil. The existing physical model is unchanged.
Each rollout covers 7.4 simulated seconds: 0.6 s settling, 6 s trajectory and
0.8 s hold. Numerical settings are 40 mm MPM grid spacing, 5 ms coupling/MPM step,
1.25 ms rigid-body step and 50 MPM iterations. This benchmark is shorter than
the 9.4 s nominal validation cycle. Results apply to this workload and preset.

The sweep has three independent process repetitions at 1, 16, 24, 32,
40, 48, 64, 96, 128 and 256 worlds. Four controls also have three repetitions:
CUDA graphs off at 1/32 worlds, one-vCPU affinity at 32, and monitoring off at 1.
The 42-run order is randomized in three blocks with seed 20261206 and frozen
before measurement. GPU jobs run sequentially, without a viewer or training job.
The 1/32/128-world pilots and custom-config pilot are separate validation data.

## Measurements and acceptance

For batch size N and measured wall time T:

- Throughput: N/T completed world rollouts/s.
- MPM world-steps/s: 1480 N/T. Rigid world-steps/s: 5920 N/T.
- Speedup: (N/T)/(1/T1), relative to a single world on the same GPU.
- Parallel efficiency: speedup/N. This is a scaling measure, not SM occupancy.
- Batch latency: T. Higher aggregate throughput can coexist with higher latency.

The primary timer is the existing `Environment.run` simulation timer: reset,
settling, control, coupled physics, device history logging and final synchronization.
It excludes imports, environment construction, compilation/graph preparation,
trajectory preparation, host copies, metric evaluation and file output. A second
timer covers the full `Environment.run` call, including preparation/metrics, but
still excludes process imports/environment construction and file output. This
second measure is not total CLI/process startup time. Setup and host metric times
are retained separately in `measurements.csv`.

The measurement subclass delegates all physics to the existing environment. Its
clock window must agree with the original timer within 0.5%; the pilot difference
was about 0.001%. A separate process samples NVML and process/host telemetry every
0.2 s. Samples are clipped and time-weighted over the simulation window, with
interpolated boundaries and full coverage required. NVML values are rolling
measurements with sensor lag, so integration and boundary values are approximate.
A 0.3 s post-run dwell keeps
the context alive for the last sample; it is outside both timers. Monitoring-off
controls quantify measurement overhead.

Every reported sample must exit successfully, use the frozen config and physics
source hashes, and pass every world's numerical-validity and trajectory-feasibility
checks. These include finite states, floor/escape and closed-wall containment
checks, terminal wall penetration, tracking and actuator constraints. Passing
these research checks does not establish physical calibration or grid convergence.
The earlier report's finer-grid and particle-repeatability limitations still apply.

Figures show medians and the observed min–max range of three process repetitions,
not confidence intervals. Identical reference trajectories are replicated to isolate batch
size; this does not represent heterogeneous optimizer candidates. Replicated
worlds need not have bit-identical soil outcomes: the original world-index
particle-repeatability limitation remains. `physical_summary.csv` reports
retained-mass variation and maximum tracking/containment errors across worlds. The first-world
pilot reproduces all original scalar physical metrics exactly.

## Assigned hardware and the meaning of capacity

The assigned resources match Google Cloud's `a2-highgpu-1g` configuration.
The saved hardware inventory records:

| Resource | Available capacity / reference |
|---|---|
| GPU | NVIDIA A100-SXM4-40GB, 40 GiB assigned VRAM |
| Power | 400 W device power limit |
| Compute reference | NVIDIA nominal 19.5 TFLOPS FP32; 9.7 TFLOPS scalar FP64 |
| Memory reference | NVIDIA nominal 1555 GB/s HBM2 bandwidth |
| Clocks | 1410 MHz maximum SM; 1215 MHz memory |
| CPU | 12 exposed vCPUs, presented as 6 cores × 2 SMT, Intel Xeon 2.20 GHz |
| RAM | 83.46 GiB visible to Linux |
| CPU limits | All 12 CPUs in affinity; no ancestor cgroup CPU-time quota |

CPU capacity means this VM's assigned vCPU time, not the full physical host.
One CPU-thread equivalent means one second of process CPU time per wall second;
1/12 therefore equals 8.33% of assigned CPU-time capacity. SMT threads are not
equivalent to separate physical cores, so this is not a peak arithmetic ratio.
Host activity and VM steal are reported separately from simulation process time.

NVML GPU utilization measures time when at least one kernel is active. It is
not percentage of peak FLOPS, occupied SMs or useful parallelism. NVML memory
utilization is memory-active time, not achieved GB/s. Allocated VRAM measures
capacity, not memory traffic; low allocation cannot rule out a bandwidth limit.
Power divided by 400 W is a power ratio, not compute efficiency. Sampled device
electrical joules/rollout include whole-GPU idle overhead and are unrelated to
the robot's estimated hydraulic energy. No real-machine energy is measured.

Hardware GPU performance counters are restricted (`ERR_NVGPUCTRPERM`), and CPU
perf sampling is unavailable. The study therefore cannot report measured SM
occupancy, achieved physics TFLOPS or DRAM GB/s. A roofline bottleneck claim would
require those counters or an independently established operation/traffic model.

Separate FP32 matrix-product and device-copy reference tests measure what this
hardware achieves on simple library workloads. FP32 GPU matmul uses CuPy/cuBLAS pedantic math (TF32 disabled);
copy traffic counts one read plus one write of a 512 MiB buffer, larger than the
A100's 40 MB L2. CPU matmul uses 1/6/12 PyTorch threads. These are reference
capability measurements, not estimates of physics utilization or a CPU version
of this MPM simulation. Each reference uses three warmups and seven timed
blocks, averaging three CPU matrix products, five GPU matrix products, or
twenty device copies per block. These within-process blocks differ from the
independent process repetitions used in the main sweep.

## Measured hardware reference capability

These isolated library tests confirm that the assigned hardware can deliver high
arithmetic and transfer rates on suitable workloads. They do not estimate the
physics solver's FLOPs or bandwidth.

| Reference workload | Measured median | Comparison |
|---|---:|---|
| GPU FP32 SGEMM, 8192×8192, pedantic math |19.14 TFLOPS|98.1% of 19.5 TFLOPS nominal FP32 peak |
| GPU 512 MiB copy, read+write accounting |1373.8 GB/s|88.3% of 1555 GB/s nominal HBM2 bandwidth |
| CPU FP32 SGEMM, 4096×4096, 1 thread |0.1305 TFLOPS|Measured VM baseline |
| CPU FP32 SGEMM, 4096×4096, 6 threads |0.7295 TFLOPS|5.59× the 1-thread rate |
| CPU FP32 SGEMM, 4096×4096, 12 threads |0.7329 TFLOPS|Little gain over 6 threads at this matrix size |

The copy payload rate is 686.9 GB/s; the table counts both the source read and
destination write for comparison with HBM traffic. The buffers exceed the A100
L2 cache. Six versus twelve CPU threads reflects the VM's presented 6-core/12-thread
topology and scheduling; twelve logical CPUs do not provide twelve independent
physical-core arithmetic pipelines.

GPU SGEMM uses CuPy 13.6.0 and cuBLAS 12.9 with `CUBLAS_PEDANTIC_MATH`, verified by
`getMathMode`; TF32 is excluded. CPU SGEMM uses the existing PyTorch 2.9.1+cpu build.
All matrix products with all-ones inputs and device copies passed exact result checks. The
initial PyTorch-CUDA reference attempt failed before producing measurements;
its log/status are retained, and the successful CuPy retry is recorded separately.
Newton/Warp physics already ran on CUDA and its packages were not replaced.

## CUDA timeline diagnostics

Nsight Systems captures 20 coupled steps at simulation t=3.0 s (0.1 simulated
seconds of active digging), with CUDA graph-node tracing. Profiles are separate
from throughput measurements because tracing changes timings. GPU activity is
the union of kernel, copy and memset intervals inside the NVTX range; overlapping
operations are not double counted. Kernel breakdowns use summed kernel duration,
clearly distinguished from elapsed wall time. CUDA API durations can overlap
GPU work and must not be added to GPU durations. API interval unions also avoid
double counting nested runtime/driver records. Node tracing inflates launch API
time; those percentages are not estimates of production launch overhead.

The five diagnostic profiles use the same 20-step window. Counts 40 and 48 were
added after the sweep located its peak/drop there; profile timings are not pooled
with the 42 throughput runs.

| Worlds | Traced window ms | GPU-active interval union | GS summed ms (% of kernels) | Voxel-coordinate summed ms |
|---:|---:|---:|---:|---:|
| 1 | 285.9 | 85.2% | 145.1 (61.6%) | 3.2 |
| 32 | 770.6 | 94.4% | 294.5 (41.2%) | 98.7 |
| 40 | 875.7 | 95.1% | 315.1 (38.4%) | 123.3 |
| 48 | 1241.6 | 96.6% | 595.3 (50.2%) | 148.0 |
| 128 | 3096.2 | 98.7% | 1570.5 (51.9%) | 394.5 |

The GS kernel launches 8000 times per profile. At 1 world it uses 216 blocks × 16
threads; at 32/40/48/128 it uses 216 × 64. Across the 40→48 transition, its summed
duration rises from 315.1 to 595.3 ms (88.9%), even though world count rises only 20%.
This accounts for 76.7% of the increase in summed kernel duration in this window.
The measured drop therefore corresponds primarily to a GS cost increase here.
The fixed grid and per-thread work loops are a plausible mechanism, but active
color-block counts and hardware counters were not measured, so cache effects,
load imbalance and instruction dependencies are not separately identified.

Voxel extraction is also material: its summed duration grows from 3.16 ms at 1
world to 394.50 ms at 128. Warp launches 512 threads for every supplied NanoVDB
leaf; excess blocks return when their leaf index exceeds the actual count.
Newton’s default rebuildable-grid configuration reserves a worst-case leaf count.
For example, one 40-world voxel-extraction launch has 5,242,880 blocks. The trace
and installed-source excerpts identify capacity-related bookkeeping work; they
do not measure the number of active leaves or establish a safe smaller capacity.
See `voxel_launch_source.txt`, `voxel_launch_evidence.json` and the per-profile
`voxel_launch_geometry.csv` files.

For one 216 × 64 GS invocation, 432 launched warps represent at most 6.25% of the
A100’s chip-wide 6912 architectural resident-warp slots (108 SMs × 64 warps/SM).
This is a static launch-budget bound, not measured occupancy, whole-simulation
utilization or a percentage of FLOPS/bandwidth. Other concurrent work can occupy
additional slots, and few warps can still saturate a particular pipeline. The
bound does not prove that increasing the launch grid would improve performance.

## Solver structure and remaining uncertainty

The installed Newton method `_RheologySolver._gs_launch_dimensions` limits the
GS launch to twice the GPU SM count and at most 64 threads per block. The kernel
then processes additional color blocks in a grid-stride loop. Its launch size
uses allocated capacity, so the maximum can be reached before peak throughput.
The colors themselves execute sequentially. Source excerpts and hashes are saved
in `mpm_launch_source.txt` and `mpm_launch_evidence.json`.

This supplies a software mechanism for diminishing returns: once the launch stops
growing, extra worlds add work inside existing threads. It does not by itself
explain a local throughput decline. Cache behavior, imbalance, memory traffic,
dependencies and costs in other kernels remain possible contributors. A causal
claim that a larger launch would improve performance would require a separate
launch-policy experiment and renewed physical validation.

## Validation and review evidence

The sweep and each of its 42 workers exited 0. All 2313 worlds are valid/feasible;
all 39 monitored runs have full telemetry coverage and only one sampled GPU
compute process each. Both idle baselines cover 29.90 s. The largest difference
between the instrumented window and the original timer is 0.00156%. All 22
articulated physics source files retain their frozen hashes.

Five separate profile runs and the full CPU/GPU reference tests completed.
`validation.json` verifies the saved protocol/config/source/affinity/metrics and
figures; `analysis_test_process.json` records a clean 3/3 CPU test pass and source
hashes. `followups_retry_process.json` records the successful reference/analysis
pipeline. The earlier CPU-only-PyTorch failure remains in `followups.log` and
`followups_process.json`; it is not counted as a successful reference result.
Independent review evidence is under `reviews/`.
Four independent review stages covered hardware interpretation, instrumentation,
analysis and final results. The final fresh Claude Sonnet review approved the
source, report and five figures without blockers. It inspected saved artifacts
but did not execute tests, query hardware counters or inspect raw SQLite traces.
Its minor memory/power labeling and machine-type provenance suggestions are
reflected above; the complete scope and limitations are in `reviews/04_final_review.md`.

## Result files and reproduction

All new artifacts live under `results/earth_throughput/`:

- `protocol.json`, `frozen_config.json`, `hardware.json`, `vendor_capacity.json`:
  experiment design, source hashes and capacity evidence.
- `runs/*/measurement.json`, `telemetry.csv`, `status.json`, `run.log`:
  physical metrics, timing, raw samples and process status for every repetition.
- `measurements.csv`, `case_summary.csv`, `physical_summary.csv`, `completion.json`: analyzed raw runs,
  per-case summaries and verification against the entire planned schedule.
- `throughput.png` / `.svg`, `hardware_capacity.png` / `.svg`,
  `graph_cpu_controls.png` / `.svg`: performance and capacity comparisons.
- `profiles/n*/profile.nsys-rep`, `profile.sqlite`, `operations.csv`, `summary.json`:
  raw and analyzed timelines; `profiles/cuda_profile.png` / `.svg`: comparison.
- `idle_before.csv`, `idle_after.csv`, `capacity_calibration.json`: idle readings
  and separate hardware reference tests (`capacity_calibration.png` / `.svg`).
- `validation.json`, `analysis_tests.xml`, `analysis_test_process.json`,
  `followups_retry_process.json`: final verification and process evidence.
- `reviews/`: independent review evidence and fixes.

Run from the repository root using the existing articulated environment;
`requirements-throughput.txt` adds telemetry and the CUDA reference-test packages. Use a new output directory for a fresh sweep;
resuming an existing directory requires exactly the saved script/config/schedule.

```bash
.venv/bin/python -m pip install -r requirements-throughput.txt
.venv/bin/python scripts/study_articulated_throughput.py sweep --controls --output results/earth_throughput_repeat
.venv/bin/python scripts/analyze_articulated_throughput.py --root results/earth_throughput_repeat
.venv/bin/python scripts/calibrate_throughput_capacity.py --output results/earth_throughput_repeat/capacity_calibration.json
.venv/bin/python -m pytest tests/test_throughput_study.py -q
```

Run profiles separately after all throughput jobs finish. This wrapper saves
command logs and actual return codes and exports the SQLite traces. Successful
profiles can be reused; partial/failed captures remain available for inspection.

```bash
.venv/bin/python scripts/profile_articulated_throughput.py --worlds 1,32,40,48,128 --output results/earth_throughput_repeat/profiles
.venv/bin/python scripts/analyze_articulated_profiles.py --root results/earth_throughput_repeat/profiles
.venv/bin/python scripts/analyze_articulated_throughput.py --root results/earth_throughput_repeat
.venv/bin/python scripts/validate_throughput_study.py --root results/earth_throughput_repeat
```

Vendor references: NVIDIA A100 Tensor Core GPU datasheet (40 GB SXM column),
Google Compute Engine A2 machine types, and NVIDIA `ERR_NVGPUCTRPERM` documentation.
Exact URLs are retained in `vendor_capacity.json`.
