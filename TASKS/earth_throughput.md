# Task: extended articulated GPU throughput study

User request: measure more batch sizes, produce a useful throughput study and
figures, and compare resource use with this VM's GPU and CPU capacity. MVP style.
Keep all existing physics, training, optimization and result files unchanged.

## Batches

1. Inventory and instrument. Record A100/VM CPU/RAM, limits and profiler access.
   Add standalone measurement scripts with exact simulation timing windows,
   external NVML/CPU telemetry and clean process status. Validate against the
   unchanged Environment timer and raw metrics before the main study.
2. Sweep. Three independent process repetitions in seeded randomized blocks at
   1,16,24,32,40,48,64,96,128,256 worlds. Same 7.4 s physics preset and cached setup.
   Separate graph-off checks at 1/32, one-vCPU affinity at 32, and monitoring-off
   control at 1. Preserve invalid outcomes; throughput acceptance requires
   actual numerical and trajectory feasibility. Keep GPU jobs sequential.
3. Profile. Capture short active-dig CUDA timelines at representative counts,
   separately from reported timings. Hardware-counter and CPU-perf access are
   restricted; do not claim measured SM occupancy, FLOPS or DRAM bandwidth.
   Measure idle telemetry before interpreting device utilization.
4. Analyze and review. Plot throughput/latency, efficiency/resource capacity,
   graph/CPU-affinity effects and measured kernel time. Report uncertainty from
   repetitions, exact timing scope, VM capacity and profiling limits. Reproduce
   all CSV/figures from saved artifacts. Fresh reviews and fixes at measurement,
   source, experimental-results and final-report stages; no stage/commit/push.

Outputs: results/earth_throughput/ and earth_throughput_report.md.
Raw data from the earlier corrected study is an historical comparison only.
No numerical parameters or controller tuning are part of this work.

Pre-sweep amendment: the successful 128-world pilot recovers some of the earlier
64-world throughput loss (128/211.715 =0.605 rollouts/s), so include256 worlds
to avoid assuming monotonic decline. This decision precedes the randomized
main sweep. The128-world pilot uses about10 GiB GPU memory, leaving capacity
for this extension. Pilot runs are separate from the measured repetitions.

Capacity-reference addition: after the sweep, run separate FP32 dense matmul
(TF32 disabled) and512 MiB device-copy measurements, plus CPU matmul at1/6/12
threads. These test available hardware capability without claiming they measure
MPM FLOPS or bandwidth. They must not overlap timed physics jobs.

Post-sweep diagnostic amendment: profile40 and48 worlds as well as1/32/128,
because the completed sweep locates its peak/drop there. These additional
profiles are attribution diagnostics, excluded from reported throughput.

Measurement and implementation status: complete;42 timed runs/2313 accepted
world rollouts, five diagnostic profiles, CPU/GPU reference tests, five PNG/SVG
figures, raw data/provenance, three passing analysis tests and artifact validation.
Final independent Claude report/source/figure review approved with no blockers.
Four review stages are recorded under results/earth_throughput/reviews/; minor
final labeling clarifications are applied. All batches are complete.
