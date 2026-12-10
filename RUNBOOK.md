# Runbook

Commands and operating procedures for this repo.

## Environment

<!-- How to get a working environment: interpreter, virtualenv path, install
command. Agents use the exact interpreter named here. -->

Use `.venv/bin/python` for every command. Install dependencies with
`.venv/bin/python -m pip install --no-cache-dir -r requirements.txt`, then
`.venv/bin/python -m pip install --no-deps --no-build-isolation -e .`.
See `README.md` for platform details and interactive viewer setup.

## Tests

<!-- The targeted command and the full command, with expected runtime, so an
agent can choose the cheap one during development and the slow one before a
handoff. -->

```bash
# targeted analytical validation
.venv/bin/python -m pytest -q tests/test_smoke.py::test_pendulum_converges

# Original CPU checks (about 20 seconds with warm compilation caches)
.venv/bin/python -m pytest -q tests/test_smoke.py -k 'not cuda_graph'

# Full suite, including NewtonEarth GPU isolation and graph checks (several minutes)
.venv/bin/python -m pytest -q
```

## Common tasks

<!-- Build, lint, format, run, evaluate. One line each. -->

```bash
# Complete the planned experiment sequence
bash scripts/run_experiments.sh results/final

# Separate construction study; includes Newton finite differences and refined checks
bash scripts/run_newton_earth.sh

# A single coupled GPU task
.venv/bin/python -m newton_demo.cable --device cuda:0 --graph on

# Rebuild figures from recorded results
.venv/bin/python -m newton_demo.plot --input results/final
```

The first run compiles Warp kernels and can take several minutes. Inspect the
individual `run.log` and `metrics.json` files for benchmark failures or skipped
capabilities. Keep GPU benchmark processes sequential for useful timing comparisons.

## Generated artifacts

Git contains source, configuration, plans and written reports. `results/`,
datasets, checkpoints, recordings, profiler traces and logs are ignored.
Commands that inspect or summarize saved artifacts require the corresponding
simulation/data-generation commands first. Historical paths in the reports
refer to local experiment outputs, not files included in a fresh clone.

## Articulated excavation

Use `.venv/bin/python` and `requirements-articulated.txt`. The primary spec is
`SPECS/newton_earth_articulated_plan.md`; model assumptions are documented in
`docs/earth_articulated_physics.md`. Do not change the old bucket-only task to
run the articulated experiment.

```bash
.venv/bin/python -m newton_demo.earth_articulated.cli simulate --output results/earth_articulated_corrected/my_run
.venv/bin/python -m newton_demo.earth_articulated.cli plot --run results/earth_articulated_corrected/my_run
.venv/bin/python -m newton_demo.earth_articulated.cli replay --run results/earth_articulated_corrected/my_run --viewer gl --record
.venv/bin/python -m newton_demo.earth_articulated.cli validate --check physics --output results/earth_articulated_corrected/my_physics_check
.venv/bin/python -m newton_demo.earth_articulated.cli validate --check worlds --output results/earth_articulated_corrected/my_world_check
.venv/bin/python -m newton_demo.earth_articulated.cli benchmark --config configs/earth_articulated/benchmark.json --output results/earth_articulated_corrected/my_benchmark
```

Physics requires CUDA. One process owns GPU physics at a time. Native GL uses
headless software EGL device1 on this cloud host; replay is CPU rendering of
saved actual poses/particles. Keep rendering/training out of dedicated timing
runs. A failed sparse-grid capacity check is a failed run, not a data label.
Fine-grid leakage or other numerical failures remain visible in result metadata.
World validation writes both the original particle-label repeatability result
and the separately amended aggregate/isolation assessment. Passing the latter
does not erase a failed particle-label check or demonstrate convergence.

Training/reproduction uses two Latin-hypercube blocks, not one combined LHS:

```bash
.venv/bin/python -m newton_demo.earth_articulated.dataset --samples 32 --world-count 32 --seed 42 --output results/earth_articulated_corrected/pilot_k6
.venv/bin/python -m newton_demo.earth_articulated.dataset --samples 128 --world-count 32 --seed 43 --pilot results/earth_articulated_corrected/pilot_k6 --output results/earth_articulated_corrected/dataset_k6
.venv/bin/python -m newton_demo.earth_articulated.surrogate --dataset results/earth_articulated_corrected/dataset_k6 --output results/earth_articulated_corrected/surrogate_k6 --seed 7
.venv/bin/python scripts/run_articulated_searches.py --seeds 3,7,19
.venv/bin/python -m newton_demo.earth_articulated.reporting
```

For K8, add `--num-spline-points 8` to both collection commands and use separate
`pilot_k8`, `dataset_k8`, `surrogate_k8` paths. Run its search with
`--spline-count 8 --methods surrogate --seeds 3`. The default FD budget formula
is sized for K6; changing dimensions requires compatible probe count/batch and
budget settings, rather than silently reducing its number of Newton calls.
Search `--resume` skips completed summaries only; reuse the same source/config
and checkpoint. Change output root for a new experiment. Do not train one model
across arbitrary machine parameters or spline dimensions without adding those
features and regenerating the dataset.

After searches complete, compare selected paths at the already tested numerical
reference and build final summaries:

```bash
.venv/bin/python -m newton_demo.earth_articulated.refine
.venv/bin/python -m newton_demo.earth_articulated.reporting
.venv/bin/python -m pytest tests/test_earth_articulated.py tests/test_articulated_leakage.py tests/test_articulated_reconciliation.py -q
.venv/bin/python -m pytest tests/test_newton_earth.py tests/test_smoke.py -q
```

The first command requires a saved `refined_baseline/config.json` under the
selected root. That baseline uses 30 mm grid, 2.5 ms coupling, 0.625 ms rigid step,
100 MPM iterations and32768 cells per world, with all physical parameters and
9.4s horizon unchanged. Use a config JSON overriding those five simulation keys
and run `cli simulate` to reproduce it. Validation is additional compute, not
part of the168-call search budget. Do not interpret a coarse-grid improvement
as a converged physical result when the reference disagrees.

The exact reference preset is now also provided, so its baseline command is:

```bash
.venv/bin/python -m newton_demo.earth_articulated.cli simulate --config configs/earth_articulated/refined.json --output results/earth_articulated_corrected/refined_baseline
```

Every new saved run includes `parameters.json` (one vector per simulated world).
To rerun an optimized trajectory with actual physics, use its saved configuration
and parameters, then plot or record the result:

```bash
.venv/bin/python -m newton_demo.earth_articulated.cli simulate --config results/earth_articulated_corrected/optimization_k6/surrogate_seed3/best/config.json --parameters results/earth_articulated_corrected/optimization_k6/surrogate_seed3/best/parameters.json --output results/earth_articulated_corrected/reproduced_best
```

A one-dimensional JSON vector is also accepted and replicated over the requested
world count. Native live path overlays use that same supplied vector. Changing
objective weights alone does not require retraining physical metric predictions;
changing the machine/material/trajectory representation does.

An extra data-only reference isolates the benefit of optimization beyond picking
the best offline sample; it reuses data and adds one N=1 call per spline count:

```bash
.venv/bin/python -m newton_demo.earth_articulated.refine --data-only
```

These are additional reference calls, outside each 176-call method comparison.
Do not combine results with different objective weights/machine/material/hydraulic
settings in one comparison root; the report command checks those sections.

After all nine K6 searches and numerical-reference checks are complete, export
actual recorded motion (no additional physics calls):

```bash
.venv/bin/python -m newton_demo.earth_articulated.deliver
```

This selects the best verified K6 surrogate run and the best verified K6 run
across methods, writes selection metadata and physical plots, renders native
Newton GL recordings, and decodes all videos as a file-integrity check.
If a feasible K8 search exists, it also exports `optimized_k8/recording/`.
`baseline_vs_surrogate.mp4` places the unchanged baseline on the left and the
best surrogate result on the right, using equal cameras/timestamps/frame rates.
Selection is best-of-seeds for a demo; method comparisons report all seeds.
An interrupted export can be resumed with the same command: it reuses a video
only when the raw trajectory hash, completion metadata and full decoded frame
count match. This applies to the unchanged camera/export settings of this study;
use a new output directory when changing visualization settings.
These are nominal-preset selections. All four selected paths fail at least one
constraint in the current finer-reference check, and the K8 nominal is invalid.
Completion of a simulation command is not a feasibility certificate: inspect
`valid_physics`, `feasible` and `failure_reasons` in `metrics.json`. Invalid
baselines keep a null objective and undefined improvement in the summary.

Regenerate comparison/diagnostic figures and CSVs without any new physics:

```bash
.venv/bin/python -m newton_demo.earth_articulated.reporting
.venv/bin/python scripts/plot_articulated_reconciliation.py --run results/earth_articulated_corrected/optimized_surrogate
```

Reporting includes fixed-phase comparisons, strict cavity/inner-skin counts,
objective terms, new-proposal feasibility and seeded proposal-origin attribution.

Search settings can be changed without retraining physical predictions. Pass
`optimize --search-config path.json` with, for example:

```json
{"optimization": {"fd_steps": 8, "newton_search_budget": 264},
 "surrogate": {"optimizer_restarts": 32, "optimization_steps": 200}}
```

The FD example obeys `8 + 8*(24+8) = 264` for K6. CEM budgets must divide its
population size; every physical batch is charged. Only `optimization` settings
and the surrogate's restart/step/margin search settings are accepted here.
Machine, material, trajectory representation and model architecture remain tied
to the dataset/checkpoint. `cli optimize --config` is an alias for this search
config; it does not silently override the physics of a trained surrogate.
The frozen comparison protocol uses the nominal defaults, not these examples.


Check preserved sources and the completed delivery without running physics:

```bash
.venv/bin/python scripts/validate_articulated_delivery.py --sources-only
.venv/bin/python scripts/validate_articulated_delivery.py
.venv/bin/python scripts/validate_articulated_delivery.py --run-tests
```

The full check reads the saved clean pytest process status/JUnit report, all
ten search summaries, invalid K8 nominal, refined failures and native recordings.
It checks the generated reporting outputs, including the null nominal; it does
not invoke `reporting.report()` or create a synthetic reporting test case.
It decodes every MP4 and rechecks raw-state hashes. Add `--run-tests` to
rerun the full CPU/GPU suite and record its actual process exit status; run this
without concurrent GPU experiments or rendering. It writes
`results/earth_articulated_corrected/final_validation.json`; it does not replace
physical validation or establish numerical convergence.


## Articulated GPU throughput study

See `earth_throughput_report.md` for the complete protocol, timing scope and
reproduction commands. All GPU jobs must run sequentially for comparable timings.
The measurement driver freezes its resolved config, script and physics hashes;
reuse an output directory only to resume that exact protocol. Use a new directory
for a changed experiment. `requirements-throughput.txt` adds NVML/psutil/NVTX and
CuPy CUDA 12 reference tests inside .venv; the installed CPU-only PyTorch is retained.
The main sweep uses graph-enabled 1–256 worlds with graph, CPU-affinity and monitor
controls. Separate profiles use 1,32,40,48,128 worlds and are excluded from throughput.
Postprocessing and saved-artifact validation commands are in the report.
