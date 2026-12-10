# NewtonEarth progress

## Articulated extension — complete, with documented numerical limitations

Primary specification: `SPECS/newton_earth_articulated_plan.md`; incremental task
file: `TASKS/newton_earth_articulated.md`. The earlier completion below describes
the preserved bucket-only study, not this new extension.

- Rechecked installed Newton1.8.0, Warp1.20.0, MuJoCo/MuJoCoWarp3.17.0 and A100.
  Re-executed official granular60frames and two-way100frames with headless tests;
  both passed. Logs in `results/earth_articulated/upstream/examples.log`.
- Inspected pinned public candidates. HEAP package explicitly says Proprietary;
  MathWorks restricts derivatives to its products/services; Kenny Vilella MJCF
  is GPL-3.0 with custom plugin/closed linkages and acknowledged approximate
  inertias. HydraSim is MIT but not needed as a dependency. Selected original
  procedural3R model; no external excavator asset imported. Evidence and commit
  IDs are in `assets/ASSET_SOURCES.md` and the inspection JSON.
- Inspected supported MuJoCo effort/body-wrench/reset APIs, MPM external
  collider/effective-mass/impulse/selective-reset APIs and native viewer particle
  logging. The upstream free-body velocity subtraction cannot be assumed correct
  for constrained articulation; coupled update order will be explicit and tested.
- Saved all existing Python source/test hashes before edits. New modules/results
  will be separate. This checkout still has no Git metadata; no commits made.
- Added original3R geometry, composite bucket inertia, continuous-branch IK,
  analytic spline derivatives and geometric cylinders. New splines compose a
  clamped cubic with a quintic time map: zero endpoint velocity/acceleration,
  D=3(K-2) free interior values. The repo had only a three-parameter phase path;
  added an explicit five-parameter phase baseline without changing that task.
- First unloaded postprocessing run passed: maximum tool tracking0.370mm,
  terminal error8e-8m, estimated pump energy841.30J, peak flow0.0002063m3/s.
  This preliminary path/config is preserved in air_postprocess; no soil used.
  First-use setup91.25s, timed7.4s simulated cycle1.025s on A100.
- Review1 independently verified hydraulic force/pressure/holding/energy formulas,
  but found phase-cylinder near-toggle and higher-K floor crossings. Moved the
  assumed bucket cylinder bracket and delayed curl; K4/6/8/10 and phase paths
  now pass independent geometry checks. Added regression coverage for those
  actual prepared paths, not just spline derivative formulas.
- Newton native GL replay/MP4 capture implemented; imageio-ffmpeg0.6.0 installed
  only in .venv. Cloud rendering uses software EGL, separately from GPU physics.
- Updated limited-air path passed:maximum tracking0.343mm, estimated pump
  energy933.87J, peak flow0.0001958m3/s. Review1 rechecked actual patched files:
  no remaining geometry/hydraulic blockers;2CPUtests passed. Native GL replay
  produced an actual MP4; snapshot visually inspected.
- First coupled coarse smoke completed but is infeasible (tracking/flow/speed
  violations). Inspecting actual contact loads and explicit coupling response;
  no dataset collection or successful-dig claim yet.
- Zero-compliance contact smoke at10ms retained0.1518kg but violated flow/speed/
  tracking. Reducing coupling to5ms and2.5ms did not cure it: peak forces5844N
  and12552N, respectively. These failed configurations remain recorded; limits
  were not relaxed to accept them.
- Inspected the installed newer `example_mujoco_mpm_coupled_solver.py` and public
  `coupling_eval_effective_mass_block` API. Testing reference effective mass/
  inertia in MPM contact, while actual rigid masses/inertias and torque-driven
  MuJoCo motion remain unchanged. This approximates contact mobility; it is not
  the full configuration-dependent articulated mobility. No velocity-overwrite
  or prescribed-position fallback was introduced.
- Preliminary effective-contact baseline passed all configured true constraints: nominal
  retained0.381538kg, estimated pump input983.7027J, peak soil force267.62N,
  tracking17.33mm. Reference effective masses are123.156/53.339/14.052kg;
  these are contact approximations, not replacements for physical link masses.
  Supported lifted soil weighs10.7457N; mean tail reaction10.7914N (0.42%).
  Cavity mass deliberately excludes supported material outside the open cavity.
  Actual acceleration is reported separately; configured acceleration limits
  apply to the trajectory reference, while actual joint/cylinder speed is limited
  by feasibility checks. Full reset, feedback, graph/eager and world checks running.
- Review2 found the effective-mass endpoint offset must be relative to COM.
  Corrected to zero, matching installed coupled solver. Earlier smoke_effective,
  nominal_effective and validation_pre_com_fix are explicitly SUPERSEDED
  diagnostics, not accepted training/final results. Rerunning physics checks;
  no data collection occurred before this fix.
- Corrected coarse contact run is feasible:0.72106kg retained,994.98J estimated
  pump input,345.50N peak force. Disabled soil feedback reduces tracking error
  from21.35mm to0.343mm, demonstrating that soil forces drive actual joints.
  A1MPa supply case saturates33.65% of cylinder samples and fails true tracking/
  flow checks; it is a limit demonstration, not a successful dig.
- Static validation with2.8s final hold matches supported weight within1.89%.
  The normal0.8s hold still has some spillage; retention is hold-dependent.
- Repeat diagnostics found bit-identical initial states and particles through
  2.6s. First reaction-force difference3.8e-6N at2.67s grows into divergent
  spilling-particle positions; no missing reset cache found in independent review.
  Three repeats retained0.6072/0.5693/0.6072kg, estimated energy995.189/994.812/
  994.827J. Changed wrench atomic accumulation to float64 followed by one cast
  per body, keeping linear contact complexity; validating this precision fix.
- Review2 approved after fixes. Full reset and graph/eager particles/joints now
  match exactly; perturbing one world and selective-reset continuation leave
  its neighbor exactly unchanged. Independent-world RMS3.435mm on60mm grid,
  max103mm from late spilling grains; matching mass, energy differs<0.01%.
  Single-versus-batched retention can differ: final optimizer selections will
  use a common single-world validation, with count sensitivity reported.
- Fixed an actual near-holding power discrepancy: closed cylinders now have
  exactly zero inlet/return flow, consistently excluding them from shared-pump
  load sensing. CPU/GPU power error<9.60e-5W. Soil work now integrates actual
  COM velocity every rigid substep; independent reconstruction agrees within
  1e-5J. Extended static supported-weight error0.579%. Four CPU tests pass.
- Native GL capsule geometry now shows cylinder barrels/rods with physical
  radii (GL line width does not implement world-space thickness). CPU EGL
  snapshot capture passed. A100 scaling1–64worlds (three repeats) and numerical
  sensitivity are running, with no concurrent physics workload.
- Paused preliminary40mm-grid scaling after1/2/4-world cases: nominal10ms
  coupling is numerically finite but violates bucket speed3.047rad/s and inlet
  flow0.000328m3/s. Shortening coupling alone to5ms or2.5ms also violates speed;
  these are failed configurations, not a converged numerical study. Testing a
  shallower reference and smaller rigid steps/damping before freezing a feasible
  nominal configuration. Limits remain unchanged; no training data collected.
- Found a stable finer-grid controller configuration: rigid step1.25ms and
  bucket derivative gain60Nms/rad (was35), with10ms MPM and unchanged path/
  actuator limits. Nominal retained0.84923kg, estimated pump1003.01J, peak
  soil349.95N, max bucket speed0.908rad/s, max tracking22.55mm; feasible.
  Peak bucket acceleration dropped from1302 to44.64rad/s2. Froze this nominal
  configuration for dataset and comparisons; validating the new defaults.
  Shallower path and rigid-step-only alternatives also passed but are not the
  selected study baseline. All alternatives are preserved under tuning_*.
- Updated nominal physics passed: reset/eager exact; static weight0.242% error;
  hydraulic power cross-check0.000111W. Live GL air recording passed. Nominal
  independent worlds match retained mass, differ<0.01% in energy/<0.35% force,
  but spilling particles have5.52mm RMS (14% of40mm voxel) and207mm maximum.
  Identical-world tolerance is now explicitly quarter-voxel RMS plus tight
  aggregate checks, not a particle-identity claim. Neighbor perturbation leaves
  states exact; selective reset is exact immediately and0.393mm after continuation.
- Claude default review attempt hit provider usage limit (429); Claude Sonnet
  source review succeeded and found no dataset/surrogate blockers. Added its
  suggested payload margin and off-nominal regularizer test. Empirical dataset/
  model performance and optimization remain unreviewed until runs exist.
- Terminal-hold sensitivity showed substantial late loss: nominal cavity mass
  0.84923kg at0.8s hold versus0.295385kg at2.8s; the latter has nearly constant
  last0.3s cavity occupancy and0.242% supported-weight error. Before collecting
  any labels, extended nominal hold to2.8s (9.4s total). Optimization rewards
  this later retained load. Benchmark preset explicitly retains0.8s hold/7.4s
  horizon for its measured scaling curve; dataset/search timing will use9.4s.
- USD export verified14,625 actual soil particles via its native PointInstancer
  positions at5.2s, matching NPZ exactly. ViewerFile records rigid states only;
  separate soil snapshots remain explicit. This was an export API check, not a
  substitute for final baseline/optimized native MP4 recordings.

## Final status — core project complete

Implemented and executed all core stages on the A100: Newton implicit MPM
excavation, independent GPU worlds, scaling/sensitivity,128valid training-data
rollouts, held-out surrogate evaluation, and CEM/Newton-FD/surrogate optimization
with145calls per method. Four additional refined checks completed. All14tests
passed in150.66s; four fresh independent review rounds completed with fixes.
Original simulation sources/tests are unchanged. No Git staging or commits.

Start with [the report](newton_earth_report.md), [three-minute demo](newton_earth_demo.md),
or [optimized animation](results/newton_earth/optimization/surrogate/best/excavation.gif).
Run `bash scripts/run_newton_earth.sh` to reproduce the study sequentially.

Remaining research limitations: payload/contact geometry is not numerically
converged; method ranking changes under refinement; material is uncalibrated;
finite-difference estimates depend strongly on perturbation size. Differentiation
is through the learned model, not MPM. Dynamic excavator control, speed/curl
parameter expansion, varying-soil robustness and MPC remain optional extensions.

## 2026-12-05 — inspection and plan
- Read `SPECS/newton_earth_plan.md`; implementation plan is in
  `TASKS/newton_earth.md`. Existing simulations and results will be preserved.
- Environment: Python 3.12, Newton 1.8.0, Warp 1.20.0, A100-SXM4-40GB;
  102 GB free disk. No Git metadata in this workspace. PyTorch not installed.
- Inspected installed official granular and two-way coupling examples, solver
  config/reset/impulse source, and independent-world tests. These versioned
  sources are the API reference; no dependency upgrade is needed.
- Confirmed `separate_worlds=True`, full MPM history reset, graph-capable bounded
  sparse grids and `check_sparse_grid_rebuild_status()` exist in this version.
- `collect_collider_impulses()` returns the reaction on the collider in world
  coordinates. Sum impulses / actual MPM step, and cross position-minus-bucket
  origin with force for torque. Work uses opposing wrench dotted with prescribed
  translational/angular velocity. No hydraulic-energy claim.
- Decisions: JSON config to match existing project; three parameters and fixed
  phase times first; open bucket assembled from boxes; deterministic recreated
  settling after full reset; surrogate autograd only; optional MPC deferred.
- Official granular example: 60 CUDA frames with `--viewer null --test`, exit 0.
  Official two-way coupling: 100 CUDA frames with the same flags, exit 0.
  Logs: `results/newton_earth/upstream/`. Both use installed Newton 1.8.0 sources.
- Added scene, trajectory, rollout, metric and plotting modules. Pure geometry,
  analytic velocity, retained-mass and signed force/torque work tests: 2 passed.
- Installed PyTorch 2.9.1+cpu in `.venv` for the small surrogate. Newton and Warp
  are unchanged. CPU training avoids competing with GPU physics benchmarks.
- Next: execute the bucket smoke rollout, inspect soil retention and force
  balance, then validate reset and independent worlds before collecting data.

### Baseline debugging
- Coarse smoke (5 cm grid, 20 iterations): 2,304 particles, 1.77 s steady
  runtime, retained mass 0.425 kg, positive work 50.90 J, peak force 569.86 N;
  finite states and no escaped mass. Animation saved under `smoke/`.
- Initial 2.5 cm S2-contact run failed sparse-grid lower-node capacity. A
  diagnostic reading state every 20 steps traced this to particles leaking
  through the floor and falling tens of meters, not legitimate grid demand.
  Do not fix this by merely increasing capacity.
- The official granular example applies post-step projection with S2 contacts.
  Projection changes momentum without reporting that correction in collider
  impulses. Testing the supported particle-contact `pic27` basis instead,
  following the official pinch/carry example, to keep wrench/work accounting
  tied to solver impulses. No result is accepted until floor leakage is fixed.
- First fresh Claude physics review is running. Existing simulation source
  hashes are recorded in `results/newton_earth/legacy_hashes.json`.
- Particle-contact baseline succeeded: 18,432 particles, 3.59 s steady runtime,
  cavity mass 0.3781 kg, positive work 23.76 J, peak force 355.68 N. No escaped
  material, final cavity-particle RMS speed 0.00181 m/s; maximum floor depth in
  saved snapshots 2.30 mm (9.2% of a voxel). Finite-resolution penetration is
  measured and will be included in validity checks, not hidden by projection.
- Force sign/units cross-check: all lifted particles (including on plates,
  outside the strict cavity) weigh 5.36485 N; mean final vertical soil reaction
  is -5.36536 N. This agrees to 0.01%; cavity mass is deliberately smaller than
  all supported material. Snapshot and animation visually inspected.
- Full reset reproduced the coarse trajectory within 2 micrometers. The first
  single/batched comparison exceeded an initially chosen 2 mm point tolerance
  (max 6.76 mm on a 50 mm grid). Investigating fixed-iteration isolation and
  checking aggregate force/work/mass as well as sub-voxel position differences.
  Set solver tolerance to zero so another world's residual cannot change the
  iteration count; this is a fixed iteration budget, not a convergence claim.
- Claude review process ended with signal/exit 143 and no report. Started a
  fresh independent Codex sub-agent review as fallback; no review approval yet.
- Isolation diagnostic now confirms changing world 1 leaves world 0 bitwise
  unchanged. Identical single/batched coarse runs differ by 0.788 mm RMS,
  15.96 mm max (<0.5 of a 50 mm voxel), 0.74% work and 0.50% peak force.
  Report these numerical differences; do not claim bitwise single/batch equality.
- Reviewer found that particles riding outside the strict cavity appeared in
  the terrain map. Fixed its definition to particles below the 0.30 m wall top,
  and labeled that cutoff. Baseline artifacts need regeneration with this fix.
- GPU scaling runner implemented: isolated processes, three repeats, measured
  serial rollout prefixes, per-case setup cost, Warp pool high-water plus whole
  device memory sampled every 200 ms. All physical durations include settling.
- Core stage-2 tests: 3 passed (`tests_stage2_final.log`). All scaling cases
  1,2,4,8,16,32,64 completed three valid repeats. Median full-rollout wall times:
  3.701, 4.214, 4.745, 5.557, 7.778, 11.365, 27.680 s. Throughput peaks at
  32 worlds; sampled device peak at64 is3716 MiB. Actual sequential prefixes
  and grid/time-step sensitivity are still running.
- Fine-grid aggregate batch agreement: cavity mass -5.41% to+3.60%, work within
  1.20%, peak force within1.07% of the single-world baseline across1–64 worlds.
  Individual material-point paths can diverge when a particle stays versus
  falls out (max0.389 m, RMS~8mm). No fine particle-path equivalence claim.
  Detailed comparison: `fine_batch_comparison.json`.
- Fresh benchmark review found no source blockers. Physics review's stale
  terrain artifact was regenerated from current single-world output; original
  preliminary output is preserved under `debug/baseline_initial/`.
- Boundary sensitivity: strict cavity mass0.346875kg; expanding cavity faces
  by1mm gives0.49375kg. The primary metric remains the requested strict local
  cavity-center test; report this substantial contact/boundary sensitivity.
- Added seeded dataset collection and CPU SiLU MLP training with independent
  trajectory splits, training-only normalizers, early stopping and surrogate
  finite-difference checks. Synthetic end-to-end training test passed in10.61s;
  this does not establish accuracy on Newton excavation data.
- Next: finish numerical checks, collect32pilot trajectories, inspect validity
  and metric variation, then expand to128 and train/test on real Newton data.
- Before collecting optimization data, fixed objective reference scales at
  0.5kg,25J,400N, rounded from baseline observations; weights remain1,0.1,0.1.
  These positive constants put the terms on comparable scales and prioritize
  retained soil. This changes only objective normalization, not any physics or
  recorded scaling timing. No optimizer has run against the earlier placeholders.
- Dataset batches will retain raw final particles/velocities/masses and complete
  wrench histories, enabling independent recomputation of all three learned
  metrics. Selected32world batches from measured A100 throughput, not assumed
  scaling. Final regression tests will include supported-weight force balance.
- Scaling plus measured sequential prefixes completed. At32 worlds:2.816
  trajectories/s,1182.56world-steps/s and10.418x measured serial speedup.
  At64:2.312trajectories/s and8.555x speedup. Setup/JIT/capture costs are separate.
- Sensitivity: cavity mass0kg at50mm,0.3469kg at25mm,0.6704kg at16.7mm.
  Work remains22.47–24.00J across those grids. Payload is not grid-converged.
  Atdt5ms:mass0.3656kg,work26.35J,peak436.82N. At100solver iterations:
  mass0.3781kg,work24.76J,peak370.74N. These are numerical comparisons only.
- dt20ms was rejected: one particle (0.003125kg) crossed the floor and fell
 49.7m. All states remained finite, demonstrating why the penetration invariant
  is necessary. Plot marks this raw result INVALID; training usesdt10ms.
- Nominal25mm world-isolation diagnostic passed: perturbing world1 left world0
  particle positions exactly unchanged. Fine aggregate comparisons and raw
  diagnostic data are saved separately from the coarse smoke checks.
- Pilot32/32 valid,20.55s end-to-end. Ranges:mass0.025–0.84375kg,
  work7.68–74.23J,peak123.72–1754.11N. Reusing the pilot and adding96 seeded
  samples for128total. All raw final states/wrench histories are retained.
- Dataset complete:128/128 valid,0% invalid attempts,67.74s end-to-end including
  reused pilot, setup, simulation and data writes. Pilot settled-payload RMS
  speed stays below0.00931m/s; final supported-weight/reaction discrepancy below
  0.662%. Real-data training/held-out evaluation now running.
- Real-data model complete:89train/19validation/20test trajectories; best epoch53.
  Held-out MAE[0.06934kg,0.97495J,36.0138N], RMSE[0.08202kg,1.24485J,44.1532N].
  Training1.30s CPU; surrogate central-difference max relative gradient error
  2.91e-11. Mass predictions are useful but imperfect; Newton validation remains
  mandatory. This is not a differentiable MPM solve.
- Third fresh review found no blockers and independently recomputed all128
  physical labels, checked ordering/cost reuse, all split/normalizer statistics,
  saved predictions, and gradients at all20test points.
- Surrogate optimization executed:16multistarts,250projected Adam iterations,
  0.234s gradient loop;16candidates tested in Newton. Common single-world check:
  theta=[0.12m,0.188718rad,0.24m],mass0.990625kg,work63.0605J,peak1109.856N,
  J=1.451544.145total physics calls including128data+16candidates+1final check;
  89.084s end-to-end including data/training;20.053s with the model reused.
- CEM executed with the same145-call protocol:mass0.953125kg,work49.4632J,
  peak777.168N,J=1.514105,91.047s. CEM currently has the better verified objective;
  no claim that surrogate AD wins. Both increase payload, work and force versus
  baseline. Optimization comparison is one seed, not a statistical superiority test.
- Batch-selected values differ from the common single-world check (surrogate
  search observedJ1.654 versus finalJ1.452). Final comparison will use identical
  single-world validation; search curves will be labeled separately.
- Reverse-direction nominal isolation also passed exactly: changing world0
  leaves world1unchanged. Newton finite differences use paired three-world
  batches so each plus/minus coordinate probe occupies the same world slot.
- Known-quadratic optimizer tests passed for interior and boundary optima.
  Direct Newton finite-difference comparison is now running (three perturbation
  sizes,8updates each;144probe rollouts+1common check).
- Newton finite differences completed:145rollouts,248.64s; common single-world
  mass0.9500kg,work54.6331J,peak858.311N,J1.466890. CEM has the highest verified
  objective in this one-seed comparison. Surrogate89.08s versus CEM91.05s is too
  small a one-run timing difference to claim a reliable speed advantage.
- Implemented common refined validation (16.7mm,5ms,100iterations) for the
  baseline and all three selected trajectories; running four extra checks,
  explicitly outside each method's nominal145-call budget. Added comparison
  plots/CSV, search-versus-time/calls curves, reproduction runner and report/demo.
- Fourth fresh reviewer independently verified CEM/surrogate budgets, objective
  selection, monotone timing and final metrics from raw data; no blocker so far.
- Review4 caught a report-generation error: the baseline table read obsolete
  objective scales embedded in its earlier benchmark metadata. Corrected the
  table to apply the current shared objective, Jbaseline=0.510174. Plot code
  already used current shared scales; physics metrics and optimizers were
  unaffected. FD probes/updates were independently recomputed and passed.
- Refined16.7mm/5ms/100iteration checks all valid. Baseline M0.824074kg,J1.409488;
  CEM M1.281481kg,J2.039548;FD M1.487037kg,J2.387087;surrogate M1.644444kg,
  J2.592083. Ranking reverses relative to nominal: no resolution-independent
  optimizer superiority claim. All selected trajectories still improve J/M
  over this refined baseline and increase force/work. Four extra checks are
  reported outside the145-call nominal comparison.
- All9original source/test files match their saved SHA256 hashes. Running the
  full old+new regression suite and final artifact/claim review now.
- Final regression:14passed in150.66s (7new,7existing); no skipped tests.
  Nominal reset/isolation, supported-weight check and smoke graph/eager match
  passed alongside all original tests. `pip check`, Python compilation, shell
  syntax and report/demo link checks passed. Both42frameGIFs verified readable.
- Fourth fresh review completed with no remaining blockers after correcting the
  report's baseline objective scale. Independently recomputed all nominal and
  refined final metrics to1e-6relative agreement and all24FDupdates. Saved
  `reviews/round4.md`. Claude attempt had failed, so all four completed reviews
  used independent Codex agents, as documented.
- Final report/demo, comparison/search/refined figures, raw artifacts, task
  status and reproduction commands are complete. No additional core stage is
  pending; physical/numerical limitations remain explicit research findings.

### Articulated study: frozen baseline, scaling and dataset stage

- Final nominal cycle is now 9.4 s: 0.6 s soil settling, 6 s motion and 2.8 s
  lifted hold. This was frozen before collecting any training data. The shorter
  0.8 s hold retained 0.849 kg but continued spilling; 2.8 s retains 0.295385 kg
  with final retained-particle RMS speed 0.00713 m/s. Exact full-reset repeat:
  zero particle-position difference and identical metrics. Full public settled
  MPM history/state is archived; private solver caches are regenerated by reset
  and settling for every rollout.
- Nominal baseline: estimated pump input 1003.456 J, peak soil force 349.953 N,
  objective 0.170472, maximum tracking 22.55 mm, all true constraints passed.
  Five-parameter baseline: 0.713846 kg, 1596.362 J, objective 0.327031; feasible.
- Numerical reference (30 mm cells, 5 ms coupling, 0.625 ms rigid integration,
  100 MPM iterations): 1.848091 kg, 1095.849 J, 964.126 N; feasible. This large
  payload difference means the coarse study is NOT numerically converged.
  The 30 mm / 10 ms sensitivity run was invalid due to one escaped particle
  penetrating the floor; excluded from accepted metric plots, retained in CSV
  with failure diagnostics. No resolution-independent optimum will be claimed.
- Completed all 1/2/4/8/16/32/64-world benchmarks with three repeats each.
  The benchmark preset explicitly retains its 7.4 s horizon. Best throughput:
  32 worlds, 1.202 rollouts/s, speedup 11.736; 64 worlds falls to 1.120/s.
  Headless synchronized simulation includes resets/settling/GPU logging; setup,
  host metrics and file writes are separately accounted for. No rendering.
- Pilot K6: 32/32 physics-valid and true-feasible. Retained mass spans
  0.209–0.431 kg; pump estimate 947.4–1115.2 J; peak soil force 289.9–398.2 N.
  Extending to 128 samples with 32 native GPU worlds. Fixed material/machine and
  soil seed; different trajectories, separate train/validation/test groups.
- Claude Sonnet independently reviewed dataset/surrogate source (review3): no
  blockers. Added minimum-payload prediction margin and off-nominal regularizer
  check; empirical accuracy still pending. Implemented budgeted CEM, Newton
  finite differences, and bounded surrogate-only autodiff search; source review
  started before actual optimizer runs. All methods charge 168 search/data calls
  plus 8 common single-world final checks; cold and amortized costs explicit.

### Surrogate empirical checks

- K6 dataset complete: 128/128 valid and feasible. Grouped split89/19/20;
  held-out MAE (mass, estimated energy, peak force) = 0.03864 kg, 9.198 J,
  8.655 N. RMSE = 0.04500 kg, 12.538 J, 11.392 N versus training-mean predictor
  RMSE0.04884 kg,44.788 J,33.138 N. Mass prediction is only a modest improvement;
  energy and force are substantially better. Ensemble mass spread0.01109kg
  understates actual error and is not a calibrated bound.
- Held-out false-safe count is0/20, but all20 actual cases are feasible: this
  safe local dataset cannot establish boundary failure-detection performance.
  Mandatory true Newton finalist checks remain in place.
- Surrogate autograd versus central FD relative L2 error2.79e-10; derivatives
  are through the learned model and analytic spline regularizer only. A CPU
  smoke produced40 distinct analytically valid, trusted predicted-feasible
  proposals. No Newton optimization outcomes claimed yet.
- K8 pilot also passed32/32; mass0.234–0.529kg, estimated energy963–1223J,
  peak force288–775N. Extending to128 for a separate18D ensemble. K8 uses
  resampled nominal controls, so the comparison changes nominal path and
  search box as well as spline dimension; it is a practical configuration
  comparison, not an isolated causal test of model capacity.

### Reviews, visualization and preservation

- Claude empirical review3 requested explicit unsafe-case denominators. Added
  `actual_unsafe_count`, conditional failure-detection rate (null with no unsafe
  cases), and safe-only-data caveat to source and existing artifacts. The observed
  false-safe fraction among predicted-safe cases remains0/20; failure detection
  among actually unsafe cases is not estimable. All31 normalized output heads
  now additionally pass a Jacobian AD/FD check (K6 relative error1.23e-10).
- Separate K8 ensemble: test MAE0.02785kg/24.140J/22.628N; RMSE0.03398kg/
  29.654J/31.082N vs mean predictor0.03996kg/55.184J/42.322N. All128 samples
  feasible; same safe-only limitation. Objective AD/FD relative error5.95e-10.
  Forty18D trusted, analytically valid proposals passed a CPU smoke.
- Native baseline GL recording completed189frames at20FPS, including explicitly
  logged soil and dynamic excavator. Oblique frame at4s visually inspected;
  cavity occupancy during digging is labeled separately from final retention.
  Side-camera recording underway. Replay now loads each compressed array once,
  avoiding repeated decompression of the whole soil animation per frame.
- All20 original Python source/test hashes remain unchanged. `pip check` reports
  no broken requirements. Six CPU tests passed, including exact FD/CEM168-call
  accounting/descent; full9.4s GPU reset/graph/eager regression is running.
- Full articulated regression:7 tests passed, including actual nominal9.4s
  physics, positive retained mass, independent cavity/energy recomputation,
  exact full-reset equality and graph/eager final-state agreement. Both baseline
  native GL views completed189frames at20FPS. Legacy task tests now running;
  subsequent optimization timings will run without a renderer or other GPU job.
- Preserved-task regression passed14 tests (pendulum, UR10, cable and prior
  NewtonEarth). Together with the7 new tests, all21 current tests pass. Timed
  optimization now starts with one surrogate search; no concurrent renderer,
  training process or GPU physics job. Its outcome will be inspected before
  continuing direct Newton methods and remaining seeds.
- Dedicated experiment protocol saved before search outcomes in
  `results/earth_articulated/experiment_protocol.md`:168 search/data +8 final
  calls, seeds3/7/19, fixed objectives/constraints/horizon, separate K8 experiment,
  cold/amortized accounting and numerical-sensitivity limitations. Baseline
  videos each decode successfully (189 frames,20FPS); side view visually checked
  during lifted spillage, confirming the mouth rotates upward and late loss is
  present in the actual recording, not inferred only from scalar labels.

### First completed optimization

- Surrogate K6 seed3:40 new proposal calls +128 charged offline calls +8 actual
  N=1 checks =176. All proposals/checks feasible. Best verified objective
  0.122603 vs nominal0.170472; retained0.443077kg, estimated pump1032.773J,
  peak soil force330.646N. New function wall time216.78s; cold-start including
  data/training402.10s. This is one seed, not a completed method comparison.
- Best offline batched sample has objective0.117551, so the result does not yet
  demonstrate added value over data-only selection; batching changes some grain
  membership. A common single-world data-only reference will be reported as
  additional validation, outside the fixed search budget.
- Added explicit parameter JSON export/import for rerunning any saved selected
  trajectory. Live desired-path overlays use supplied parameters. Physics and
  search algorithms are unchanged; first-search output-only source changes are
  documented in its SOURCE_VERSION_NOTE.md. Future provenance snapshots package
  hashes at import instead of repeatedly hashing possibly edited files.
- CEM K6 seed3 completed168 search +8 verification calls, all search candidates
  feasible. Verified best objective0.113073, retained0.430769kg, estimated pump
  input963.548J, peak soil force319.733N. Function wall time510.16s. The unchanged
  N=1 baseline again reproduced objective0.170471553 exactly. First Newton
  finite-difference search now executing its actual solver probes.
- Newton FD K6 seed3 completed168+8 calls, all feasible. Verified objective
  0.126639, retained0.406154kg, estimated pump977.332J, peak343.383N;
  function wall506.43s. First-seed ranking is CEM, surrogate, FD, but cannot
  establish a general advantage. Other search seeds are in progress.
- Fresh Claude review4 initial pass found no source blockers in optimizer,
  dataset/surrogate, reporting/refinement code. It flagged overstatement of
  sparse-sample support. Corrected wording: cutoff0.99816(K6)/1.32451(K8),
  accepted K6 seed3 nearest distances0.82267–0.99588; this is a weak heuristic,
  not reliable interpolation/extrapolation or safety evidence. Actual Newton
  checks determine acceptance. Added nominal-fallback flags/strict own-baseline
  improvement counts to reporting; documented shared dataset/model across
  surrogate seeds, Adam-plus-uniform candidate generation and non-monotone
  coarse Newton FD current iterates. Algorithms/budgets unchanged. Final
  empirical review closure still requires the full cohort and recordings.
- Surrogate K6 seed7 completed176 charged calls: verified objective0.124173,
  retained0.443077kg, estimated pump1038.882J; cold-start402.37s. Both completed
  surrogate results improve on nominal and are not fallback paths. CEM seed7
  is running; full method/seed aggregates remain pending.
- CEM K6 seed7 completed176 calls, all searched candidates feasible. Verified
  objective0.132095, retained0.381538kg, estimated pump975.840J, peak356.333N;
  wall510.44s. This is worse than CEM seed3, preserving meaningful search-seed
  variability rather than reporting only the best seed. Five of nine K6
  comparisons are complete; Newton FD seed7 is running.
- Newton FD K6 seed7 completed176 calls, all feasible. Verified objective
  0.123705, retained0.443077kg, estimated pump1019.834J, peak359.725N;
  wall510.33s. A non-incumbent batched candidate won the N=1 checks, reinforcing
  the need to separate search scores from verified outcomes. Six of nine K6
  runs are complete; final search seed19 has started.
- Surrogate K6 seed19 completed176 charged calls, all feasible. Verified best
  objective0.116219, retained0.455385kg, estimated pump1026.491J, peak324.520N;
  cold-start401.69s. All three surrogate searches are complete with objective
  range0.116219–0.124173. Remaining K6 runs: CEM and Newton FD seed19.
- Added optimization-only JSON overrides for search effort/batching/restarts,
  with guards against silently changing a checkpoint's physical problem or
  accepting zero final-verification counts. Existing frozen runs use unchanged
  defaults. Added a CPU configuration-boundary test (pending execution after
  dedicated timings). Fixed the new refined preset's missing `extends` entry
  before running its documented command; actual earlier refined baseline used
  the full resolved config and was unaffected. New native export module will
  select recorded verified runs, render/validate MP4s, and make a synchronized
  baseline-versus-surrogate video without extra physics calls.
- CEM K6 seed19 completed176 calls, all feasible. Verified objective0.134638,
  retained0.393846kg, estimated pump995.562J, peak349.527N; wall509.91s.
  CEM's three-seed range is0.113073–0.134638. Eight of nine K6 runs complete;
  final Newton FD seed19 is executing. No settings were changed in response
  to outcomes; new search-configuration options are unused by the frozen study.

- Newton FD K6 seed19 completed176 charged calls: verified objective0.131802, retained0.418462kg, estimated pump1039.276J, peak356.965N. All nine K6 comparisons now complete; each improves on its unchanged nominal N=1 check. The separately trained K8/18D surrogate comparison has started with the same176-call accounting.
- K8/18D surrogate seed3 completed176 charged calls: objective0.117697, retained0.455385kg, estimated pump1041.249J, peak304.168N; new217.454s/cold401.442s. This is exploratory, with separate data/model and a resampled nominal path/search box, not a dimension-only comparison. All ten planned searches are complete. Additional data-only and refined checks are now running separately from the search budgets.
- Final CPU rerun:7 passed,1 GPU test deselected in8.17s, including the new search-config/physical-problem boundary test. Combined staged coverage is now8 articulated tests (7CPU plus earlier full GPU test) and14 preserved-task tests. Recomputed20 original source/test hashes: unchanged. pip check passes. Executed and visually checked the INFEASIBLE plot banner on the pressure-limited diagnostic.
- Data-only N=1 references passed: K6 objective0.129897/M0.381538kg/E980.212J; K8 objective0.151457/M0.480000kg/E1182.818J. Both are worse than their surrogate-search results, at a lower128+1-call cost; AD alone is not isolated from supplemental ranked proposals. Reporting completed:10 searches,1760 summed cold charged calls,1504 actual unique cohort calls (256offline+1168newsearch+80checks), plus2 separate data-only checks.
- All4 additional refined selected-path checks passed. K6 CEM: M1.858302kg/E1049.153J/L-0.341370; K6 FD: M2.088037/E1125.519/L-0.398194; K6 surrogate: M2.251404/E1141.632/L-0.453669; K8 surrogate: M2.430087/E1165.844/L-0.509388. K6 refined nominal was M1.848091/E1095.849/L-0.323999. All selected K6 gains persist, but the method order reverses. There is no separate refined K8 nominal and no convergence claim. Native optimized video export has started; physics experiments are complete.
- Final source compilation passed. Reporting regeneration passed with16 comparison rows; the five-parameter phase baseline correctly leaves spline K blank. Claude Sonnet round4 continuation is reviewing all completed quantitative results and final source changes while the CPU native renderer exports the actual saved optimized trajectories. Video integrity/visual closure remains pending.
- Claude Sonnet round4 continuation approved final source and quantitative claims with no blockers (review4_results.md). Added its useful comparisons: data-only beats3/6 direct-search outcomes; CEM refined gain is chiefly energy, FD/surrogate gains chiefly mass. README already contains dataset/train/search/report/test commands; the reviewer retained its older README impression. Final media/file-integrity review remains pending export.
- Optimized surrogate oblique recording completed:189 frames at20FPS from the saved seed19 trajectory. Visually inspected actual digging at4s and lifted hold at9s; both articulated machine and soil are visible with native paths/metric overlays. Side view and best-CEM recording export continue; final full-decode manifest is pending. Retention is explicitly a finite-hold metric, since late spillage remains visible.

## Corrective milestone — containment defect found in final video review

- Actual side-view inspection prompted a new containment diagnostic. During the final hold, nominal29particles/0.357kg, best K6 surrogate34/0.418kg and refined surrogate189/0.965kg crossed full closed back-wall thickness without a sampled mouth/top exit. Mid-wall crossings occur far from seams. Earlier staticforce balance checked supportedweight but did not establish containment.
- Fresh independent physics review confirmed missing lagged proxy rewind: finite-mass MPM response used already-constrained actual velocity, admitting fictitious wallward drift. Upstream rewind removes the previous reaction impulse in the same effective mass/inertia frame. Implemented a separate proxyvelocity buffer; actual articulated state remains untouched. A full corrected run is executing.
- Old results/earth_articulated is explicitly SUPERSEDED as an excavation performance study. Preserving rawvalues, configs, checkpoints and videos as diagnostics; earlier final-review approval is withdrawn for physicalcontainment. Corrected datasets/comparisons will be regenerated under results/earth_articulated_corrected after targeted validation.
- Diagnostic attempts:80mmwalls rejected by floorpreflight;50mmwalls still15closed-wall crossings/0.185kg;zero-mobility10ms had0closed crossings but failed floor/flow/speed checks. No particle projection/clamping added.
- Corrected integrated-guard candidate passes with3x proportional gains andsqrt(3)x derivative gains,5mscoupling/1.25msrigid. At100iterations:M2.264615kg/E1223.761J/F1970.938N/maxtracking38.924mm/zero closedwallcrossings. At50iterations:M2.116923/E1214.883/F1938.633/maxtracking38.260mm/zero crossings,22.19s physics. Iteration sensitivity remains measurable (~7%mass); not a convergenceclaim. Testing8.8shold before freezingnominal.
- Independent followupreview found no sourceblockers in proxyrewind/frames/reset/guard and ran3CPUidentity/guard tests. Root fullCPUset passed10tests (GPUtest pendingcorrectedconfig). AddedGPUregressionassertions for positiveheldpayload andzero closedwallcrossingmass.
- Newdefault output paths point to results/earth_articulated_corrected to avoid mixing studies. Superseded videoscompleted andall6decoded, but the multi-viewrenderer process exited143 duringcleanup afterwriting delivery.json. Export now isolates nativeGL contexts in one processpervideo; newrecordingswilltest this path.
- Longhold8.8s passed withzero fullclosedwallcrossings; strictcavity M2.055385kg andretainedRMSspeed0.262mm/s at15.4s. Couplingcorrection therefore removes observedsteadythrough-wallcreep; finite-cavity/iteration/grid sensitivity remains. Frozen nominal:proxyrewindTrue,5msMPM50iterations,1.25msrigid,Kp[60000,36000,7500],Kd=sqrt3*[1100,450,60],physical/hydrauliclimitsunchanged.
- Exact-size searchbatching independently approved: environmentcache up to32worlds, no padding orhiddenrollouts; FDinitial8 explicit, original168+8 budgets retained. RootCPUset now11passed (newGPUbatchaccountingtestincluded),GPUfullreset/graphdigtest running. Freshreviewer ran3focusedCPUtests; noGPUjobs.
- Corrected GPU regression passed in223.78s: actualdig feasible/positivepayload/zero closedwallcrossingmass, independent cavity/energy recomputation, exact fullreset andgraph/eageragreement. Current corrected coverage12tests (11CPU+1GPU), with14legacytests previouslypassed andoriginalsourcesunchanged. Broaderphysics/feedback/pressurelimits validation running.
- Independent longhold accounting: supportedmass2.916923kg (includes outside-cavity supportedmaterial), weight28.615015N versusmeanreaction28.615107N, relativeerror3.19e-6. Virtualworkmaxerror1.97e-5W, NumPy/GPUestimatedpump-powererror9.34e-5W. Strictcavitymass2.055385kg remainsdifferentfromall supportedmass.
- Corrected full physics validation passed: fullreset andgraph/eagerparticle/joint differences exactly0; feedbackjointdifference0.03117rad; enabledtracking38.26mm versusdisabled0.115mm;1MPaairdemo saturated33.6%andcorrectlyfailedflow/tracking/lift. Static8.8shold relativeweight error3.19e-6. Savedbaseline is an exactcopy of validation/coupled (no extra simulatedcall), with validation_source.json provenance. Worldisolation/selectivereset validation running.

- Corrected two-world validation failed its original particle-label RMS gate: 13.514 mm versus a 10 mm limit. Preserve `world_validation.log` and `validation/world_checks.json` as failure evidence. Neighbor perturbation leaves world 0 particles and joint history identical; immediate selective reset also leaves the neighbor identical. Median paired-particle difference is 0.171 mm, with a few spilled grains dominating RMS. Independent review is separating label repeatability from world isolation before accepting aggregate validation.
- Corrected five-parameter phase baseline is physically valid and feasible: retained mass 5.083077 kg, estimated pump input 1919.941 J, peak soil force 1644.080 N, objective -1.048484, and zero monitored closed-wall crossings. It currently beats the nominal spline objective -0.383851 despite greater energy. This baseline remains in final comparisons; do not imply spline search is inherently superior. Complete public settled-state history has been saved for the corrected nominal baseline.

- Independent review found no cross-world contamination blocker. Preserved the original particle-label repeatability failure. Added a separately named aggregate geometry/metric assessment after inspection, explicitly amending the protocol before scaling/data: directional nearest-neighbor RMS 3.00/2.29 mm <10 mm; mass-center difference 0.131 mm <0.4 mm; prior mass/energy/force/joint/isolation/reset gates unchanged. `world_acceptance.json` reports paired repeatability false and aggregate/isolation true. No additional physics calls were needed for this postprocessing.
- Corrected refined baseline (30 mm grid, 2.5 ms coupling, 0.625 ms rigid, 100 MPM iterations) passes: 2.950820 kg retained, 1288.585 J estimated pump input, objective -0.643391. Nominal is 2.116923 kg/-0.383851. Resolution dependence remains; no convergence claim. Corrected native baseline recordings are being exported before collecting new training labels.

- Corrected side-view native recording completed: 189 frames at 20 FPS, full FFmpeg decode passed, renderer subprocess exited normally. Oblique view is exporting separately. Before corrected benchmark execution, replaced the duplicate 5 ms sensitivity case with 10 ms, so coupling is tested on both sides of the frozen 5 ms default; grid40 already covers nominal 5 ms. No physical defaults or search budgets changed.

- Claude's fresh correction review requested terminal mass reconciliation before data collection. Added disjoint cavity/initial-payload-wall/initial-other/noninitial-wall/noninitial-other classes, wall-depth statistics and a configurable6.25mm final penetration gate. Root and independent CPU implementation review reconcile all elevated nominal mass:2.916923kg=2.116923kg strictcavity+0.800000kg shallow wall-band centers, other0. Maximum nominal depth1.746mm, phase3.074mm, refined2.564mm, static1.888mm; all below gate. No physics or strictcavity label changed. Preserved metrics_before_reconciliation.json beside all reprocessed outputs.
- Twelve CPU tests pass in9.58s after reconciliation, plus the earlier corrected GPU reset/graph test. Fixed the diagnostic feedbackFalse path so it does not rewind a wrench never applied to the rigid body. Its new run still shows0.03117rad feedback-induced joint deviation, but correctly fails closed-wall and final penetration gates; it is an invalid one-way diagnostic, not an accepted excavation result.
- Full9.4s nominal32-world validation passed32/32 physics/feasibility checks. Strictcavity range2.080000–2.178462kg (mean2.110769,std0.040353); estimated pump1218.383–1218.813J; peakforce1941.753–1954.613N; maxwall-depth1.444–2.019mm; zero monitored crossings. These32additional calls are validation, outside search budgets. World-index variation persists; commonN1 rechecks remain required.
- Claude followup closed the reconciliation/gate/feedback issues and requested an inner-vs-outer contact-skin diagnostic and explicit label decision. The primary spec requires cavity mass excluding shell, so retain that strict objective, add near-inner-wall skin as an audited covariate, and disclose conservative boundary dependence. No corrected training labels have been collected yet.

- Inner-skin classification complete, with two targeted CPU tests. Nominal inner skin0.787692kg and otherwall0.012308kg; phase0.947692/0.012308; refined0.643258/0.030631; static0.849231/0.012308. Inner skin is16–29% of cavity-plus-skin diagnostic. Per primary spec, strictcavity remains the loss/NN mass label; CSV and metadata expose both diagnostic covariates. Final CPU suite13passed/1GPUdeselected in9.52s; earlierGPUtestpassed, giving14articulatedtests plus14preserved-tasktests.

- Claude Sonnet correction review closure: no source/physics blockers remain for collection under the explicit strictcavity definition (claude_label_review.md). It verified skin covariates stay out of training targets/objective, geometry classes and32-world acceptance. Data/optimizer empirical review remains pending. Corrected isolated A100 scaling/sensitivity study started; no concurrent renderer/training/physics jobs.

- Corrected scaling completed1,2,4,8,16,32,64worlds with three successful repetitions at every size. Median batch times sofar:17.282,19.695,21.829,25.327,34.064,50.314,110.247s.32worlds is the measured throughput best at0.636rollouts/s and10.992x speedup;64fits but drops toabout0.581rollouts/s. All completed scaling worlds are feasible. Numerical sensitivity cases now running.

- Corrected sensitivity:60mm grid is valid/feasible but retains only0.189753kg at7.4s;40mm nominal retains2.129231kg.30mm with otherwise nominal5ms/50iterations is numerically invalid: maximum floor penetration35.9666m, rejected as soil_floor_leakage despite positive cavitymass. Raw diagnostic retained, invalid values excluded from accepted sensitivity bars. This reinforces unresolved resolution/stability limits; combined30mm/2.5ms/100iteration reference passed earlier.

- Corrected benchmark fully complete:381scaling rollouts plus9single-case sensitivity runs. All381scaling runs feasible. Sensitivity rejects30mm/5ms floorleakage,10ms floorleakage and2.5ms/50iteration finalwallpenetration7.701mm>6.25mm. Other6variants pass; figures/CSVvisuallychecked andreportupdated. SeparateK6/K8 pilots of32trajectories each nowrunningsequentially at32worlds, usingthe final reviewed metric definition.

- Corrected pilots completed and inspected before extension. K6: 27/32 physically valid and 26/32 feasible; five wall-penetration failures and two tracking failures (one overlap). K8: 28/32 valid and 20/32 feasible; four wall-penetration and eight tracking failures. No monitored closed-wall crossings or floor leaks. Extending each to 128 total calls by reusing the completed 32-call pilot and adding 96 seeded samples. Physical parameters, bounds, limits and budgets remain frozen. Unlike the superseded dataset, these datasets include actual failures; held-out false-safe denominators must be reported.

- K6 extension complete: 128 actual calls, 102 physically valid and 94 feasible; 26 terminal wall-penetration failures and 11 tracking failures (three overlap). All monitored hold crossings are zero, and every mass/skin partition has zero residual. Valid regression labels are finite. Data collection costs 305.32 s including the reused pilot and new setup/writes. K8 extension is running independently.

- K8 extension complete: 128 calls, 104 physically valid and 71 feasible; 24 terminal penetration failures, 40 tracking failures and one monitored closed-wall crossing (overlapping categories). Trajectory107 crosses one particle/0.012308 kg and is correctly excluded from valid regression; the containment correction is not universally stable over the search box. Every mass partition balances, and all valid labels are finite. Collection costs304.99s. Dataset validation is saved in dataset_review.json; separate ensemble training started only after both physics collections finished.

- Corrected ensembles trained separately (K6 8.00 s, K8 6.14 s). Held-out valid-regression counts18/16 out of20 test trajectories. Mass/energy/force MAE: K6 0.246kg/39.55J/69.59N; K8 0.300kg/56.20J/103.14N. Their corresponding RMSEs beat the training-mean predictor, but some constraint heads do not. K6 false-feasible2/18 predicted-feasible (2/4 actually unsafe); K8 3/15 (3/8 unsafe). No separate contact-depth/crossing predictor is claimed, so actual Newton checks remain essential. Surrogate objective and all-head AD/central-FD checks pass (~1e-10 relative); these are not physics-gradient checks. Trust cutoffs1.006/1.349 in unit-box coordinates remain weak sparse-data heuristics. The frozen nine-run K6 comparison has started sequentially, without concurrent renderer or training.

- Fresh Claude Sonnet dataset/model review found no blockers in labels, grouped splits, selection or call accounting and approved frozen search. It independently checked CSV counts and invalid trajectory107, valid regression split counts, all31 target mappings, objective consistency, false-feasible denominators and AD scope. Final outcomes/media were not yet reviewed. Incorporated limitations: some constraint heads have only zero/nonviolating training values; stroke prediction underperforms the mean; minimum pressure/negative power also lack separate heads. Final cross-method failure tables will use new-proposal fractions, not the surrogate's combined offline+online fraction. Review saved as claude_dataset_review.md.

- Corrected K6 surrogate seed3 complete: 128 offline +40 new +8 N=1 =176 charged calls. New proposals30/40 valid/feasible; ten wall-penetration failures. Final checks6/8 feasible; two batched-feasible candidates fail the N=1 penetration check. Verified best M3.495385kg/E1352.007J/F2055.508N/L-0.805512, versus nominal L-0.383851. New wall309.10s; cold data+training+search622.41s. Inner-skin1.120kg and max terminal penetration2.382mm remain reported separately. Phase baseline L-1.048484 still wins. CEM seed3 has started.

- Corrected K6 CEM seed3 complete:176 calls,129/168 search proposals feasible,7/8 N=1 checks feasible. Search rejects36 wall-penetration and3 crossing cases; a further crossing is rejected during verification. Verified best M3.261538kg/E1292.100J/F1933.512N/L-0.742244; wall605.25s. Verified ordering differs from batched ranking. Newton finite-difference seed3 starts next.

- Corrected K6 Newton FD seed3 complete:176 charged calls, new-proposal physics/feasibility fractions 0.8512/0.8333,7/8 verified feasible. Best M3.175385kg/E1389.731J/F2216.057N/L-0.690296; wall692.92s. Seed3 ranking after N=1 checks is surrogate, CEM, FD; all improve nominal but lose to the phase baseline. Remaining seeds7 and19 are required before aggregate conclusions.

- Corrected K6 surrogate seed7 complete:176 charged calls; proposal valid/feasible0.675/0.675, 6/8 N=1 checks feasible. Best M3.384615kg/E1473.830J/F2052.879N/L-0.740500; new305.58s/cold618.90s. Batched winner rejected during N=1 verification; only actual feasible outcomes selected. CEM seed7 follows.

- Corrected K6 CEM seed7 complete:176 calls, proposal physics/feasibility0.7560/0.7381, 7/8 N=1 checks feasible. Best M4.012308kg/E1428.102J/F2289.277N/L-0.966055; wall601.69s. This beats completed surrogate runs under nominal settings, but the phase baseline remains better. Five of nine K6 searches complete; FD seed7 follows.

- Corrected K6 Newton FD seed7 complete:176 calls, proposal physics/feasibility0.7798/0.3274, 5/8 N=1 checks feasible. Best M3.433846kg/E1597.010J/F2557.546N/L-0.729063; wall693.57s. Six of nine K6 searches complete. All verified outcomes so far improve nominal; phase baseline still has the lowest objective. Final seed19 cohort starts next.

- Corrected K6 surrogate seed19 complete:176 calls, proposal valid/feasible0.825/0.825, 6/8 N=1 checks feasible. Best M3.790769kg/E1454.294J/F2030.375N/L-0.879426; new307.52s/cold620.84s. All three K6 surrogate searches complete; seed19 is strongest. CEM and FD seed19 remain before K8 and additional references.

- Corrected K6 CEM seed19 complete:176 calls, proposal physics/feasibility0.6905/0.6845, 5/8 N=1 checks feasible. Best M3.372308kg/E1345.447J/F2144.673N/L-0.770093; wall601.54s. All three CEM runs complete; seed7 remains strongest. Eight of nine K6 comparisons complete; FD seed19 follows.

- Corrected K6 Newton FD seed19 complete:176 calls, best M3.224615kg/E1371.411J/F2211.313N/L-0.708965; wall689.00s. All nine K6 searches complete, all verified bests feasible and improving nominal, and all nine nominal rechecks exactly reproduce baseline. Package source hashes match corrected dataset. k6_cohort_review.json independently checks budgets, source and outcomes. CEM mean objective is slightly lower than surrogate at this preset; no universal AD advantage is claimed.

- K8 surrogate search is running with its independent18D model and the same176-call accounting. Its unchanged N=1 nominal is numerically invalid: terminal wall depth8.685mm exceeds6.25mm; objective remains null. Candidate verification continues. The reporting aggregation needs a null-safe own-baseline comparison for this newly observed failure; that postprocessing fix will follow physics completion and will not change any run, objective or physical limit.

- Corrected K8 surrogate seed3 complete:176 charged calls, proposal valid/feasible0.850/0.850, 4/8 N=1 checks feasible (nominal invalid). Best M4.640000kg/E1587.656J/F2341.257N/L-1.122953; new305.98s/cold617.12s. Best nominal-preset objective across the tested trajectories, including phase, but only one seed and a different nominal curve/search box; not a dimension-only causal comparison. All ten searches complete. Additional data-only and refined checks follow outside search budgets, and native K8 recording will accompany K6 media.

- Data-only N=1 references complete (two extra calls): K6 best batched offline sample fails9.965mm terminal penetration; objective null. K8 passes withM3.507692kg/E1274.180J/L-0.833538. A single failed K6 reference does not rule out better offline-only selection with more checks. Seeded proposal-origin replay finds all four selected surrogate winners in Adam archives; K6 new proposal Adam/uniform counts13/27,10/30,10/30 andK8 27/13. No gradient-vs-uniform ablation claim. Four refined selected-path checks are running.

- All four additional refined selected-path checks completed; none is fully feasible. K6 CEM: tracking53.715mm, wall3.548mm (physics valid, tracking rejected). K6 FD: tracking60.991mm and wall10.913mm (both rejected). K6 surrogate: tracking49.222mm but wall10.918mm (physics invalid). K8 surrogate: tracking violation with otherwise valid physics. All objectives remain null. These failures preclude claims of resolution-robust optimized trajectories; finer nominal K6 baseline remains feasible. No physical limits were loosened or trajectories retuned. Timed experimental physics is complete; final postprocessing fixes and native export follow.


- Fresh Claude source/quantitative review independently verified budgets, every method mean, N=1 feasibility, false-feasible denominators, invalid K8 nominal, skin accounting and all four refined failures. No data/source correctness blocker was found; its documentation blocker requested clearer refined-failure caveats in the lead and comparison sections. Those caveats are now explicit. Review: `results/earth_articulated_corrected/claude_results_final_review.md`. Media and final process closure remain outside that approval scope.
- The full suite printed 28 passed and wrote JUnit XML, but its process returned 143. Native multi-view export also returned 143 after completing the first view and interrupting the second. The cause is unresolved; successful assertions alone are not a clean process exit. No renderer remained afterward. Export now resumes only recordings whose source hash, completion metadata and full decoded frame count match; the partial second view is being rendered again. Full tests will be rerun without a concurrent renderer.

- Claude follow-up accepted the revised quantitative claims, source-freeze verifier and export resume logic. Its media documentation blocker identified that opaque bucket walls hide retained particles in the chosen cameras. Added explicit report/demo caveats, links to baseline/optimized raw-particle reconciliation figures, and the distinction between instantaneous HUD cavity occupancy and terminal retained mass. The videos show actual coupled motion but do not alone prove containment. Also bound exported config/metrics/raw states to the selected original run, and added source/test/config hashes and start time to the clean test process manifest.

- All seven corrected native MP4s completed: baseline oblique/side, selected K6 surrogate oblique/side, best K6 CEM, exploratory K8, and baseline-versus-surrogate comparison. Full decode validates 189 frames at 20 FPS each. Resumed export process exited 0; `delivery.json` and `delivery_process.json` record the outcome. Digging/hold frames for every selected run were inspected; representative PNGs and source hashes are in `review_frames/`. The full current test suite is now running alone through the reproducible delivery validator, with explicit subprocess status recording.

- Isolated final regression completed cleanly: 28 passed in 336.29 s, zero failures/errors/skips; pytest subprocess returned 0 and the overall validator returned 0. `final_test_process.json` includes start time and source/test/config hashes; XML/logs are saved separately from the interrupted attempt. Final artifact validation also passed: 20 legacy hashes unchanged, only reporting/export differ from frozen package sources, ten 176-call searches, 1,504 unique cohort calls, undefined improvement for invalid K8 nominal, all four refined selections infeasible, and seven full video decodes/provenance checks. `final_validation.json` is reproducible with `scripts/validate_articulated_delivery.py`. Final Claude closure review is next.

- Final independent Claude Sonnet closure review approved the research implementation/delivery with no remaining correctness or misleading-claim blockers (`claude_final_closure_review.md`). It directly inspected representative CEM/K8 images and earlier baseline/surrogate views, reviewed source/provenance and recorded validation evidence, and explicitly did not run tests or decode videos itself. Both documentation blockers are closed. Report/demo/README/task status now reflect completion; RUNBOOK clarifies that the artifact validator checks saved reporting outputs rather than rerunning the reporting function. Baseline raw trajectory was independently rechecked byte-identical to `validation/coupled/trajectory.npz`.
- Final scope: original procedural 3R dynamics, simplified pressure-limited hydraulic estimates, configurable spline/IK/PD trajectories, two-way MPM, GPU batching, separate K6/K8 differentiable surrogates and measured optimization, native recordings, plots/tests/provenance and reproducible commands are complete. All four selected paths fail finer-reference constraints; world-index particle-label repeatability fails its original gate; shallow contact-skin accounting and surrogate false-feasible predictions remain material limitations. No calibrated hydraulic consumption, real-machine validity, numerical convergence or differentiation through Newton MPM is claimed. Existing UR10, cable and bucket-only task sources/tests are preserved.

- Added a dedicated GPU throughput section to `earth_articulated_report.md`, separating it from numerical sensitivity. It defines rollouts/s, world-steps/s, speedup, efficiency and timing scope; records the 32-world throughput peak and 8.7% decline at 64; distinguishes aggregate throughput from batch latency; and states that the precise bottleneck and plateau extent are unmeasured. Added raw-result filenames and a scaling-only reproduction command. This is a documentation update using the existing three-repeat A100 measurements; no simulation, timing, model or generated result was changed.


## Extended GPU throughput study — complete

- User requested new measurements, figures and comparison with GPU/CPU capacity. Plan: `TASKS/earth_throughput.md`; separate outputs `results/earth_throughput/`. The physics package and previous experiment artifacts remain unchanged. New study will randomize independent process repetitions across dense batch sizes around and beyond the old peak, compare CUDA graphs and CPU affinity, and profile separately from timings.
- Inventory confirms A100-SXM4-40GB, 400 W power limit, 12 exposed vCPUs (VM topology 6 cores x2 threads), about83.46 GiB usable RAM and no cgroup CPU quota. Nsight Systems/Compute are installed, but hardware performance counters and CPU perf sampling are restricted. Use CUDA timeline tracing and process/NVML telemetry; do not equate NVML utilization with percentage of theoretical FLOPS/bandwidth. An idle26% NVML reading with no compute process needs a recorded idle baseline.

- Instrumented pilots at1/32/128 worlds passed all161 physical/feasibility checks. N1 physical metrics match the previous benchmark exactly. Timers agree with the unchanged Environment timer to about1e-5 relative. Pilot times17.313/50.311/211.715s; N128 rate0.605 rollouts/s recovers part of the earlier64-world decline, motivating a pre-sweep extension to256 worlds. These pilots are not mixed into the randomized comparison.
- Independent source review found custom --config was not forwarded and resume could accept a previously failed sampler. Fixed both before main collection; the resolved config and physics hashes are frozen and checked. Host busy time now excludes separately reported VM steal. The worker holds its context0.3s after all timed work for bracketing telemetry; this dwell is explicitly excluded from both timers. Three CPU tests validate time-weighted interpolation/coverage and GPU interval-union math.

- Source follow-up review approved the measurement implementation. A custom hold=1.0 s pilot verified config forwarding, matching source hashes and full telemetry coverage; timing differs by0.00101%. The randomized42-run/2313-world sweep is now running sequentially with frozen source/config/schedule. Nsight graph-node tracing succeeded forN1; its diagnostic trace is separate from throughput data.

- Fresh Claude Sonnet analysis review found no blockers in timing, telemetry integration, profile isolation, interval union, scaling math or capacity-calibration arithmetic. It did not execute code/GPU work. Clarified CPU driver-wait, whole-device idle energy and tracing-inflated launch time in figures; API shares now use interval unions to avoid nested runtime/driver double counting. Fixed partial-sweep plotting when a control count is not yet available. Review03 and raw response are retained.

- First randomized block has completed13/14 cases, all feasible;256 worlds is running. Dense sampling finds a new provisional peak at40 worlds:57.443s or0.69634 rollouts/s,9.46% aboveN32 (0.63617). N48/64/96/128 give0.5817/0.5802/0.5902/0.6046; repetitions remain. First controls: graph-offN1=109.549s vs17.322s on; graph-offN32=127.464s vs50.301s on; one-vCPU N32=50.307s; monitor-offN1=17.316s. These are first-block observations, not final medians.
- Installed Newton GS source caps launch at2xSM_count blocks and64 threads/block, then processes additional rows in per-thread loops. N1 trace shows216x16 and61.6% of summed kernel time inGS. Independent hardware follow-up accepts this as a plausible mechanism for diminishing returns, not proof of the dip or measured occupancy. Larger profiles remain queued.

- First block completed cleanly (14 runs/771 world rollouts). N256 passes all256 checks at414.919s,0.616988 rollouts/s, with roughly18.48 GiB sampled GPU allocation. This is11.40% below the provisionalN40 peak despite substantial free VRAM. All results remain provisional until the next two randomized blocks finish; no physics or timing-driver changes have been made.

- Two blocks completed cleanly:28 runs/1542 accepted world rollouts. N40 timings57.4429/57.4519s reproduce the new0.696 rollouts/s peak. N256 timings414.919/414.813s, N128211.709/211.744s, and one-vCPU N3250.3066/50.3088s are consistent. Third block started. Current analysis tests pass3/3 with clean process status, JUnit output and source hashes.

- All42 scheduled timed processes completed with exit0; the sweep process also exited0. All2313 world rollouts are valid and feasible. ThreeN40 runs give0.6960–0.6963 rollouts/s; allN256 timings414.81–414.92s reproduce the lower plateau. Both30s idle baselines completed. N32/N128 diagnostic profiles and separate hardware reference benchmarks are now running sequentially; no profiled timing enters the throughput comparison.

- Initial capacity-reference attempt failed because the installed PyTorch2.9.1 build is CPU-only; no capacity results were emitted. Failure and subprocess status are retained in followups.log/followups_process.json. Preserve that build and add CuPy13.6.0 only to.venv for direct cuBLAS pedantic FP32 SGEMM and device-copy references; CPU references still use PyTorch. Existing NumPy and physics packages are unchanged.
- Post-sweep diagnostic amendment: the peak is nowN40 rather than the earlierN32, so add separateN40/N48 CUDA traces to inspect the measured peak/drop. These are excluded from all42 throughput repetitions. N32 trace confirms216x64 GS launch, but GS accounts for41.2% of summed kernel time, with voxel extraction and sorting substantial. The report will not attribute the entire plateau to GS.

- All five profiles and the CuPy reference retry completed cleanly. Peak/drop attribution: GS summed time315.09→595.29ms for40→48 worlds accounts for76.7% of added summed kernel time in the sampled digging window; fixed216x64 geometry, voxel extraction and sorting remain explicit. No causal launch-tuning or measured occupancy claim. GPU dense pedantic FP32 reaches19.138TFLOPS (98.1% nominal);512MiB copy read+write1373.83GB/s (88.3% nominal). CPU1/6/12-thread FP32 rates0.1305/0.7295/0.7329TFLOPS. Exact numerical/copy checks passed.
- Final saved-artifact validation passed:42 runs/2313 accepted worlds, full coverage for39 monitored runs,22 unchanged physics source files, five profiles, and maximum timer difference0.00156%. Analysis tests pass3/3 with process0 and source hashes. Final report/figure review follows.

- Final fresh Claude Sonnet review approved with no correctness or misleading-result blockers (`results/earth_throughput/reviews/04_final_review.md`, CLI exit 0). It read the source, representative raw artifacts, all five figures and profile CSVs; it did not run tests or inspect SQLite directly. Four independent review stages are complete. Clarified whole-device memory including idle, median-of-run-mean power, and inferred VM machine type; corrected figure grammar. Figures were regenerated, all three analysis tests passed again, saved-artifact validation passed, and final code/test/validation hashes agree. No timed measurements or physics sources changed.
- Extended-study outcome: 40 worlds is the best tested batch at 0.6962 rollouts/s (12.06x single-world); 48–256 worlds form a lower 0.58–0.62 plateau. At 40 worlds, used GPU memory is 4.074/40 GiB and process CPU time is 1.001/12 thread-equivalents. The one-vCPU control changes latency by -0.12%. Separate library reference workloads reach 98.1% of nominal FP32 peak and 88.3% of nominal memory bandwidth; these do not measure physics utilization. Profiled GS and voxel-processing costs provide attribution, with hardware-counter limitations retained. Final report: earth_throughput_report.md; raw measurements, PNG/SVG figures, scripts/process evidence and reviews: results/earth_throughput/. Existing simulation tasks and earlier results are preserved.

## Shape-constrained 3D excavation planning — 2026-12-10

- Created `SPECS/newton_earth_hole_plan.md` for persistent multi-cycle excavation
  of specified bottom footprints/depths, with allowed slopes, protected terrain,
  physical dumping, settled-hole geometry and mass accounting. Includes base
  yaw, swing hydraulic estimates, spatial splines and a terrain-conditioned
  surrogate. Existing prototype parameters remain labeled assumptions.
- Defined paired direct-Newton CEM and surrogate-gradient comparisons, both
  open-loop and with cycle-level MPC; same-model CEM and matched-horizon controls
  separate search, prediction and replanning effects. Costs include collection,
  training, candidate prefix replay and Newton verification. No real-time claim.
- Planned three granular presets, three core shape families, size/depth variants,
  separate material/shape holdouts and robustness/ablation experiments. Added
  related-work context and a conditional research contribution rather than a
  promise of novelty or publication.
- Numerical diagnosis/repair is a gate before large datasets: preserve known
  fine-reference failures, separate grid/particle/time/iteration/domain effects,
  validate full soil-history continuation, then qualify final selections equally
  across methods. Unresolved sensitivity must limit the reported conclusions.
- Created `TASKS/newton_earth_hole.md` with 13 pending vertical batches, explicit
  dependencies, validation procedures, acceptance criteria, review requirements
  and the first execution prompt. Proposed commands are labeled as future
  interfaces. All implementation batches remain pending.
- Validation for this documentation change: inspected current source/configs,
  existing reports and cached literature; author-reviewed both plans and checked
  numbered batches, Markdown fences and referenced existing paths. No code,
  physics results, datasets or recordings changed; no simulation tests were run.


## GitHub preparation — paused 2026-12-10

- User authorized publishing the current source to personal repository
  `https://github.com/fjavid/cnstrction_rob.git`. Remote is empty; authenticated
  account and repository owner are `fjavid`. Local branch is `main`; `origin`
  points to that URL. Nothing is staged, committed or pushed.
- Prepared comprehensive agent/output ignores, rewritten README, requirements.txt,
  a 119-package installed dependency snapshot, packaging metadata, Python version,
  text attributes and third-party notices. Updated RUNBOOK/ARCHITECTURE for a fresh
  checkout. Existing simulation sources and generated results are unchanged.
- Passed dependency checks, installation dry-run, editable installation, original
  frozen-source checks, ignore/path checks and a publication secret-pattern scan.
  Fresh Claude Sonnet packaging review and follow-up both reported no blockers.
- Full pytest was interrupted at the user's request after partial progress;
  no full-suite pass is claimed. All task command processes are stopped.
  Review/check logs and pause metadata are in `.venv/cache/github_prep/`.
- Resume with final validation and publication inventory, then stage the intended
  source/docs/configs, commit and push main. The user has already authorized that
  push; the pause changes timing, not its approved destination or scope.


## GitHub source snapshot — validated 2026-12-10

- Resumed the authorized publication to `fjavid/cnstrction_rob` after the pause.
  The initial `main` snapshot contains 101 source, test, configuration and written
  documentation files. Agent installations/instructions, the virtual environment,
  downloaded assets and generated experiment outputs are excluded by `.gitignore`.
- README documents setup, examples, current limitations and the planned status of
  the hole/MPC extension. Requirements include the 119-package tested environment;
  project metadata, Python version, text attributes and upstream notices are included.
- The resumed full CPU/GPU suite passed all 31 tests in 374.84 seconds with process
  exit 0. Package dependency checks, frozen simulation-source checks, ignore rules,
  publication inventory and secret-pattern checks passed. Two fresh Claude Sonnet
  packaging reviews previously completed without blockers.
- No simulation implementation or historical results were changed. Validation
  logs remain local in `.venv/cache/github_prep/`; Git tracks the reproducible code
  and written study reports, not datasets, measurements, checkpoints or recordings.
