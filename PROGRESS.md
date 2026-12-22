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


## Hole excavation study, branch `feat/earth-hole` (started 2026-12-10)

Primary spec `SPECS/newton_earth_hole_plan.md`, batches in `TASKS/newton_earth_hole.md`.
Nothing is staged or committed. Earlier studies and `results/` trees are untouched.

### Starting evidence

- Installed versions: Newton 1.8.0, Warp 1.20.0, MuJoCo and MuJoCo-Warp 3.17.0,
  NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.9.1+cpu; A100-SXM4-40GB idle at start.
- Baseline before any edit: `scripts/validate_articulated_delivery.py --sources-only`
  passed; 13 CPU articulated tests passed (1 GPU test deselected).
- Preserved finer-reference failures, read from
  `results/earth_articulated_corrected/refined_optimization/comparison.csv`:
  K6 CEM fails tracking; K6 finite difference fails bucket wall penetration and
  tracking; K6 surrogate fails bucket wall penetration; K8 surrogate fails
  tracking. Batch 2 reproduces these before interpreting them.

### Batch 1: target regions and hole metrics from particles (implemented; reviewed, no blockers)

New files: `src/newton_demo/earth_hole/{config,target,metrics,synthetic,validation,cli}.py`,
`configs/earth_hole/target.json`, `tests/test_earth_hole_target.py`. No shared
file changed. No Newton physics is run by this batch.

- `target.py` defines the required region C (column over the bottom footprint),
  the allowed envelope A (footprint grown by `bottom_margin_m` at the bottom and
  `top_margin_m` at the surface, plus `overdepth_m`), and the spoil zone, for
  round, elliptical and rounded-rectangle footprints with rotation. It rejects an
  empty removal volume, a bottom below the floor clearance, regions that leave
  the site and a spoil zone that overlaps the allowed top footprint.
- `metrics.py` spreads each particle as a cube of its own bulk volume over an
  independent metric grid, finds the supported terrain surface per column and
  scores volumes from that surface. The mass ledger is origin (required,
  excavation, spoil, other) by final location (the same plus bucket, airborne,
  escaped).
- Commands and results:
  `.venv/bin/python -m pytest tests/test_earth_hole_target.py -q` gives 6 passed in 29 s
  (5 before the review follow-ups).
  `.venv/bin/python -m newton_demo.earth_hole.cli validate --check target --output results/earth_hole/target_validation`
  exits 0 with all ten checks true; outputs `target_validation.json`,
  `scenarios.png`, `measurement_error.png`, `command.log`.
- Measured at the default 20 mm metric grid with 20 mm particles: footprint area
  and required volume within 0.26 % of analytic for all three shapes (1.08 % at
  40 mm, 0.06 % at 10 mm). A lattice bed reproduces filled, empty and partly
  filled cell fractions to 3e-14, and a sharp dense surface to 1e-15 cell heights.
  One particle 0.2 m above the bed leaves the surface unchanged and is reported
  as 8e-6 m3 of unsupported volume. A particle only 10 or 20 mm above a dense
  bed is inside the two-particle gap and does raise its column. The ledger sums
  to the total mass within 3.4e-10 kg of 899 kg; that is a floating-point check
  only, because the ledger is a count of the same masses.
- Thirteen hand-built scenes give the intended verdicts: filled fails (remaining
  material, bottom coverage); vertical, 52 degree and 34 degree walls all pass;
  shifted hole, too wide, too deep, compacted-not-removed, spoil outside the
  zone, spoil heaped on the rim and last load in the bucket each fail for their
  own reason. A load held above the hole or above the spoil zone with no bucket
  mask from the caller fails as unsupported material (added after review). A
  correct hole reads 0.5 % of the required volume as missing, from jittered
  particles under the hole floor.
- Metric refinement: over-excavated volume of the too-wide scene is 80.3 %, 88.0 %
  and 88.9 % of the required volume at 40, 20 and 10 mm. 40 mm is too coarse;
  20 mm differs from 10 mm by under 1 %.

Decisions, each forced by a measurement:

- Volumes use the supported surface, not cell-by-cell mass differences. With
  nothing dug and 1 mm of random motion on every particle, the cell-by-cell
  formula reported over-excavation of 2.9 required volumes with the unclipped
  mass ratio (a scratch measurement during development, not kept in the tree).
  The reviewer measured 2.0 required volumes with f clipped to [0, 1] as the
  spec writes it. The surface version reports 0. The spec formulas are kept,
  with f taken as the occupancy under the supported surface.
- Surface changes below a 10 mm dead-band (half a particle spacing) do not count
  as lowered or raised ground. 1 mm of particle noise moves the worst of 5,400
  columns by 6.8 mm. In the preserved articulated baseline, soil away from the
  bucket moved 4.5 mm (median) during the dig, in a small bed that was still
  slumping into its wall gaps.
- Material counts as unsupported only above a vertical gap of two particle
  sizes. On the real settled bed of that preserved run, a one-cell rule cut
  1.1 % of columns short at 20 mm cells and 50 % at 10 mm; the two-particle rule
  gives 0 % and 0.04 %.
- Mass movements are net balances of whole regions. One-way counts of particles
  crossing a region boundary read 6.7 % of the required mass as spill under the
  same 1 mm noise; net balances read 0.7 %.
- Compaction is the volume the retained soil of the excavation column would
  fill at its initial bulk density, minus the volume it fills now.
- Ground raised anywhere outside the spoil zone is a failure, including inside
  the allowed top footprint. Otherwise heaping spoil on the rim passes.
- Final particles more than three metric cells above the terrain of their own
  and the eight neighbouring columns count as airborne. They are a ledger
  location of their own, never delivered material, and fail the hole above the
  misplaced-mass limit. Before this a held load with no bucket mask passed when
  it hung above the spoil zone.

Review (round 1, fresh Claude sub-agent, read-only): no blockers. Full text in
`results/earth_hole/reviews/batch01_round1.md`. Follow-ups applied: the airborne
rule above, a direct test of the rotation sign, a mirrored-ellipse scene, a
too-wide vertical hole, a ledger check against the measured pile volume, a
"skipped" value instead of true when the preserved recording is absent, and
the corrected statements in this section. `validate --check target` exits 0
again with ten checks true and now also writes `noise_and_settlement_sensitivity`.

Unresolved or provisional:

- Site layout, hole size and all tolerances in `configs/earth_hole/target.json`
  are provisional. Batch 5 fixes them from the physics pilot, before any
  optimization. The 10 % missing/over/misplaced and 15 mm bottom tolerances
  are not yet justified by physics.
- Loose soil at the surface reads low by its missing fraction of two cells.
  Spoil pile heights are therefore lower bounds until checked on real piles.
- The metric has seen real MPM particles only in one settled bed from the old
  3R scene. Dug holes and dumped piles from Newton arrive with Batch 4.
- The next scene must fill the bed wall to wall and wait for a measured settled
  state before the initial terrain is recorded, given the slumping seen above.
- The false-signal check holds at one operating point only (reviewer finding,
  reproduced by `sensitivity_checks`). With 1 mm of random motion the worst
  column moves 6.8 mm on a bed with 10 % lattice jitter, 10.4 mm at 20 % and
  193 mm at 30 %, where two stacked cells under 0.5 occupancy end the soil
  stack early (2.0 % false over-excavation). 3 mm of independent motion reads
  5.1 % over-excavation and 6.9 % compaction in an undug bed. The real settled
  bed has a cell-occupancy spread between the 20 % and 30 % cases. The dead
  band and the stack rule are therefore unproven for disturbed soil and must be
  set from measured scatter on Batch 4 particles before tolerances are frozen.
- The compaction limit is too tight for its region. It is 5 % of the required
  volume but is measured over the whole top-footprint column, about 14 times
  larger. A correct hole whose retained bed settles uniformly by 1 mm reads
  3.0 %, and by 2 mm reads 6.9 % and fails. Batch 5 must set this limit, or
  narrow its region, from the settlement the physics shows.
- The dead band also hides thin scattered spill. The reviewer placed 8 % of the
  dug soil as single particles on the rim inside the allowed top footprint; it
  read as 5.6 % raised ground and passed, and no mass check applies there.
- A full-height pillar on 9 % of the bottom footprint passes the 90 % coverage
  limit; the maximum bottom error is reported but not limited.

### Batch 2: contact diagnosis on the preserved 3R machine (implemented, validated and approved in review round 2)

New files: `src/newton_demo/earth_hole/{contact,contact_report}.py` and
`tests/test_earth_hole_contact.py`. `scene.py` holds the two functions the repair
needs, `union_mesh` and `collider_model`. `cli.py` gained `diagnose --stage` and
`validate --check contact`. No `earth_articulated` source, configuration or
result changed. The diagnostic environment subclasses the preserved one and adds
logging that reads state and writes only its own buffers. For the watertight
repair it also replaces the module attribute `environment.make_soil` in memory
while the preserved constructor runs and restores it afterwards.

Commands, run one at a time on the A100. Raw outputs are under
`results/earth_hole/numerics/contact/<stage>/`, the report under `report/` there.

```bash
for stage in reproduce variability repair sweep leak geometry scenes depth qualify watertight; do
  .venv/bin/python -m newton_demo.earth_hole.cli diagnose --stage $stage --output results/earth_hole/numerics/contact
done
.venv/bin/python -m newton_demo.earth_hole.cli validate --check contact --output results/earth_hole/numerics/contact
```

`validate --check contact` exits 0 with all eight checks true in 22 s on the CPU.
It reads the saved stage outputs and writes `contact_validation.json`, 18 CSV
tables and six figures (`failure_timelines`, `variability`, `sweep`, `scenes`,
`repairs`, `crossings`). The checks are: preserved failures reproduced, logging
does not change physics, static load balances, impulse accounting closes, graph
capture changes nothing, watertight hold
keeps the load and the dump empties the bucket, the conservative case passes at
both references, and the repair leaves the load unchanged.

#### What was already correct

- Reproduction. All four preserved finer-reference failures rerun from their
  saved `config.json` and `parameters.json`, with and without the new logging,
  give a maximum relative difference of 0.0 and the same failure reasons in all
  8 runs (82 to 84 s each).
- Impulse accounting. Over the 24 variability runs (the residual is summed over
  the four worlds of a run) the change of total soil
  momentum matches gravity plus the harvested collider impulses within 0.004 %
  of the impulse on the moving bodies. A CPU test shows the balance fails when
  the impulse has the wrong sign or is counted twice.
- Static load. During the hold the soil force on the arm equals the carried
  weight within 0.02 %, and the joint moments from the wrench, from the weight
  and from the controller agree within 0.31 %. Force point, frame and centre of
  mass are therefore consistent.
- One world against a batch. Each preserved failure alone in one world differs
  from the same path among 4 or 2 worlds by at most 0.16 % in path error, 0.52 %
  in peak force, 0.38 % in energy and 1.9 % in retained mass. The final
  wall-penetration number differs by 20 to 89 %, because it is the depth of one
  particle.
- CUDA graph capture and 40 rigid iterations change nothing (0.0). A rigid step
  of 0.3125 ms with the controller at the same rate changes peak force by at most
  0.5 %. Doubling the settle time changes it by at most 0.8 %.

#### Variability at the two preserved references

Six paths (four K6, two K8) over six particle samplings at the nominal reference
(40 mm grid, 5 ms coupling, 1.25 ms rigid step, 50 MPM iterations) and at the
finer one (30 mm, 2.5 ms, 0.625 ms, 100 iterations), both with 8 particles per cell. That is 72 pairs in 24
runs, about 29 s and 115 s per four-world run.

| Reference | Pairs passing the preserved gates | Tracking failures | Wall-penetration failures | Floor leaks | Closed-wall passage above 1 % |
|---|---|---|---|---|---|
| nominal | 19 of 36 | 4 | 12 | 7 | 23 |
| finer | 5 of 36 | 26 | 6 | 20 | 0 |

Scatter between samplings is 0.9 to 1.1 % on peak force, 0.6 to 0.7 % on
estimated pump energy, 0.8 to 1.1 % on path error and 1.9 to 5.5 % on retained
mass. The shift from the nominal to the finer reference is far larger: peak
force +9.8 to +18.9 %, energy +4.6 to +11.2 %, path error +11.5 to +21.6 % and
retained mass +15.5 to +41.6 %. So the same failure types appear at both
references, and the preserved scene does not meet the 10 % inter-reference
target at 8 particles per cell.

#### The four preserved failures

| Case | Preserved reasons | Path error at nominal, mean of six | Shift at the finer reference | Tracking failures (nominal, finer) | Wall-penetration failures (nominal, finer) |
|---|---|---|---|---|---|
| `k6_cem` | tracking | 46.4 mm of 50 | +16 %, force +18 % | 0/6, 6/6 | 4/6, 0/6 |
| `k6_finite_difference` | wall penetration, tracking | 50.1 mm of 50 | +22 %, force +13 % | 4/6, 6/6 | 3/6, 1/6 |
| `k6_surrogate` | wall penetration | 43.0 mm of 50 | +16 %, force +19 % | 0/6, 4/6 | 1/6, 2/6 |
| `k8_surrogate` | tracking | 47.7 mm of 50 | +14 %, force +15 % | 0/6, 6/6 | 3/6, 1/6 |

Tracking: the three paths that fail tracking sit 0 to 7 % under the 50 mm limit
at the reference they were optimized on. The finer reference gives 13 to 19 % more soil
force, the PD controller deflects in proportion, and the limit is crossed. This
is a load difference between the references, not a contact defect.

Wall penetration: the preserved gate reads the depth of the single deepest
particle at the end of the run. It trips in 0 to 4 of 6 samplings at either
reference, so it follows the sampling. The cause is in the next section.

#### Cause of the wall crossings and floor leaks

The installed implicit MPM solver (`implicit_mpm_model._create_body_collider_mesh`
and `_merge_meshes`) concatenates the box meshes of a body, and all static
shapes of a world, into one collider mesh. Where two boxes touch, both faces
stay in the mesh, inside the solid. The solver takes the sign of the collider
distance from the average face normal, which is undefined along those seams.

- For the preserved bucket the concatenated mesh has 0.02675 m2 of faces with
  solid on both sides. A union surface of the same four boxes has none and
  encloses the same 0.0062775 m3 (CPU test).
- Of 291 wall crossings logged with box colliders (the count leaves out the
  no-rewind, kinematic and `project_outside` cases, which logged 2,534 more;
  stages sweep, leak, 40 mm
  walls, scenes and depth), 290 left the cavity within 6 mm of its floor (median
  0.04 mm), so they sank through the top of the bottom plate. That alone does
  not point at the seams. Their position along the plate does: 94.5 % were
  within 15 mm of the back wall or a side wall, where a wall stands on the
  plate (62 % back wall, 54 % side wall). The variability stage ran
  before exit positions were logged and is not in this count.
- All 25 floor exits with a logged position are at the foot of a bed wall, where
  the wall stands on the ground plane (y = ±0.341 to ±0.357 m or x = -0.553 m).
  They are 6 distinct spots: the four worlds of a run share one particle cloud,
  and the two stages that logged positions (leak and 40 mm walls) repeat them.
  None is under the bucket, whose lowest point was 0.08 to 0.48 m above the
  ground at the time. A particle more than
  1.73 cells inside a collider is outside the solver's distance query and is no
  longer held, which is why leaked particles end more than 100 m below ground.

#### Candidate changes, same paths and samplings before and after

| Candidate | Reference | Pairs | Wall-penetration failures | Floor leaks | Passage above 1 % | Unaccounted momentum | Mean peak force | Mean estimated energy |
|---|---|---|---|---|---|---|---|---|
| `project_outside` after each MPM step | nominal | 24 | 9 to 0 | 5 to 4 | 16 to 0 | 0.004 % to 7.4 % | 2202 to 809 N | 1422 to 1153 J |
| `project_outside` | finer | 24 | 3 to 0 | 13 to 5 | 0 to 0 | 0.001 % to 3.6 % | 2561 to 1781 N | 1553 to 1393 J |
| 40 mm bucket walls | nominal | 12 | 4 to 6 | 4 to 4 | 8 to 9 | 0.004 % to 0.004 % | 2199 to 2783 N | 1422 to 1631 J |
| 40 mm bucket walls | finer | 12 | 2 to 2 | 7 to 8 | 0 to 1 | 0.001 % to 0.001 % | 2558 to 2835 N | 1554 to 1739 J |
| watertight collider surfaces | nominal | 24 | 9 to 0 | 5 to 0 | 16 to 0 | 0.004 % to 0.001 % | 2202.3 to 2198.6 N (-0.17 %) | 1422.5 to 1421.8 J (-0.05 %) |
| watertight collider surfaces | finer | 24 | 3 to 0 | 13 to 0 | 0 to 0 | 0.001 % to 0.001 % | 2560.6 to 2563.7 N (+0.12 %) | 1552.9 to 1554.1 J (+0.08 %) |

- `project_outside` is rejected. It moves particles with no reaction on the arm,
  so the impulse accounting no longer closes, the load falls by 30 to 63 %, and
  floor leaks remain.
- Thicker walls are not adopted. 40 mm walls keep the seams and the crossings,
  and they are a physical change that raises the load 11 to 27 %. With 60 mm
  walls all four preserved paths fail their own floor or end-wall screening, and
  with 50 mm one does, so those could not be compared at all.
- Watertight collider surfaces are adopted. Every solid the soil touched keeps
  its shape. The chassis box and the ground plane outside the bed walls are not
  in the watertight set; no soil reached either in any run (escaped mass 0). Links
  and bucket are the union of their preserved boxes, and the bed is its four
  walls on a 0.1 m slab whose top is the old ground plane. The soil solver reads
  a second, shape-only model for these surfaces and takes poses, centres of mass
  and contact inertia from the rigid model as before. Tracking failures stay (4
  to 4 and 16 to 15), as expected for a load effect. At 8 particles per cell the
  largest particle depth in a wall slab falls from 12.5 mm to 3.7 mm and 1.5 mm.

#### One factor at a time, from the finer reference

Mean and largest relative change over the four K6 paths, one sampling. Scatter
between samplings is about 1 %.

| Factor | Path error | Peak force | Note |
|---|---|---|---|
| coupling step 5 ms (from 2.5) | -3.2 % | -2.7 % (largest -3.6 %) | floor leak in 4 of 4 worlds |
| coupling step 1.25 ms | +2.1 % | +2.0 % (largest +4.6 %) | no leak |
| rigid step 0.3125 ms with controller | 0.0 % | -0.1 % | |
| MPM iterations 50, 200 (from 100) | -0.3 %, +0.3 % | -0.2 %, +0.4 % | |
| 27 particles per cell (from 8) | +20.8 % | +12.4 % (largest +23.6 %) | all four paths fail tracking |
| no proxy rewind | -55 % | -7.6 % | about 100 % of the cavity mass crosses a wall |
| kinematic collider (zero contact inertia) | -26 % | +516 % | |
| bed walls 0.2 m from the soil block (from 0.1) | -35.0 % | -34.0 % | retained mass -19.9 % |
| same 10 mm particle cloud, 1.25 ms, 200 iterations, on a 40, 30, 20 mm grid | +14 %, +19 %, +2 % | +12.5 %, +12.0 %, +2.2 % | 64, 27 and 8 particles per cell |

Reading: the load follows the number of particles per cell. Going from 8 to 27
raises peak force 1 to 24 % per path (mean 12 %) and path error 19 to 23 %.
With 27 or more per cell the 40 mm and 30 mm grids agree within 3.3 % per path
on peak force; retained mass still differs by 6.5 to 27.8 % and path error by
2.5 to 5.2 %. With 8 per cell the 30 mm and 20 mm grids agree within 6 % on
force (retained mass 15 to 23 % apart), although those two runs also differ in
coupling step and iterations. The three fixed-cloud rows change grid, particles
per cell, coupling step and iterations together, so they are not one-factor
rows. Coupling step, iteration count and settle time each move the load by
under 5 %. Rigid step and controller rate were changed together, once, from
0.625 to 0.3125 ms (-0.1 %). The nominal reference's 1.25 ms rigid step with
its 800 Hz controller was never isolated, and neither was the 40 mm grid at 8
per cell. Coupling step (-2.7 %) and iterations (-0.2 %) explain about 3 of the
14 points by which the nominal mean force (2202 N) sits below the finer one
(2561 N). No sweep row isolates the 40 mm grid at 8 per cell. The direct evidence
for particles per cell is the gap between the two references: 16.6 % at 8 per
cell (2199 against 2564 N) and 4.3 % at 27 (2731 against 2848 N). The proxy rewind and the effective
contact inertia are both needed. The gap between the soil block and the bed
walls is a physical layout effect: the free-standing block slumps into it before
the dig starts.

#### Conservative contact case

Preserved machine, bed and K6 paths, watertight collider surfaces. Physical
checks per pair: static force within 1 %, static joint moments within 2 %,
impulse accounting within 1 %, closed-wall passage at most 1 % of peak cavity
mass, no soil below the floor and none outside the bed walls.

| Particles per cell | Reference | Pairs passing all physical checks | Mean peak force | Sampling std, force and energy | Largest shift from nominal: force, energy, retained mass, path error |
|---|---|---|---|---|---|
| 8 | nominal | 24 of 24 | 2199 N | 0.8 %, 0.6 % | |
| 8 | finer | 24 of 24 | 2564 N | 1.0 %, 1.0 % | +18.8 %, +11.8 %, +37.2 %, +22.1 % |
| 27 | nominal | 12 of 12 | 2731 N | 0.5 %, 0.5 % | |
| 27 | finer | 12 of 12 | 2848 N | 0.5 %, 0.8 % | +9.9 %, +5.8 %, +10.5 %, +11.2 % |

The acceptance is met: a contact and retention case passes the physical checks
at two numerical settings, with measured scatter. At 27 particles per cell the
two references also agree within the 10 % target on peak force and energy. The
force margin is thin (9.9 % on one path) and rests on three samplings. A run of
four worlds takes 51 s at the nominal reference and 211 s at the finer one with
27 particles per cell, against 29 s and 115 s with 8. One standard error on the
force shift is about 0.7 points, so 9.9 % is not distinguishable from 10 %.

Particles sit deeper in the 25 mm bucket walls at 27 per cell than at 8. During
the path the deepest particle centre is 7.0 to 12.3 mm inside a wall in all 12
nominal worlds (12.5 mm is the wall's mid-plane), with up to 33 g deeper than
6.25 mm. At the finer reference it is 4.2 to 7.4 mm, over 6.25 mm in 4 of 12
worlds, up to 3.2 g. At the end of the run the depth is at most 5.2 mm and
3.4 mm, no soil is deeper than 6.25 mm, and closed-wall passage is 0 in all 24
worlds, so every gate passes. The passage monitor counts cavity-to-outside
transitions only. It does not rule out soil resting inside a plate during the
path, and no particle positions were saved for this stage.

The preserved 50 mm tracking gate still fails on most paths with 27 particles
per cell (path error 49 to 67 mm nominal, 54 to 74 mm finer). Against 8 particles per cell with the same samplings, the density the paths
were optimized on, peak soil force is 13 to 33 % higher per pair at the nominal
reference and 0 to 24 % higher at the finer one. That is left as it is. No limit, controller gain or bucket
dimension was changed.

Hold and dump scenes on the same machine, one world each:

| Scene | Reference | Colliders | Closed-wall passage | Cavity plus wall-skin mass, hold start to end | Emptied by the dump |
|---|---|---|---|---|---|
| 8 s hold | nominal | boxes | 62 g | 2.905 to 2.917 kg | |
| 8 s hold | finer | boxes | 26 g, 15 g of it during the hold | 3.630 to 3.609 kg | |
| 8 s hold | nominal | watertight | 0 | 2.843 to 2.843 kg | |
| 8 s hold | finer | watertight | 0 | 3.681 to 3.686 kg | |
| dump | nominal, finer | boxes | 49 g, 5 g | | 100 % |
| dump | nominal, finer | watertight | 0, 0 | | 100 % |

The strict cavity mass alone falls 1 to 15 % during a hold while particle centres
settle a few millimetres into the wall faces. Cavity plus wall skin is the
carried mass used here.

#### Deeper bed: not conclusive

`diagnose --stage depth` lowers the floor 0.15 m and lifts pivot, soil surface
and paths together. Peak force falls 32 to 64 % and retained mass 60 to 100 % at
all three settings tried.

Slump alone is large enough to explain it. Floor distance is not separated: no
run holds the slump fixed while the floor moves. The preserved soil block stands free,
0.1 m from the bed walls, and a taller block slumps more before the dig. The same
stage measures the soil surface under the bucket's track at the end of the 0.6 s
settle (`depth/settled_surface.json`, highest particle centre per 50 mm of track
inside the bucket width, one world, sampling 42):

| Reference | Block height | Mean surface drop over the dug span | Largest |
|---|---|---|---|
| nominal | 0.25 m (preserved) | 36 mm | 45 mm |
| nominal | 0.40 m | 110 mm | 123 mm |
| finer | 0.25 m (preserved) | 26 mm | 33 mm |
| finer | 0.40 m | 102 mm | 115 mm |

The deepest reference cut is 154 mm below the original surface. The deeper bed
therefore leaves about 45 to 50 mm of cut where the preserved bed leaves 120 to
130 mm. The stage cannot say whether a rigid floor near the cut changes the
load. Two side observations: the preserved bed itself has dropped 26 to 36 mm
when the dig starts, and it drops 10 mm more at the nominal reference than at
the finer one. That makes the nominal cut shallower and probably contributes to
the gap between the references in the old scene. Its share is not quantified.
The largest particle speed at the end of the settle is 0.11 to 0.12 m/s
(nominal) and 0.03 to 0.04 m/s (finer), so the block is still moving when the
dig starts.

#### Decisions

- In the new scene the soil never collides with the rigid model's box shapes.
  Every body and the site get one watertight collider surface built from the
  same boxes. The four-joint machine keeps its 25 mm bucket walls.
- `project_outside` is not used.
- The new site fills its container wall to wall, so the bed does not slump
  before the first cycle, and it has a floor slab in place of the ground plane.
- Particle spacing is its own parameter in the new scene. The pilot starts at 27
  particles per 40 mm cell. The numerical freeze is Batch 6.
- Gates in the new scene are mass based (closed-wall passage as a fraction of
  peak cavity mass, mass below the floor), not the depth of one particle.
- Limits used here are in `contact_report.LIMITS`. Six were set before the
  sweeps. The 2 % load limit for a numerical repair was set after one smoke test
  and before the full watertight stage. The 1 % hold limit was written after the
  hold scenes had run and is reported as such.

#### Unresolved

- The preserved scene at 8 particles per cell misses the 10 % inter-reference
  target (force +18.8 %, energy +11.8 %). The preserved optimization results keep
  that caveat. They are not rerun.
- At 27 particles per cell every preserved optimized path fails the preserved
  tracking gate at the finer reference. No preserved path is certified by this
  batch. A valid seed case allows development to go on.
- Whether a rigid floor one cell under the cut inflates the load is not
  resolved on the old scene (see the deeper-bed section). It is measured in the
  Batch 4 pilot on the wall-to-wall site.
- 64 particles per cell was only run on the 40 mm grid, so "27 is enough" rests
  on two grids agreeing, not on a density series at one grid.
- The watertight repair was run on the four K6 paths, not the two K8 paths.
- At 27 particles per cell on the 40 mm grid, particle centres reach the
  mid-plane of the 25 mm bucket wall during the path (see the conservative
  case). Passage is 0, but the wall is thinner than a cell. The Batch 4 pilot
  and the Batch 6 freeze track this depth on the new machine.
- Rigid step and controller rate at the nominal 1.25 ms were not isolated.
- One watertight smoke test overlapped the 40 mm wall stage on the GPU. The
  wall-seconds of `geometry_wall_40mm` are therefore not clean timings. No
  timing above comes from that stage.
- The reference-pose effective inertia is still a pose-independent
  approximation of the articulated contact mobility.

#### Tests

CPU: `.venv/bin/python -m pytest tests/test_earth_hole_robot.py tests/test_earth_hole_episode.py tests/test_earth_hole_target.py tests/test_earth_hole_contact.py -q -k "not gpu"`
gives 21 passed, 2 deselected (102 s).

GPU and preserved regression tests in one run, after the last diagnostic stage:
`.venv/bin/python -m pytest tests/test_earth_hole_contact.py tests/test_earth_hole_target.py tests/test_earth_articulated.py tests/test_articulated_leakage.py tests/test_articulated_reconciliation.py tests/test_smoke.py tests/test_newton_earth.py -q`
gives 42 passed in 505 s. That includes the two GPU contact tests (the logged
run equals the preserved environment bit for bit and closes momentum, 52 s; the
sampling that leaks with box colliders keeps its soil with watertight surfaces
at the same peak force within 3 %, 48 s) and the preserved pendulum, UR10,
cable, excavation and articulated tests. `scripts/validate_articulated_delivery.py --sources-only`
prints "Source checks passed" after the last edit of this batch. That script rewrites
`results/earth_articulated_corrected/source_freeze_check.json` on every run. The
file holds source hashes and fixed strings with no timestamp, and the check
reports the preserved sources unchanged, so its content is the same as before.
It is the one file in a preserved results tree that this work has rewritten (by
me and once by the round 2 reviewer). The check is not run again.

New tests in `tests/test_earth_hole_contact.py` (8 in total): the passage monitor
separates a wall crossing from a mouth exit, the floor monitor keeps the first
sample below the limit, the momentum balance closes only with the impulse on the
collider, the static balance recovers a known load about each joint, the union
surface keeps the bucket volume and has no face inside the solid, and the deeper
bed keeps the joint reference.

### Batch 3: four-joint machine in air (implemented, validated and approved in review round 1)

New files: `src/newton_demo/earth_hole/{machine,motion,actuation,episode,simulate,recording}.py`,
`make_machine` in `scene.py`, `configs/earth_hole/air.json` and
`tests/test_earth_hole_robot.py`. `cli.py` gained `simulate` and `replay`. No
`earth_articulated` file changed, and the 3R tests pass (they are in the
42-test GPU run recorded under Batch 2).

- Machine. A swing joint about world +Z at (-0.8, 0) carries a 150 kg upper
  structure with an explicit inertia (5.07 kg m2 about the vertical through its
  own centre, which is 0.2 m behind the swing axis, so 11.07 kg m2 about the axis) and the
  preserved boom, stick and bucket (35, 18 and 8 kg, 25 mm bucket walls). The
  boom pivot sits 0.1 m ahead of the swing axis at 0.48 m height. The chassis is
  fixed and Newton's implicit joint drives are off. The swing inertia of the
  whole machine about the axis is 31.3 kg m2 in the park pose.
- Motion. Task coordinates are radius, height, pitch and yaw of the cutting lip.
  A cycle is a list of phases, each a clamped B-spline (cubic from four control
  points up, a quadratic with three, a line with two) with a duration and
  an optional dwell. `motion.build` rejects a path that breaks reach, cylinder
  stroke, joint or cylinder speed, joint acceleration, tool speed and
  acceleration, pitch rate or
  floor clearance, and counts the free variables (20 for `reference`, 24 for
  `wide`).
- Actuation. The three cylinders are the preserved quasi-static model. The swing
  motor is quasi-static too, with a displacement of 8e-5 m3/rad and mechanical
  and volumetric efficiencies of 0.90 and 0.95. All four draw from one pump at
  one supply pressure, so a lightly loaded actuator pays the throttling loss.
  There is no regeneration: an overrunning actuator returns no energy. A braking
  swing motor still draws its displacement flow at the shared supply pressure,
  as the preserved cylinders do. That braking draw is about half of the swing
  share below (117 of 233 J in `reference`, 248 of 471 J in `wide`), against 9
  and 18 J of positive swing work, so the swing share is not drive work.
- Controller. PD plus gravity compensation on its own clock (`control_dt_s`),
  sampled and held between rigid steps, so a rigid-step sweep does not change
  the controller.

Commands and results:

```bash
.venv/bin/python -m pytest tests/test_earth_hole_robot.py -q          # 7 passed, CPU
.venv/bin/python -m newton_demo.earth_hole.cli simulate --config configs/earth_hole/air.json --output results/earth_hole/air
.venv/bin/python -m newton_demo.earth_hole.cli replay --run results/earth_hole/air/reference --viewer gl --record
.venv/bin/python -m newton_demo.earth_hole.cli replay --run results/earth_hole/air/wide --viewer gl --record
```

| Cycle | Duration | Swing | Peak lip error | Phase deadlines met | Estimated pump input | Swing, boom, stick, bucket share | Peak flow of 8.0e-4 m3/s | GPU wall time |
|---|---|---|---|---|---|---|---|---|
| `reference` | 17.5 s | 0 to 0.757 rad | 0.31 mm | 5 of 5 | 4040 J | 233, 477, 1605, 1725 J | 5.0e-4 | 4.5 s |
| `wide` | 19.5 s | -0.35 to 1.10 rad | 0.34 mm | 5 of 5 | 3972 J | 471, 422, 1449, 1630 J | 3.9e-4 | 5.0 s |

Both cycles are feasible under the declared limits (50 mm tracking, 30 mm and
0.1 rad arrival). Setup, including graph capture, takes 21.9 s. The same cycles
on the CPU gave 0.31 mm and 4040 J, and 0.34 mm and 3972 J. The estimated pump
input is never negative (minimum 0.000 W and 0.004 W) while the signed actuator
power falls to -61 W and -63 W, which is the declared no-regeneration
convention. The energy is a quasi-static estimate, not a measured consumption.

Recordings: Newton ViewerGL on software EGL (llvmpipe), saved body poses only,
no new physics and no resampling. `reference` has 501 frames and `wide` 558, at
28.57 frames per second, all decoded from the MP4. I looked at the saved frames:
the machine, the swing and both lip paths are visible.

What the seven tests cover: forward kinematics against Newton body frames and
the swing direction, the inverse round trip and analytic Jacobians against
finite differences, cycle continuity, variable count and rejection of bad paths,
cylinder virtual work with motor efficiency and the shared pump, the GPU-free
controller against a CPU reference on its own clock, swing torque sign and
inertia against the rigid model, and a missed deadline that is still reported
when the dwell recovers.

Review round 1 (fresh independent Claude sub-agent, read-only): approve, no
blockers. It recomputed peak lip error, energy and its split, peak flow, minimum
pump power, deadlines and swing inertia from the saved files and they match. It
reran both cycles on the CPU without the captured graph and matched the saved
GPU history to 1.2e-7 rad. Corrections applied after it: the inertia axis and
B-spline degree statements above, a lip acceleration assertion in
`motion.build` (peak 0.71 and 0.58 m/s2 of 3.0), two tighter test tolerances and
the swing braking sentence. 7 tests pass after the changes. Full text:
`results/earth_hole/reviews/batch03_round1.md`. Not checked by the reviewer: a
captured-graph run with the controller period longer than the rigid step.

Not done in this batch: no soil, no moving chassis, no fluid circuit. The
effective contact masses the soil coupling will use at the park pose are 4341,
162, 59.8 and 16.7 kg for the four bodies; they are pose-independent
approximations.


### Batch 4: one scoop, swing, dump and return in soil (implemented, validated and approved in review round 2; pilot check open on the final surface between settings)

New or changed files: the soil path of `earth_hole/{episode,simulate,recording}.py`,
`make_soil`, `site_boxes` and `soil_points` in `scene.py`, `pilot_report.py`,
`configs/earth_hole/single_cycle.json`, `tests/test_earth_hole_episode.py`.
`cli.py` gained `simulate --override`, `validate --check pilot` and soil
replay. No `earth_articulated` file changed.

- Scene. The soil bed fills a closed tray (floor slab and four walls, 0.1 m
  thick) over x -0.5 to 0.7 m and y -0.5 to 1.3 m, 0.26 m deep. The settled
  surface is at 0.2546 m at the nominal setting. The hole is on the arm axis at
  radius 0.9 m. The spoil zone is a 0.7 m circle at swing angle 0.757 rad. The
  four moving bodies, the chassis and the tray collide with the soil as
  watertight unions of the boxes the rigid model shows. Contact mobility is the
  reference-pose effective mass of each body, as in the preserved study.
- Episode. The bed settles for 0.6 s under the parked machine. A cycle then
  runs on the same particles. Nothing is reset, deleted or moved by hand between
  dig and dump. The soil leaves the bucket by the bucket rotating about a held
  wrist over the spoil zone.
- Monitors over the whole cycle: closed-wall passage and deepest particle centre
  in a wall, particles below the floor, soil momentum against collider impulse,
  cavity mass, and the mass ledger by origin and final location.
- Flags. `valid_physics` is finite state, wall passage within the Batch 2 limit,
  momentum residual within the Batch 2 limit and nothing below the floor.
  `feasible` adds lip tracking within 50 mm, arrival at each phase deadline,
  pump flow within its limit and finite values. Torque saturation and joint
  speed are reported but are not failure reasons. No saved feasible run
  saturates, and peak joint speeds are 0.48, 0.34, 0.80 and 1.90 rad/s against
  limits of 1.5, 2, 2.5 and 3 rad/s. `task_success` adds a settled bed and the hole criteria.
  One scoop cannot dig the hole, so `task_success` is false here by design.

Commands:

```bash
.venv/bin/python -m newton_demo.earth_hole.cli simulate --config configs/earth_hole/single_cycle.json --output results/earth_hole/pilot/nominal_40mm
.venv/bin/python -m newton_demo.earth_hole.cli simulate --config configs/earth_hole/single_cycle.json \
  --override '{"simulation": {"grid_spacing_m": 0.03, "particle_spacing_m": 0.01, "coupling_dt_s": 0.0025, "rigid_dt_s": 0.000625, "mpm_iterations": 100, "cells_per_world": 65536}}' \
  --output results/earth_hole/pilot/refined_30mm
.venv/bin/python -m newton_demo.earth_hole.cli validate --check pilot --output results/earth_hole/pilot
.venv/bin/python -m newton_demo.earth_hole.cli replay --run results/earth_hole/pilot/nominal_40mm/scoop --viewer gl --record
```

The pilots after `nominal_40mm` were started by
`/tmp/claude-1002/s/004987295324/scratchpad/design/queue.sh`, which writes the
command as the first line of `results/earth_hole/pilot/<case>.log`. The first
four (`nominal`, `scoop2`, `scoop3`, `nominal_40mm`) were started by hand and
their logs hold no command. Their commands are:

```bash
.venv/bin/python -m newton_demo.earth_hole.cli simulate --config configs/earth_hole/scoop_free_pitch.json --output results/earth_hole/pilot/nominal
.venv/bin/python -m newton_demo.earth_hole.cli simulate --config configs/earth_hole/scoop_path_pitch.json --output results/earth_hole/pilot/scoop2
.venv/bin/python -m newton_demo.earth_hole.cli simulate --config configs/earth_hole/single_cycle.json --output results/earth_hole/pilot/scoop3
```

The two rejected stroke configs are copies of the `scoop/config.json` those runs
saved. They differ from `single_cycle.json` only in `cycles` and `note`. Each
pilot ran alone on the GPU. After the review I ran `nominal_40mm` again with
today's code into `results/earth_hole/pilot/nominal_rerun`. Final particles,
body poses, joint history and snapshots are bit-identical. Wall times differ,
and the soil momentum and collider impulse sums differ by about 1e-13 (the
order of a float64 atomic sum).

#### Finding the scoop

The first two lip paths were not feasible. The cause was the bucket, not the
solver. With a free pitch the heel of the 0.24 m bottom plate sat 76 mm and
128 mm below the ground its own lip had cut, so the plate pressed into uncut
soil. In the second path the boom saturated at 2400 N m and the lip fell 93 mm
behind. No limit, gain, material or bucket dimension was changed. The fix is in
the reference: the pitch keeps the heel on the track the lip has already cut,
less 0.04 rad of clearance. The third path does that and is the `scoop` cycle
in `single_cycle.json` (19.0 s, 52 free variables).

| Path | Plate below its own cut | Feasible | Peak lip error | Peak boom torque | Peak cavity mass | Spoil gain |
|---|---|---|---|---|---|---|
| first (free pitch) | 76 mm | no, tracking | 52.1 mm | 2213 N m | 0.84 kg | 0.81 kg |
| second (pitch along the path) | 128 mm | no, tracking | 93.3 mm | 2400 N m (limit) | 3.49 kg | 3.74 kg |
| `scoop` (heel on the cut) | 1.3 mm | yes | 18.6 mm | 416 N m | 4.29 kg | 4.58 kg |

Limits: 50 mm tracking, 2400 N m boom torque. The plate column is
`dig.plate_intrusion` over the dig phase against flat ground at 0.2546 m.

Where the soil of the `scoop` cycle goes at the nominal setting, from the
ledger: 8.30 kg leaves the hole region, 4.58 kg ends in the spoil zone and
3.71 kg ends on other ground, mostly in a heap up to 0.08 m high on the machine
side of the cut. That heap was never in the bucket: of the soil that ended
on other ground, 4 g was inside the bucket at any saved snapshot. A further
5.2 kg of soil from the required region ends in the ring between the bottom
footprint and the edge of the allowed top footprint, mostly on the machine
side. Since Batch 5 that counts as material outside the spoil zone (see the
Batch 5 entry). The lip
enters the ground at t = 4.03 s. The cavity monitor reads 4.07 kg at t = 5.5 s
and peaks at 4.29 kg: the last 3 s of the stroke add about 0.2 kg while the
bucket keeps moving through soil. Batch 5 traces the heap to the plate pushing
soil ahead of the lip. Bucket and escaped mass at the end are 0, airborne mass
is 3.7 g (49.6 g at the finer setting), and the ledger closes to 0.0 kg.

#### Pilot matrix

One `scoop` cycle per case, 19.0 s simulated. All eight cases: `valid_physics`
true, `feasible` true, 5 of 5 phase deadlines met, closed-wall passage 0 kg,
nothing below the floor, momentum residual 3.1e-5 to 4.9e-5 (limit 0.01), bed
settled at the end (99th percentile particle speed at most 2.2e-5 m/s, limit
0.02), ledger residual 0.

| Case | Particles | Peak lip error | Estimated pump energy | Peak boom, stick, bucket torque (N m) | Spoil gain | Dug | Deepest centre in a wall | Wall time (per simulated s) | GPU pool |
|---|---|---|---|---|---|---|---|---|---|
| `nominal_40mm` (40 mm grid, 27 per cell, 5 ms, 50 iterations) | 243,000 | 18.6 mm | 4181 J | 416, 374, 131 | 4.58 kg | 8.30 kg | 12.5 mm | 99 s (5.2) | 1.71 GB |
| `refined_30mm` (30 mm, 27 per cell, 2.5 ms, 100 iterations) | 561,600 | 17.5 mm | 4201 J | 424, 385, 135 | 5.29 kg | 9.09 kg | 8.2 mm | 377 s (19.8) | 3.57 GB |
| `coarse_8ppc` (40 mm, 8 per cell) | 70,200 | 13.8 mm | 4129 J | 414, 255, 97 | 4.29 kg | 6.94 kg | 1.7 mm | 59 s (3.1) | 0.69 GB |
| `two_worlds_hold` (world 0; world 1 holds the park pose) | 2 x 243,000 | 18.6 mm | 4184 J | 417, 374, 131 | 4.64 kg | 8.32 kg | 12.5 mm | 158 s (8.3) | 2.05 GB |
| `two_worlds_same` (world 0; world 1 digs too) | 2 x 243,000 | 18.6 mm | 4184 J | 417, 374, 131 | 4.64 kg | 8.32 kg | 12.5 mm | 156 s (8.2) | 2.05 GB |
| `deep_bed` (floor 0.12 m lower) | 352,350 | 18.0 mm | 4173 J | 416, 358, 124 | 4.59 kg | 8.15 kg | 12.5 mm | 106 s (5.6) | 2.53 GB |
| `mass_half` (contact mass x 0.5) | 243,000 | 18.5 mm | 4182 J | 417, 370, 130 | 4.64 kg | 8.25 kg | 12.5 mm | 106 s (5.6) | 1.71 GB |
| `mass_double` (contact mass x 2) | 243,000 | 18.7 mm | 4184 J | 416, 376, 131 | 4.60 kg | 8.31 kg | 12.5 mm | 109 s (5.7) | 1.71 GB |

Energy is the quasi-static pump estimate, not a measured consumption. Peak swing
torque is 26 N m in every case. Setup takes 7.4 s and settling 3.4 s at the
nominal setting.

What the matrix shows:

- Two settings. From nominal to finer, estimated energy changes by +0.5 %, peak
  boom, stick and bucket torque by +1.8, +3.1 and +3.1 %, and peak lip error by
  -6.0 %. All are inside the 10 % target.
- Masses move more than loads. The finer setting delivers 0.71 kg more to the
  spoil zone (+15.5 %, which is 6.3 % of the 11.34 kg required mass) and digs
  0.79 kg more (+9.6 %).
- Terrain volumes, as fractions of the 0.00709 m3 the hole requires, recomputed
  from the saved particles with the current metric code: missing volume differs
  by -0.5 % (-4.0 % by the supported surface alone; since Batch 5 the missing
  volume is the larger of that and the spec's occupied-fraction sum), raised
  ground outside the spoil zone by -3.4 %, the spoil pile by +0.6 %,
  over-excavation by 0.0 % and the compaction reading by +3.3 % (-0.00082
  against -0.00059 m3). All five are inside the 5 % target.
- The final surfaces do not agree within the height tolerance. Per 20 mm cell,
  the change of the surface differs between the settings by 16.1 mm on average
  (absolute) inside the bottom footprint, 10.1 mm inside the top footprint and
  2.2 mm in the spoil zone. The bottom height tolerance is 15 mm, so the spec's
  target "bottom/surface differences below the task's physical height
  tolerance" fails. Signed means are -2.2, -2.8 and +0.2 mm, because the steep
  face at the end of the cut sits one or two cells apart and raised and lowered
  cells cancel. Single cells differ by up to 55 mm inside the bottom footprint
  and 100 mm on the heap beside it.
- Worlds are isolated. World 0 gives identical numbers whether world 1 digs or
  holds still. Two worlds against one differ by at most 0.2 % in loads and 1.4 %
  in delivered mass, so a batch is not bit-identical to a single world. Two
  worlds cost 1.6 times the wall time of one.
- Floor distance. A floor 0.12 m lower changes peak stick and bucket torque by
  -4.1 and -5.1 %, peak lip error by -3.6 %, estimated energy by -0.2 % and delivered mass
  by +0.2 %. The 0.26 m bed stays.
- Contact mass. Half and double the reference-pose contact mass change loads by
  at most 1.0 % and delivered mass by at most 1.2 %.
- Particles per cell. At 8 per cell peak stick and bucket torque read 32 and
  26 % lower and dug mass 16 % lower, and the compaction reading is +0.00121 m3
  (3.4 times its limit; column density 1644 to 1666 kg/m3), where both 27 per
  cell settings read negative. 8 per cell is not usable for loads or terrain.

`validate --check pilot` writes `results/earth_hole/pilot/pilot_validation.json`
and `pilots.png`. It reads motion and physics numbers from each `summary.json`
and recomputes the hole metrics from the saved final particles with the current
metric code. A run must deliver more than 1 kg to the spoil zone to count as
delivering soil. It exits 1: six of seven checks pass, and
`hole_surface_within_height_tolerance_between_settings` fails at 16.1 mm against
15 mm. Before the compaction correction below, the volume check failed on the
compaction reading instead.

#### The compaction reading

The first definition compared the soil left in the excavation column, at the
column's initial bulk density, with the space under the measured surface. It
read 0.00038 to 0.00060 m3 for one scoop at the nominal setting and 0.00115 m3
at the finer one, above the provisional limit of 0.00035 m3. It counted loose
soil lying above the measured surface (the surface is the height where the
column holds half the settled density) as if it were packed into the space
below. In the bottom footprint, occupancy-grid cells 40 mm or more below both
the initial and the final surface change density by -0.4 to -1.0 % in the
nominal-setting cases, -0.03 % at the finer setting, +0.06 % at 8 per cell and
+0.87 % at `critical_fraction` 0.9.
The soil model has no compressive yield (yield pressure 1e12 Pa).

The metric now counts only soil at or below the measured surface, and reports
the mass above it as `excavation_column_mass_above_surface_kg` (2.3 kg nominal,
2.8 kg finer). It reads -0.00082 m3 at the nominal setting, -0.00059 m3 at the
finer one and 0 in the world that holds still for 19 s (particles move 1.8e-7 m
at the median). A negative reading is soil left looser than the settled bed.
`test_loose_soil_above_the_measured_surface_is_not_read_as_compaction` checks
that lifted loose soil is not compaction and that the same particles pressed
into the bed are. The change was made in Batch 5, after these runs, and is
applied to them by recomputing from their saved particles.

#### Soil inside the bucket walls

At 27 particles per cell on the 40 mm grid, particle centres reach the middle
of the 25 mm bucket walls (12.5 mm, at t = 5.69 s), in the bottom plate during
the cut. The wall monitor, sampled at every coupling step, gives the mass with
centres inside a wall: at most 0.68 kg (t = 12.8 s, as the bucket opens over
the spoil zone) and none from t = 13.52 s on. The mass deeper than a quarter
wall (6.25 mm) peaks at 0.14 kg at t = 5.2 s, all in the bottom plate, and is
0 from t = 5.88 s on. No particle crosses a wall. The finer setting reaches
8.2 mm and 8 per cell 1.7 mm. This matches the Batch 2 observation that more
particles per cell sit deeper in the walls. It is a contact-thickness error of
up to half a wall, and it is why the walls stay 25 mm. An earlier version of
this paragraph read 0.70 kg at t = 6 s from particle snapshots paired with body
poses at the wrong times. Runs now save `particle_snapshot_times`.

#### Dilation limit of the soil

`critical_fraction` is the packing fraction below which the solver lets dilated
soil compress without pressure. The preserved 3R study and every installed
Newton MPM example use 0, so dilated soil keeps carrying load at any packing.
The pilot ran with 0. Two more `scoop` runs at the nominal setting set it to
0.7 and 0.9 (`--override '{"soil": {"critical_fraction": 0.9}}'`); `make_soil`
now reads it from the soil block, default 0.

| `critical_fraction` | Peak stick, bucket torque | Estimated energy | Spoil gain | Raised outside spoil (max height) | Over-excavation | Compaction reading | Soil above the surface in the column | Wall passage |
|---|---|---|---|---|---|---|---|---|
| 0 (pilot) | 374, 131 N m | 4181 J | 4.58 kg | 0.00622 m3 (0.080 m) | 0.00001 m3 | -0.00082 m3 | 2.32 kg | 0 kg |
| 0.7 | 351, 126 N m (-6.1, -3.8 %) | 4185 J | 4.73 kg | 0.00398 m3 (0.054 m) | 0.00006 m3 | 0.00245 m3 | 0.40 kg | 0 kg |
| 0.9 | 338, 121 N m (-9.6, -7.8 %) | 4179 J | 4.87 kg | 0.00216 m3 (0.045 m) | 0.00184 m3 (26 % of required) | 0.00512 m3 | 0.18 kg | 0.011 kg (0.24 % of peak cavity) |

Over-excavation and compaction use the current metric code on the saved
particles. All three are valid, feasible and settled. Loads and estimated
energy move by under 10 %.
The terrain does not. At 0 loosened soil stands in sparse, steep heaps and
leaves a loose layer over the cut. At 0.9 that soil collapses, the heap
beside the cut is a third as large, the cut reaches 26 % of the required volume
below the target bottom, and the column reads 0.00512 m3 of compaction even
under the corrected definition. I have not separated how much of that is soil
compressed under the bucket and how much is the surface reconstruction. This is a bulk-response property of the soil,
not a numerical setting, so it belongs to the Batch 6 presets. Everything else
in this batch and in Batch 5 uses 0, the preserved value.

#### Recording

```bash
.venv/bin/python -m newton_demo.earth_hole.cli replay --run results/earth_hole/pilot/nominal_40mm/scoop --viewer gl --record
```

Newton ViewerGL on software EGL (llvmpipe) replays the saved body poses and
the particle snapshots (one every 13 coupling steps, 15.38 per simulated
second, stored as 0.1 mm steps from the first snapshot). Drawing all 243,000
spheres took over 8 s per frame, so the replay draws only the particles that
can be seen. Each column two spacings wide is split wherever a vertical gap
exceeds two spacings. Soil above a gap (in the bucket or falling) is always
drawn. Ground particles are drawn when they lie at or above the tenth ground
particle from the top of their own column and of the eight around it. That
keeps 41,600 particles per frame on average. The first render culled with the
top particle of each column, which hid loose soil at the bottom of the cut.
The second rule counted the carried load as cover for the ground below it,
which hid up to 22 columns of ground down to the tray floor during the swing.
On all 293 saved frames the current rule leaves a ground column with nothing
drawn in 3 frames (at most 5 columns, t = 4.68 to 5.72 s, under particles the
bucket is pushing). Rendered again with this rule: 293 frames,
all decoded from the MP4, 10 min 9 s on the CPU. In the saved frames the cut,
the dump onto the spoil zone and the heap are visible, and the ground under the
raised bucket is drawn during the swing and dump.

#### Runtime and memory

One world of 243,000 particles takes 5.2 s of wall time per simulated second
and 1.71 GB of GPU pool. A 19 s cycle is 99 s. The finer setting costs 3.8 times
that (19.8 s per simulated second, 3.57 GB). A six-cycle episode at the nominal
setting is about 10 minutes, and at the finer setting about 38 minutes.

The pool includes the particle snapshot buffer for the recording, sized for the
24 s longest cycle and kept for world 0 only: 1.08 GB of the 1.71 GB nominal
and 2.40 GB of the 3.57 GB finer. Simulation alone takes 0.63 GB for one world
at the nominal setting, and a second world adds 0.34 GB (2.05 GB in total).
Experiment matrices are sized from the simulation memory and turn snapshots off
where no recording is needed.

#### Decisions

- The nominal setting (40 mm, 27 per cell, 5 ms, 50 iterations) is the working
  setting for Batch 5. The finer setting is the comparison reference.
- `critical_fraction` stays 0, the preserved value. Its effect on the terrain
  is a Batch 6 soil-preset question.
- A too-short deadline in soil was not produced. Shortening the phases by 30 %
  or more makes `motion.build` reject the reference on joint and cylinder speed
  before any soil is touched. The rule that a missed deadline fails even when
  the dwell recovers is the same `cycle_metrics` code for air and soil and is
  covered by `test_missed_deadline_is_reported_even_when_the_dwell_recovers`.
- "A single small task passes at two tested settings" is read as: one valid,
  feasible scoop that delivers more than 1 kg to the spoil zone at both
  settings. That holds. `task_success` is false at both settings, as it must be
  for one scoop of a multi-cycle hole. The numerical question is not closed:
  delivered mass differs by 15.5 % and the final surface by 16.1 mm against a
  15 mm tolerance, so `validate --check pilot` fails. The numerical freeze is
  Batch 6.

#### Unresolved

- The final surface inside the bottom footprint differs between settings by
  16.1 mm on average, above the 15 mm height tolerance. Open for the numerical
  freeze (Batch 6).
- Delivered mass differs by 15.5 % between settings for the same reference. Two
  settings do not show convergence.
- One site, one soil, one particle sampling per setting.
- Loose soil above the measured surface counts in no limit. Inside the required
  region that is 0.72 kg at the nominal setting and 0.77 kg at the finer one.
  The missing volume comes from the supported surface, not from the spec's sum
  of occupied fraction over the required region: 0.00133 against 0.00140 m3 at
  the nominal setting and 0.00105 against 0.00137 m3 at the finer one. A hole
  refilled with loose soil could therefore read as dug. Fixed in Batch 5: the
  missing volume is now the larger of the two readings.
- With `critical_fraction` 0.9 the excavation column reads 0.00512 m3 of
  compaction after one scoop under the corrected definition. Not yet explained.
- 45 % of the dug soil ends on other ground. The 25 mm plate front is part of
  the cause. A thinner plate would be a bucket redesign and would need the
  Batch 2 contact qualification again, so it is not done here.

#### Tests

`tests/test_earth_hole_episode.py` adds a GPU test that runs the `scoop` cycle
at 8 particles per cell and checks: valid and feasible, every phase deadline
met, no wall passage and nothing below the floor, a settled bed, more than 1 kg
gained by the spoil zone and more than 0.5 kg of required-region soil delivered
there, excavation loss at least the spoil gain, nothing left in the bucket or
escaped, a closed ledger, an unchanged particle count, the last saved snapshot
equal to the final particles within 0.1 mm, snapshot times equal to the body
times they were taken at, and no snapshot-to-snapshot jump over 0.3 m. After
the review fixes it passed in 84 s (`pytest tests/test_earth_hole_episode.py -k gpu`).
`test_replay_draws_a_carried_load_and_the_ground_under_it` checks the culling
on a lattice bed with a load held 0.2 m above it. The CPU tests of the hole
study give 26 passed, 4 deselected (92 s).

### Batch 5: multi-cycle heuristic episodes (implemented and reviewed; acceptance not met, no episode passes)

#### What was built

- `heuristic.py` picks each stroke from the measured terrain. It removes soil in
  the far end of the hole first. It reads the hole's remaining soil as the
  metric does: solid ground above the bottom plus loose soil (occupied
  thickness). The stroke is the common template of `dig.py`: approach, level
  run, curl, swing, dump and return. Runs are 0.06 to 0.26 m long and the lip
  goes at most 7.5 cm below the mean surface of the run, never lower than 4 cm
  above the bottom.
- `simulate --method heuristic` runs up to 8 cycles in one persistent episode,
  with no soil reset. It stops when the hole passes, when no stroke is left or
  when a cycle fails. The machine then parks for a further 1 s and the hole is
  measured again.
- Metric corrections (`metrics.py`), each tested on synthetic scenes:
  - The missing volume is the larger of two readings: the supported surface,
    and the occupied fraction of resting particles in the required region. A
    hole refilled with loose soil no longer reads as dug
    (`test_loose_soil_left_in_the_hole_counts_as_missing`).
  - Soil from the required region left in the allowed ring around the hole
    counts as soil outside the spoil zone, by origin.
  - Raised ground is limited on protected ground only (outside the allowed
    region A), as the spec says. Inside A side slopes may form.
  - After review: a net loss of other ground no longer offsets soil left in
    the ring.
- `validate --check strokes` tabulates 18 single-stroke pilots;
  `validate --check episodes` re-measures every saved cycle and final state of
  the heuristic episodes with the current metric code.

```bash
.venv/bin/python -m newton_demo.earth_hole.cli validate --check strokes --output results/earth_hole/pilot
.venv/bin/python -m newton_demo.earth_hole.cli simulate --method heuristic --config configs/earth_hole/pilot.json --output results/earth_hole/pilot/heuristic_fourth
.venv/bin/python -m newton_demo.earth_hole.cli simulate --method heuristic --config configs/earth_hole/pilot_offaxis.json --output results/earth_hole/pilot/heuristic_offaxis
.venv/bin/python -m newton_demo.earth_hole.cli validate --check episodes --output results/earth_hole/pilot
```

#### Stroke pilots

All 18 single strokes were valid and feasible (`strokes.json`, `strokes.png`).
The template choices come from them:

| Stroke | Most in the bucket | Spoil gain | Soil of C left in the ring | Net gain of other ground | Missing |
| --- | --- | --- | --- | --- | --- |
| 0.16 m level run, 6 cm deep (first template) | 4.93 kg | 3.73 kg | 3.68 kg | -0.05 kg | 76 % |
| 0.28 m level run, 6 cm deep | 7.91 kg | 7.16 kg | 4.98 kg | +1.91 kg | 25 % |
| 0.24 m level run, 6 cm deep | 7.67 kg | 6.84 kg | 4.95 kg | +0.54 kg | 25 % |
| 0.24 m run, 40 deg exit ramp | 8.72 kg | 7.91 kg | 4.90 kg | +3.29 kg | 23 % |
| 0.28 m run, 40 deg exit ramp | 9.17 kg | 8.30 kg | 4.88 kg | +4.18 kg | 22 % |

Long level runs fill the bucket. Exit ramps carry about 1 kg more but push 2 to
4 kg onto ground outside A, so the template keeps the level run. Every stroke
leaves 3.7 to 6.8 kg of the required region's soil in the ring: the bucket
pushes soil ahead of its 25 mm plate. Estimated energy is 4.2 to 5.0 kJ per
stroke.

#### Episodes

Every final state and every cycle measured again with the current metric code
(`episodes.json`, `episodes.png`). All three round-hole episodes ran 8 cycles,
every cycle valid and feasible, and settled in the final dwell.

| Episode | Missing | Over-excavation | Spoil gain | Outside the spoil zone (limit 1.13 kg) | Of which C in the ring | Bottom coverage (needs 0.9) | Mean bottom error | Estimated energy | Cycle wall time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| second: runs 0.09 to 0.16 m | 15.9 % | 11.1 % | 10.99 kg | 10.69 kg | 3.97 kg | 0.64 | -7.0 mm | 36.4 kJ | 778 s |
| third: long runs, ring clean-up from cycle 5 | 13.0 % | 9.0 % | 12.56 kg | 8.49 kg | 3.34 kg | 0.59 | -7.6 mm | 35.9 kJ | 799 s |
| fourth: long runs, far end first, loose soil read as work | 8.8 % | 20.5 % | 16.45 kg | 8.30 kg | 2.58 kg | 0.77 | -10.5 mm | 36.5 kJ | 759 s |
| off-axis ellipse, same heuristic | 8.9 % | 23.6 % | 18.34 kg | 7.31 kg (limit 1.15) | 2.24 kg | 0.75 | -8.8 mm | 36.4 kJ | 747 s |

The off-axis ellipse (0.38 by 0.24 m, turned 0.6 rad, centred 0.158 rad off
the machine's centre line; required 0.00717 m3) behaves like the round hole:
missing 8.9 %, over-excavation rising from 12 % after the first cycle to 24 %.
The fourth episode meets the missing-volume tolerance (10 %) but fails
over-excavation, soil outside the spoil zone, raised protected ground and
bottom coverage. Its over-excavation rises every cycle after the second (9 %
to 20 %): once the required region is nearly empty the heuristic keeps cutting
the cells that are still above the bottom tolerance, and the level runs lower
ground outside A. Required volume is 0.00709 m3 (11.34 kg). The fourth episode
delivered 16.45 kg to the spoil zone, more than the required mass, because the
bucket also carries ring and side soil. The ring clean-up of the third episode
was dropped: its strokes delivered about 0 kg and pushed 0.8 kg per stroke onto
protected ground.

Runtime: 87 to 104 s of wall time per 19 s cycle, 1.71 GB GPU pool with the
recording buffer, 4.7 s setup. Another project's processes used the GPU and
CPU during these runs.

#### Decisions

- The heuristic of the fourth episode is the frozen baseline from here on
  (`heuristic.py`, `planning.heuristic_policy`). It gets no extra cycles and no
  resets.
- The tolerances stay as declared in Batch 1. No method has been optimized
  yet, so nothing was tuned on optimized results.

#### Unresolved

- No episode passes. The acceptance of this batch, a multi-cycle task passing
  every constraint, is not met. The binding limit is soil outside the spoil
  zone: 8.3 to 10.7 kg against 1.13 kg (10 % of the required mass). Part of it
  is soil from C left in the ring (2.6 to 4.0 kg), which the template never
  recovers; the rest is soil pushed onto other ground. In the third episode
  that soil lay mostly to the sides, at swing angles of 20 to 27 degrees. The other difficult limits are bottom
  coverage (0.59 to 0.77 against 0.9) and, for the fourth episode,
  over-excavation. This is recorded as the baseline's failure, not hidden by a
  wider tolerance.
- Missing-volume bias: a perfectly dug synthetic hole reads 0.86 % of the
  required volume as missing with the bottom on a metric cell boundary. The
  reviewer estimates about 4 % with the bottom mid-cell, as in the settled bed.
  Conservative; not corrected.

#### Review

Round 1, a fresh Claude sub-agent, with Batch 6
(`results/earth_hole/reviews/batch05_06_round1.md`). Blocking for this batch:
none in the heuristic or metrics. The non-blocking metric point (net loss of
other ground offsetting ring soil) and two wording errors were fixed.

#### Tests

`tests/test_earth_hole_dig.py` checks that the heuristic digs the far end
first, then the near end, reads loose soil as work, and returns nothing for a
heap across the edge of A. `tests/test_earth_hole_target.py` adds the loose-soil
and ring-soil cases. CPU: 12 passed, 1 deselected (target and dig).

### Batch 6: soil presets and numerical freeze (implemented and reviewed; several declared targets not met, claims narrowed)

#### Material mapping

The installed implicit MPM soil (Newton 1.8.0, `YieldParamVec` in
`implicit_mpm/rheology_solver_kernels.py`) bounds the deviatoric stress by
`yield_stress + friction * p` on a Drucker-Prager-type cone. `friction` is that
cone's slope, not tan(phi) of a Mohr-Coulomb angle. The nominal soil is
rigid-plastic (Young's modulus 1e15 Pa, yield pressure 1e12 Pa) and
cohesionless (`yield_stress` 0). The presets change only `friction`: low 0.45,
medium 0.68 (every earlier batch), high 0.9. Cohesion is supported by the
solver but not used and not verified here. These are idealized granular
presets, not calibrated sand or clay.

#### Soil benchmarks

```bash
.venv/bin/python -m newton_demo.earth_hole.cli sweep --check soils --config configs/earth_hole/single_cycle.json --output results/earth_hole/soils
.venv/bin/python -m newton_demo.earth_hole.cli validate --check soils --output results/earth_hole/soils
```

Soil-only scenes with one prescribed plate, at the nominal and refined
settings (601 s for both):

| Preset | Slump flank angle (nominal / refined) | Steady drag at 50 mm | Press force at 40 mm | Column density under the press |
| --- | --- | --- | --- | --- |
| low, 0.45 | 7.6 / 9.5 deg | 47.8 / 45.9 N | 154 / 214 N | 1.008 / 1.022 |
| medium, 0.68 | 13.3 / 18.7 deg | 135.5 / 123.5 N | 329 / 308 N | 0.974 / 1.032 |
| high, 0.9 | 24.0 / 24.0 deg | 198.1 / 179.6 N | 764 / 1028 N | 1.052 / 1.035 |

- The three presets order by friction in flank angle, drag and press force at
  both settings.
- Drag agrees within 9.3 % between settings. Press force differs by up to 39 %
  (low) and 35 % (high), above the 10 % target.
- The column density ratio under the press, 0.974 to 1.052, fails the 1.02 "no
  compression" check. The column holds about 600 particles at the nominal
  spacing, so counting alone gives about 4 % noise. The check cannot resolve
  2 %; compression under the press is neither shown nor excluded.
- Drag is 4 to 8 times Rankine's passive force with tan(phi) set to the cone
  slope. That mapping is nominal and the measured flank angles are well below
  arctan of the slope, so the ratio only shows scale.
- The first run of this sweep reported minus the collider impulse, so press
  forces came out negative. It is kept in `results/earth_hole/soils_sign_error_run`.
  The current code uses the impulse on the plate, as the coupled step and
  Newton's two-way coupling example do; the rerun's press forces are positive
  and rise with depth.

#### Numerical sweep

```bash
.venv/bin/python -m newton_demo.earth_hole.cli sweep --check numerics --output results/earth_hole/numerics
.venv/bin/python -m newton_demo.earth_hole.cli validate --check numerics --output results/earth_hole/numerics
```

One frozen stroke (`configs/earth_hole/numerics.json`: the heuristic's first
stroke from the settled nominal bed, then swing, dump and return), one factor
changed per case, each case in its own process, one world, graphs on. The
sweep took 2,543 s. Differences from the nominal case (40 mm grid, 27 per cell,
5 ms coupling, 50 iterations):

| Case | Energy | Peak stick torque | Peak bucket torque | Spoil gain (% of required mass) | Missing (% of required volume) | Raised ground (% of required volume) | Bottom surface, signed / mean abs. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coupling 2.5 ms | +0.7 % | +11.5 % | +8.9 % | +1.5 | -3.1 | +4.8 | -2.2 / 13.3 mm |
| 100 MPM iterations | +0.1 % | +3.4 % | +3.3 % | +0.8 | -1.8 | +2.1 | +1.1 / 15.3 mm |
| 30 mm grid, 27 per cell | -0.6 % | -8.8 % | +1.5 % | -4.4 | +1.4 | +8.0 | -6.5 / 21.5 mm |
| 40 mm grid, 64 per cell | +1.3 % | -6.4 % | +5.4 % | +17.7 | -3.0 | -20.7 | -8.0 / 18.7 mm |
| sampling seed 1 | +0.1 % | -1.7 % | -0.4 % | +1.0 | -1.3 | +0.3 | -0.5 / 13.1 mm |
| sampling seed 2 | -0.1 % | -2.6 % | -1.0 % | +0.2 | -0.7 | -0.5 | +2.6 / 14.5 mm |
| graphs off | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 mm |
| floor 0.12 m lower | 0.0 % | -7.6 % | -7.3 % | +2.8 | -0.5 | -3.5 | +1.5 / 14.7 mm |
| refined: 30 mm, 2.5 ms, 100 it. | 0.0 % | +8.7 % | +12.6 % | -4.1 | -1.7 | +10.1 | -10.6 / 23.3 mm |
| third: 25 mm, 2.5 ms, 100 it. | +0.2 % | +5.2 % | +14.4 % | -0.9 | +3.4 | +6.2 | -6.5 / 25.0 mm |

Every case was valid and feasible except the 64-per-cell case. That case
failed the wall-passage limit: 0.099 kg crossed a closed wall, 1.35 % of the
peak cavity mass against the declared 1 %. It also carried 7.33 kg at peak
against 5.98 kg nominal. The refined and third settings also halve the rigid
step (0.000625 s). The 30 mm grid case changes the particle cloud with the grid
(10 mm spacing); it shares that cloud with the 64-per-cell case, so the pair
separates the grid from the particle count.

What this shows:

- CUDA graphs change nothing: every number is bit-identical with graphs off.
- Estimated energy agrees within 1.3 % everywhere. Missing volume agrees within
  3.4 % of the required volume and over-excavation within 2.6 %. These pass the
  5 % and 10 % targets for every factor.
- Peak stick and bucket torque move by up to 14.4 %, with the coupling step
  and the grid. That exceeds the 10 % target.
- Raised ground outside the spoil zone moves by up to 10 % of the required
  volume at the refined setting and 21 % at 64 per cell. The spoil pile volume
  moves by up to 11 %. Both exceed the 5 % target.
- The mean absolute difference of the final surface over the bottom footprint
  is 13.1 to 14.5 mm between particle samplings at the same setting. That is
  about one particle spacing (13.3 mm), and it is the floor of this statistic.
  The refined and third settings reach 23 and 25 mm. The signed mean
  difference, the bottom's level, stays within 10.6 mm. The declared check uses
  the mean absolute difference against the 15 mm tolerance. Resampling (seeds 1
  and 2), the 2.5 ms coupling step and the deeper bed pass it with only 0.3 to
  1.9 mm to spare; 100 iterations, the 30 mm grid, 64 particles per cell and the
  refined and third settings fail it. The tolerance sits just above the
  resampling floor.
- Particles per cell matter for carrying: 64 per cell carried 22 % more at
  peak and delivered 17.7 % of the required mass more than 27 per cell.
- Re-measuring the nominal case on a 10 mm evaluation grid moves the missing
  volume by -9.7 % of the required volume and the compaction reading by +16.7 %.
  The evaluation grid is a larger source of error in those two readings than any
  simulation factor.

`validate --check numerics` fails: loads, volumes, surface and the evaluation
grid exceed their targets for at least one factor, and the 64-per-cell case is
invalid.

#### Decisions (numerical freeze, before any optimization)

- Working setting: 40 mm grid, 27 particles per cell, 5 ms coupling, 50 MPM
  iterations, graphs on. Reference setting: 30 mm grid, 2.5 ms, 100 iterations
  (`refined_30mm`). Third setting: 25 mm grid with the same steps.
- Physical tolerances stay as declared in Batch 1 (missing and over-excavation
  10 % of the required volume, bottom height 15 mm, coverage 0.9, soil outside
  the spoil zone 10 % of the required mass, compaction 5 %). They are not
  widened to absorb numerical differences.
- Claims are narrowed to what the settings resolve. Missing volume (within
  3.4 % of required), over-excavation (2.6 %) and estimated energy (1.3 %) are
  resolved at the 5 % and 10 % targets. Peak stick and bucket torque (up to
  14 %), raised ground (up to 10 % of required volume), spoil pile volume
  (11 %), delivered mass between particle counts (up to 18 % of the required
  mass) and the per-cell bottom surface (23 to 25 mm against a 13 to 14.5 mm
  resampling floor) are not. A method difference smaller than those is not
  reported as a difference.
- The evaluation grid stays at 20 mm. On a 10 mm grid the missing volume reads
  9.7 % of the required volume lower: the metric's own uncertainty is as large
  as the missing-volume tolerance. Methods are compared on the same grid, so a
  shared offset does not change a paired difference, but a pass or fail near
  the tolerance is not resolved.
- Core scope: medium-friction soil, round and off-axis elliptical holes. The
  low- and high-friction presets have soil benchmarks but no qualified
  multi-cycle path, so they are not in the comparison.

#### Unresolved

- Peak stick and bucket torque, raised ground, spoil pile volume, carried mass
  between particle counts and the per-cell bottom surface exceed their targets
  between settings (see the table). Two or three agreeing settings would bound
  sensitivity; these do not agree, and nothing here shows convergence.
- The sweep does not separate the rigid step, rigid iterations, a 1.25 ms
  coupling step or 200 MPM iterations, which the spec lists.
- Press force differs by up to 39 % between settings.
- Compaction moves by 5.9 % (30 mm grid) and 6.3 % (refined) of the required
  volume against the 5 % target, and by 16.7 % on the 10 mm evaluation grid.
- Only the medium preset has a qualified multi-cycle path.

#### Review

Round 1 with Batch 5 (`results/earth_hole/reviews/batch05_06_round1.md`). The
press-force blocker came from the stale first run; the rerun with the current
code is the answer. The friction labels were fixed (cone slope, nominal Rankine
mapping).

#### Tests

`tests/test_earth_hole_numerics.py`: the soil check's ordering and compression
rules, the one-factor merge of cases, and the surface difference. 3 passed.

### Batch 7: save, restore and branch the episode (implemented, validated; review round 1 blockers fixed)

New files: `src/newton_demo/earth_hole/{branching,continuation}.py`,
`tests/test_earth_hole_continuation.py`. `cli.py` gained `sweep --check continuation`
and `validate --check continuation`.

- `save` clones every array the episode owns: rigid states, controller, MuJoCo-Warp
  data, the coupling wrench, soil particles and the MPM solver's warm starts. `load`
  copies them back. A snapshot of a two-world episode is 358 MB; save takes 0.02 s
  and load 0.005 s with the device synchronized.
- `branch` copies one world's execution state to the other worlds. It copies only an
  allowlist of per-world arrays, then calls the solver's own
  `SolverImplicitMPM.reset` for the target worlds, which clears their warm starts.
  Model constants, gains and the MuJoCo index maps are never copied. Inside the
  soil state the per-world shape rule does copy a few solver index arrays whose
  length equals the particle or world count (quadrature cell indices, partition
  node indices, collider ids, the grid's per-world offsets). Newton rebuilds all
  of them at the start of every step before reading them, so copying them has no
  effect with the current solver settings; a setting that kept the grid geometry
  across steps would break this. `check_branch` snapshots
  every array outside the allowlist, branches, and reports what changed; only the
  warm-start fields the solver resets may change. Branching took 0.17 s at two worlds
  and 0.33 s at four.
- Arrays that do not own their memory (views into the solver's pooled per-step
  temporaries) are not saved. Cloning one of them crashed the first GPU test with a
  segmentation fault; that log is kept as
  `results/earth_hole/continuation/gpu_test_segfault_before_fix.log`.

Commands:

```bash
.venv/bin/python -m pytest -q tests/test_earth_hole_continuation.py -k gpu
.venv/bin/python -m newton_demo.earth_hole.cli sweep --check continuation --output results/earth_hole/continuation
.venv/bin/python -m newton_demo.earth_hole.cli validate --check continuation --output results/earth_hole/continuation
```

The GPU test passed (1 test, 144 s). The sweep ran three cases in 2,821 s and
`validate --check continuation` passes all seven checks:

| Check | Result |
| --- | --- |
| restore bit-identical, CUDA graphs on | yes (2 worlds) |
| restore bit-identical, graphs off | yes (2 worlds) |
| world 0 unchanged when world 1 runs a different reference | yes |
| branch copies world 0's particles exactly | yes (2 and 4 worlds) |
| world 0's next cycle bit-identical after a branch | yes (2 and 4 worlds) |
| branch changes nothing outside execution state except the solver's warm starts | yes (2 and 4 worlds) |
| branched worlds within the declared targets after one cycle | yes |

Branched worlds against world 0 after the next cycle (5 comparisons over the three
cases): estimated energy within 0.1 %, peak stick torque within 5.3 %, peak bucket
torque within 1.7 %, mass movements within 1.2 % of the required mass, missing and
over-excavated volume within 0.6 % of the required volume, and the bottom surface
within 4.5 to 5.5 mm per cell on average. Validity and failure reasons matched in
every comparison.

A world that ran the same three cycles without branching drifted further from world
0: 7.9 % in peak stick torque, 5.1 % of the required volume in missing volume, and a
different set of failure reasons. Worlds are independent but not bit-identical when
given identical inputs, and the drift grows with cycles. A difference between two
plans evaluated in different worlds is therefore only meaningful above about 1 % of
the required volume after one cycle, and more after several.

Cycle wall time: 137 to 155 s at two worlds with graphs, 358 to 365 s without
graphs, 203 to 207 s at four worlds.

#### Review

Round 1 (`results/earth_hole/reviews/batch07_08_round1.md`): the first `branch`
copied every array, including gains and index maps; it was rewritten with the
allowlist and `check_branch`. The continuation experiment now records
`check_branch` and validation requires it to pass.

#### Unresolved

- Branched arrays that cannot be split by world (MuJoCo-Warp contact buffers, the
  grid velocity field) are not copied. They are rebuilt each step; the agreement
  above is the evidence that this is enough, not a proof.

### Batch 8: direct Newton CEM over open-loop plans (implemented, validated and reviewed)

New: `planning.py` (`Planner`, `cem_open`, `compare`, `merit`, the plate-intrusion
screen in `heuristic_policy`), `configs/earth_hole/search_pilot.json`,
`tests/test_earth_hole_planning.py`, `compare` in `cli.py`.

- The planner settles one bed, saves it, and evaluates up to `world_count` plans
  per batch: restore, branch world 0 to every world, run the plans. A plan is a
  list of dig actions (yaw, run end, run length, lip height); the transfer, dump
  and return phases are the fixed ones of the heuristic. Durations are fixed.
- Merit (lower is better): remaining required volume plus over-excavated volume
  as fractions of the required volume, plus soil outside the spoil zone as a
  fraction of the required mass, plus 0.05 times the estimated energy over 5 kJ
  per cycle. A plan that does not complete every cycle feasibly gets a fixed
  penalty and cannot be selected.
- CEM: 6 candidates per generation, 3 generations, 2 elites, minimum standard
  deviation 0.05 of the unit box. The first candidate is the box centre. Plans
  that fail the analytic screens are resampled and counted.
- The selected plan is executed again in world 0 from the saved bed. Every
  Newton cycle, including the heuristic, the candidates and the execution, is
  charged in the ledger.

Commands (scene seeds 42 and 1, optimizer seed 0, one process each):

```bash
.venv/bin/python -m pytest -q tests/test_earth_hole_planning.py -k gpu
for scene in 42 1; do
  .venv/bin/python -m newton_demo.earth_hole.cli compare --methods heuristic,cem_open --config configs/earth_hole/search_pilot.json \
    --seed 0 --override "{\"simulation\": {\"seed\": $scene}}" --output results/earth_hole/search/seed_$scene
done
```

The GPU planning test passed (247 s): candidates start from one bed, a rerun of
the centre plan is identical, world 0 executes exactly, and a commit lowers the
missing volume.

Two-cycle results, from the settled bed (`comparison.json` in each folder):

| Scene | Plan | Merit | Missing (% of required) | Over (% of required) | Outside spoil zone (kg) | Spoil gain (kg) | Estimated energy (kJ) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | heuristic | 0.990 | 22.7 | 9.5 | 7.03 | 9.19 | 9.71 |
| 42 | CEM selected | 1.028 | 56.5 | 2.6 | 4.43 | 4.54 | 9.23 |
| 42 | CEM executed in world 0 | 1.032 | 55.1 | 2.5 | 4.65 | 4.54 | 9.24 |
| 1 | heuristic | 0.978 | 22.2 | 8.5 | 7.06 | 9.13 | 9.67 |
| 1 | CEM selected | 1.013 | 54.1 | 2.6 | 4.54 | 4.66 | 9.23 |
| 1 | CEM executed in world 0 | 1.024 | 56.3 | 2.5 | 4.43 | 4.60 | 9.21 |

- The heuristic has the lower merit on both scenes. CEM's best plan removes
  about half as much soil, over-excavates less and puts 2.4 to 2.6 kg less
  outside the spoil zone. Both still leave 4.4 to 7.1 kg outside the zone after
  two cycles, against the 1.13 kg limit for the whole task.
- CEM did not improve after its first generation on either scene: the best plan
  is the fifth random sample of generation 0, the same sample on both scenes
  because the optimizer seed is shared. 18 candidates in an 8-dimensional box
  are too few to say more than that the heuristic is not easy to beat.
- Execution in world 0 reproduced the selected plan within 2.1 % of the required
  volume in missing volume, 0.22 kg outside the zone and 0.011 in merit. The
  Batch 7 cross-world variability after two to three cycles is of the same size,
  so this is within qualified variability.
- Budgets reconcile: 10 batch cycles per scene (heuristic 2, CEM 3 x 2,
  execution 2) at 6 worlds is 60 world-cycles and 1,140 simulated
  world-seconds; 18 candidates; no analytic rejections. Batch cycles took
  2,536 to 2,546 s (about 255 s per cycle at 6 worlds), end to end 2,610 to
  2,623 s, GPU pool high-water 3.0 GB, snapshot 1.07 GB.

#### Review

Round 1 (`results/earth_hole/reviews/batch07_08_round1.md`): the row count for
padded worlds and the sign of plan against execution were fixed; round 2
(`batch05_08_round2.md`) confirmed both.

#### Unresolved

- Two scenes and one optimizer seed. The comparison says nothing about CEM with
  a larger budget.
- The soil momentum check sums all worlds of a batch (see the physics document).

### Batch 9: transition data and the learned cycle model (implemented and validated; acceptance partly met)

New: `surrogate.py` (`train`, `fit_ensemble`, `check`), `planning.collect`,
`configs/earth_hole/dataset_pilot.json`, `tests/test_earth_hole_surrogate.py`,
`collect`, `train` and `validate --check surrogate` in `cli.py`.

- A transition is one world and one cycle of an evolving episode: the soil mass
  map before the cycle (thickness at bulk density on the 20 mm metric grid,
  pooled to 60 mm cells), the dig action with its entry height, the map after
  the cycle and eight labels (estimated pump energy, three peak joint torques,
  spoil gain, and the changes in remaining, over-excavated and misplaced
  material). Held cycles (the analytic screens rejected the stroke) are counted
  and left out.
- Collection restores one settled bed per scene, branches it to 16 worlds and
  lets every world dig 8 cycles, the episode budget. Half the worlds follow the
  heuristic with 0.15 unit-box noise on every action, half take uniform random
  actions. Scenes 101, 102 and 103, one run each.
- The model is three MLPs (two hidden layers of 256, SiLU) fitted on bootstrap
  samples of the training trajectories, early-stopped on validation
  trajectories. Splits group whole trajectories (scene, run, world).

Commands:

```bash
for scene in 101 102 103; do
  .venv/bin/python -m newton_demo.earth_hole.cli collect --config configs/earth_hole/dataset_pilot.json --runs 1 --seed $scene \
    --output results/earth_hole/dataset/scene_$scene --override "{\"simulation\": {\"seed\": $scene}}"
done
.venv/bin/python -m newton_demo.earth_hole.cli train --seed 7 --output results/earth_hole/surrogate/pilot \
  --dataset results/earth_hole/dataset/scene_101/transitions.npz --dataset results/earth_hole/dataset/scene_102/transitions.npz \
  --dataset results/earth_hole/dataset/scene_103/transitions.npz
.venv/bin/python -m newton_demo.earth_hole.cli validate --check surrogate --output results/earth_hole/surrogate/pilot
```

Collection cost: 5,429, 5,207 and 5,235 s per scene (15,871 s of GPU time for
the dataset), 128 transitions and 2,432 simulated world-seconds each, GPU pool
high-water 7.87 GB, snapshot 2.86 GB. Training took 82 s on 4 CPU threads.

Data: 384 transitions, 28 held (9, 11 and 8 per scene), 356 usable. No cycle
had invalid physics, and every usable transition completed feasibly. The
feasibility head therefore saw no negative example, and its false-feasible
rate cannot be measured: it predicts every test transition feasible.
Every stroke that ran completed feasibly; the 28 rejected strokes were
stopped by the analytic screens before running. Splits: 34 training, 7
validation and 7 test trajectories (254, 50 and 52 transitions).

Held-out test trajectories (`training.json`, `surrogate.png`):

| Quantity | Model | Baseline |
| --- | --- | --- |
| Mass-map change, mean absolute error per 60 mm cell | 2.0 mm | 3.3 mm (no change) |
| Same, cells where soil moved more than 5 mm | 8.2 mm | |
| Remaining-material change | 0.25 of baseline | training mean |
| Over-excavation change | 0.59 of baseline | training mean |
| Other labels | 0.31 to 0.34 of baseline | training mean |
| Mass balance per cycle | 0.05 kg mean absolute error | |
| Gradient check (autograd against central differences) | 6e-11 relative | passes below 1e-4 |

Rolling the model on its own maps over 8 held-out cycles (5 test
trajectories), the map error passes the one-cycle no-change error (3.3 mm)
after 2 to 3 cycles and ends at 3.4 to 5.0 mm. The MPC horizon of two cycles
is at the edge of that range. Two of the three members stopped within 33
epochs of the 3,000-epoch cap, so longer training may still help.

Batch 9 checks (`validate --check surrogate`, `checks.json`,
`surrogate_checks.png`; 222 s on 4 CPU threads, eight refits, each with seed
7 and the same 3,000-epoch cap). All four declared checks pass: the splits are
disjoint and complete, the test field beats no change, and with each bed held
out in turn the refitted model beats no change on the field and the training
mean on the remaining-volume change.

- Calibration. The spread is the members' sample standard deviation times
  sqrt((M+1)/M), so a calibrated ensemble reads an RMS error over RMS spread
  of 1, with 58 % of rows within one spread and 82 % within two (Student t,
  2 degrees of freedom). For the remaining-volume change the ensemble is close
  to calibrated: ratio 1.03 on validation and 1.17 on test, 54 and 46 % within
  one spread, 76 and 73 % within two. For map cells whose predicted change
  exceeds 5 mm the spread is too small: ratio 1.61 and 1.56, 38 % within one
  spread and 65 % within two. With three members each row's spread is itself
  noisy.
- Error by digging history: at cycle 0 the model's one-cycle map error is
  1.8 mm against 7.5 mm for no change. The no-change error falls as the hole
  deepens and later cycles move less soil; from cycle 4 on the model is level
  with no change (1.6 to 1.8 mm against 1.9 to 2.0 mm), and at cycle 7 it is
  worse (1.4 against 1.3 mm, 6 rows). The model adds least where the MPC
  episodes spend most of their decisions.
- Learning curve (validation): 3.0, 2.4 and 2.1 mm with 25, 50 and 100 % of
  the training trajectories (57, 126 and 254 transitions). The error is still
  falling, so more data would likely help.
- Leave one bed out. A refit without bed b trains on 164 to 177 rows, so each
  gets a size-matched control: a refit on as many rows of whole training
  trajectories drawn from every bed (164 to 179 rows), with the same
  validation rows and seed. On bed b's test rows the never-seen model scores
  2.20, 2.71 and 2.04 mm, the size-matched control 2.49, 2.54 and 2.48 mm, the
  main model (254 rows) 1.97, 2.13 and 1.99 mm, and no change 3.35, 3.81 and
  2.84 mm. A never-seen bed costs -0.44 to +0.17 mm against the same amount
  of data. That comes from one refit per model on 24, 13 and 15 test rows,
  its sign varies, and its size is that of the learning-curve gain from 126
  to 254 rows (0.31 mm), so it does not resolve a bed effect either way. The
  main model's advantage over both comes from its larger training set. The
  beds differ only by scene seed (same soil and target), so this tests a new
  particle layout, not a new material.

#### Review

Batches 9 to 12 were reviewed together by fresh Claude sub-agents (mvp,
read-only, CPU only). Round 1 (`results/earth_hole/reviews/batch09_12_round1.md`)
found three blockers, all fixed before any transition was collected: map-cell
normalization scales near zero (now one shared scale per map, floored at
1 mm), no over-excavation term in the predicted merit (Batch 10), and study
cost medians that counted failed episodes (Batch 12). Round 2
(`batch09_12_round2.md`) found no blockers and led to three targeted tests.
Round 3 (`batch09_12_round3.md`) covered the checks, study and hashing code
added after round 2 and found two blockers: the spread was compared with the
error against the wrong reference (a calibrated 3-member ensemble read 1.41,
which I had reported as understatement), and the leave-one-bed-out comparison
confounded a new bed with a third less training data. Both were fixed and the
checks regenerated; the numbers above are the regenerated ones. Round 4
(`batch09_12_round4.md`) confirmed the fixes and found no blockers; its three
suggestions were taken.

#### Unresolved

- One soil, one shape, nominal numerics. No held-out material or shape family
  was collected, so the spec's generalization holdouts are not tested.
- No infeasible executed transitions: the false-feasible rate is unmeasured.
- The map spread is about 1.6 times smaller than the map error. The
  uncertainty penalty uses the remaining-volume disagreement, whose spread is
  close to calibrated; its weight was set before training and not tuned.
- The bounded phase-timing inputs of Batch 10 step 4 were not added; durations
  stay fixed.

### Batch 10: surrogate search verified in Newton, and CEM on the same model (implemented and piloted)

New: `surrogate_planning.py` (`gradient_search`, `model_cem`, `predicted_merit`,
`search_and_verify`), `configs/earth_hole/mpc_pilot.json`, `surrogate_open` in
`planning.compare`.

- `predicted_merit` scores a two-cycle plan on the ensemble the way `merit`
  scores it in Newton: remaining plus over-excavated volume over the required
  volume, soil outside the spoil zone over the required mass, and the energy
  term, plus penalties of 1 per required volume of ensemble disagreement on the
  remaining volume and 2 per unit of predicted infeasibility below 0.5. The
  weights were set before training and were not tuned.
- Gradient search: 16 random starts, 150 Adam steps each on the unit box
  (2,416 model plan evaluations). Model CEM gets the same number of plan
  evaluations (population 64, 8 elites; 2,368 used).
- The best three plans of each optimizer run in one Newton batch from the
  saved bed (6 worlds, both shortlists at once). Only a plan that completes
  every cycle feasibly can be selected; the lowest verified merit wins. The
  model never decides feasibility.

Commands (scene seeds 42 and 1, as in Batch 8):

```bash
for scene in 42 1; do
  .venv/bin/python -m newton_demo.earth_hole.cli compare --methods heuristic,surrogate_open --config configs/earth_hole/mpc_pilot.json \
    --seed 0 --output results/earth_hole/search/surrogate_seed_$scene --override "{\"simulation\": {\"seed\": $scene}}"
done
```

Two-cycle merit, lower is better (Batch 8 Newton CEM numbers repeated for
reference; `comparison.json` in each folder):

| Scene | Heuristic | Newton CEM, 18 plans | Surrogate gradient, best verified | Model CEM, best verified |
| --- | --- | --- | --- | --- |
| 42 | 0.990 | 1.028 | 0.851 | 0.840 |
| 1 | 0.978 | 1.013 | 0.848 | 0.851 |

| Scene 42 plan | Missing (% of required) | Over (% of required) | Outside spoil zone (kg) | Spoil gain (kg) | Estimated energy (kJ) |
| --- | --- | --- | --- | --- | --- |
| heuristic | 22.7 | 9.5 | 7.03 | 9.19 | 9.71 |
| surrogate gradient, selected | 39.7 | 0.0 | 4.65 | 2.48 | 8.88 |
| model CEM, selected | 36.4 | 0.0 | 4.90 | 2.68 | 8.86 |

- Both model-based searches beat the heuristic and direct Newton CEM on the
  two-cycle merit, on both scenes, after verification in Newton. All 12
  verified plans completed feasibly.
- They win by digging less: the selected plans use nearly the shortest run
  (0 to 0.05 of the unit box in both cycles), remove 58 to 64 % of the
  required volume in two cycles against the heuristic's 77 to 78 %,
  over-excavate nothing and leave 2.1 to 2.7 kg less soil outside the spoil
  zone. Less soil reaches the spoil zone (2.3 to 2.7 kg against 9.1 to
  9.2 kg). Whether digging less
  per cycle still finishes the hole within 8 cycles is the question for the
  Batch 11 episodes. A short horizon rewards this.
- Prediction error on verified plans: the verified minus predicted merit is
  +0.016 to +0.056 and -0.064 to -0.067 for gradient picks, and -0.033 to
  -0.079 for model-CEM picks. Within each shortlist the model's order does not
  match the verified order: the gradient's best predicted plan (0.888) was the
  worst verified (0.929 and 0.944). The gradient reaches lower predicted merit
  than model CEM (0.888 against 0.918) without a better verified result, which
  is what an optimizer exploiting model error looks like. Equal model
  evaluations, not equal wall time: gradient search took 2.6 to 2.7 s, model
  CEM 0.33 s.
- The two scenes selected nearly the same plans: one optimizer seed, and the
  scene seed only jitters the particle bed.
- Online cost per two-cycle plan: model search 3 s plus one Newton batch of 2
  cycles (516 to 524 s, 12 world-cycles) against 6 batch cycles for 18 Newton
  CEM candidates (about 1,530 s, 36 world-cycles) plus 2 cycles of execution.
  Each run: 4 batch cycles, 24 world-cycles, 1,055 to 1,083 s end to end, GPU
  pool 3.0 GB.
- Offline cost: 15,871 s of GPU collection and 82 s of CPU training. At about
  1,010 s saved per two-cycle decision against direct CEM, the dataset pays
  for itself after about 16 decisions, two eight-cycle episodes, at this
  CEM budget. The Batch 11 ledgers give the measured per-episode figures.

Process notes for scene 42 (`surrogate_seed_42`):

- From about 04:56:00 to 04:58:35 a CPU test run of mine used the wrong
  selector (`-m "not gpu"`; GPU tests are selected by name, so the right one
  is `-k "not gpu"`) and started a GPU planning test while this run was on the
  GPU. I stopped it by process id. The scene 42 wall times include about
  2.5 min of shared GPU; physics outcomes are unaffected. Scene 1 ran alone.
- That run recorded `source_sha256` when it finished, after I had edited
  `surrogate.py` (training refactor and checks), `cli.py`, `planning.py` and
  `mpc.py` (hashes now read at process start). None of these edits changes
  what `compare` computes, but its hashes describe the edited files. From
  scene 1 on, hashes are read when the process starts.

#### Review

Rounds 1 and 2 of the Batch 9 to 12 review covered this batch; see Batch 9.

#### Unresolved

- The finer-numerics recheck of selections is done for the study episodes
  (Batch 12), not for these open-loop pilots.
- Bounded phase timing (step 4) was not implemented: durations stay fixed.
- Penalty weights were set before training, not from validation calibration.
  The Batch 9 checks find the remaining-volume spread close to calibrated
  (error over spread 1.03 and 1.17) and the map spread about 1.6 times too
  small.

### Batch 11: cycle-level MPC episodes (implemented and piloted on scene 42)

New: `mpc.py` (`run_mpc`, `decide`, `reexecute`), the episode methods
`heuristic_episode`, `surrogate_mpc` and `cem_mpc` in `compare`,
`tests/test_earth_hole_mpc.py`.

- After every executed cycle the planner keeps world 0's actual soil, machine
  and controller state as the decision state. Each decision plans two cycles
  from that state (one at the last decision, so no plan runs past the 8-cycle
  budget), executes only the first cycle in world 0, and repeats. Physics is
  paused while planning, and the planning time is the decision latency.
- `cem_mpc` runs the Batch 8 Newton CEM (3 generations of 6 plans) from the
  decision state in branched worlds. `surrogate_mpc` runs the Batch 10 search
  and verifies 3 gradient and 3 model-CEM plans in Newton; it executes the
  first cycle of the best verified gradient plan. `heuristic_episode` runs the
  frozen heuristic under the same loop. All use 6 worlds, the same action box,
  stroke template, controller, budget and ending.
- An intermediate plan must complete every cycle in Newton; a decision with no
  such plan stops the episode with `no_verified_plan`. Success is judged once,
  on the final settled state.

Commands (scene 42, optimizer seed 0):

```bash
for method in heuristic_episode surrogate_mpc cem_mpc; do
  .venv/bin/python -m newton_demo.earth_hole.cli compare --methods $method --config configs/earth_hole/mpc_pilot.json \
    --seed 0 --output results/earth_hole/mpc/pilot_42 --override '{"simulation": {"seed": 42}}'
done
```

Final settled state after 8 cycles (`mpc.json` in each method folder):

| Method | Task success | Missing (% of required) | Over (% of required) | Outside spoil zone (kg) | Spoil gain (kg) | Bottom coverage | Estimated energy (kJ) | Newton world-cycles | End to end (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| heuristic | no | 7.9 | 19.5 | 7.58 | 17.07 | 0.68 | 36.5 | 48 | 2,097 |
| surrogate MPC | no | 39.7 | 1.0 | 5.57 | 3.42 | 0.23 | 35.3 | 138 | 6,028 |
| CEM-MPC | no | 16.8 | 4.2 | 7.03 | 10.29 | 0.63 | 35.4 | 318 | 13,845 |

Limits: missing and over 10 % of required, outside spoil zone 1.13 kg,
bottom coverage 0.9.

- Every executed cycle of every method completed feasibly. No episode passes.
  Every episode stopped at the 8-cycle budget.
- The heuristic gets the hole within the volume limit (7.9 % missing) but
  over-excavates (19.5 %), raises protected ground and adds 5.2 kg to other
  ground plus 2.3 kg of required soil left in the ring.
- Surrogate MPC stalls after its second cycle: over the last six cycles the
  missing volume moves between 39.7 and 48.9 % of required, and ends
  0.8 points below its value after cycle 2 (40.5 %). Every stroke is
  short (run 0.06 to 0.08 m against the heuristic's 0.16 to 0.26 m), and from
  decision 1 on also shallow (bottom 0.236 to 0.244 m against 0.195 m). These
  strokes push required soil into the ring around the hole (4.8 kg) and lift
  little out (3.4 kg to the spoil zone in 8 cycles). The verified two-cycle
  merits of all candidates from decision 1 on are 0.87 to 1.02. My first
  reading was that under this merit and a two-cycle horizon removing more
  soil also puts more soil outside the spoil zone, so the two terms nearly
  cancel. The CEM-MPC episode below argues against that being the whole cause.
- Replanning changed all 7 comparable decisions by more than 5 % of a
  parameter's search range (largest per decision 9 to 69 %). The executed
  action differs from the previous plan's second cycle by up to 0.14 rad of
  yaw (36 % of its 0.4 rad range) and 0.20 m of end radius (69 % of 0.29 m);
  run length and bottom height stayed within 0.02 m (9 % of their ranges).
- Prediction against verification over the 8 decisions (24 plans per
  search): gradient picks verified 0.028 worse than predicted on average
  (median 0.037), model-CEM picks 0.004 (median -0.005). Among completed
  plans, the gradient's best predicted plan verified best in 0 of 8
  shortlists and model CEM's in 2 of 8; a random order gives 2.8. The
  gradient's third-ranked plan verified best at all 8 decisions, and its
  optimism falls with rank (+0.056, +0.042 and -0.011 for ranks 1 to 3);
  model CEM shows no such pattern (+0.006, +0.002, +0.005). The plans the
  gradient rates best are the ones that exploit model error most. One plan
  of each search failed in Newton. The executed cycle comes from the best
  verified gradient plan, so the ranking error costs shortlist quality, not
  selection.
- Surrogate MPC costs: 23 batch cycles (138 world-cycles), decision latency
  521 to 529 s (260 s at the one-cycle last decision), two of 48 verified plans
  failed in Newton (decisions 1 and 3), GPU pool 4.1 GB.
- CEM-MPC (3 generations of 6 two-cycle plans per decision in Newton) keeps
  digging after cycle 2: missing volume 77.2, 49.8, 31.4, 27.1, 26.4, 26.3,
  18.1 and 16.8 % after cycles 1 to 8. It also slows in the middle (cycles 5
  and 6 remove 0.7 and 0.1 % of required). It over-excavates 4.2 % and leaves
  7.03 kg outside the spoil zone (2.52 kg on other ground, 4.51 kg of
  required soil in the ring). Executed strokes: run 0.09 to 0.20 m, bottom
  0.193 to 0.229 m.
- Geometry and disposal score of the final state (the merit without energy,
  lower is better): heuristic 0.942, surrogate MPC 0.898, CEM-MPC 0.831.
  No method meets the 1.13 kg outside-spoil limit; the closest is surrogate
  MPC at 5.57 kg, and it gets there by removing little soil.
- The surrogate MPC stall is not only a property of the merit and the
  two-cycle horizon: CEM-MPC uses the same merit, horizon and budget and
  keeps removing soil. The Batch 9 checks give one likely reason: from cycle
  4 on the model's one-cycle error is level with no change, so it predicts
  late-episode strokes no better than "nothing moves". I have not isolated
  this cause.
- CEM-MPC replanning also changed all 7 comparable decisions by more than
  5 % of a range (largest per decision 20 to 66 %). The median change from the
  previous plan's second cycle is 0.032 rad of yaw, 0.023 m of end radius,
  0.039 m of run and 0.021 m of bottom height (8, 8, 20 and 30 % of their
  ranges). Surrogate MPC changes mostly where it swings and where the run ends
  (medians 14 % of each range), CEM-MPC mostly how long and how deep it cuts.
- CEM-MPC costs: 53 batch cycles (318 world-cycles), decision latency 1,553
  to 1,588 s (788 s at the one-cycle last decision), GPU pool 4.1 GB,
  13,845 s end to end (13,857 s process wall time).
- Amortization, measured: surrogate MPC took 7,817 s less than CEM-MPC on
  this episode, so the 15,871 s dataset is repaid in time after about two
  episodes. On this scene it also left a worse final state (0.898 against
  0.831), so the time saving is not a like-for-like saving.

Decision: the study runs with the frozen merit, horizon, budgets and
tolerances of `configs/earth_hole/study.json`, unchanged after these pilots.
Spec section 6 would allow re-weighting after a validation pilot, but that
would need a new pilot round (about 6 GPU hours) and no tested weight is
known to meet the 1.13 kg limit. The pilot behaviour above is reported as
found.

#### Review

Rounds 1 and 2 of the Batch 9 to 12 review covered this batch; see Batch 9.

#### Unresolved

- One scene and one optimizer seed per method.
- The shared-material-mismatch arm (step 4) was not run: every planner used the
  true material. The Newton predictor reads the full simulator state, so
  `cem_mpc` is a simulator-oracle baseline, not a sensor-based controller.
- No matched full-remaining-horizon subset was run: the open-loop pilots plan
  two cycles, the episodes eight, so feedback and horizon effects are not
  separated.

### Batch 12: frozen study and throughput benchmark (done; no method meets the task)

New: `study.py` (`manifest`, `run_study`, `run_refined`, `report`, `plot_progress`),
`benchmark.py`, `configs/earth_hole/study.json`, `study` and `benchmark` in `cli.py`.

#### Frozen protocol

`configs/earth_hole/study.json` was written before any study scene ran, after the
Batch 8 CEM pilots and the throughput benchmark, and was not changed after the
Batch 11 episode pilots (see the decision there).

- Measured costs at 6 worlds set the scope: about 255 s per batch cycle, so a
  heuristic episode is about 35 min, a surrogate MPC episode about 1.7 h and a
  CEM-MPC episode about 3.9 h (Batch 11 pilots: 2,097, 6,028 and 13,845 s).
  The specification's matrix (3 soils x 3 shapes x 2 settings x 5 scenes) would
  take several hundred GPU hours. It is reduced to one family: the round hole,
  the medium soil and the nominal numerics, on scene seeds 7, 8 and 9 (kept
  apart from the pilot seeds 42 and 1 and the collection seeds 101 to 103).
- Why one family: the surrogate's labels are measured against the round target,
  so another shape needs its own collection, and the other soils were not
  qualified for multi-cycle digging (Batch 6).
- Methods `heuristic_episode`, `surrogate_mpc` and `cem_mpc`, optimizer seed 0,
  budgets, tolerances and success rule of `mpc_pilot.json` and `pilot.json`.
  Method order within each scene is shuffled with seed 2026. The heuristic is
  the reference for paired differences.
- Every finished episode is re-executed open loop at the refined setting
  (30 mm grid, 10 mm particle spacing, 2.5 ms coupling, 0.625 ms rigid step,
  100 iterations) in one world. Outcome and ranking changes are reported.
- Not run: held-out soil and shape, the third numerical setting, and the
  timing, mismatch and uncertainty ablations.

Commands (one GPU process at a time):

```bash
.venv/bin/python -m newton_demo.earth_hole.cli study --config configs/earth_hole/study.json --output results/earth_hole/study
.venv/bin/python -m newton_demo.earth_hole.cli study --refined --output results/earth_hole/study
.venv/bin/python -m newton_demo.earth_hole.cli study --report-only --output results/earth_hole/study
```

The study started at 11:38 on 2026-12-11. The planned GPU time is about
18.6 h for the nine episodes and about 7.4 h for the refined re-executions
(368 s per refined cycle in Batch 6, 72 cycles).

Code changes after the study started. The first episode (scene 7, surrogate
MPC) started at 11:38 and recorded its source hashes then. Between 11:48 and
12:07, after review rounds 3 and 4, I edited `surrogate.py` (the checks and
their plot), `study.py` (report, replanning ranges, provenance, ensemble hash
list and prediction figure), and `planning.py` and `mpc.py` (one shared hash
helper that imports the learned-model modules before hashing, and the
ensemble file's hash in `mpc.json`). None of these edits changes what an
episode computes. Every later episode records the new hashes, and the study
report lists each episode whose hashes differ from the first one's
(`source_changes_against_first_episode`). For 222 s from about 11:52 the
surrogate checks were refitted on the CPU (4 threads, GPU hidden) while the
first episode ran on the GPU, and the CPU tests of the review ran beside it
earlier.

Interruption. At about 20:58 Claude Code stopped the queue because the machine
was critically low on host memory. Another project's job had started about a
minute earlier (`experiments.gpu_large_train --phase compile --workers 9`, nine
processes of about 24 GB resident each; 83 GB total, 11 GB available
afterwards). Episodes 1 to 5 had finished with exit code 0 and are kept. The
sixth (scene 8, CEM-MPC) had run 68 min and finished 2 of its 8 decisions. It
left no result file, so a restarted study runs it again from the start with the
same seeds. Its log is kept as
`results/earth_hole/study/round_medium/scene_8/cem_mpc_stopped_2058.log`. The
ledger has no entry for it because the study process was stopped too. The
study waits for a restart.

Cluster workers (prepared, not yet run). The machine has one A100, and the
Batch 12 benchmark shows it near its peak at the study's 6 worlds (0.43 of
0.50 world-seconds per wall second, interpolated between 4 and 8 worlds). A
second process on the same card would add at most about 15 %. The rest of the
queue is independent jobs: 4 episodes, 9 refined re-executions and 6
recording re-executions. So I added a worker mode for running them on several
single-GPU jobs or one 4-GPU job on Narval:

- `study --worker` and `study --refined --worker` take tasks through
  exclusive-create claim files. In the refined step a worker waits for
  episodes that others are still running. The report is built afterwards
  with `study --report-only`, which reads results only.
- Every ledger entry records host, cluster, Slurm job and GPU index. The
  report summarises wall time and decision latency per machine, pairs wall
  times only on the same machine, and marks machines by marker shape in the
  timing panels.
- A resumed study asserts that its manifest equals the frozen one.
- Replay reads `EARTH_HOLE_EGL_DEVICE`.
- New scripts in `scripts/narval/` (environment, worker, job scripts and
  pinned requirements).

Tests: a worker test (a claim held by another worker, waiting for its episode,
hosts kept apart in the report), plus stub tests of `reexecute` and of
`record_episode`. All 50 CPU hole tests pass. Two concurrent shell workers
with stand-in commands split the six recording re-executions with none run
twice. These edits change `study.py`, `cli.py` and `recording.py`, so
episodes 6 to 9 will record new source hashes; none of the edits changes what
an episode computes.

The recording re-executions of workstation episodes (scene 42 pilots, scene
7) will run on another A100. Each `reexecution.json` records whether the
re-execution reproduced the episode (`identical`) and the largest difference
in the hole measures, to check before a video stands for the reported episode.

Reviews: round 1 found two blockers. Wall times and latencies from different
machines were pooled, and the docs told users to build the report with a
plain `study` run, which restarts unfinished episodes. Both are fixed, along
with its suggestions: input checks in the worker, a per-process wait in the
node job, and no `WARP_CACHE_PATH` (the code sets Warp's cache to
`<venv>/cache/warp`). Round 2 found the same plain-run advice left in the
`--worker` help and in this entry, now fixed. Following its suggestion, the
job time limit is now 14 h.

Estimated wall time for the remaining work (from the measured job times; not
run yet): about 5.5 h on four A100s, against about 20 h on this machine. The
floor is about 4.6 h, one CEM-MPC episode (3.8 h) followed by its refined run
(0.8 h).

Narval setup (2026-12-12). The checkout `~/work/cnstrction_rob` was
fast-forwarded to the pushed commit `4a8f12d`. Changes made since then, all to
`scripts/narval/` and not yet committed, were copied to Narval directly.

- Environment: Alliance's Python rejects manylinux wheels from PyPI
  (`_manylinux.manylinux_compatible` returns False), and its wheelhouse has
  Warp only up to 1.14 and no Newton or MuJoCo-Warp. `setup_env.sh` therefore
  installs `uv` 0.13.14 and CPython 3.12.3 into the repository's `.venv`. The
  package list equals the workstation's apart from open3d, whose wheel needs
  glibc 2.35 (Narval has 2.34) and which only Newton's examples use.
- Inputs copied: the study folder, the scene 42 pilot episodes, the ensemble,
  the frozen heuristic episode (for its video), one saved scoop cycle (for the
  rendering check) and the workstation's Warp kernel cache.
- Check job 12118192 (`check.sbatch`, node ng10203):
  - driver 580.178.04, the same as the workstation, with an A100-SXM4-40GB and
    an AMD EPYC 7413 host;
  - 50 CPU tests pass, and one soil cycle on the GPU passes in 76 s using the
    copied CUDA kernels (the only new cache entries were CPU objects from the
    CPU tests);
  - EGL device 0 renders on the A100 itself: a 293-frame replay in about
    65 s, against about 10 min in software on the workstation.

  Device 0 had shown the A100 renders, so I cancelled the job during the
  device 1 check, which was no longer needed.
- So the workers now also render each recording re-execution into one video
  on their own GPU, plus the frozen heuristic episode.
- Workers: job array 12119102, four single-GPU tasks on account
  `def-mmehride`, started at 00:36 workstation time. Ledger `finished` stamps
  are in each machine's local time (Narval's is US Eastern, 5 h behind).

#### Results

The Narval job array 12119102 ran from 00:36 to 06:26 workstation time (UTC) on
2026-12-12, 5 h 50 min against the 5.5 h estimate. It used nodes ng31005,
ng10203, ng10302 and ng10504. All four tasks ended COMPLETED with exit code 0
after 5:24 to 5:49 each, and no log has a traceback. The job logs are in
`results/earth_hole/narval_logs/`. Everything was copied back with rsync
(claim files left out). A dry run first showed that the copy changed only
two existing files:

- the ledger, whose first 5 lines are unchanged, with 4 appended;
- `scene_8/cem_mpc.log`, whose stopped-run content was already saved as
  `cem_mpc_stopped_2058.log`.

```bash
sbatch --account=def-mmehride scripts/narval/check.sbatch
sbatch --account=def-mmehride --array=1-4 scripts/narval/worker.sbatch
# workstation, CPU only: tables, figures and study_sections.png
.venv/bin/python -m newton_demo.earth_hole.cli study --report-only --output results/earth_hole/study
```

Each scene's three methods ran on one machine, except scene 8, where CEM-MPC
ran on Narval. Score is the report's final score: (missing + over-excavated
volume)/required volume + soil outside the spoil zone/required mass. Lower is
better. Episode time is the episode's own end-to-end time in `mpc.json`.

| Scene | Method | Machine | Missing | Outside spoil (kg) | Score | Refined missing | Refined outside (kg) | Refined score | Episode time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | Heuristic | workstation | 7.8 % | 7.76 | 0.978 | 6.1 % | 5.08 | 0.760 | 2,070 |
| 7 | Surrogate MPC | workstation | 36.0 % | 6.27 | 0.927 | 30.9 % | 5.52 | 0.810 | 5,929 |
| 7 | CEM-MPC | workstation | 15.9 % | 6.66 | 0.790 | 13.3 % | 4.71 | 0.573 | 13,670 |
| 8 | Heuristic | workstation | 10.9 % | 7.34 | 0.932 | 6.1 % | 5.11 | 0.735 | 1,960 |
| 8 | Surrogate MPC | workstation | 21.8 % | 8.07 | 0.970 | 23.2 % | 6.65 | 0.841 | 5,853 |
| 8 | CEM-MPC | Narval | 16.8 % | 6.68 | 0.820 | 14.1 % | 4.55 | 0.608 | 13,288 |
| 9 | Heuristic | Narval | 8.8 % | 7.79 | 0.971 | 5.3 % | 5.03 | 0.742 | 2,041 |
| 9 | Surrogate MPC | Narval | 41.5 % | 5.71 | 0.941 | 35.2 % | 5.07 | 0.811 | 5,874 |
| 9 | CEM-MPC | Narval | 15.4 % | 6.73 | 0.787 | 13.1 % | 5.23 | 0.622 | 13,582 |

- No episode met the task, at either setting: 0 of 3 per method, a Wilson
  95 % interval of 0 to 0.56. Every episode used all 8 cycles.
  - Soil outside the spoil zone (5.7 to 8.1 kg against 1.13 kg) and bottom
    coverage (0.20 to 0.72 against 0.9) fail in all 9.
  - The heuristic leaves less than the 10 % missing-volume limit on scenes 7
    and 9, but over-excavates on all three scenes.
- CEM-MPC has the lowest score on every scene, at both settings. Against the
  heuristic, paired by scene:
  - CEM-MPC leaves 6.9 percentage points more volume (bootstrap 95 % 5.9 to
    8.1) and 0.94 kg less soil outside the spoil zone (-1.09 to -0.66);
  - surrogate MPC leaves 23.9 points more volume (10.9 to 32.7) and 0.95 kg
    less soil outside (-2.08 to +0.73).

  A bootstrap over three scenes has only ten distinct resamples, so these
  intervals are rough.
- Surrogate MPC stalled on all three scenes, as in the scene 42 pilot. Its
  remaining volume rose from 0.40 to 0.45 after cycle 1 or 2 to 0.55 to 0.62
  by cycle 6 or 7, with dips of 0.07 to 0.08 on the way. It fell to 0.22 to
  0.42 only at the end: in the last cycle on scenes 7 and 9, in the last two
  on scene 8.
  - The learned model ranks its own shortlists no better than chance. Its
    best-predicted plan was the verified best in 5 of 24 gradient shortlists
    (8.5 expected by chance) and 3 of 24 model-CEM shortlists (8.0 expected).
  - Its predictions are optimistic: verified merit exceeds predicted merit by
    0.039 for gradient and 0.028 for model CEM, on average.
- Replanning changes the plan. In all 21 compared decisions of each MPC
  method, the executed action moved at least one parameter by more than 5 %
  of its range from the previous decision's second cycle.
- Estimated pump energy (assumed hydraulic model) is 35.5 to 36.6 kJ per
  episode: CEM-MPC 35.5 to 35.6, surrogate MPC 35.6 to 36.0, heuristic 36.4
  to 36.6. The report pairs cost only over successes, so it has no paired
  energy or wall-time difference.
- Time per episode is about 2,000 s for the heuristic, 5,900 s for surrogate
  MPC and 13,300 to 13,700 s for CEM-MPC. Median decision latency is 0.26 s
  (Narval) and 0.41 s (workstation) for the heuristic, 512 and 513 s for
  surrogate MPC, and 1,517 and 1,546 s for CEM-MPC.

Refined re-execution (30 mm grid, 10 mm particles, 2.5 ms coupling, 100
iterations, one world) of the same actions:

- All 9 stay feasible, and none meets the task.
- Every score is lower at the refined setting, by 0.12 to 0.23. Soil outside
  the spoil zone is 0.65 to 2.76 kg lower, 87 % of the total fall, but only
  43 to 56 % of it for surrogate MPC on scenes 7 and 9.
  Neither setting is a converged reference: the Batch 6 grid uncertainty is
  as large as the tolerance.
- CEM-MPC stays first on all three scenes. The heuristic and surrogate MPC,
  whose scores are close, swap places on scenes 7 and 9. The report counts
  this as an order change on 2 of 3 scenes.

Provenance:

- Episodes after the first record changed source hashes, for the edits
  described above (`mpc.py`, `planning.py`, `study.py` and `surrogate.py`).
  Episodes 6 to 9 add `cli.py` and `recording.py`, for the worker mode.
- The Narval jobs ran the Python source of commit 4a8f12d (all recorded
  hashes match it). The
  recording re-executions there replayed the saved actions of the scene 42
  pilots, which ran before the study and its edits, and of the scene 7
  episodes, run on the workstation.
  - All six end with the same soil masses (difference 0) and the same
    missing and over-excavated volumes to the last bits of a float64 sum (at most 2.2e-19 m^3 on a
    required 7.1e-3 m^3).
  - `identical` asks for exact zeros, so it reads true only for the scene 42
    CEM-MPC episode.

  So the physics and measurement of a given action sequence did not change
  with the edits or the machine, to that precision. The planners were not
  re-run; that the planner edits leave the chosen actions unchanged rests on
  reading their diff.
- Every surrogate episode that records the ensemble file's hash records the
  same one. The scene 7 episode predates that field.

Figures, all from saved data:

- `results/earth_hole/study/study.png`;
- `study_progress.png`;
- `study_prediction.png`;
- `study_sections.png`, the settled sections through the hole centre, which
  show a berm 4.5 to 6.7 cm high on the machine side of every hole, inside
  the allowed edge (largest rise of the x section between the hole and that
  edge).

Videos, one per episode, all eight cycles:

- the three scene 42 pilots, re-executed;
- the three scene 7 episodes, re-executed;
- the frozen heuristic episode.

They were rendered on Narval's A100 through EGL. A late frame of each was
inspected, and every one shows the machine, soil, hole, spoil heap and target
outlines.

#### Throughput benchmark

```bash
.venv/bin/python -m newton_demo.earth_hole.cli benchmark --worlds 1,4,8,16,32 --repeats 3 --output results/earth_hole/benchmark
```

Each measurement is its own process: build the episode on `configs/earth_hole/numerics.json`,
settle, then time the approach and cut of one scoop (5.5 s simulated, 243,000 particles per
world, CUDA graphs on). The timed span is the stepping loop only; setup and host copies are
reported separately. Repetitions are interleaved by world count. No other GPU process of mine
ran during the 2,693 s run, and `nvidia-smi` listed no other project's GPU process at 21:42
(before) or at 22:58 (after); it was not polled during the run.

| Worlds | World-seconds per wall second (median of 3) | Stepping (s) | Setup (s) | GPU pool high-water (GB) |
| --- | --- | --- | --- | --- |
| 1 | 0.179 | 30.7 | 6.6 | 0.63 |
| 4 | 0.366 | 60.1 | 8.4 | 1.84 |
| 8 | 0.498 | 88.3 | 11.0 | 3.58 |
| 16 | 0.485 | 181.3 | 16.1 | 7.05 |
| 32 | 0.505 | 348.8 | 25.7 | 13.99 |

The three repeats agree within 0.2 % at every count. Throughput rises 2.8 times from 1 to 8
worlds and is flat from 8 to 32; memory grows about 0.44 GB per world. More worlds therefore
buy more candidates per batch, not more simulation per second. The collection uses 16 worlds;
the planners use 6, the pilot setting chosen before this benchmark. Six worlds were not
measured; they lie between 0.37 at 4 and 0.50 at 8. No profiler was run, and no FLOPS figure
is claimed.

### Batch 13: recordings, figures and final handoff (done)

New: `artifacts.py` (`validate --check artifacts`), `study.settled_surfaces` and
`study.plot_sections` (`study_sections.png` in the study report), `scripts/narval/check.sbatch`, and
the render step in `scripts/narval/worker.sh`.

```bash
.venv/bin/python -m newton_demo.earth_hole.cli study --report-only --output results/earth_hole/study
.venv/bin/python -m newton_demo.earth_hole.cli validate --check artifacts --document earth_hole_report.md --output results/earth_hole/artifacts
.venv/bin/python -m pytest -q
```

- Videos: seven whole episodes, all eight cycles each, rendered on Narval A100s through EGL:
  the three scene 42 pilots, the three scene 7 study episodes (re-executed with particle
  snapshots) and the frozen heuristic episode. The rule, fixed before the study results: the pilot
  scene and the first study scene, every method. All are failures, as every episode is. They share
  one fixed camera and frame rate and draw the reference and actual lip paths and the target outlines.
  A late frame of each was inspected.
- Artifact check on `earth_hole_report.md`: passed. 33 cited patterns, 62 files, 10 videos decode
  to their recorded frame counts, and the 6 re-execution videos come from re-executions that
  reproduce their episodes (largest difference 2.2e-19 m^3).
- Full suite, run alone on the idle A100 (no other GPU process at the start): 88 passed in
  1,149 s, exit code 0. It ran the artifact test before its last rewrite. The rewritten test and
  the study tests pass on the CPU (13 passed).
- Reviews: two rounds, results under Batch 13 in the task file's review history. The round 1
  blockers were two overstated sentences in the report and PROGRESS, both corrected.
- Not done: force and soil-response figures beyond those of earlier batches, a mismatch arm, a
  timing ablation, held-out soils and shapes, and a related-work refresh beyond the five surveyed
  works.

Open limits of the whole study, unchanged by this batch:

- No method meets the 1.13 kg outside-spoil limit.
- The surface check passes only at the resampling floor.
- The 10 mm grid uncertainty is as large as the tolerance.
- The matrix is reduced to one family and three scenes.
- The false-feasible rate is unmeasured.
- Source files changed mid-study; the edits are listed and their effect checked as above.
- Episodes 6 to 9 ran on Narval with a separately built environment (same versions, no open3d).


## Second hole design (`SPECS/newton_earth_hole_v2_plan.md`, approved 2026-12-13)

### Decisions and plan, 2026-12-13

- The user answered every open question of the specification. Newton CEM is compared on hole depths
  0.05, 0.10 and 0.15 m, and the two deepest holes run with the heuristic and the learned model only.
  About 1,500 transitions are collected. Energy is compared across all episodes per kg removed. One
  learned model serves every hole size and never sees the target. The bevelled lip is adopted only if
  rim soil falls by 30 % or more and the bucket load by less than 10 %.
- A gradient method on the simulator was explored and deferred. Newton 1.8.0's implicit MPM and
  MuJoCo-Warp 3.17.0 both switch off Warp's backward pass, so automatic differentiation of the current
  simulation is not available. The findings are in the specification under R10.
- The task plan is `TASKS/newton_earth_hole_v2.md`, eleven batches. Batch 1 (the cycle without
  dumping) is built and passed on a GPU. It has had no review round. No other batch is started.

### Check of the cycle without dumping, requirement R9 (GPU run passed on Narval, 2026-12-13)

- What changed: `dig.cycle_without_dump` returns the approach, cut and curl of `dig.cycle`, starting at
  the park pose turned to the previous cycle's swing angle. `Episode.remove_particles` clears the
  `ACTIVE` flag of chosen soil particles in the model's array and in the MPM solver's two private copies,
  in place, and parks them 10 m higher. `removal.check_removal` (`validate --check removal`,
  `configs/earth_hole/removal_check.json`) runs two worlds, two strokes each, with a removal after every
  stroke. `simulate.soil_checks` takes `removed_mass_kg`, default 0, and leaves that mass out of the
  gravity term of its momentum balance. `dig.cycle`, the controller and every first-study call are
  unchanged.
- Why: the user dropped dumping from the cycle. That halves the simulated time per cycle (8.5 s against
  17.5 s) and removes the dump area from the bed.
- Run on this Mac's CPU with Newton 1.8.0, Warp 1.20.0 and MuJoCo-Warp 3.17.0 in a scratch environment:
  - `tests/test_earth_hole_removal.py`: 2 passed, 1 skipped (the GPU test). Three walled soil columns:
    with its lower half switched off a column's upper half fell, with its upper half switched off the
    lower half stayed within 1 mm, and the untouched column stayed within 1 mm.
  - The hole tests of the changed modules (`dig`, `episode`, `planning`, `mpc`, `continuation`,
    `contact`): 25 passed. Two tests of `test_earth_hole_episode.py` could not run because the scratch
    environment has no `imageio_ffmpeg`.
  - The whole check as a dry run: device `cpu`, one particle per grid cell (8,100 per world), 10 MPM
    iterations, Python's `-O` flag to skip the assertion that MPM needs CUDA. Not a result, only a test
    of the code path. Seven of eight checks passed. The eighth, `captured_graph_used`, cannot pass
    without CUDA. Both strokes in both worlds were feasible and valid. The soil force on the resting
    bucket equalled the removed weight within 0.001 % (for example 38.09 N for 3.883 kg), and was 0 N
    after removal. The bed's 99.9th-percentile displacement in the 0.5 s after removal was 1.3 to
    2.0 mm, against 1.5 to 3.1 mm in the 0.5 s before.
- Run on Narval, 2026-12-13: job 12287179 (`scripts/narval/removal_check.sbatch`, allocation
  `def-mmehride_gpu`, node ng10606, one A100-SXM4-40GB, commit `59bb67a`), 5 min 26 s in total. The CPU
  tests passed there (2 passed, 1 deselected). The check at the first study's resolution (243,000
  particles per world, two worlds, captured CUDA graph) passed all eight checks in 3 min 37 s. Results
  are in `results/earth_hole_v2/removal_check/` (`removal_check.json`, the job output and
  `video/episode.mp4`, copied to the Mac).

  | Stroke | World | Swing (rad) | Removed (kg) | Force before (N) | Weight error | Force after (N) | Bed move before, p99.9 (mm) | Bed move after, p99.9 (mm) |
  |---|---|---|---|---|---|---|---|---|
  | 1 | 0 | 0.0 | 6.03 | 59.15 | 0.03 % | 0 | 0.64 | 0.48 |
  | 1 | 1 | 0.2 | 6.01 | 59.02 | 0.06 % | 0 | 0.42 | 0.23 |
  | 2 | 0 | 0.4 | 6.56 | 64.45 | 0.16 % | 0 | 0.46 | 0.24 |
  | 2 | 1 | 0.6 | 6.46 | 63.38 | 0.07 % | 0 | 0.63 | 0.30 |

  Every stroke was feasible and passed the physics checks. Estimated pump energy was 2,397 to 2,450 J
  per cycle (a quasi-static estimate, not measured consumption). One 8.5 s cycle of two worlds took
  68 s of wall time. Single particles still moved up to 0.10 m in the 0.5 s after removal, against up
  to 0.42 m before. Where those particles are was not checked.
- Not done: the GPU test in `tests/test_earth_hole_removal.py` (the job runs the same check at full
  resolution instead), and saving and restoring the flag arrays in `branching.py` for the planners. No
  review round yet.
- Found on the way: `Episode.settle` after a cycle replays the first second of that cycle's approach,
  so the first study's final settle did not hold the machine at the park pose. In an air run the
  bucket's lowest corner stayed at 0.53 m, above the 0.26 m bed. The code is unchanged. Details are in
  the draft specification's concerns.

### Review of the cycle without dumping, 2026-12-13

- A fresh Claude reviewer read the removal code of commit `59bb67a` and found no blockers. It checked the
  flag mechanism against the Newton 1.8.0 source and with a CPU probe: with only `model.particle_flags`
  cleared, removed particles fell 0.20 m, so the solver reads its own two copies, as the code assumes.
- The GPU test `test_removal_check_gpu_run_passes_at_8_particles_per_cell` had never run. It passed on
  Narval (job 12291291, one A100, 1 passed in 108 s).
- Carried into later batches of `TASKS/newton_earth_hole_v2.md`: `Episode.remove_particles` counts a
  particle twice if it is passed twice, the bed check has no absolute cap, and `branching.py` does not
  carry the particle flags.

### Cylinder-fit rule on synthetic soil, 2026-12-13

Reviews: three rounds by fresh Claude reviewers. Round 1 found the cell-fraction error and the
grid-aligned check described below. Round 2 found that loose soil over a deep floor was dropped as
airborne. Round 3 found no blockers. Its two suggestions were handled with the bevelled lip pilot:
rim soil now includes the particles that the airborne test dropped (0.01 to 0.21 kg on the first
study's states), and the unused `cylinder_weights` field is removed.


`metrics.cylinder_fill` measures the soil left in a cylinder from the settled initial surface,
using the larger of supported-surface and particle volumes on the 20 mm grid. The particle
reading counts every particle not marked removed, including sparse loose soil above a deep
floor. The surface reading is bounded by the cylinder's bottom and original surface. Particle
cubes are clipped to the same vertical interval before their volumes are spread over columns,
capped at the cylinder depth. Rim mass now counts every unremoved particle from inside the
cylinder ending in the metric grid outside its footprint, without an airborne filter.
Partial edge columns keep their fractional footprint area. Only a fill share above 2 % fails.
Extra lowered volume, soil from the cylinder left on the rim, and removed mass are reported
without limits. Extra lowered volume uses the same vertical intersection to exclude digging
inside the cylinder. `metrics.cylinder_score` adds estimated energy divided by a 5,000 J reference
to the fill share times a provisional weight of 1. The energy is a quasi-static estimate,
not measured consumption. Energy per kg removed is computed where energy is known, in the
batch that runs episodes. `configs/earth_hole_v2/target.json` defines a cylinder 0.3 m across
and 0.10 m deep, so wider and deeper digging can pass without a disposal limit.

The review reproduced a vertical overlap error in the original cell weighting. With 13.33 mm
particles and a flat floor flush below the cylinder, an empty 0.10 m hole read 3.9603 % filled;
it now reads zero to floating-point precision. An undug bed with its surface at 0.25456 m read
96.0397 % and now reads 100 %. A floor 6.66665 mm above the bottom of a 0.10 m cylinder read
8.8889 % and now reads the hand value, 6.66665 %. The old clearance recipe also failed at the
pilot's exact particle spacing: at 0.118 m depth it read 3.6755 % for zero true fill. After the
vertical repair it reads 0.4153 %. These false failures came from mixing soil and cylinder
fractions within a vertical cell, including when the cut had clearance.

The CPU command `validate --check cylinder` passed all ten checks and regenerated
`results/earth_hole_v2/cylinder_check/cylinder_check.json`. It uses the pilot's 0.0133333 m
particle spacing, 10 % jitter and seed 2. Rounding the synthetic bed to 20 particle layers
puts its nominal top at 0.266666 m; the measured surface is 0.266306 to 0.266321 m across the
centres, away from a metric cell boundary. For each base depth, five diagonal centre shifts
and five additional depths span 0 to 20 mm in 5 mm steps. The 0.25 m base has only four depth
offsets because the five cases at 0.27 m would extend below the bed floor. There are 120 valid
offset combinations and five recorded skips.

The table gives measured fill in percent for geometrically empty cylinders. The clear recipe
deletes centres within one particle spacing beyond the radius and half a spacing below the
bottom. The two wall cases remove every cube touching the stated radius or clearance and
clear the bottom by 40 mm, or to the bed floor. Their remaining fill readings show the round
edge error. Wall clearance is measured from the cube extent, not its centre.

| Base depth (m) | Tested depth range (m) | Clear recipe (%) | Wall at radius (%) | Wall with 6.67 mm clearance (%) |
| --- | --- | --- | --- | --- |
| 0.05 | 0.050 to 0.070 | 0.223 to 0.469 | 0.780 to 1.440 | 0.099 to 0.256 |
| 0.10 | 0.100 to 0.120 | 0.224 to 0.458 | 0.772 to 1.452 | 0.093 to 0.247 |
| 0.15 | 0.150 to 0.170 | 0.233 to 0.445 | 0.747 to 1.455 | 0.089 to 0.243 |
| 0.20 | 0.200 to 0.220 | 0.230 to 0.443 | 0.750 to 1.457 | 0.088 to 0.239 |
| 0.25 | 0.250 to 0.265 | 0.226 to 0.443 | 0.751 to 1.451 | 0.083 to 0.237 |

All empty cases pass the 2 % rule. The worst wall reading uses about 73 % of that allowance.
For an empty cylinder the round-edge error is one-sided: it only raises the reading. On 70 cylinders
cut from the first study's settled states it was negative in 4, by at most 0.14 points. For a vertical wall at the
radius it adds 0.75 to 1.46 percentage points in this sweep, so a hole with a true fill of
1.5 to 1.9 % can fail the 2 % rule. The table is unchanged by the loose-soil repair below.
Cuts by centre without bottom clearance remain separate diagnostics: they can leave real
soil in the cylinder, so their readings are not a measurement floor. This synthetic sweep
does not establish the floor for every simulated terrain or particle arrangement.

A wider, deeper cone read 0 % filled and 0.026192 m3 of extra lowered volume. The short-hole
cut read 20.6366 % against a hand value of 20.3605 %, calculated from the retained lattice
layer's top. Its test uses 0.005 absolute fill tolerance, or 0.5 percentage points, instead
of the old 0.04. Sparse soil returned within 40 mm above the bottom read 11.8770 % filled.
The added loose-soil scene cuts 90 mm below the bottom and keeps a random 25 % of a slab's
particles away from the round edge. It reads 5.7217 % against a clipped-cube hand value of
5.3241 %, within the same 0.5 percentage point tolerance.
Moving 20 known particles to the rim measured 0.0758513 kg of rim soil. Parking an excluded
particle 10 m higher changed no metric. The cylinder and existing target tests passed
together: 31 passed. No simulation ran. The first study's metric and simulation paths are
unchanged. The new bed, bucket lip, planner integration, differentiable score and numerical
pilot are not done here.

Review round 2 reproduced loose soil disappearing when its supported floor was more than
60 mm below the particles. With 25 % of a slab retained at random and the cut 90 mm below
the cylinder bottom, the reading was 4.3097 % against a grid-free cube sum of 9.1920 %.
Counting every particle not marked removed raises it to 9.5747 %. A separate test keeps
the same loose particles while lowering the cut from 6.7 to 60 and 90 mm below the bottom;
the reading stays at 9.5747 %. Tests also reject removing either the particle top clip or
the surface depth clip: soil above the original surface, beside and overhanging the cylinder,
must not change its fill. The unused third occupancy calculation and its returned
`resting_ratio` field were removed.

On seven saved settled states from the first study, read without modification, the original
reading was below the cube sum by 0.1919 to 12.4366 percentage points across 70 cylinders
and gave six false passes. After the repair, code minus cube sum ranges from -0.4601 to
+0.3245 points, with no false passes against that reference. For a 0.3 m diameter and
0.05 m depth, `pilot/heuristic_second` changes from 10.5116 to 20.5087 % against 20.5711 %;
`pilot/heuristic_fourth` changes from 4.8081 to 8.7582 % against 8.5366 %;
`mpc/pilot_42/cem_mpc` changes from 10.0419 to 11.7920 % against 11.4676 %.

### Bevelled lip and matched single strokes, 2026-12-13

**GPU result, 2026-12-14 (Narval job 12335535, one A100, 15 min 54 s, exit 0).**
Commit `08b53ec`. All 24 strokes are feasible with valid physics, on 243,000
particles with the captured graph. Outputs are in
`results/earth_hole_v2/lip_pilot/`. Energy is a quasi-static estimate, not
measured consumption. Means over the eight strokes of each lip:

| Lip | Bucket load (kg) | Rim soil (kg) | Rim share of displaced soil | Estimated energy (J) | Energy per kg loaded (J/kg) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blunt | 4.885 | 6.331 | 0.574 | 2332.9 | 477.6 |
| Chamfer | 4.628 | 5.931 | 0.568 | 2318.3 | 501.0 |
| Wedge | 7.798 | 7.115 | 0.486 | 2456.6 | 315.0 |

Chamfer against blunt: rim soil falls by 6.3 % (30 % or more is required) and
bucket load falls by 5.3 % (under 10 % is required). The rim check fails, so
`adopt_bevel` is false and the blunt lip stays. The chamfer's crossing check
reads 0.0074 kg, equal to the blunt control, so its excess is zero. Its
tip-pass mass is 0.111 kg against 0.159 kg for the blunt control. The weak
coverage of the chamfer's crossing check does not matter for this decision,
because the rim check fails on its own.

Wedge against blunt: bucket load rises by 59.6 % and rim soil rises by 12.4 %.
The wedge digs about 25 mm deeper and 50 mm further, so this is a bigger cut,
not a cleaner one. It fails the rim rule. Its gated crossing mass is zero and
its tip-pass mass is 0.030 kg (0.3 % of peak cavity mass). The code never
adopts the wedge. The user decides.

The optional `excavator.lip_bevel` now accepts a zero extension. It moves the
same front-face vertices of the MPM collider as the 50 mm wedge. With zero
extension only the four top vertices move, leaving a 5 mm front edge inside
the blunt outline. `machine.bucket_corners` keeps the blunt clearance envelope
exactly for this chamfer. With the key absent the original mesh and outline
are unchanged. The rigid boxes, mass, controller and reference paths stay the
same for all three lips.

All meshes have 52 vertices, 100 triangles and 150 edges. Every edge is shared
by two oppositely directed triangle edges and every triangle has nonzero area.
The blunt volume is 0.0062775 m3. The chamfer volume is 0.0062400 m3, a change
of -0.0000375 m3. The extended wedge volume is 0.0064650 m3, a change of
+0.0001875 m3. Both changes match the analytic trapezoid volume. The chamfer
outline array equals the blunt array exactly. The chamfer is smaller than the
40 mm grid and may show no effect.

`lip_pilot` runs blunt, chamfer and wedge in that order, with the same seed and
references. The eight worlds cover swings 0.0 and 0.3 rad at lip depths 75,
30, 45 and 60 mm. World 0 is the 75 mm stroke at zero swing so the snapshot
gate covers a deep stroke. The rim cylinder is now 0.20 m deep, because the
old 0.10 m window missed soil lifted from below it. At the nominal 0.2546 m
surface its bottom is 0.0546 m, above the metric grid floor and below every
reference outline. Tests cover every stroke and lip. The existing cylinder
floor assertion remains. This repair does not change `metrics.cylinder_fill`.
Each lip saves all worlds' settled beds once in `settled_bed.npz` so another
window can be measured later. Worlds do not settle to identical beds. Each
completed lip also writes its rows immediately to `lip_pilot_<lip>.json`. The
JSON field `rim_window_fill_fraction` and the printed table identify fill as
that of the 0.20 m rim window, not the study's 0.10 m pass cylinder.

Replay previously asserted because its inherited 0.02 m overdepth put the
allowed bottom at 0.0346 m, below the inherited 0.05 m clearance. The pilot now
sets overdepth to 0 and floor clearance to 0.02 m. Only `target.make_target`
reads these keys, so the pilot physics and rim metrics are unchanged. Replay
draws the 0.20 m bottom, inherited allowed top and inherited spoil outlines,
alongside rigid boxes, saved particles and lip paths. It does not draw the
bevelled collider or the study's pass cylinder.

The table below comes from reference paths at that nominal surface, without
simulation. Both swing angles give the same values. End radius is the lowest
outline point projected into the stroke's arm plane at the cut deadline.
Each pilot row also records these quantities using its own settled surface.

| Lip depth (mm) | Blunt reach (mm) | Chamfer reach (mm) | Wedge reach (mm) | Blunt/chamfer end radius (m) | Wedge end radius (m) |
| --- | --- | --- | --- | --- | --- |
| 30 | 60.18 | 60.18 | 85.11 | 0.79901 | 0.74910 |
| 45 | 75.92 | 75.92 | 101.17 | 0.79901 | 0.74910 |
| 60 | 91.05 | 91.05 | 116.67 | 0.79901 | 0.74910 |
| 75 | 105.68 | 105.68 | 131.52 | 0.79901 | 0.74910 |

The wedge makes a bigger cut, about 25 mm deeper and 50 mm longer in these
references. Its adoption is left to the user. `wedge_meets_ratios` reports the
two mass ratios, and the crossing gate and feasibility checks are separate.
`wedge_needs_user_decision` is always true. `adopt_bevel` now means the chamfer
only. It requires at least 30 % less mean rim soil and less than 10 % mean
bucket-load loss against blunt, every blunt and chamfer stroke feasible and
valid, and the sampled solid-crossing gate. `adopted_lip` is `chamfer` or `blunt`.
CPU and partial tables cannot adopt the chamfer. A full, feasible, valid GPU
table for all three lips exits 0 regardless of the adoption decisions.
Rim / (rim + bucket load) is reported per stroke and averaged per lip.

For both bevel variants, the saved world-0 snapshots give mass inside the
solid, deepest particle-centre penetration in mm, gated crossing mass and
tip-pass mass. The tested region is the solid from the tip to x = 0 in lip
coordinates, between the underside and sloped top across the full plate width.
For the chamfer it is the plate's remaining front region. Depth uses the
nearest sloped top, underside, tip or side face. The x = 0 plane is only a
sampling boundary, not a free face.

A side change is sampled above the sloped top and then below the underside,
or the reverse, with only in-solid samples between. It is gated if both side
samples are at least 6.25 mm behind the tip face and at least 6.25 mm inside
both side faces. The side condition is `|y| <= width/2 + thick - 0.00625`.
It also gates if an intervening sample is more than 6.25 mm inside the solid.
One quarter-wall reference sets all three margins. Other side changes are
tip passes. Each category counts unique particles; separate events can put a
particle in both categories. State continues across the dig and rests.
Removed particles are excluded. A 65 ms sample can miss a fast crossing.
Snapshot positions are quantized to 0.1 mm. This does not qualify continuous
passage or other worlds.

The chamfer gate covers only the rear 6.25 mm of the 12.5 mm chamfer. A leak
through the front half reads zero gated mass and counts as a tip pass.
Synthetic chamfer leaks read 0 to 49 % of their true mass on the gate, and
1.3 to 40 % with a realistic exit under the plate. The low readings occur at
a 20 mm/s drift along the plate, and the measured median drift of soil there
is 14 to 18 mm/s. A passing gate therefore gives no upper bound on a chamfer
leak. Leaks that read 8 to 40 % are bounded at roughly 2.5 to 13 % of peak
cavity mass. The tip-pass comparison below has no limit and is not a complete
count either: 10 to 31 % of synthetic chamfer leaks are neither gated nor tip
passes. The wedge gate reads 79 to 84 % of a synthetic leak. On 2026-12-14
the user accepted chamfer adoption on the rear-half check. That was before the
range above was corrected (an earlier note said 8 to 48 %), so `adopt_bevel`
needs the user's confirmation: `chamfer_adoption_needs_user_confirmation` is
true in `lip_pilot.json`. The gate rule and adoption criteria stay unchanged.

The final chamfer check subtracts the blunt run's gated mass in the chamfer
region from the chamfer's gated mass. That excess must be at most 1 % of the
chamfer run's world-0 peak cavity mass over the dig and rests. A negative
excess passes. A missing mass fails. The control comes from the same pilot,
under `runs.blunt.bevel_region_controls.chamfer`. The wedge gate uses its
absolute mass and its own peak cavity mass. Its region is open space on the
blunt bucket, so the blunt wedge reading is not a baseline.
`wedge_needs_user_decision` stays true.

`comparisons.<lip>.solid_crossing` records the absolute mass and fraction,
peak cavity mass and 1 % limit. The chamfer entry also records the blunt
control's mass and fraction, the excess mass, and the excess divided by the
chamfer peak. The control fraction uses the blunt peak, which is also saved.
The per-lip JSON files are written as each run returns. Their solid summaries
and blunt controls contain absolute readings, tip passes and sample series,
without pass flags or limits. The excess check belongs to `lip_pilot.json`.

`limits.chamfer_gate_covered_length_m` is 0.00625 and `limits.chamfer_length_m`
is 0.0125. `limits.chamfer_gate_coverage_note` and the top-level
`chamfer_crossing_coverage_note` state the coverage and dated user decision.
Each per-lip solid summary's `note` states the chamfer and wedge coverage.

`comparisons.chamfer.solid_crossing` also reports `tip_pass_mass_kg`,
`blunt_control_tip_pass_mass_kg` and `tip_pass_excess_mass_kg`. The control is
the blunt run's tip-pass mass in the chamfer region. The excess is the
chamfer reading minus that control. Their fractions are
`tip_pass_fraction_of_peak_cavity_mass`,
`blunt_control_tip_pass_fraction_of_peak_cavity_mass` and
`tip_pass_excess_fraction_of_peak_cavity_mass`. All three use the chamfer
run's peak cavity mass. The wedge entry reports only its own `tip_pass_mass_kg`
and `tip_pass_fraction_of_peak_cavity_mass`, using its own peak cavity mass.
Missing readings give null. Both entries carry `tip_pass_note`: these readings
have no limit or pass flag and do not affect adoption.

The rule was fixed before any GPU run of this lip pilot. The old 2.5 mm
interior threshold and tip-only endpoint margin read 0.294 to 1.130 % on the
qualified blunt lip itself at the pilot resolution: 243,000 particles at
13.33 mm spacing. The chamfer region is inside that solid. Soil sliding down
past the front edge during curl reached 2.5 to 6.9 mm inside the outline;
some endpoints also lay within 6.25 mm of a side face. The coarse CPU runs
had centres only 1.1 to 2.2 mm deep and did not reveal this problem.

The table applies both rules to the first 8.5 s of cycle 1 in eight saved
first-study records. Peak cavity mass uses that same interval. The saved
records were read without changes. Counts match the reviewer's independent
`real_variants.py`, including its side margin. No new blunt reading exceeds
0.5 %. The maximum is 0.452 %.

| Record under `results/earth_hole/` | Peak cavity (kg) | Old particles | Old mass (kg) | Old / peak (%) | New particles | New mass (kg) | New / peak (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pilot/heuristic_fourth | 5.97940 | 12 | 0.044373 | 0.742 | 0 | 0.000000 | 0.000 |
| pilot/heuristic_offaxis | 6.19757 | 18 | 0.066560 | 1.074 | 2 | 0.007396 | 0.119 |
| study/round_medium/scene_7/heuristic_episode_recorded | 5.87586 | 15 | 0.055467 | 0.944 | 3 | 0.011093 | 0.189 |
| study/round_medium/scene_7/cem_mpc_recorded | 3.88271 | 6 | 0.022187 | 0.571 | 0 | 0.000000 | 0.000 |
| study/round_medium/scene_7/surrogate_mpc_recorded | 3.25407 | 8 | 0.029582 | 0.909 | 0 | 0.000000 | 0.000 |
| mpc/pilot_42/heuristic_episode_recorded | 5.96091 | 15 | 0.055467 | 0.931 | 1 | 0.003698 | 0.062 |
| mpc/pilot_42/cem_mpc_recorded | 3.76807 | 3 | 0.011093 | 0.294 | 0 | 0.000000 | 0.000 |
| mpc/pilot_42/surrogate_mpc_recorded | 3.27256 | 10 | 0.036978 | 1.130 | 4 | 0.014791 | 0.452 |

The existing wall-passage and floor-exit monitors still run in every world.
The pilot reports box-slab penetration but does not enforce the 6.25 mm depth
gate, measure continuous bevel crossing or repeat the full contact
qualification matrices. For chamfer rows, `maximum_wall_slab_depth_m` still
counts the cut-away triangle as wall. Its roughly 8 mm reading is not
penetration of the chamfer solid. Rest momentum is reported but excluded
from rest validity as in `removal.py`. The job script records a failing CPU
test status and still runs the GPU pilot. Its final exit status stays nonzero
after a test failure. It runs all three lips and gives each
of the three videos 15 minutes, leaving 45 minutes of its 1 h 30 allocation
for tests and simulation. GPU timing and videos have not been checked.

Validation on this Mac used the delegated Python 3.12 environment, not the
repository environment. The final lip tests gave 24 passed and 1 CUDA skip. The
requested five files gave 58 passed, 3 CUDA skips and the known robot energy
sum failure. Its difference is 2.50349785e-7 J at relative tolerance 1e-9,
the same failure already reproduced at `f9baf32`. The earlier repair also ran
contact and target tests with 15 passed and 2 GPU tests deselected. Shell syntax validation passed.
The job script passed a local stub check: test exit 7 still ran the pilot and
all three replay commands, then returned 7. With `lip_bevel` absent, the
first study's air and pilot configs match HEAD exactly for two-world collider
meshes, bucket outlines, reference arrays and floor-exit diagnostics.
No packages were installed and no remote machine was contacted. No GPU
pilot or video has been made; those remain for Claude after review.

The changed pilot completed one CPU code-path run with `python -O`, device
`cpu`, 40 mm particles, two worlds and 10 MPM iterations. Both strokes are
75 mm deep, at swings 0.0 and 0.3 rad. Output is under the delegated scratch
folder `codex/b2_fix3/cpu_dry_run/`; the log and `verify_fresh.py` are alongside
it. All six rows match the prior `codex/b2_fix2/cpu_dry_run/` for load, rim mass,
fill, energy and reference geometry. These are code-path measurements only,
not GPU experiment results. Energy is a quasi-static estimate, not measured
consumption.

| Lip | World | Swing (rad) | Load (kg) | Rim soil (kg) | Rim share (%) | 0.20 m rim-window fill (%) | Estimated energy (J) | Feasible | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| blunt | 0 | 0.0 | 6.9888 | 4.9920 | 41.667 | 72.427 | 2509.75 | yes | yes |
| blunt | 1 | 0.3 | 7.2107 | 5.4357 | 42.982 | 73.670 | 2546.55 | yes | no |
| chamfer | 0 | 0.0 | 9.3184 | 1.9968 | 17.647 | 75.849 | 2485.52 | yes | yes |
| chamfer | 1 | 0.3 | 7.4325 | 3.6608 | 33.000 | 75.986 | 2528.12 | yes | yes |
| wedge | 0 | 0.0 | 15.6416 | 1.7749 | 10.191 | 69.803 | 2656.70 | yes | yes |
| wedge | 1 | 0.3 | 16.3072 | 1.8859 | 10.366 | 67.619 | 2707.51 | yes | yes |

Mean rim shares are 42.325 % for blunt, 25.324 % for chamfer and 10.278 % for
wedge. The coarse blunt world 1 flags 0.11093 kg with `soil_below_floor` during
the dig and rests. That failure is retained; no limit was changed. All six
strokes are feasible, and the other five are valid under the existing rules.
Empty-bucket rest momentum residuals remain excluded from rest validity.

Recomputing the saved CPU cycles with this rule gives the table below. No
soil simulation was repeated for this table. The 40 mm files are in
`codex/b2_fix2/cpu_dry_run/`. The 20 mm files are in `review_b2_r2/fine02/`,
the source referenced by `b2_fix2/verify_crossings.py`. Blunt controls use the
corresponding blunt run. The wedge excess is not applicable because that
region is open space on blunt.

| Spacing (mm) | Lip | Peak cavity (kg) | Gated mass (kg) | Blunt region control (kg) | Excess (kg) | Tested / peak (%) | Crossing gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 40 | chamfer | 7.654398 | 0.000000 | 0.000000 | 0.000000 | 0.000 | pass |
| 40 | wedge | 11.758931 | 0.000000 | 7.543467 | not applicable | 0.000 | pass |
| 20 | chamfer | 6.899243 | 0.000000 | 0.000000 | 0.000000 | 0.000 | pass |
| 20 | wedge | 9.420886 | 0.000000 | 3.699200 | not applicable | 0.000 | pass |

All four bevel runs pass their crossing gates. These snapshot figures do not
qualify continuous passage through the thin solid.

The coarse particle mass is 0.11093 kg. The CPU run cannot adopt the chamfer,
and the wedge remains a user decision. The command exits 1 for the CPU device,
incomplete tables and the invalid blunt stroke.

Recomputing the new saved arrays reproduces every world's rim soil, load,
fill, reference reach and end radius. It also reproduces both bevel solid
summaries and both blunt controls under the new definition. Both bevels and
the blunt chamfer control read zero gated mass. The blunt wedge control reads
7.543467 kg and has no gate. The final JSON records zero chamfer excess and
both crossing gates pass. The overall CPU pilot still exits 1 as expected.
The all-world settled beds and reference arrays match across lips.
All twelve new cycle files have source hashes matching the final code, and
all twelve pass `recording.target_overlays` with asserts on. The three per-lip
JSON files match their entries in the final report. The per-lip files contain
absolute readings only. The excess fields are in the final report.
`b2_fix3/verification.json` and `fresh_cycles.json` record these checks.
`records_old.json`, `records_new.json` and `reviewer_variants.log` record the
eight first-study comparisons. `saved_cycles.json` records the earlier CPU
cycles under the new rule.
`imageio_ffmpeg` is unavailable, so no MP4 was rendered. The arrays used in
later comparisons are copied or reduced before the CPU solver can reuse their
live buffers.

### Batch 4: fixed deeper bed and benchmark, 2026-12-13

The GPU job passed on Narval on 2026-12-14 (job 12317451, one A100, 1 h 32 min,
exit code 0). Results are in `results/earth_hole_v2/bed/`. The text below this
block was written before the job and its CPU numbers are code-path tests.

GPU results:

- CPU tests on Narval: 69 passed.
- Settled bed: 547,200 particles, captured graph used, every check passed.
  Static momentum residual 4.0e-8 against a limit of 0.01.
- Benchmark, three repeats per count, one full `dig_step` (10.5 simulated
  seconds). All rows feasible with valid physics.

  | Worlds | Seconds per cycle per world | Stepping seconds | GPU memory (GB) |
  | ---: | ---: | ---: | ---: |
  | 1 | 77.3 | 77.1 | 1.33 |
  | 2 | 55.9 | 111.6 | 2.09 |
  | 3 | 47.1 | 140.8 | 3.03 |
  | 4 | 42.5 | 169.4 | 4.00 |
  | 6 | 47.0 | 281.3 | 5.89 |
  | 8 | 44.3 | 353.4 | 7.79 |

  The rule (smallest count within 5 % of the best) picks 4 worlds. The measured
  42.5 to 47 s per cycle per world replaces the spec's 50 s estimate. One world
  alone costs 77 s per cycle.
- Floor check, deepest cut (lip 0.29 m below the original surface, from a pit
  0.20 m deep). Both strokes feasible with valid physics. The ground under the
  stroke differed by 2.6 mm at most, against the 5 mm limit.

  | Quantity | Floor at -0.24 m | Floor at -0.36 m | Change |
  | --- | ---: | ---: | ---: |
  | Estimated energy (J) | 3080.9 | 3037.4 | -1.4 % |
  | Peak boom torque (Nm) | 695.1 | 617.1 | -11.2 % |
  | Peak stick torque (Nm) | 737.1 | 689.4 | -6.5 % |
  | Peak bucket torque (Nm) | 246.0 | 236.3 | -3.9 % |
  | Peak swing torque (Nm) | 17.3 | 10.0 | -7.3 Nm |
  | Largest tracking error (mm), limit 50 | 39.2 | 36.6 | |
  | Lowest bucket corner above the floor (m) | 0.179 | 0.299 | |

  The floor matters more here than in the first study, which saw 0.2 % in
  energy and at most 5 % in peak torque. At the deepest cut the 0.5 m bed
  raises peak boom torque by about 11 %. Energy, the study's measure, moves by
  1.4 %. Peak torques stay far below their limits (boom 2,400 Nm). Two caveats
  from the review: the lowered bed settles 1.4 mm more, so its cut is about
  1.5 % shallower, and seeds moved peak stick torque by up to 2.6 % in the
  first study. The bed depth is the user's decision. Work continues on the
  0.5 m bed.

The new scene uses the blunt bucket until the separate lip decision.

`configs/earth_hole_v2/scene.json` extends the first study's pilot. Its box is
x = [-0.5, 1.1], y = [-0.8, 0.8], z = [-0.24, 0.26] m. The existing jittered
lattice rounds each axis: 120 x 120 x 38 = **547,200 particles per world**,
2,048 kg total. Actual lattice spacings are 13.333333, 13.333333 and
13.157895 mm; the requested spacing remains 13.3333 mm. The 20 mm metric
image is 80 x 80. Wall height is 0.5 m and metric height is 1.04 m, keeping
their tops at 0.26 and 0.8 m. Sparse-cell capacity is 65,536 per world so the
larger bed and its 0.62 m floor-check variant have room for the grid support.
This changes allocation capacity, not grid spacing, steps or solver iterations.

Floor and old-bound assumptions inspected:

- `scene.make_machine` had a rigid ground plane at zero even when the MPM
  floor slab was lower. Its plane now follows `site.floor_z_m`. The zero-floor
  first-study model is unchanged; the second study's bucket can reach below zero.
- `scene.site_walls` and `scene.soil_points` already use the site floor and
  bounds. No changes to these functions or the lip collider code were needed.
- `Episode.record` already converts the site floor to `monitor_floor`'s
  origin-relative threshold: z < floor - half an MPM cell. `soil_checks`
  uses these events, not z < 0. Tests exercise particles on both sides of -0.26 m.
- `metrics.make_grid`, `supported_surface`, `cylinder_fill`, `synthetic.lattice`
  and `motion.build` already use the configured floor/bounds. No edits. The
  metric height is measured from the floor, hence the new config's 1.04 m.
- `target.make_target` already checks the configured floor clearance and
  bounds. Its inherited spoil zone at y = 0.85 m would leave this bed. The
  new scene has no spoil/envelope; the new paths use the cylinder metric.
- `dig.cycle_without_dump` previously built unused dump phases and therefore
  required that old spoil zone. `dig.cycle` can now stop after curl; the full
  cycle still defaults to its original phases, with identical reference values.
- `recording.target_overlays` previously required the legacy spoil/envelope.
  For a cylinder-only config it now draws the cylinder bottom and top at the
  measured surface. Legacy overlays are unchanged.
- The zero-floor material fixtures in `soils.py`, the preserved 3R contact
  diagnostic and its translated `deepened` fixture, and the first study's fixed
  `numerics.deep_bed` case are separate experiments. None supplies the new bed;
  they were left alone.

`removal.dig_step(episode, references, removed)` runs the supplied no-dump
reference, holds 1 s, removes every active particle above its world's original
settled surface plus 0.15 m, then holds another 1 s. It updates the cumulative
mask and returns copied records, per-world motion/physics summaries and newly
removed kg. Energy includes both holds and is a quasi-static estimate, not
measured consumption. Copying the records prevents subsequent CPU steps from
overwriting them. `Episode.remove_particles` intersects a copied mask with
the active flags, so repeating a removal neither recounts nor moves the soil.

`check_removal` uses this same function with explicit 0.5 s spill, drift and
post-removal holds. `REST_S`, `rest`'s default, the yaw sequence, reference
surface, actions and published force/displacement windows remain unchanged.
Its bed-motion check now also caps the 99.9th percentile at 1 mm absolutely,
beside the existing drift + 1 mm limit. The earlier GPU readings (0.23–0.48 mm)
meet that cap, but the refactored check has not been rerun on a GPU. Raw rest
momentum readings now subtract cumulative removed mass; their zero-arm-impulse
denominator remains excluded from rest validity, as before.

`benchmark.py` accepts a config through the existing CLI and uses
`benchmark.dig_step=true` to time an 8.5 s stroke plus two 1 s holds and removal.
It reports synchronized stepping, total dig-step wall time including copies,
removal and metrics, and Warp GPU memory pool high-water bytes for every count.
Setup, initial settling and reference/surface preparation are excluded. Each
case and the running table are saved before the next process starts. Failed
cases are recorded and cause a nonzero final exit. The chosen count is the
smallest within 5% of the best median total seconds per cycle per world, only
after all requested CUDA-graph cases complete with every world feasible and valid physics. CPU runs cannot select a GPU
world count. Without a config the first study still times its original 5.5 s
approach/cut from `configs/earth_hole/numerics.json`.

`bed.py` checks the settled bed with the existing floor, wall, finite-state and
speed limits. A static bed has no arm impulse, so its gravity residual uses all
collider impulse and the existing 1% limit; the raw `soil_checks` reading is
retained. Its surface limit is one 20 mm measurement cell from the first
study's nominal 0.26 m top. The floor check lowers only the floor by 0.12 m,
adds soil/wall/grid height below, and repeats exactly the same reference.
It writes each case immediately and reports signed estimated-energy and peak
torque changes for swing, boom, stick and bucket. No new percentage-change
acceptance threshold is invented; infeasible/invalid runs cannot establish
floor independence.

The floor stroke now uses already lowered ground, as an episode does. The old
vertical entry pushed a level plate 0.315 m into uncut soil, against the 5 mm
plate limit. In its CPU code-path test the boom stayed at 2400 Nm for about
30% of the dig and the entry missed by about 0.17 m. The normal template cannot
reach a lip 0.29 m below untouched ground. That is why the vertical entry was
removed, rather than accepted as a floor comparison.

After settling, `bed.floor_case` measures the original surface. The base case
freezes one box at x = [-0.39, 1.10] m, y = [-0.45, 0.45] m, and
z = [surface - 0.20, surface + 0.10] m. Both cases use those exact saved bounds
with `Episode.remove_particles`. Each rests in 1 s holds until active soil's
p99 speed is at most 0.02 m/s, up to 10 s. The pit sides may slump.

The existing supported-surface measurement gives the highest ground across
the bucket width plus wall thickness at radii 0.61 to 1.64 m. The base case
builds `dig.cycle_without_dump` from the maximum of this measured profile,
with end radius 0.81 m, run 0.23 m and requested lip height 0.29 m below the
original surface. The lower case reads the same saved reference. Each checks
plate intrusion against 5 mm before calling `removal.dig_step`. This gate also
runs with `python -O`. The stroke lasts 8.5 s, with two 1 s removal holds.
The pit mask is included in the dig step's cumulative removed-mass ledger.

`floor_preparation.json` saves the shared bounds and base ground profile.
`floor_reference.npz` saves the reference. Each process writes its own
`floor_base.json` or `floor_lowered.json` when done. These include pit mass,
rest speeds, ground profile, intrusion, tracking errors, boom saturation,
energy, all peak torques and reference/actual outline clearances above the floor.
The separate `--check floor` report reads both results without making an
Episode. `floor_check.json` reports energy and torque differences. A valid
comparison needs both strokes feasible with valid physics, quiet prepared
soil, and at most 5 mm maximum pointwise difference between ground profiles.
Captured graphs are also required for GPU qualification.

Newton 1.8.0's `solver_implicit_mpm.py` asks callers to check sparse-grid status
after graph replay (lines 891 and 1863). The status accumulates until reset.
`check_sparse_grid_rebuild_status()` synchronizes and raises on capacity or
topology failures. `benchmark.measure` now calls it after `dig_step`. `bed.py`
also calls it after settling, preparation rests and its dig step. The CPU
probe has a rebuildable sparse grid, current status [0] and accumulated status
[0]. The call reads these buffers and returns None without error. It is not a
no-op on this CPU setup. CUDA replay and overflow detection still need a GPU.

`scripts/narval/bed_benchmark.sbatch` requests one A100, 12 CPUs, 60 GB host RAM,
allocation `def-mmehride_gpu`, and 3 hours. It runs CPU tests, the settled bed,
`--check floor-base`, `--check floor-lowered`, the `--check floor` report, then
three benchmark repeats at 1/2/3/4/6/8 worlds. Floor cases are separate Python
processes, so no process owns two Episodes with captured graphs. A timeout
in the benchmark leaves the completed floor result. Every step runs after a
failure. Any failure leaves a nonzero final exit. Outputs go under
`results/earth_hole_v2/bed/` as each step ends. Commands are in `RUNBOOK.md`.

Cost estimate, not a measured benchmark: 547200/243000 = 2.251852 times the
particles. Scaling 16 wall s per simulated s at eight worlds gives 36.02963
wall s per simulated s, or 47.28889 wall s per 10.5 s cycle per world. The
counts sum to 24, and three repeats give 72 world-cycles. Including each 0.6 s
initial settle: 72 x 11.1 x 36.02963 / 8 = 3599.36 s. Each floor case allows
0.6 + 10 + 10.5 = 21.1 simulated seconds. The lower floor has 676800 particles,
47/38 times the base count. The pair costs (1 + 47/38) x 21.1 x 36.02963 / 8
= 212.56 s. The settled-bed check adds 1.6 x 36.02963 / 8 = 7.21 s. A factor
of 2.5 for lower-count efficiency, host work and setup, plus 1200 s for
compilation/tests, gives 10747.82 s, or 179.13 min. The request stays 3 hours.
Linear memory scaling from 3.6 GB gives 1.01/2.03/3.04/4.05/6.08/8.11 GB at
1/2/3/4/6/8 worlds. These are estimates, not bounds. Actual memory, throughput
and the world choice await Narval.

The initial implementation validation used the supplied scratch `venv312/bin/python` (Newton 1.8.0,
Warp 1.20.0), with `PYTHONPATH=src` plus a scratch-only `sitecustomize.py` that
redirects runtime caches under `scratchpad/codex/b4/`. Bytecode was disabled;
pytest files, logs, matplotlib caches and all dry-run outputs also stay there.
Soil processes use `-O`, 40 mm particles, 10 MPM iterations and one/two CPU
worlds. These runs test code paths, not physical qualification or GPU cost.

The CPU dig removed 40 particles, 4.266666770 kg, only above the original
surface + 0.15 m. Remaining plus removed mass equals 2048.000049591 kg (the
float32 model's initial mass). Repeating the mask removed 0 kg and changed no
positions. Its holds were exactly 1 s each and its full duration 10.5 s.
The coarse surface estimator reads 0.224080672 m for the new bed and
0.237714444 m for the first bed at the same coarse settings: a 13.63 mm
difference, within one 20 mm measurement cell. The configured top is exactly
0.26 m in both. This comparison does not establish full-resolution surface
agreement. An initial test incorrectly compared the coarse reading directly
with the nominal top; that test was corrected to compare the two coarse beds.
The GPU qualification limit was not relaxed.

The final settled-bed CPU command exits 1: no CUDA graph, surface height outside
the 20 mm qualification band, and p99 speed 0.03465 m/s against 0.02 m/s. Its
floor/wall/finite checks pass and its static momentum residual is 1.39e-6
against 0.01. Those failed checks remain in `settled_final/settled.json`.

Compatibility checks: all first-study config files, the removal-check inputs,
SPECS/TASKS and frozen lip files retain their starting hashes. The Batch 2
changes in shared files remain intact; the only extra `scene.py` line moves
the rigid plane, and the only extra CLI line forwards benchmark config/overrides.
Batch 2 text remains an exact prefix of both documentation files. The first
study's air, pilot and removal-check rigid models match HEAD exactly in shape
transforms/types/scales, masses, centres, inertias, joints and joint transforms.
Full/no-dump phase definitions match HEAD too. Rebuilding the saved 15-row
first-study benchmark into scratch produces an identical table. No first-study
result file was written. The new absolute displacement cap also passes all
four saved GPU removal rows (0.48034, 0.23166, 0.24097 and 0.30255 mm).

The repair uses the supplied `venv312/bin/python`, `PYTHONPATH=src`, and a
scratch-only cache redirect. All repair logs, caches, tests and outputs are in
`scratchpad/codex/b4_fix1/`. No remote machine was contacted. No package was
installed. The two floor cases use the job's separate `--check floor-base` and
`--check floor-lowered` commands, with `python -O`, CPU, 40 mm particles and
10 MPM iterations. The saved base reference also rebuilds with assertions on.
These are code-path tests. They do not establish GPU floor independence.

The shell control-flow test runs one all-success case and six cases with a
failure injected at each test/simulation step. Each invokes every later step,
retains its result files, and exits nonzero when a step fails. The recorded
order puts both floor cases and their report before the benchmark.
`job_stub/control_flow.json` retains the seven results.

Repair validation on 2026-12-14: the requested six-file pytest command returns
67 passed, 3 CUDA skips and the known HEAD robot energy-sum failure in 753.46 s.
The difference is 2.50349785e-7 J at relative tolerance 1e-9. A focused run
returns 3 passed, including the additional ground-difference rejection test.
All ten bed tests pass across these runs. The tests pin the shared pit bounds,
particle selection, active flags and mass conservation, the floor reference's
plate intrusion, and world-count selection with an infeasible or invalid row.
`pytest.log` and `pytest_fast_final.log` retain the outputs.

The four untracked lip-pilot files match `scratchpad/b2_snapshot/` byte for byte.
All other frozen sources, first-study configs, TASKS and SPECS retain their
repair-start hashes. Both documentation prefixes, including Batch 2, are
byte-identical. All 1,988 first-study result files retain their hashes, with no
additions or removals. Only bed.py, benchmark.py, the bed job, the bed tests and
the Batch 4 entries of these two documentation files changed in this repair.
No further edits to the already reviewed scene, episode, dig, removal,
recording or CLI code were needed.

CPU code-path measurements. Each case ran in a fresh process through the job's
`--check floor-base` and `--check floor-lowered` commands. The report used
`--check floor`. The CPU overrides were device `cpu`, 40 mm particles and
10 MPM iterations. No stroke or solver setting was substituted.

| Quantity | Floor -0.24 m | Floor -0.36 m |
| --- | ---: | ---: |
| Pit mass removed (kg) | 405.653343 | 371.801611 |
| Ground along stroke, maximum z (m) | 0.031393 | 0.046105 |
| Pit rest (s) | 2 | 2 |
| Final preparation p99 speed (m/s) | 0.014365 | 0.019675 |
| Plate intrusion (mm) | 0.000 | 0.000 |
| Feasible / valid combined physics | True / True | True / True |
| Peak boom torque (Nm) | 553.198 | 573.104 |
| Dig samples at boom torque limit (%) | 0.000 | 0.000 |
| Entry-end tracking error (mm) | 19.578 | 14.751 |
| Cut-end tracking error (mm) | 8.357 | 6.427 |
| Estimated energy (J) | 2918.060 | 2922.026 |
| Lowest reference outline above floor (mm) | 144.284 | 264.284 |
| Lowest actual outline above floor (mm) | 145.921 | 265.511 |

The entry-end sample is the first sample in the cut phase at or inside
radius 1.04 m, where the entry ramp reaches the level run. The cut-end
sample is the 5.5 s phase deadline. Torque-limit share is measured over
the 8.5 s dig. Energy includes both 1 s holds.

The maximum pointwise ground difference is 16.379 mm
against the 5 mm gate. `valid_comparison=false`.
The estimated-energy change is +3.966 J
(+0.136%). Peak torques change as follows:

| Joint | Base (Nm) | Lower floor (Nm) | Change (Nm) | Change (%) |
| --- | ---: | ---: | ---: | ---: |
| Swing | 31.372 | 22.375 | -8.998 | -28.680 |
| Boom | 553.198 | 573.104 | +19.906 | +3.598 |
| Stick | 425.986 | 320.647 | -105.339 | -24.728 |
| Bucket | 153.652 | 134.394 | -19.258 | -12.534 |

CPU command exit codes are base 0, lower 0,
and report 1. Neither case used a CUDA graph. These numbers
do not qualify full-resolution floor independence or GPU cost. The saved
base reference rebuilds with kinematic assertions enabled and 0 mm plate
intrusion. Pit bounds and the saved reference are identical in both cases.

`bash -n scripts/narval/bed_benchmark.sbatch` and `git diff --check` pass.
Captured CUDA graphs, full-resolution ground agreement, physical floor
independence, GPU memory, throughput and the chosen world count remain
unverified. No departure from the pit repair was needed. Nothing was
staged, committed or pushed.

### Batch 5: cylinder heuristic episodes, 2026-12-14

The current rule is recorded under "Three user decisions, 2026-12-14"
at the end of this entry. It supersedes the old 0.12 m load-gate step,
fixed 0.70 L m limit, 0.1 m episode centre and infeasible-cycle stop
described in the historical records below. Recorded GPU results stay
unchanged. The taper still uses 0.12 m as its reference depth.

**GPU result, shallow hole, 2026-12-14 (Narval job 12358923, one A100, 1 h 45 min,
exit 0, commit `47dff34`).** Hole 0.3 m by 0.10 m, blunt lip, one world,
547,200 particles, captured graph. The 121 CPU tests passed on Narval in
3,471 s. Outputs are in `results/earth_hole_v2/heuristic_shallow_12358923/`.
Energy is a quasi-static estimate, not measured consumption.

All 16 cycles are feasible with valid physics. The hole did not pass. The
episode ended on its 16-cycle budget at 5.39 % fill against the 2 % limit.

| Cycle | Fill after (%) | Removed (kg) | Largest tracking error (mm) |
| ---: | ---: | ---: | ---: |
| 1 | 39.82 | 7.39 | 26.2 |
| 2 | 25.37 | 3.91 | 16.7 |
| 3 | 17.19 | 3.68 | 15.7 |
| 4 | 12.40 | 2.72 | 14.2 |
| 5 | 10.03 | 2.17 | 13.7 |
| 6 | 10.72 | 1.97 | 15.0 |
| 7 | 9.84 | 1.80 | 12.5 |
| 8 | 10.47 | 1.90 | 14.8 |
| 9 | 9.57 | 1.93 | 13.4 |
| 10 | 8.66 | 2.14 | 13.8 |
| 11 | 8.19 | 1.78 | 12.5 |
| 12 | 7.01 | 1.65 | 10.9 |
| 13 | 5.04 | 1.19 | 11.7 |
| 14 | 5.23 | 1.54 | 12.9 |
| 15 | 4.59 | 2.10 | 19.2 |
| 16 | 5.39 | 1.70 | 9.5 |

Total removed 39.59 kg, against about 11.3 kg of soil in the cylinder at the
start. Estimated energy 908 J per kg removed. The lowered ground runs 0.246 m
beyond the cylinder and stays 0.30 m clear of the machine-side wall. At least
0.300 m of soil stays under the bucket's path.

Diagnosis of the residual, from the saved particles (analysis only, scripts in
the session scratch folder `diag_shallow/`, not in the repo):

- The 5.39 % is real soil at rest (median speed 0.21 mm/s). A longer rest does
  not change the reading (drift about 1 mL/s with no consistent sign).
- The measurement floor on this terrain is 0.2 to 0.8 %.
- From cycle 7 on, each level cut clears the cylinder to 0.4 to 0.9 %. Then
  200 to 300 mL falls back in during the curl, within about 1.3 s.
- About three quarters of the final content is the heap the lip pushes ahead
  of itself. Every run ends at radius 0.73 to 0.74 m, about 10 mm outside the
  cylinder's near edge (0.75 m). When the bucket curls away, that heap
  collapses 31 to 128 mm toward the axis. The other quarter is soil that stood
  beside the bucket's side walls (the bucket is as wide as the hole). Spill
  from the bucket is under 0.06 % per stroke.
- `cylinder_episode.choose_stroke` scores only cylinder soil under the level
  run, so the run that ends at the near edge wins every time. Runs ending at
  0.55 to 0.70 m built and lost on score.
- Not tested: whether a run that ends further toward the machine keeps the
  heap out. Without the heap the reading would be about 1.35 %, so the margin
  under 2 % is thin (the side slough alone is 0.7 to 1.3 % per stroke).

**GPU result, deep hole, 2026-12-14 (Narval job 12358924, one A100, 3 h 31 min,
exit 1, commit `47dff34`).** Hole 0.4 m by 0.25 m, blunt lip, one world,
547,200 particles, captured graph. The 121 CPU tests passed on Narval in
3,146 s. Outputs are in `results/earth_hole_v2/heuristic_deep_12358924/`. The
exit code 1 is the episode's own: its last cycle was infeasible.

The hole did not pass. Cycles 1 to 59 are feasible with valid physics. Cycle
60, the last of the budget, missed the cut deadline (35.2 mm against 30 mm),
so the stop reason is `cycle_failed`. Fill was 8.34 % after cycle 59 and had
stayed between 8 and 12 % since cycle 41.

| Cycle | Fill after (%) | Removed (kg) | Removed in total (kg) | Largest tracking error (mm) | Error at cut deadline (mm) | Feasible |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 75.20 | 7.22 | 7.2 | 28.3 | 12.8 | yes |
| 5 | 48.71 | 4.88 | 29.7 | 15.5 | 14.3 | yes |
| 10 | 36.00 | 2.02 | 45.1 | 14.8 | 13.9 | yes |
| 20 | 27.23 | 2.05 | 67.1 | 16.6 | 16.4 | yes |
| 30 | 22.14 | 2.83 | 83.6 | 27.9 | 25.4 | yes |
| 41 | 11.98 | 0.54 | 104.3 | 9.1 | 8.5 | yes |
| 50 | 10.34 | 1.41 | 117.6 | 19.2 | 18.6 | yes |
| 55 | 9.08 | 2.12 | 126.0 | 18.9 | 16.9 | yes |
| 56 | 9.03 | 1.62 | 127.7 | 14.0 | 13.3 | yes |
| 57 | 8.62 | 1.44 | 129.1 | 16.0 | 15.6 | yes |
| 58 | 8.47 | 1.93 | 131.0 | 14.5 | 13.8 | yes |
| 59 | 8.34 | 2.26 | 133.3 | 22.2 | 20.9 | yes |
| 60 | 10.46 | 3.78 | 137.1 | 35.6 | 35.2 | no |

Total removed 137.1 kg, against about 50 kg of soil in the cylinder at the
start. Estimated energy 1111 J per kg removed (quasi-static estimate). The
lowered ground runs 0.369 m beyond the cylinder. On the machine side it
runs 0.26 m out and stays 0.14 m clear of the wall. At least
0.178 m of soil stays under the bucket's path. Wall time was about 115 s
per cycle with recording and stroke choice.

Diagnosis from the saved particles of cycles 1 to 55 (analysis only, scripts in
the session scratch folders `diag_deep/` and `feasibility/`, not in the repo):

- The residual is the toe of an unfinished repose cone, not a heap pushed by
  the lip. Dense walls rest at 33 to 34 degrees (lateral and far) and 28 to 30
  degrees (near). The cylinder is clear only when the cone's crest is 0.57 to
  0.67 m from the axis. At cycle 55 it is 0.42 m out on the near side, 0.42 to
  0.44 m laterally and 0.56 m on the far side.
- The supported floor reached the bottom plane around cycle 41. After that the
  episode recycled slough: 21.7 kg removed over cycles 42 to 55 lowered the
  cylinder's content by 0.91 L.
- The lateral walls were never worked. The centre stroke won the score by a
  factor of 5 or more. For yawed strips the bite reference was a ledge cell,
  so their lips sat above the soil.
- In 13 of 15 late strokes the bite reference was one ledge cell, 68 to 172 mm
  above the run's median ground. The lip rode a median 75 mm above that ground.
- Reach is not the limit. A level run at bottom height builds down to end
  radius 0.65 to 0.67 m, and the hole's near edge is at 0.70 m. No hole of the
  approved range is out of reach. Depths of 0.15 m and more are marginal on the
  near side (predicted residual under 1 %).
- The finished pit holds 213 to 287 kg. At the 2.3 kg per stroke of this
  episode, 60 cycles could not be enough.
- A finished cone at 29 degrees meets the machine-side wall for every 0.25 m
  hole at the current centre (swing radius 0.90 m). A centre at 0.95 m is the
  best position for the deepest holes. Open question for the user.

**GPU result, shallow hole with the redesigned stroke choice, 2026-12-14 (Narval
job 12373525, one A100, 20 min, exit 0, commit `c579a98`, CPU tests skipped by
`EARTH_HOLE_SKIP_TESTS=1`).** Outputs are in
`results/earth_hole_v2/heuristic_shallow_12373525/`, with the video.

The hole passed after 7 cycles at 1.74 % fill (limit 2 %). All 7 cycles are
feasible with valid physics. One hole and one seed: the margin under the
limit is 0.26 points.

| Cycle | Fill after (%) | Removed (kg) | End radius (m) | Yaw (rad) | Lip under grade (mm) | Largest tracking error (mm) | Error at cut deadline (mm) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 29.33 | 7.40 | 0.71 | +0.062 | 75 | 28.0 | 14.8 |
| 2 | 9.78 | 6.22 | 0.62 | -0.062 | 75 | 20.8 | 13.9 |
| 3 | 5.69 | 3.93 | 0.61 | +0.062 | 75 | 17.0 | 13.5 |
| 4 | 4.00 | 5.67 | 0.61 | -0.062 | 115 | 26.2 | 19.4 |
| 5 | 3.08 | 4.46 | 0.61 | +0.062 | 117 | 24.6 | 23.5 |
| 6 | 2.46 | 5.76 | 0.61 | -0.062 | 140 | 27.1 | 25.1 |
| 7 | 1.74 | 4.86 | 0.62 | +0.062 | 140 | 27.1 | 25.5 |

Total removed 38.30 kg. Estimated energy 412 J per kg removed, against 908 J
per kg in the first run (quasi-static estimate). The lowered ground runs
0.224 m beyond the cylinder and stays 0.24 m clear of the machine-side
wall. From cycle 2 on every run ends at radius 0.61 to 0.62 m, about 0.13 m
past the hole's near edge, and the strokes alternate between yaw +0.062 and
-0.062 rad. The error at the cut deadline rose from 14.8 to 25.5 mm through
the episode (limit 30 mm). These are the first executed strokes with end
radii under 0.68 m.

#### Redesign after the first two GPU episodes

This change follows the saved shallow and deep particles and the local
`diag_shallow/`, `diag_deep/` and `feasibility/` analyses. The shallow cut
briefly left 0.4 to 0.9% fill. Curl then returned 200 to 300 mL. About 75%
came from the heap ahead of the lip and 25% from beside the side walls.
The heap moved 31 to 128 mm toward the cylinder axis. Ending only 10 mm
outside the near edge did not keep it out.

The deep run left an unfinished repose cone. Dense lateral and far walls
stood at 33 to 34 degrees, near walls at 28 to 30 degrees and loose toes at
27 degrees. The centre strip won the old score by a factor of five or more.
In cycles 41 to 55, 9509 of 9873 rejections were `no_predicted_removal`.
In 13 of those 15 strokes, one outer ledge cell raised the reference 68 to
172 mm above median ground. The median lip stood 75 mm above median ground.
Loads after cycle 10 were usually 0.5 to 3 kg. Fill stayed around 8 to 12%.

All 60 deep cycle ledgers and states are now on this Mac in
`results/earth_hole_v2/heuristic_deep_12358924/`. Cycle 60's ledger gives: end radius
0.72 m, run 0.26 m, lip z 0.008 m, bottom 0.003 m and grade 0.253 m.
Predicted cut was 1.11 L, removal 3.78 kg and cut-deadline error 35.2 mm
against 30 mm. Peak swing, boom, stick and bucket torques were 29, 672, 975
and 226 Nm. Its pre-stroke terrain is available. The lip was 28.93 mm
above the run's median ground. Its load was 1.270564 L m. The earlier
71-stroke fit omitted cycles 56 to 60; the load check below includes them.

`heuristic.cylinder_floor_weights` sweeps the cylinder footprint 0.08 m
toward the swing axis, then dilates it by 0.05 m. The two distances are
module constants. They give 0.13 m of near margin and 0.05 m of lateral and
far margin at the cylinder bottom. The source is the 31 to 128 mm heap
run-in and the 15 to 35 mm dense toe tolerance for a 2% reading. For the
shallow hole the centreline floor runs from swing radius 0.62 to 1.10 m.
For the deep hole it runs from 0.57 to 1.15 m. Slopes outside are left to
slough. They are not scored as work.

Yaw ranking, run construction and `cylinder_episode.choose_stroke` now use
this enlarged floor. Its weight is one in the interior with fractional edge
cells. The score is `dx² sum(w * min(h, max(bottom + h - lip + plate, 0)))`
over the interior strip and level run. Here `h` is the larger supported and
occupied height above bottom, clipped at grade. `cylinder_fill` already
returns both heights on the whole grid before footprint weighting. No
particle regridding or metric changes were needed. Every reported fill and
the pass rule still use the true cylinder.

The bite and taper depth now use the median clipped ground over the run's
interior width. The lip also stays at most 75 mm below the clipped wide-band
90th percentile. Actual heaps remain in the entry and plate profiles. The
10 mm entry clearance, 5 mm plate gate, bottom minus 40 mm floor, search
ceiling and entry/bite retry ladders retain their rules. A narrow heap can
produce a short run that cannot curl near the machine. Such runs also try
0.26 m, extended behind the heap with the same near endpoint. This is the
only additional run fallback. The near-heap test needs it.

The reach analysis found minimum end radii of 0.46 m at grade, 0.57 m at
0.10 m depth and 0.66 m at 0.24 m depth for 0.26 m runs. The entry's
transmission gate sets that limit. Yaw does not change the envelope. A
bottom-level deep run can reach 0.65 to 0.67 m in an ideal pit, and the far
toe can be held at 1.14 m or more. The deep floor's 0.57 m near goal may
therefore remain unreachable at bottom height. No gate was weakened.

The episode stop rules are unchanged. Physical invalidity now reads
"a simulation validity failure, not a soil result". Motion infeasibility
keeps its separate interpretation. No hole is moved or resized.

#### Taper evidence and decision

All 76 local GPU strokes are below, followed by the five earlier CPU probes.
GPU ground is the median over the bucket's interior width and level run in
the state before that stroke, clipped at original grade. Depth is grade
minus that median. Signed bite is median minus lip, so a negative bite
means the lip was above median ground. The cut error comes from
`motion.dig.arrival`, phase `cut`. Peak tracking is
`motion.dig.maximum_tracking_error_m`.

The probe files save the measured median pit floor, not the pre-stroke
particle state or the run's median. Their rows use that floor as a proxy and
show its measured depth. Their nominal pit depths are in the row labels.
The round 2 measurements round to 51.3 mm bite / 31.87 mm cut error at
0.15 m and 28.9 mm / 22.37 mm at 0.20 m. The three later probes are in
`codex/b5_fix2/`. This difference in ground reference limits the fit.

| Source and cycle/pit | Ground depth (mm) | Signed bite (mm) | Cut deadline (mm) | Peak tracking (mm) |
| --- | ---: | ---: | ---: | ---: |
| shallow 1 | 0.00 | +75.00 | 12.88 | 26.24 |
| shallow 2 | 119.88 | -44.88 | 13.41 | 16.71 |
| shallow 3 | 126.18 | -51.18 | 12.75 | 15.71 |
| shallow 4 | 131.23 | -56.23 | 11.56 | 14.20 |
| shallow 5 | 131.75 | -56.75 | 10.54 | 13.70 |
| shallow 6 | 132.11 | -44.10 | 12.87 | 15.01 |
| shallow 7 | 138.58 | -55.02 | 10.41 | 12.53 |
| shallow 8 | 139.33 | -44.23 | 12.79 | 14.84 |
| shallow 9 | 146.58 | -52.47 | 10.63 | 13.42 |
| shallow 10 | 148.08 | -49.90 | 11.18 | 13.83 |
| shallow 11 | 150.49 | -52.78 | 11.02 | 12.48 |
| shallow 12 | 153.97 | -55.51 | 9.72 | 10.92 |
| shallow 13 | 152.56 | -68.65 | 9.21 | 11.69 |
| shallow 14 | 155.43 | -51.60 | 11.50 | 12.89 |
| shallow 15 | 154.12 | -35.01 | 18.42 | 19.23 |
| shallow 16 | 169.23 | -69.68 | 8.62 | 9.47 |
| deep 1 | 0.00 | +75.00 | 12.76 | 28.34 |
| deep 2 | 13.88 | +61.12 | 13.39 | 19.09 |
| deep 3 | 128.47 | -7.51 | 18.26 | 22.20 |
| deep 4 | 95.98 | -20.98 | 14.44 | 18.74 |
| deep 5 | 126.65 | -51.65 | 14.28 | 15.50 |
| deep 6 | 139.02 | -19.46 | 15.34 | 18.41 |
| deep 7 | 127.39 | -52.39 | 12.59 | 15.77 |
| deep 8 | 170.01 | -85.23 | 12.63 | 12.96 |
| deep 9 | 169.13 | -23.04 | 22.30 | 24.12 |
| deep 10 | 186.02 | -92.61 | 13.87 | 14.76 |
| deep 11 | 190.22 | -43.64 | 19.74 | 20.94 |
| deep 12 | 188.86 | -87.39 | 12.74 | 14.41 |
| deep 13 | 181.03 | -78.35 | 5.62 | 6.33 |
| deep 14 | 187.69 | -74.13 | 6.95 | 7.81 |
| deep 15 | 187.32 | -35.62 | 15.23 | 15.79 |
| deep 16 | 189.70 | -37.21 | 16.04 | 17.38 |
| deep 17 | 189.41 | -81.99 | 14.11 | 15.41 |
| deep 18 | 193.14 | -56.86 | 6.70 | 7.62 |
| deep 19 | 192.05 | -29.09 | 26.02 | 26.30 |
| deep 20 | 209.46 | -91.58 | 16.38 | 16.64 |
| deep 21 | 209.60 | -42.23 | 18.97 | 19.22 |
| deep 22 | 211.56 | -104.64 | 9.92 | 14.59 |
| deep 23 | 211.68 | -76.91 | 18.27 | 18.51 |
| deep 24 | 192.38 | -81.59 | 13.90 | 14.32 |
| deep 25 | 204.10 | -82.19 | 4.78 | 5.70 |
| deep 26 | 210.60 | -92.88 | 4.88 | 5.00 |
| deep 27 | 206.28 | -62.86 | 6.74 | 7.55 |
| deep 28 | 208.33 | -45.48 | 17.35 | 17.71 |
| deep 29 | 211.00 | -104.62 | 10.36 | 10.59 |
| deep 30 | 215.21 | -48.10 | 25.40 | 27.94 |
| deep 31 | 226.86 | -77.99 | 12.71 | 15.84 |
| deep 32 | 223.98 | -35.27 | 20.65 | 22.39 |
| deep 33 | 229.09 | -79.83 | 11.81 | 12.72 |
| deep 34 | 228.20 | -24.08 | 19.11 | 21.67 |
| deep 35 | 250.91 | -110.92 | 10.64 | 11.35 |
| deep 36 | 250.76 | -99.32 | 12.32 | 12.96 |
| deep 37 | 249.94 | -65.21 | 17.26 | 17.45 |
| deep 38 | 247.47 | -103.41 | 9.43 | 10.23 |
| deep 39 | 249.22 | -40.27 | 27.53 | 27.73 |
| deep 40 | 258.59 | -80.69 | 9.12 | 10.56 |
| deep 41 | 261.71 | -130.33 | 8.51 | 9.14 |
| deep 42 | 261.48 | -75.13 | 11.40 | 15.85 |
| deep 43 | 259.98 | -55.95 | 22.65 | 27.15 |
| deep 44 | 259.84 | -75.92 | 9.13 | 13.61 |
| deep 45 | 260.87 | -61.65 | 17.78 | 21.46 |
| deep 46 | 256.79 | -69.71 | 6.69 | 7.39 |
| deep 47 | 257.63 | -95.81 | 10.75 | 11.22 |
| deep 48 | 257.58 | -51.53 | 25.10 | 25.63 |
| deep 49 | 260.70 | -113.02 | 9.33 | 10.43 |
| deep 50 | 258.95 | -57.12 | 18.62 | 19.17 |
| deep 51 | 262.27 | -97.61 | 13.95 | 14.17 |
| deep 52 | 259.30 | -38.07 | 21.44 | 24.51 |
| deep 53 | 270.03 | -79.92 | 10.07 | 11.42 |
| deep 54 | 269.03 | -54.95 | 16.32 | 17.60 |
| deep 55 | 272.73 | -85.40 | 16.89 | 18.93 |
| deep 56 | 273.29 | -86.85 | 13.34 | 13.96 |
| deep 57 | 272.51 | -75.68 | 15.57 | 16.05 |
| deep 58 | 270.57 | -77.56 | 13.79 | 14.54 |
| deep 59 | 272.60 | -48.84 | 20.90 | 22.17 |
| deep 60 | 274.08 | -28.93 | 35.21 | 35.63 |
| round2 0.15 | 146.47 | +51.25 | 31.87 | 32.58 |
| round2 0.2 | 196.61 | +28.94 | 22.37 | 23.93 |
| fix2 0.1 | 105.10 | +33.29 | 12.87 | 26.88 |
| fix2 0.15 | 146.47 | +18.95 | 11.77 | 17.76 |
| fix2 0.2 | 196.61 | +14.22 | 10.01 | 15.10 |

There are only eight positive-bite observations, including the five probes.
Of the first 71 GPU strokes, 68 skimmed above median ground. Signed bite
and cut-deadline error have correlation 0.34. Six of those skimming strokes
still had cut errors above 22 mm. Cycle 60 failed while its lip was 28.93 mm
above the median. Median bite does not bound the soil met by the stroke.

The earlier nonnegative fit used those 71 GPU strokes and five CPU probes.
With depth d and positive bite b in metres, its cut-error forecast in mm was
`10.3053 + 16.5889*d + 31.4758*b + 1372.2165*d*b`. RMS residual was 5.104 mm.
The largest underprediction was 13.092 mm. The fit is weak and does not
establish a cut-deadline error bound or an 8 mm spare margin.

Keep `D = 0.12` and `B = 0.017`. The taper remains
`np.interp(depth, [0, 0.12], [0.075, 0.017])`. It bounds the bite on flat
floor sweeps at 75, 46 and 17 mm for 0, 60 and 120 mm ground depth.
The 50, 30 and 10 mm retries remain when below the cap. At a lip depth
past 0.12 m, a run set by the taper or 75 mm guard also tries lips 20 and
50 mm above median ground. The guard, bottom floor and search ceiling
still apply. The load gate below supplies the empirical bound for
cut-deadline control at depth. The actual 30 mm acceptance limit is fixed.
End radii 0.57 to 0.66 m were not executed in the first two GPU jobs. Job
12373525 later executed six strokes ending at 0.61 to 0.62 m (see review
round 5 below).

Scripts `taper_data.py` and `taper_fit.py`, CSV/JSON rows and the fit are under
`/private/tmp/claude-501/-Users-farhad-work-personal-cnstrction-rob/12ca5789-bd36-4f6c-99e4-72e513010395/scratchpad/codex/b5_fix3/`.
No new physical probe was run.

#### Load gate repair after review round 4

The check recomputed all 60 deep and 16 shallow strokes from their
pre-stroke particles and removal masks. No shallow stroke had a lip deeper
than 0.12 m under the original grade. The table lists every stroke that did.
Feasibility comes from the executed cycle ledger.

Load is lip depth under grade in metres times soil volume in litres. The
volume covers the bucket's outer width from end radius minus 0.05 m to
the level-run start. Its top is the larger of final_surface and bottom plus
cylinder_occupied_height. Its base is the lip minus plate thickness.
Positive column heights are summed with the metric cell area. Heaps above
grade count in this load even though scoring clips remaining soil at grade.

| Executed stroke | Load (L m) | Cut deadline (mm) | Feasible |
| --- | ---: | ---: | --- |
| deep 3 | 0.427149 | 18.265 | yes |
| deep 9 | 0.563891 | 22.300 | yes |
| deep 11 | 0.382690 | 19.743 | yes |
| deep 15 | 0.202362 | 15.233 | yes |
| deep 16 | 0.197203 | 16.041 | yes |
| deep 18 | 0.072095 | 6.700 | yes |
| deep 19 | 0.413585 | 26.019 | yes |
| deep 21 | 0.148280 | 18.970 | yes |
| deep 23 | 0.215425 | 18.275 | yes |
| deep 25 | 0.109741 | 4.775 | yes |
| deep 27 | 0.071943 | 6.740 | yes |
| deep 28 | 0.123935 | 17.352 | yes |
| deep 30 | 0.536015 | 25.396 | yes |
| deep 31 | 0.190558 | 12.705 | yes |
| deep 32 | 0.349988 | 20.652 | yes |
| deep 33 | 0.196414 | 11.810 | yes |
| deep 34 | 0.464397 | 19.110 | yes |
| deep 35 | 0.175009 | 10.637 | yes |
| deep 36 | 0.174082 | 12.321 | yes |
| deep 37 | 0.400358 | 17.257 | yes |
| deep 38 | 0.146747 | 9.433 | yes |
| deep 39 | 0.497016 | 27.531 | yes |
| deep 40 | 0.183910 | 9.116 | yes |
| deep 41 | 0.107491 | 8.513 | yes |
| deep 42 | 0.263694 | 11.402 | yes |
| deep 43 | 0.447889 | 22.652 | yes |
| deep 44 | 0.259649 | 9.129 | yes |
| deep 45 | 0.370678 | 17.783 | yes |
| deep 46 | 0.105933 | 6.687 | yes |
| deep 47 | 0.194086 | 10.750 | yes |
| deep 48 | 0.396207 | 25.097 | yes |
| deep 49 | 0.122582 | 9.326 | yes |
| deep 50 | 0.280137 | 18.620 | yes |
| deep 51 | 0.165188 | 13.946 | yes |
| deep 52 | 0.548127 | 21.436 | yes |
| deep 53 | 0.209532 | 10.074 | yes |
| deep 54 | 0.240752 | 16.322 | yes |
| deep 55 | 0.323804 | 16.893 | yes |
| deep 56 | 0.232283 | 13.341 | yes |
| deep 57 | 0.289684 | 15.568 | yes |
| deep 58 | 0.274340 | 13.794 | yes |
| deep 59 | 0.698389 | 20.903 | yes |
| deep 60 | 1.270564 | 35.212 | no |

All 42 feasible strokes are at or below 0.698389 L m. The failed stroke is
1.270564 L m, with 35.212 mm error. This reproduces the reviewer's separation.
Keep `LOAD_AT_DEPTH_MAX = 0.70 L m`. It is 0.001611 L m above the largest
feasible observation and 0.570564 L m below the failure. No threshold
adjustment is needed.

#### Review round 5: the load gate against the shallow rerun

The shallow rerun (job 12373525) ran on commit `c579a98`, before the load
gate. Round 5 recomputed the load number for its seven strokes:

| Cycle | End radius (m) | Lip under grade (mm) | Soil (L) | Load (L m) | Error at cut deadline (mm) | Under the gate |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0.71 | 75.0 | 9.32 | 0.699 | 14.8 | not applied |
| 2 | 0.62 | 75.0 | 9.59 | 0.719 | 13.9 | not applied |
| 3 | 0.61 | 75.0 | 6.07 | 0.455 | 13.5 | not applied |
| 4 | 0.61 | 114.7 | 8.22 | 0.942 | 19.4 | not applied, lip under 0.12 m |
| 5 | 0.61 | 116.9 | 7.86 | 0.919 | 23.5 | not applied, lip under 0.12 m |
| 6 | 0.61 | 140.0 | 9.56 | 1.338 | 25.1 | rejected |
| 7 | 0.62 | 140.0 | 8.79 | 1.230 | 25.5 | rejected |

- The statements above that no shallow stroke had a lip deeper than 0.12 m,
  and that end radii 0.57 to 0.66 m were never executed, describe the first
  two GPU jobs only. Job 12373525 executed six strokes ending at 0.61 to
  0.62 m.
- The 0.70 L m separation holds inside deep job 12358924 only. Cycles 6 and 7
  of the shallow rerun were feasible at 1.338 and 1.230 L m, one of them above
  the failed deep stroke's 1.271. Runs that end nearer the machine reach a
  given error at about twice the load. A line through the 42 feasible deep
  strokes predicts 48 and 45 mm for these two strokes; they measured 25.1 and
  25.5 mm. The gate is on the safe side there and over-restrictive.
- The committed code reproduces cycles 1 to 5 of the shallow rerun exactly and
  rejects the strokes of cycles 6 and 7. On the same states it would choose
  runs ending at 0.58 and 0.56 m with lips 113 and 100 mm under grade, which
  predict 3 to 5 % less cut and 18 to 25 % less cylinder soil. So the shallow
  pass recorded above is a result of `c579a98`, not of the code with the load
  gate. The shallow hole is rerun on the committed code (see below).
- The gate has a step at 0.12 m: a lip at 113 mm passes with load 0.906 while
  a lip at 121 mm is held to 0.70. Not changed in this round.

#### GPU reruns on the code with the load gate, 2026-12-14

Energy is a quasi-static estimate, not measured consumption. Both jobs skipped
the CPU tests (`EARTH_HOLE_SKIP_TESTS=1`); the deep job also skipped the video.

**Shallow hole, Narval job 12377311 (20 min, exit 0, commit `1a72107`).** The
hole passed after 8 cycles at 1.88 % fill. All 8 cycles are feasible with valid
physics. Total removed 40.50 kg, 419 J per kg. This is the shallow result
of the committed code. Outputs are in
`results/earth_hole_v2/heuristic_shallow_12377311/`, with the video.

| Cycle | Fill after (%) | Removed (kg) | End radius (m) | Yaw (rad) | Lip under grade (mm) | Error at cut deadline (mm) | Peak stick torque (Nm) | Feasible |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 29.33 | 7.40 | 0.71 | +0.062 | 75 | 14.8 | 607 | yes |
| 2 | 9.89 | 6.31 | 0.62 | -0.062 | 75 | 13.9 | 501 | yes |
| 3 | 5.79 | 3.92 | 0.61 | +0.062 | 75 | 14.1 | 512 | yes |
| 4 | 4.76 | 4.90 | 0.61 | -0.062 | 112 | 25.3 | 865 | yes |
| 5 | 3.45 | 4.60 | 0.61 | +0.062 | 111 | 23.1 | 712 | yes |
| 6 | 2.19 | 4.72 | 0.58 | -0.062 | 107 | 17.9 | 586 | yes |
| 7 | 2.29 | 4.38 | 0.62 | +0.124 | 110 | 15.7 | 539 | yes |
| 8 | 1.88 | 4.27 | 0.61 | -0.124 | 105 | 13.9 | 493 | yes |

Cycle 1 repeats job 12373525 exactly. Cycle 2 reads 9.89 % against 9.78 %
there, with the same action, so two GPU runs of one stroke are not bit for
bit equal. With the gate the late strokes are lighter: 13.9 to 17.9 mm at the
cut deadline in cycles 6 to 8, against 25.1 and 25.5 mm without it.

**Deep hole, Narval job 12376486 (19 min, exit 1, commit `10d36f6`).** The
episode stopped at cycle 9, which missed the cut deadline (31.5 mm against
30 mm). Cycles 1 to 8 are feasible, all 9 have valid physics. Fill was
27.66 % after cycle 9, against 38.05 % at cycle 9 of the first run. Total
removed 56.42 kg, 6.3 kg per stroke against 2.3 in the first run. Outputs are
in `results/earth_hole_v2/heuristic_deep_12376486/`.

| Cycle | Fill after (%) | Removed (kg) | End radius (m) | Yaw (rad) | Lip under grade (mm) | Error at cut deadline (mm) | Peak stick torque (Nm) | Feasible |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 73.01 | 7.34 | 0.73 | -0.080 | 75 | 12.9 | 569 | yes |
| 2 | 59.27 | 7.12 | 0.59 | +0.080 | 75 | 15.2 | 611 | yes |
| 3 | 51.60 | 10.58 | 0.77 | +0.000 | 137 | 16.3 | 565 | yes |
| 4 | 45.24 | 5.58 | 0.56 | -0.080 | 75 | 19.7 | 690 | yes |
| 5 | 39.57 | 5.33 | 0.63 | +0.000 | 135 | 22.2 | 726 | yes |
| 6 | 37.13 | 4.73 | 0.61 | +0.000 | 138 | 26.7 | 852 | yes |
| 7 | 31.65 | 4.87 | 0.67 | +0.000 | 170 | 28.6 | 944 | yes |
| 8 | 29.26 | 5.03 | 0.59 | +0.080 | 128 | 27.1 | 817 | yes |
| 9 | 27.66 | 5.83 | 0.60 | -0.080 | 144 | 31.5 | 961 | no |

The load gate did not prevent the miss. Every stroke deeper than 0.12 m was
within 0.70 L m, and the error still rose from 22.2 to 31.5 mm over cycles 5
to 9.

**What the cut-deadline error measures.** Over all 92 strokes of the four GPU
jobs, the position error at the cut deadline follows the peak stick torque:
error in mm = 0.0313 times torque in Nm, minus 0.28, correlation 0.955, RMS
residual 1.84 mm, largest under-prediction 4.93 mm. The 30 mm limit
corresponds to 966 Nm and 22 mm to 711 Nm. The stick's torque limit is
1,500 Nm. No stroke saturated a joint or the hydraulics (largest saturation
fraction 0.0). The two infeasible strokes had 961 and 975 Nm. So the deadline
limit acts as a stick torque limit at about 64 % of the stick's capacity: the
error is the controller's lag under load. Open question for the user: keep the
30 mm limit and let the heuristic react to the measured stick torque, or
change the limit.
The gate rejects only lips deeper than 0.12 m and loads above 0.70 L m,
with reason `load_at_depth`. The candidate's load is saved with the rejection.
These observations motivate the gate. They do not prove that every admitted
stroke will meet its deadline on new terrain.

#### Offline choices after the load repair

Each saved-state row uses the preceding cycle's yaw as the starting yaw.
All nine cylinder fills recompute within 1e-12 of their ledgers. Every chosen
reference builds and passes the unchanged entry, plate, outline and motion
gates. All runs are 0.26 m long. These are offline geometric predictions,
not payloads, measured cylinder removal or executed deadline results.

| Saved state | Yaw (rad) | End radius (m) | Lip under grade (mm) | Load (L m) | Predicted cut (L) | Cylinder cut (L) | Cylinder share (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shallow 5 | +0.0620 | 0.61 | 75.00 | 0.557334 | 3.082 | 0.4250 | 13.79 |
| shallow 8 | -0.0620 | 0.61 | 75.00 | 0.502977 | 2.762 | 0.5010 | 18.14 |
| shallow 12 | -0.0000 | 0.62 | 82.34 | 0.516257 | 2.376 | 0.3664 | 15.43 |
| shallow 16 | -0.0000 | 0.62 | 90.33 | 0.589897 | 2.211 | 0.3049 | 13.79 |
| deep 20 | +0.0804 | 0.58 | 79.21 | 0.414491 | 2.416 | 0.0764 | 3.16 |
| deep 41 | +0.0000 | 0.59 | 126.17 | 0.560480 | 2.114 | 0.0997 | 4.71 |
| deep 50 | +0.0804 | 0.57 | 126.71 | 0.587784 | 1.712 | 0.0024 | 0.14 |
| deep 55 | +0.0000 | 0.65 | 191.71 | 0.694466 | 1.661 | 0.2702 | 16.27 |
| deep 60 | -0.0804 | 0.57 | 141.14 | 0.648883 | 1.748 | 0.0102 | 0.58 |

The four shallow choices match HEAD `c579a98` exactly in action, entry,
score and every reference array. Their lips are only 75.00 to 90.33 mm
under grade. Deeper alternatives are now load-gated, so build counts change
from 88/80/78/85 to 86/76/72/78. Load rejections are 30/60/74/94.
Deep states 20 and 41 also keep their choices. HEAD loads for states 41,
55 and 60 were 0.560480, 0.716293 and 1.235344 L m. State 60's HEAD lip
was 212.964 mm under grade with 5.800722 L above the plate underside.

The gate alone on state 60 chooses 0.802 L of floor coverage with only
0.002 L inside the cylinder. With the new rungs it chooses 1.748 L, including
0.0102 L of cylinder soil, at 0.648883 L m. The lip is 20 mm above median
ground. It remains mainly an apron cut. State 50 is also mainly apron work.
The repair bounds load; it has not established that these choices finish
the deep cylinder.

The reviewer's `laidback.py` variant lowers the near apron to the documented
reach envelope. Its second variant then relaxes the surface to 30 degrees.
The same edits were applied to saved states 41, 55 and 60, with starting
yaw zero as in that script. No particles were simulated or saved back.

Envelope only:

| Saved state | Yaw (rad) | End radius (m) | Lip under grade (mm) | Load (L m) | Predicted cut (L) | Cylinder cut (L) | Cylinder share (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deep 41 | +0.0804 | 0.71 | 210.69 | 0.672004 | 2.017 | 1.5213 | 75.41 |
| deep 55 | +0.1609 | 0.76 | 189.41 | 0.610563 | 1.395 | 0.3216 | 23.06 |
| deep 60 | +0.0000 | 0.68 | 228.76 | 0.689297 | 2.057 | 1.8260 | 88.78 |

Envelope followed by 30 degree relaxation:

| Saved state | Yaw (rad) | End radius (m) | Lip under grade (mm) | Load (L m) | Predicted cut (L) | Cylinder cut (L) | Cylinder share (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deep 41 | +0.1609 | 0.70 | 180.04 | 0.632251 | 2.022 | 0.5828 | 28.82 |
| deep 55 | -0.1609 | 0.71 | 174.90 | 0.391479 | 1.124 | 0.1952 | 17.36 |
| deep 60 | +0.1609 | 0.70 | 172.31 | 0.360561 | 1.069 | 0.1669 | 15.61 |

All six variants retain cylinder cuts under the load gate. State 60 covers
1.826 L of cylinder soil before relaxation and 0.167 L after it. These
synthetic terrain edits test available choices, not the terrain an episode
will actually leave.

#### Rerun budgets and job control

Shallow stays at 16 cycles. Deep now allows 100 cycles. The estimated pit
removal, including slopes and the enlarged floor, is 213 to 287 kg. This is
in the deep config note. Required cycle counts remain unknown.

Job 12358924 ran 60 cycles between minute 55 and minute 170. That is about
115 wall seconds per cycle, including recording and choice, rather than
the bare benchmark's 77.3 s. Use a 1.25 margin:

| Job | Cycles | Episode estimate (s) | Episode cap (s) | Video cap (s) | Tests (s) | Report/margin (s) | Slurm time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Shallow | 16 | 2300 | 2400 | 2400 | 4500 | 600 | 02:45:00 |
| Deep | 100 | 14375 | 14400 | 13200 | 4500 | 600 | 09:05:00 |

Episode caps round up for setup. Video uses 163 frames per cycle and the
measured `51/294 * 547200/243000` seconds per frame. Estimates are 1018.76
and 6367.23 s. Caps exceed twice those values. All caps and comments agree.
Both jobs keep one A100, 12 CPUs and 60 GB RAM.

`EARTH_HOLE_SKIP_TESTS=1` and `EARTH_HOLE_SKIP_VIDEO=1` default off. The
headers describe them as rerun options for a commit whose tests already ran
on Narval. The report always runs before video, including after a failed or
timed-out episode. A failed executed step retains a nonzero job status.

#### Validation of the load gate repair

All 56 tests in `tests/test_earth_hole_v2_heuristic.py` passed in 1029.46 s.
The file includes the two new regressions and the coarse CPU episode check.
Both new regressions fail against HEAD `c579a98`. The episode check uses
19200 particles, 40 mm spacing and 10 MPM iterations. It is code-path
validation, not a full-resolution physical result.

The full seven-file pytest command from `scripts/narval/heuristic_shallow.sbatch`
returned 126 passed, 3 deselected and 1 known HEAD failure in 1681.75 s.
It used the supplied Python 3.12 CPU environment, `-p no:cacheprovider` and
`-k "not gpu"`. The command exits 1. No new test failure was introduced.

The isolated HEAD controller test reproduces the known failure at
`tests/test_earth_hole_robot.py:166` in 5.65 s. Its actuator energy sum differs
by 2.50349785e-7 J, or 3.08270496e-9 relative, against a 1e-9 tolerance.
The controller, energy calculation and test are unchanged.

All 64 first-study compatibility cases match HEAD `c579a98` bit for bit.
Its six heuristic functions are textually unchanged. The nine saved-state
rechoices and six apron variants build. Every selected lip deeper than
0.12 m meets the load gate. `git diff --check` passes.

Scripts, complete load rows, rechoices, reference hashes and test logs are in
`/private/tmp/claude-501/-Users-farhad-work-personal-cnstrction-rob/12ca5789-bd36-4f6c-99e4-72e513010395/scratchpad/codex/b5_fix4/`.
All scratch writes use that folder. No remote machine was contacted and no
package was installed. The seven allowed files are the only repo changes.
Results, task files, specs and job scripts are unchanged.

The GPU must still verify cut deadlines, physical validity, cylinder pass
rates, deep toe clearance, heap return during curl and episode timing.
The load threshold is supported by the saved strokes. It is not a proof
of feasibility for new terrain. The running shallow GPU job uses HEAD;
this working-tree repair does not affect it.

#### Validation before the load gate repair

The requested seven-file CPU pytest command returned 124 passed, 3 deselected
and the one known HEAD failure in 1761.63 s. All 54 heuristic tests passed.
The failure is `test_controller_matches_the_cpu_reference_on_its_own_clock`
at `tests/test_earth_hole_robot.py:166`: the actuator energy sum differs by
2.5035e-7 J, or 3.0827e-9 relative, against a 1e-9 tolerance. That file and
the energy implementation are unchanged. The suite exits 1 for this failure.

All 64 first-study compatibility cases match HEAD `8966713` bit for bit.
The six first-study heuristic functions are textually unchanged. Both job
scripts pass separate `bash -n` checks. All 144 stub scenarios pass. These
cover both skip switches, two fresh job IDs, step failures and timeouts,
report execution and retained scalar output. `git diff --check` passes.
The final reporting-only adjustment passed two focused tests in 1.72 s.

The coarse shallow episode used 19200 particles, 40 mm spacing, 10 MPM
iterations and the unchanged 16-cycle budget. It stopped on `hole_passes`
after two cycles and exited 0. Both cycles were feasible and valid. This
is code-path evidence, not a full-resolution physical result.

| Coarse cycle | Fill (%) | Removed (kg) | Cut deadline (mm) | Peak tracking (mm) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 13.844002 | 5.653333 | 3.227 | 14.000 |
| 2 | 0.954079 | 3.733333 | 3.523 | 7.202 |

Total removal was 9.386667 kg. Both saved cylinder metrics recompute exactly.
Removal and energy ledgers, enlarged-floor scores and bite bounds all pass
recomputation. Report-only reconstruction exits 0 and retains the result.
The supplied CPU environment and caches were used, with all new scratch
writes redirected to `codex/b5_fix3/`. No full-resolution simulation ran.

The full-resolution GPU rerun remains the physical test. Unverified items
are cylinder pass rates, heap return during curl, deep toe clearance, loads,
validity and deadlines over whole episodes, actual GPU wall time and video.
The coarse CPU run is code-path evidence only. No remote machine was
contacted, no package installed, and no result, task or spec file changed.

#### Earlier implementation and validation before this redesign

The following records describe the preceding rule and its probes. The
redesign above supersedes their highest-cell reference, 30 mm deep bite,
60-cycle budget and job sizes.

The cylinder heuristic repair uses a clipped ground reference and smaller bites
at depth. Only the cylinder path changes. The first-study heuristic is preserved.
The shallow and deep cylinders remain 0.3/0.10 m and 0.4/0.25 m in diameter/depth,
then centred at [0.1, 0] m (moved to [0.15, 0] m on 2026-12-14). Each episode uses one persistent world and no dumping.

The user confirmed the lip range on 2026-12-14: "from 1 cm under the surface down
to 4 cm below the bottom, each bite at most 75 mm". This range is no longer
pending. The lip ceiling is bottom plus 0.09 m shallow and 0.24 m deep. The floor
is bottom minus 0.04 m. The blunt lip stays after the lip pilot, Narval job
12335535. The chamfer reduced rim soil by 6.3%, below the required 30%.

#### Ground reference and bite depth

`heuristic.cylinder_actions` clips each cell of the run at the original grade
before taking its maximum. The run includes both side walls. Spoil heaps 50 to
75 mm above grade no longer raise the bite reference. Entry and plate checks
still read those heaps. In the reviewer's full-resolution deep cycle 2, the old
reference cut 26.9 mm below grade and removed 3.37 kg. Clipping at grade cut
75 mm and removed 5.98 kg. Tracking was 17.8 mm, cut-deadline error 14.5 mm and
peak stick torque 512 Nm. That reviewer run was feasible and valid. These are
prior review measurements, not a rerun of cycle 2 by this repair.

The largest bite now depends on d, original grade minus that clipped reference:
`np.interp(d, [0.0, 0.12], [0.075, 0.030])`. It is 75 mm at grade, 52.5 mm at
60 mm depth and 30 mm at 120 mm depth or more. The retry ladder starts there,
then keeps only the 50, 30 and 10 mm steps below that value. Lower entries retry
in 20 mm steps while maintaining 10 mm clearance at the first cut point.

The depth-dependent bite comes from two full-resolution CPU points and is
provisional. Both reviewer probes used a 0.4 m pit floor and 34 degree walls.
At 0.15 m pit depth, a lip 51.3 mm below the measured pit floor removed 8.43 kg
but missed the cut deadline: 31.87 mm against 30 mm. At 0.20 m, a lip 28.9 mm
below the measured floor removed 6.92 kg and passed at 22.37 mm. Surface cuts
of 75 mm gave about 12 to 14 mm deadline error. The two deep points motivate
the taper; they do not establish a safe envelope for every terrain. Coarse
probes read 3.1 to 3.6 times lower and cannot qualify this bound.

The 50 mm tracking, 30 mm cut-deadline and 5 mm plate-intrusion limits stay in
force. Torque limits remain swing/boom/stick/bucket 1500/2400/1500/600 Nm.
Reach, joint, 25 mm moment-arm, floor and wall gates remain active. An infeasible
cycle ends the episode with `task_success=false`, even when fill is below 2%.

The chosen buildable run maximizes covered cylinder volume:
`dx² sum(w * min(max(c, o), max(b + max(c, o) - z + t, 0)))`.
The sum covers the bucket interior and level run. w is footprint fraction,
c/o are cylinder surface/occupied heights, b is bottom, z is lip and t is plate
thickness. This is geometric coverage in cubic metres, not predicted payload.
The first buildable retry represents each run. Equal scores keep candidate order.

`cylinder_episode.stop_interpretation` reads the recorded rejection counts.
It calls `no_feasible_stroke` a reach limit only when reach and moment-arm
rejections together exceed half the attempts. Otherwise it names the dominant
gate. On the saved review terrains, ceiling and no-predicted-removal rejections
made up 96 to 99% of attempts. Calling those stops reach limits was misleading.
`cycle_failed` lists the executed stroke's failures and identifies a limit of
the heuristic on this machine, not a soil result. Every other stop has a label.
Each rejected reference, including retries, counts once at its first failed gate.

#### Provisional budgets and job sizes

The shallow budget is 16 cycles. The earlier full-resolution prefix still had
28.6% fill after 2 cycles, with roughly 4 to 10 percentage points of progress
per later cycle. The old 4 to 5 cycle estimate was not supported. The deep
budget is 60 cycles to allow smaller bites at depth. Neither budget has been
established by a complete full-resolution episode.

The jobs use one A100, one world, 12 CPUs and 60 GB RAM. Narval job 12317451
measured 77.3 wall seconds per 10.5 s dig step. Initial settling adds 0.6/10.5
of a step. The episode estimate includes a 1.5 factor for host work and recording.

| Job | Step and settle estimate (s) | With 1.5 factor (s) | Episode cap (s) | Frames | Video estimate / cap (s) | Total request |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Shallow, 16 cycles | 1241.22 | 1861.83 | 2400 | 2608 | 1018.76 / 2400 | 2 h 45 min |
| Deep, 60 cycles | 4642.42 | 6963.63 | 8400 | 9780 | 3820.34 / 8400 | 6 h 5 min |

The formulas are `(cycles + 0.6/10.5) * 77.3` and
`cycles * 163 * 51/294 * 547200/243000` for the step and video estimates.
The measured video rate is 51 s per 294 frames on EGL device 0 at 243000
particles. Each video cap rounds up twice its estimate. Both replay lines
now default `EARTH_HOLE_EGL_DEVICE` to 0.

The six older test files took 1402.74 s on Narval, about 2.1 times the Mac.
The new heuristic file took about 940 s on the Mac. The Narval estimate is
`1402.74 + 2.1 * 940 = 3376.74 s`. The 4500 s cap adds 33% to that estimate.
Requests add tests, episode, video and 600 s for reporting and margin:
shallow `4500 + 2400 + 2400 + 600 = 9900 s`; deep
`4500 + 8400 + 8400 + 600 = 21900 s` (the episode cap was raised from 7200 s
after review round 3). Reports precede video and run after an
episode timeout. Video failure preserves cycle and summary files. Every new
submission uses an output folder ending in its job id.

#### Repair validation

All new evidence is under
`/private/tmp/claude-501/-Users-farhad-work-personal-cnstrction-rob/12ca5789-bd36-4f6c-99e4-72e513010395/scratchpad/codex/b5_fix2/`.
The supplied Python 3.12 environment uses scratch caches. The full-resolution
cone probes and coarse deep episode use the reviewer's runner with every
assertion enabled except `Episode`'s CUDA-only guard. `results/` is read-only.
No remote machine was contacted and no package was installed.

The job's pytest command returned 120 passed, 3 deselected and 1 known HEAD
failure in 1732.84 s (28 min 52.84 s). All 50 heuristic tests passed. The failure
is `tests/test_earth_hole_robot.py:166`: actuator energy sum differs by
2.50349785e-7 J, or 3.08270496e-9 relative, against rtol 1e-9. No energy code
or tolerance changed. The five new focused cases also passed in 2.43 s.
The rim-heap regression fails against the pre-repair `cylinder_actions`.

All 64 first-study compatibility cases match fresh `git show HEAD` copies of
heuristic.py, machine.py and motion.py exactly. They also match both supplied
reviewer HEAD baselines. Both job scripts pass `bash -n`. All 36 control-flow
stub cases pass, including test, episode and video timeouts, failure exits,
fresh job ids and preservation of cycle and summary files.

The optional physical cycle-2 restart was not run. `run_variant.py` reruns
cycle 1. The saved NPZ files contain particles, removal masks and surfaces,
not the solver and rigid-body checkpoint needed for an exact restart.
Rechoosing from the reviewer's saved deep cycle-1 terrain exactly reproduces
its heap-clipped cycle-2 action, entry, profile, plate intrusion and score.
This is reference reproduction, not a new physical cycle.

All three full-resolution CPU probes completed in parallel and exited 0.
They used 547200 particles, 50 MPM iterations, a 0.4 m pit floor and 34 degree
walls. Every assertion except the CUDA-only guard was enabled. These are
single-stroke probes, not complete hole episodes. Pit floor below means the
median supported floor reading used by the reviewer, after preparation and rest.
Depths and errors are positive downward or in magnitude.

| Pit depth (m) | Lip below original grade (mm) | Lip below measured floor (mm) | Tracking (mm) | Cut deadline (mm) | Peak stick (Nm) | Peak boom (Nm) | Removed (kg) | Feasible / valid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.10 | 138.391 | 33.293 | 26.875 | 12.868 | 504.152 | 491.492 | 7.182222 | True / True |
| 0.15 | 165.421 | 18.946 | 17.761 | 11.767 | 504.971 | 428.363 | 3.675322 | True / True |
| 0.20 | 210.830 | 14.219 | 15.098 | 10.006 | 414.075 | 433.620 | 3.200000 | True / True |

Planned plate intrusions were 4.761, 1.684 and 1.916 mm, all below 5 mm.
Wall times were 3933.99, 3891.13 and 3837.26 s. The 0.15 m probe's deadline
error fell from the reviewer's 31.87 mm to 11.77 mm, with removal falling from
8.43 to 3.68 kg. All acceptance limits remain unchanged. These probes do not
establish a complete full-resolution episode or a general feasible depth envelope.

The coarse deep episode ran to its own stop after 8 of 60 allowed cycles.
It used 19200 particles at 40 mm spacing and 10 MPM iterations. This is
code-path evidence only. It does not establish full-resolution feasibility,
physical run-out or a soil result.

| Cycle | Removed (kg) | Fill (%) | Tracking (mm) | Cut deadline (mm) | Peak stick (Nm) | Peak boom (Nm) | Feasible / valid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 6.400000 | 79.185469 | 14.043 | 4.070 | 259.199 | 459.751 | True / True |
| 2 | 2.986667 | 70.292894 | 6.316 | 3.443 | 155.710 | 417.748 | True / True |
| 3 | 1.706667 | 64.535668 | 7.703 | 3.928 | 196.018 | 394.666 | True / True |
| 4 | 4.373333 | 66.131670 | 14.448 | 5.757 | 257.477 | 455.666 | True / True |
| 5 | 1.280000 | 61.209345 | 10.773 | 7.160 | 289.139 | 394.391 | True / True |
| 6 | 0.533333 | 58.174922 | 6.565 | 4.457 | 172.996 | 390.499 | True / True |
| 7 | 0.746667 | 57.706792 | 8.589 | 7.177 | 235.228 | 392.214 | True / True |
| 8 | 0.533333 | 54.402605 | 10.207 | 8.705 | 279.254 | 424.111 | True / False |

Cycle 8 stopped with `cycle_failed` and exit 1 because physics validity failed
on `bucket_wall_passage`. Closed-wall passage was 0.106667 kg, or 20.0% of the
0.533333 kg peak cavity mass, against the unchanged 1% limit. Motion remained
feasible: tracking was 10.207 mm, cut-deadline error 8.705 mm, peak stick torque
279.254 Nm and peak boom torque 424.111 Nm. Planned plate intrusion was 0 mm.
Final fill was 54.402605%; total removal was 18.560000 kg. `task_success=false`.
No further cycle ran and no limit was relaxed.

All 8 saved states reproduce their cylinder metrics exactly. Cumulative and
per-cycle removal agree with the masks. Every executed bite satisfies the
clipped, depth-dependent bound and bottom/search limits. Rebuilt references
pass the unchanged reach, moment-arm and plate gates.

One wording refinement followed this coarse result. When motion is feasible
but physics is invalid, `cycle_failed` now says "physically invalid" instead
of "infeasible". The requested infeasible wording remains for motion failures.
The focused stop/report tests passed, 2 passed and 48 deselected in 1.41 s.
A report-only rebuild preserves exit 1, every scalar measurement and the
failed task status, and reports `bucket_wall_passage` as physically invalid.
The original terminal artifact retains the wording recorded during execution.
This refinement changes no physics, action choice or acceptance rule.

`git diff --check` passes. This repair edits only the 9 allowed files. Both
documentation prefixes are byte-identical to the repair-start copies. Concurrent
edits to TASKS and SPECS were detected and left intact. They were committed
externally as 737904d during the run; that commit changes no source. Other
working-tree edits are outside this repair. This repair did not stage, commit
or push. Energy remains a quasi-static estimate, not measured consumption.

GPU graphs, GPU memory and episode timing, actual EGL video encoding, and
complete full-resolution 16/60-cycle episodes remain unverified on this Mac.
The three successful full-resolution CPU strokes do not establish a general
feasible envelope. The depth-dependent bite and cycle budgets remain provisional.

#### Three user decisions, 2026-12-14

This is the current cylinder heuristic rule. It supersedes the earlier
0.12 m load-gate step and fixed 0.70 L m limit in this entry. The recorded
GPU results and offline choices above describe the old code and old centre.
They are preserved as historical evidence.

The 30 mm cut-deadline limit stays. Each episode starts with a load limit
of 0.70 L m. At every lip depth, `choose_stroke` rejects a larger load with
reason `load_limit`. `stroke_load_l_m` computes the load for both candidates
and the replay below. Load is lip depth under original grade in metres
times soil litres above the plate underside. The swath spans the outer
bucket width, from end radius minus 0.05 m to the level-run start. Its top
is the larger of final_surface and bottom plus cylinder_occupied_height.
It includes heaps above grade.

After an executed stroke with load L >= 0.15 L m and peak stick torque T,
the proposed limit is `L * (711 - 330) / max(T - 330, 1)`. A lower proposal
takes effect immediately. A higher proposal rises by at most 10% of the
current limit. Clip the result to [0.20, 1.40] L m. Ignore updates for
L < 0.15 L m. The measured torque is index 2 of
`motion.dig.peak_delivered_torque_nm`, ordered swing, boom, stick, bucket.
The target is 711 Nm, corresponding to 22 mm in the supplied deadline fit.
The taper remains `np.interp(depth, [0, 0.12], [0.075, 0.017])`.
The 75 mm guard, enlarged floor, ceiling, entry, plate and motion gates stay.
The 20 and 50 mm lips above median ground are now tried at every depth,
including when the floor or 75 mm guard raises the lip. All gates still apply.

Each cycle records `load_limit_l_m`, `load_l_m`, `peak_stick_torque_nm` and
`next_load_limit_l_m`. The summary's `load_limit_history_l_m` starts with
0.70, then holds the limit after each executed cycle. Historical ledgers
without these measurements have an empty history when reported again.

The second-study scene centre is [0.15, 0.0] m. It is 0.05 m farther from
the machine, at swing radius 0.95 m. Shallow and deep episode configs
inherit it. An infeasible cycle with valid physics is saved and the episode
continues. Invalid physics still stops immediately as `cycle_failed`, with
the wording "a simulation validity failure, not a soil result". Passing,
budget, no stroke, no soil removed and unsettled-soil stops retain their
rules. `task_success` still needs a pass and every cycle feasible and valid.
The summary records `infeasible_cycle_count` and `infeasible_cycles`.
A pass or budget stop after infeasible cycles names those cycles and says
the episode counts as failed. Its process exit remains nonzero.

#### Unloaded torque fit and replay

All 100 strokes from the five saved jobs were recomputed from their own
pre-stroke particle states and recorded configs at centre [0.1, 0.0] m.
The first stroke uses initial_state.npz. Each later stroke uses the previous
state_NNN.npz, including its removed mask. No saved result was changed.
The first 76 loads match the preceding load analysis exactly.

On all 87 strokes with L >= 0.15 L m, ordinary least squares gives
`T = 456.663841 * L + 329.318314` Nm. Correlation is 0.715386 and RMS
residual is 114.804 Nm. Use the intercept rounded to 10 Nm: **T0 = 330 Nm**.
The 250 Nm fallback was not used. This is an empirical baseline, not a
direct unloaded-stroke measurement. There are no zero-load strokes.
The 13 near-empty strokes all come from job 12358924. Their loads range
from 0.043687 to 0.148280 L m. Torque ranges from 116.3 to 541.9 Nm,
with mean 260.0 and median 207.1 Nm. This spread limits the physical meaning
of a single unloaded torque. The fitted slope and intercept still support
the requested linear feedback baseline without tuning it to replay outcomes.

Each job restarts the replay limit at 0.70 L m. Every recorded (L, T) pair
updates it, even if that stroke would have been rejected. These tables
test the update rule on measured sequences. They do not predict the soil,
torques or success of a different episode. No choices were recomputed on
old-centre soil with the new centre.

| Job | Inside / executed | Outside cycles |
| --- | ---: | --- |
| shallow 12358923 | 16 / 16 | none |
| deep 12358924 | 56 / 60 | 1, 30, 52, 60 |
| shallow 12373525 | 3 / 7 | 4, 5, 6, 7 |
| shallow 12377311 | 6 / 8 | 5, 6 |
| deep 12376486 | 3 / 9 | 1, 2, 6, 7, 8, 9 |

For deep job 12376486, the limit falls from 0.931700 to 0.627538 after
cycle 4. It is 0.401971 before cycle 9, which carried 0.689994 L m.
The requested reduction before cycle 9 occurs. Shallow job 12377311 loses
2 of 8 executed strokes, or 25%. That is a material share, so the replay
does not establish the requested small-share condition. The rule is unchanged.
Cycle 4's 865.2 Nm lowers its limit to 0.632787. The next two recorded
loads exceed the limit while it recovers by 10% per stroke.

The exact load recomputation also finds 0.704319 L m for cycle 3 of job
12376486, with a 137.053 mm lip depth. Its pre-cycle fill reproduces the
ledger exactly. Thus the earlier statement that every deep lip in that
job was within 0.70 needs this small exception. The current replay uses
the recomputed values without rounding at the gate.

Job 12358923. 16/16 executed strokes inside the replayed limit.

| Cycle | Limit before (L m) | Executed load (L m) | Stick torque (Nm) | Inside |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0.700000 | 0.657669 | 563.5 | yes |
| 2 | 0.770000 | 0.504841 | 482.1 | yes |
| 3 | 0.847000 | 0.393534 | 455.7 | yes |
| 4 | 0.931700 | 0.277292 | 422.4 | yes |
| 5 | 1.024870 | 0.237286 | 398.8 | yes |
| 6 | 1.127357 | 0.351520 | 444.6 | yes |
| 7 | 1.168986 | 0.295261 | 368.6 | yes |
| 8 | 1.285885 | 0.404862 | 441.6 | yes |
| 9 | 1.382258 | 0.382339 | 397.0 | yes |
| 10 | 1.400000 | 0.414575 | 396.4 | yes |
| 11 | 1.400000 | 0.401644 | 366.4 | yes |
| 12 | 1.400000 | 0.384143 | 306.0 | yes |
| 13 | 1.400000 | 0.216916 | 339.5 | yes |
| 14 | 1.400000 | 0.411364 | 370.7 | yes |
| 15 | 1.400000 | 0.620950 | 565.9 | yes |
| 16 | 1.002868 | 0.373369 | 270.2 | yes |

Job 12358924. 56/60 executed strokes inside the replayed limit.

| Cycle | Limit before (L m) | Executed load (L m) | Stick torque (Nm) | Inside |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0.700000 | 0.703233 | 607.4 | no |
| 2 | 0.770000 | 0.657811 | 501.3 | yes |
| 3 | 0.847000 | 0.427149 | 609.5 | yes |
| 4 | 0.582329 | 0.432421 | 545.3 | yes |
| 5 | 0.640562 | 0.391791 | 452.2 | yes |
| 6 | 0.704618 | 0.286218 | 532.6 | yes |
| 7 | 0.538292 | 0.313323 | 465.4 | yes |
| 8 | 0.592121 | 0.163642 | 385.4 | yes |
| 9 | 0.651333 | 0.563891 | 701.6 | yes |
| 10 | 0.578189 | 0.236717 | 443.0 | yes |
| 11 | 0.636008 | 0.382690 | 612.1 | yes |
| 12 | 0.516810 | 0.232981 | 418.7 | yes |
| 13 | 0.568491 | 0.126849 | 155.2 | yes |
| 14 | 0.568491 | 0.043687 | 207.1 | yes |
| 15 | 0.568491 | 0.202362 | 447.5 | yes |
| 16 | 0.625340 | 0.197203 | 495.4 | yes |
| 17 | 0.454303 | 0.215211 | 454.5 | yes |
| 18 | 0.499733 | 0.072095 | 195.3 | yes |
| 19 | 0.499733 | 0.413585 | 760.9 | yes |
| 20 | 0.365665 | 0.224505 | 485.1 | yes |
| 21 | 0.402231 | 0.148280 | 541.9 | yes |
| 22 | 0.402231 | 0.225521 | 432.7 | yes |
| 23 | 0.442455 | 0.215425 | 548.0 | yes |
| 24 | 0.376528 | 0.246766 | 417.3 | yes |
| 25 | 0.414181 | 0.109741 | 131.8 | yes |
| 26 | 0.414181 | 0.044808 | 116.3 | yes |
| 27 | 0.414181 | 0.071943 | 189.5 | yes |
| 28 | 0.414181 | 0.123935 | 500.2 | yes |
| 29 | 0.414181 | 0.144669 | 313.1 | yes |
| 30 | 0.414181 | 0.536015 | 801.0 | no |
| 31 | 0.433600 | 0.190558 | 456.8 | yes |
| 32 | 0.476960 | 0.349988 | 638.9 | yes |
| 33 | 0.431615 | 0.196414 | 360.9 | yes |
| 34 | 0.474777 | 0.464397 | 596.2 | yes |
| 35 | 0.522255 | 0.175009 | 323.4 | yes |
| 36 | 0.574480 | 0.174082 | 371.2 | yes |
| 37 | 0.631928 | 0.400358 | 496.0 | yes |
| 38 | 0.695121 | 0.146747 | 287.3 | yes |
| 39 | 0.695121 | 0.497016 | 775.5 | yes |
| 40 | 0.425051 | 0.183910 | 291.1 | yes |
| 41 | 0.467556 | 0.107491 | 258.5 | yes |
| 42 | 0.467556 | 0.263694 | 442.8 | yes |
| 43 | 0.514312 | 0.447889 | 760.4 | yes |
| 44 | 0.396437 | 0.259649 | 379.7 | yes |
| 45 | 0.436081 | 0.370678 | 602.0 | yes |
| 46 | 0.479689 | 0.105933 | 189.8 | yes |
| 47 | 0.479689 | 0.194086 | 311.7 | yes |
| 48 | 0.527658 | 0.396207 | 717.3 | yes |
| 49 | 0.389729 | 0.122582 | 294.6 | yes |
| 50 | 0.389729 | 0.280137 | 535.5 | yes |
| 51 | 0.428702 | 0.165188 | 403.4 | yes |
| 52 | 0.471573 | 0.548127 | 678.4 | no |
| 53 | 0.518730 | 0.209532 | 312.1 | yes |
| 54 | 0.570603 | 0.240752 | 483.7 | yes |
| 55 | 0.596644 | 0.323804 | 540.2 | yes |
| 56 | 0.586972 | 0.232283 | 393.3 | yes |
| 57 | 0.645669 | 0.289684 | 448.8 | yes |
| 58 | 0.710236 | 0.274340 | 403.2 | yes |
| 59 | 0.781259 | 0.698389 | 626.7 | yes |
| 60 | 0.859385 | 1.270564 | 975.4 | no |

Job 12373525. 3/7 executed strokes inside the replayed limit.

| Cycle | Limit before (L m) | Executed load (L m) | Stick torque (Nm) | Inside |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0.700000 | 0.698793 | 606.7 | yes |
| 2 | 0.770000 | 0.719379 | 502.3 | yes |
| 3 | 0.847000 | 0.454890 | 504.5 | yes |
| 4 | 0.931700 | 0.942466 | 776.3 | no |
| 5 | 0.804526 | 0.918531 | 717.9 | no |
| 6 | 0.884979 | 1.337703 | 814.8 | no |
| 7 | 0.973477 | 1.229917 | 805.3 | no |

Job 12377311. 6/8 executed strokes inside the replayed limit.

| Cycle | Limit before (L m) | Executed load (L m) | Stick torque (Nm) | Inside |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0.700000 | 0.698793 | 606.7 | yes |
| 2 | 0.770000 | 0.719379 | 501.2 | yes |
| 3 | 0.847000 | 0.451605 | 512.1 | yes |
| 4 | 0.931700 | 0.888833 | 865.2 | yes |
| 5 | 0.632787 | 0.828251 | 711.7 | no |
| 6 | 0.696066 | 0.805099 | 586.0 | no |
| 7 | 0.765672 | 0.740140 | 539.4 | yes |
| 8 | 0.842240 | 0.651886 | 493.0 | yes |

Job 12376486. 3/9 executed strokes inside the replayed limit.

| Cycle | Limit before (L m) | Executed load (L m) | Stick torque (Nm) | Inside |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0.700000 | 0.702400 | 569.2 | no |
| 2 | 0.770000 | 0.810437 | 610.9 | no |
| 3 | 0.847000 | 0.704319 | 564.6 | yes |
| 4 | 0.931700 | 0.592264 | 689.6 | yes |
| 5 | 0.627538 | 0.627257 | 725.6 | yes |
| 6 | 0.604131 | 0.666522 | 851.7 | no |
| 7 | 0.486740 | 0.588935 | 944.0 | no |
| 8 | 0.365428 | 0.693523 | 816.7 | no |
| 9 | 0.401971 | 0.689994 | 960.9 | no |

#### Centre dependencies and recorded results

Batch 4's bed benchmark and floor check were measured with centre
[0.1, 0.0] m. All five heuristic GPU jobs also used that centre:
12358923, 12358924, 12373525, 12377311 and 12376486. Their timing,
feasibility and fill results do not qualify episodes at the new centre.

The floor check in bed.py reads scene.json, but its preparation box,
ground profile and deepest stroke use the machine axis and fixed
END_RADIUS_M and RUN_M. The full-cycle benchmark in benchmark.py also
uses a fixed machine-relative action from removal.py. Moving the target
does not move those physical strokes. The pit bounds and every reference
array are identical at the two centres in the CPU audit, on the synthetic CPU
bed. On the GPU-settled bed the footprint's median surface differs by 0.12 mm
between the centres (review round 6), which is negligible. The stored
Batch 4 measurements retain their provenance. They do not test new-centre
heuristic paths. These modules were not edited.

The first-study pilot.json keeps [0.1, 0.0] m. The second-study lip_pilot.json
extends that pilot and deliberately keeps [0.1, 0.0] m too. Its existing
0.90 m swing-radius assertions remain correct. Another inheritance exception
is configs/earth_hole_v2/target.json. It extends the first-study target,
not scene.json, and still has [0.1, 0.0] m. It is outside the allowed edits.
Thus not every file under configs/earth_hole_v2 inherits the scene centre.

cylinder_check.py reads the centre from its supplied config and offsets
relative to it. It has no fixed 0.1 m centre. Its existing tests and documented
command use target.json and retain the old centre. All eight synthetic
scenario outcomes also match expectations when supplied the new shallow
config at [0.15, 0.0] m. This check constructs particles without simulating
soil. A full new-centre grid-offset sweep was not run. The heuristic tests
now pin both centres and shift the floor-boundary and runout assertions.

The GPU reruns still need to establish cylinder clearance, deep toe removal,
heap return during curl, feasibility, valid physics, 30 mm deadlines and
timing over whole episodes. The replay does not establish those results.
The coarse CPU episode below is code-path evidence only.

#### Coarse CPU episode at the new centre

The shallow episode at [0.15, 0.0] m ran to its own stop with the unchanged
16-cycle budget. It used 19,200 particles, 0.04 m spacing, 10 MPM iterations
and no particle video. It passed after 2 cycles at 1.887677% fill and exited
0. Both cycles were feasible with valid physics. Total removal was
9.386667 kg. This is code-path evidence only, not a physical qualification.

| Cycle | Fill (%) | Removed (kg) | Load (L m) | Limit before (L m) | Stick torque (Nm) | Limit after (L m) | Cut error (mm) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 15.629728 | 5.973333 | 0.691667 | 0.700000 | 244.930 | 0.770000 | 3.906 |
| 2 | 1.887677 | 3.413333 | 0.722623 | 0.770000 | 192.752 | 0.847000 | 3.337 |

The CPU runner bypasses only Episode's CUDA assertion in memory. No source
outside the allowed files was changed. All other assertions stay active.
The final-code candidates exactly match those used for both coarse strokes.
Every saved fill, load, torque-index reading, limit update and energy sum
recomputes exactly. Report-only preserves the summary and exits 0.
No full-resolution soil simulation ran. No new-centre choice was made on
old-centre GPU soil.

#### Validation of the three decisions

The requested seven-file pytest selection from heuristic_shallow.sbatch
returned 131 passed, 3 deselected and the one known HEAD failure in
1758.30 s. It exited 1. The failure is
`tests/test_earth_hole_robot.py::test_controller_matches_the_cpu_reference_on_its_own_clock`.
Its actuator energy sum differs by 2.50349785e-7 J, or 3.08270496e-9
relative, against the 1e-9 tolerance. That test and its implementation
are unchanged. No new test failure was introduced.

The final heuristic-only check, excluding its CPU episode test, passed
60 tests in 456.67 s. The full suite includes that CPU episode test too.
The focused rule, centre, ladder, stopping and stub-episode check passed
14 tests in 2.66 s. The stub executes an infeasible cycle followed by a
pass or budget stop. Both summaries retain failure, list cycle 1, record
the load history and exit 1 through the report-only CLI.

All 64 first-study compatibility cases match HEAD `15a7b53` bit for bit.
The six first-study functions in heuristic.py are unchanged. All 100
replay rows satisfy the specified update rule. No rounding is used at
the gate. `git diff --check` passes.

The supplied venv312 Python and cache-variable pattern were used.
The only pytest command addition was `--basetemp` under the scratch root.
The CPU-only standalone runner bypassed the CUDA assertion in memory;
this departure is described with the coarse result above. The requested
small-share replay condition is not established: 25% of job 12377311's
executed strokes are outside the limit. No rule was tuned to hide it.
The target.json inheritance exception is recorded in the centre audit.

Scripts, the fit, complete replay tables, centre checks, first-study
comparison files, CPU episode, test logs and reviewer prompt are under
`/private/tmp/claude-501/-Users-farhad-work-personal-cnstrction-rob/12ca5789-bd36-4f6c-99e4-72e513010395/scratchpad/codex/b5_fix5/`.
Only the eight allowed implementation, config, test and documentation
files changed in this work. The orchestrator's existing task and spec
edits were left alone. Results were read only. No remote machine was
contacted and no package was installed. Nothing was staged, committed
or pushed. Full-resolution GPU evidence remains outstanding as listed above.

#### GPU result, shallow hole at the new centre, 2026-12-15

Narval job 12391940, one A100, 20 min, exit 0, commit `f12b5c5`, CPU tests
skipped. Hole 0.3 m by 0.10 m centred at [0.15, 0] m (swing radius 0.95 m),
blunt lip, torque feedback on. Outputs and the video are in
`results/earth_hole_v2/heuristic_shallow_12391940/`. Energy is a quasi-static
estimate, not measured consumption.

The hole passed after 7 cycles at 1.93 % fill. All 7 cycles are feasible
with valid physics. Total removed 33.86 kg, 468 J per kg.

| Cycle | Fill after (%) | Removed (kg) | End radius (m) | Load (L m) | Load limit in force (L m) | Peak stick torque (Nm) | Error at cut deadline (mm) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 33.52 | 7.26 | 0.78 | 0.699 | 0.700 | 576 | 11.0 |
| 2 | 11.78 | 6.39 | 0.70 | 0.706 | 0.770 | 562 | 13.2 |
| 3 | 5.83 | 4.53 | 0.67 | 0.512 | 0.847 | 507 | 14.0 |
| 4 | 4.56 | 3.71 | 0.66 | 0.638 | 0.932 | 501 | 13.0 |
| 5 | 3.54 | 4.39 | 0.67 | 0.897 | 1.025 | 724 | 23.3 |
| 6 | 2.72 | 4.04 | 0.66 | 0.666 | 0.867 | 590 | 17.6 |
| 7 | 1.93 | 3.53 | 0.66 | 0.706 | 0.954 | 541 | 13.6 |

The load limit rose by 10 % per stroke from 0.70 to 1.025, then fell to 0.867
after cycle 5, whose stick torque (724 Nm) passed the 711 Nm target. The
error at the cut deadline stayed between 11.0 and 23.3 mm. The lowered ground
runs 0.243 m beyond the cylinder and stays 0.30 m clear of the machine-side
wall. Review round 6 recomputed every limit in this ledger from the rule and
found them equal bit for bit.

#### Deep hole at the new centre, first attempt, 2026-12-15

Narval job 12391942, commit `f12b5c5`, CPU tests run (132 passed in 3,526 s),
video skipped. The episode stopped after 14 cycles because the home folder on
Narval reached its 50 GB quota while saving cycle 15 (`OSError: [Errno 122]
Disk quota exceeded`). That is not a soil or machine result. All 14 cycles are
feasible with valid physics. Outputs are in
`results/earth_hole_v2/heuristic_deep_12391942/`.

| Cycle | Fill after (%) | Removed (kg) | Load (L m) | Load limit in force (L m) | Peak stick torque (Nm) | Error at cut deadline (mm) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 73.22 | 7.36 | 0.697 | 0.700 | 536 | 14.0 |
| 2 | 62.26 | 8.38 | 0.690 | 0.770 | 496 | 11.8 |
| 3 | 55.44 | 5.89 | 0.741 | 0.847 | 535 | 16.4 |
| 4 | 45.99 | 9.96 | 0.895 | 0.932 | 783 | 24.1 |
| 5 | 40.26 | 4.79 | 0.586 | 0.753 | 713 | 21.5 |
| 6 | 38.51 | 5.18 | 0.384 | 0.583 | 519 | 16.1 |
| 7 | 38.05 | 5.92 | 0.630 | 0.641 | 556 | 18.5 |
| 8 | 33.06 | 6.03 | 0.626 | 0.705 | 788 | 26.3 |
| 9 | 31.28 | 4.55 | 0.437 | 0.521 | 651 | 20.0 |
| 10 | 29.81 | 4.08 | 0.475 | 0.519 | 626 | 20.5 |
| 11 | 25.72 | 4.07 | 0.518 | 0.571 | 756 | 22.7 |
| 12 | 24.13 | 3.16 | 0.424 | 0.463 | 681 | 21.0 |
| 13 | 24.79 | 4.10 | 0.434 | 0.460 | 469 | 15.6 |
| 14 | 27.75 | 5.77 | 0.446 | 0.506 | 407 | 13.1 |

The torque feedback held the stick at or under 788 Nm and the error at the cut
deadline at or under 26.3 mm. The limit fell from 0.93 to 0.46 over cycles 4
to 13. Fill was 24.13 % at cycle 12, against 33.39 % at cycle 12 of the first
deep run. It rose again in cycles 13 and 14, to 27.75 %.

The verified result folders were moved from Narval home to
`/home/fjavid/scratch/earth_hole_v2_archive/` after their file lists and sizes
were checked against the Mac copies. The rerun (job 12394505) writes to
scratch through a link at `results/earth_hole_v2/heuristic_deep_12394505`.

#### Deep hole at the new centre, rerun, 2026-12-15

Narval job 12394505, commit `3378d5a` (code unchanged since `f12b5c5`), CPU
tests and video skipped, output on Narval scratch. Wall time 3 h 14 min. The
episode used its full 100-cycle budget and did not pass. All 100 cycles are
feasible with valid physics, so the stop is the budget, not the machine or the
soil. Removed 312.8 kg in total, 841 J per kg (quasi-static estimate). Outputs
are in `results/earth_hole_v2/heuristic_deep_12394505/`; the Mac copy was
checked against Narval by file list and size (1,408 files).

| Cycle | Fill after (%) | Removed (kg) | Load (L m) | Load limit in force (L m) | Peak stick torque (Nm) | Error at cut deadline (mm) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 73.22 | 7.36 | 0.697 | 0.700 | 536 | 14.0 |
| 10 | 35.31 | 4.39 | 0.507 | 0.542 | 686 | 21.1 |
| 15 | 21.68 | 4.49 | 0.728 | 0.746 | 904 | 27.0 |
| 20 | 19.41 | 2.97 | 0.428 | 0.467 | 618 | 20.9 |
| 30 | 13.94 | 4.23 | 0.621 | 0.705 | 700 | 24.3 |
| 32 | 11.80 | 3.27 | 0.674 | 0.701 | 849 | 29.6 |
| 40 | 8.99 | 2.89 | 0.639 | 0.883 | 518 | 17.9 |
| 50 | 7.11 | 4.11 | 0.993 | 1.324 | 618 | 22.0 |
| 60 | 7.38 | 2.89 | 0.892 | 1.400 | 547 | 19.5 |
| 69 | 5.27 | 2.07 | 1.266 | 1.400 | 413 | 12.5 |
| 80 | 6.71 | 1.73 | 0.624 | 1.400 | 304 | 9.6 |
| 90 | 6.26 | 1.11 | 0.968 | 1.400 | 419 | 13.9 |
| 100 | 6.12 | 0.87 | 0.954 | 1.400 | 203 | 6.7 |

The full per-cycle table is in `cycles/NNN.json` and was printed by the
watcher. The highest stick torque was 904 Nm (cycle 15) and the largest error
at the cut deadline was 29.6 mm (cycle 32), 0.4 mm inside the 30 mm limit. The
load limit in force fell to 0.424 L m at cycle 19, then rose and sat at its
1.40 cap from cycle 55 on. The fill reached 5.27 % at cycle 69 and stayed
between 5.3 and 7.4 % for the last 50 cycles while the mass per stroke fell
to about 1 kg. So the hole stalled near 6 %, three times the 2 % limit.

At cycle 100 about 900 unremoved particles sit inside the cylinder, almost all
in its bottom 10 cm, and more than half of them against the far wall (more than
0.10 m beyond the centre, away from the machine). Chosen strokes end at radius
0.64 to 0.68 m in the stroke frame and start no farther than about 0.92 m.
Candidate strokes that start farther out at the depth of that soil are rejected
as unreachable or near-singular, and most mid-range candidates are rejected by
the load gate even at its 1.40 cap.

Diagnosis (read-only, CPU, saved states; rerunning `choose_stroke` on states
60 and 99 reproduces the recorded actions for cycles 61 and 100 exactly):

- Of the 6.12 % left at cycle 100, 5.43 points lie within 5 cm of the bottom.
  3.42 points lie on the far side (more than 0.10 m beyond the centre) and 1.34
  on the machine side. Removing everything beyond 0.10 m on the far side would
  still leave 2.73 %. About 2.5 of the 3.1 kg left started outside the
  cylinder and slumped in; the final banks stand near 30 degrees.
- Reach at the bottom, in the swing-axis frame, with the existing IK and
  `motion.build`: a static lip pose reaches radius 1.14 m; a full stroke on
  flat entry ground starts no farther than 1.11 m (beyond that, a reference
  cylinder speed violation); on the cycle-100 terrain with the 35 degree entry,
  no start beyond 1.00 m builds, because the entry meets the far bank. The far
  bottom corner is at radius 1.15 m for centre x = 0.15, so it is out of reach.
  The earlier reach map, which set the centre at 0.95 m, found the near side
  short; the stroke template makes the far side the binding one.
- Load gate: on state 99, 16 of the 42 kinematically valid candidates fail
  only on the load gate. The best has L = 1.50 L m (lip 0.259 m under grade
  times 5.79 L) and would take about 1.8 points of fill. The fit
  T = 456.7 L + 329 Nm predicts 1,014 Nm for it, but that fit overpredicts
  cycles 51 to 100 by a median 277 Nm; strokes at L 1.27 to 1.35 measured 331
  to 413 Nm.
- The chooser scores the swept and dilated floor region, so late strokes put
  only 2 to 21 % of their predicted cut inside the cylinder, and 20 of the last
  52 strokes used yaw 0.30 rad, outside the cylinder's 0.21 rad half-angle.
  Only 6 % of the mass removed in cycles 51 to 100 was inside the cylinder.
- The near slope reaching the bed edge on the machine side (`meets_machine_side_wall`
  from cycle 54) is a lowered slope, not a spoil pile, and does not affect
  validity (at least 0.145 m of soil under every path).

Conclusion: at centre x = 0.15 the 0.4 m by 0.25 m hole cannot pass with this
arm and stroke template, because the far bottom corner is out of reach. The
reachable bottom band, from end radius 0.66 m to start radius 1.11 m, is
0.45 m wide, so a centre near x = 0.085 to 0.10 fits it with about 25 mm to
spare per side. Next steps wait for a user decision.

#### Cylinder scoring, local loads and entry fallback, 2026-12-15

This entry supersedes the active rule above. Historical GPU measurements and their recorded centres remain unchanged. The scene centre is again [0.10, 0.0] m, swing radius 0.90 m. Shallow and deep budgets remain 16 and 100. The 2% cylinder-fill pass rule, 30 mm cut deadline, taper, validity checks and stop rules are unchanged.

`choose_stroke` maximizes predicted cut inside the true cylinder, using the existing supported/occupied heights clipped between bottom and original surface. Floor-region cut breaks cylinder-volume ties within 1e-12 m3; it cannot buy a loss of cylinder cut. The ledger records the primary value as `predicted_cut_volume_m3` and the secondary value as `predicted_floor_cut_volume_m3`. The swept/dilated floor still supplies candidates and the unchanged no-removal stop. Yaws are nine angles within the true angular span, including zero: shallow +/-0.167448079 rad, deep +/-0.224093092 rad.

`dig.py` owns the entry angle. The user approved its minimal scope extension: keyword-only `entry_rad` in `lip_track`, `cycle` and `cycle_without_dump`, default 35 degrees. Only a `motion.build` failure triggers 45 then 50 degrees. A buildable angle is retained; later plate or outline rejection does not trigger a steeper retry. Entry clearance is checked at every attempt. Each executed cycle records `entry_angle_deg`. The existing shallow-drop cap in the template remains. Every angle uses the same IK, transmission, cylinder speed, stroke, acceleration, plate and outline gates. `motion.py` is unchanged.

Load depth is maximum supported ground height across the outer bucket width over the level run minus lip height, clipped at zero. It includes heaps and does not refer to original grade. The litres term is unchanged, including loose soil and the 50 mm forward margin. A median supported-ground depth was zero for 200 of 221 recorded strokes, including the 975 Nm failure, so it misses narrow standing banks. The maximum retains those banks and is appropriate to the peak-torque response, but remains an empirical predictor.

All 221 strokes were recomputed from their own pre-stroke particles, masks and recorded configs: deep 12358924/12376486/12391942/12394505 contribute 60/9/14/100; shallow 12358923/12373525/12377311/12391940 contribute 16/7/8/7. Both centres are included. All 121 recorded old-load fields match within 3.4e-16 L m; the original 87-stroke fit is reproduced.

| New-load fit | n | Slope (Nm / L m) | Intercept (Nm) | r | RMS residual (Nm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All recorded | 221 | 220.563 | 436.797 | 0.431 | 151.368 |
| L >= 0.15 | 150 | 141.493 | 492.542 | 0.309 | 137.497 |
| 12394505 cycles 1 to 50 | 50 | 36.602 | 599.880 | 0.093 | 94.015 |
| 12394505 cycles 51 to 100 | 50 | 777.039 | 235.871 | 0.752 | 79.655 |

The active-fit residual 5th to 95th percentiles are -180.533 to +239.912 Nm. The separate late-half fit gives -125.650 to +111.835 Nm. Using the new pooled active fit on that late half still overpredicts by a median 131.910 Nm, versus 277.397 Nm for the old fit. The early-half correlation remains weak. These are recorded-sequence fits, not predictions of new episodes.

| Constant | Before | After | Basis |
| --- | ---: | ---: | --- |
| Starting limit (L m) | 0.70 | 0.70 | Flat first cuts still measure 0.658 to 0.704 and were feasible. |
| Clip range (L m) | [0.20, 1.40] | [0.20, 1.40] | Retain the original clip scale; the active unrounded fit reaches 711 Nm at L=1.544, above the cap. |
| Fitted baseline T0 (Nm) | 330 | 490 | Active-fit intercept 492.542 rounded to 10 Nm, same method as before. |
| Tiny-update threshold (L m) | 0.15 | 0.15 | Retain the near-empty exclusion; low-load torques remain scattered. |
| Target / rise cap / denominator floor | 711 Nm / 10% / 1 Nm | unchanged | Required update form. |
| Forward litres margin | 50 mm | 50 mm | Unchanged litres definition. |

The update is `clip(min(L*(711-490)/max(T-490,1), current_limit*1.10), 0.20, 1.40)`, ignored for L<0.15. The old deep feasible/failing separation no longer holds: cycle 3 of 12358924 is feasible at L=0.167455, but cycle 60 failed at L=0.155488. Thus the original largest-feasible-load reasoning cannot establish a separating threshold. The retained start and clips are empirical controls supported by the initial bite scale and fitted torque range, not a deadline guarantee. No gate was changed to hide this overlap.

At the cleared bottom z=0.010 m, a 1 mm reach sweep gives overlapping buildable level-run intervals covering r=0.659 to 1.122 m. The cylinder spans 0.700 to 1.100 m: near margin 41 mm, far margin 22 mm. At flat initial grade z=0.260 m, the deepest near-wall lip is z=0.089 m with 35 degrees (171 mm deep), and the deepest far-wall lip is z=0.048 m with 50 degrees (212 mm deep). Both pass the plate and outline gates. With the unchanged 75 mm bite guard, both walls build at z=0.185 m, using 35 degrees near and 45 degrees far. A full-depth initial-grade stroke is neither buildable nor a legal first bite.

Offline rechoice used the new config on every saved state of the four x=0.10 jobs: 84 post-cycle states plus four initial states, 88 choices. Each job replays the new load and measured torque history to set its adaptive limit. This does not simulate a counterfactual trajectory. Post-pass states were queried for comparison only. There are 87 selected 35 degree entries and one 45 degree entry.

Actions below are (yaw rad, end m, run m, lip z m); cut is inside-cylinder litres, loads are L m. State N is after cycle N. Rejections count failed attempts, including separate angles.

| Job/state | Action | Entry | Cut L | New L | Old L | Inside % | Rejected |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12358924/20 | (+0.0000, 0.67, 0.25, 0.12182) | 35 | 0.391052 | 0.377674 | 0.447180 | 26.61 | 915 |
| 12358924/41 | (+0.0000, 0.65, 0.26, 0.08173) | 35 | 0.340920 | 0.451553 | 0.650099 | 22.31 | 815 |
| 12358924/55 | (+0.0000, 0.65, 0.26, 0.05424) | 35 | 0.401203 | 0.443218 | 0.798324 | 23.31 | 1010 |
| 12358924/60 | (+0.2241, 0.70, 0.26, 0.12929) | 35 | 0.002241 | 0.186889 | 0.327142 | 1.17 | 1363 |
| 12376486/5 | (+0.0560, 0.67, 0.26, 0.09678) | 35 | 1.643717 | 0.662630 | 0.759311 | 65.12 | 547 |
| 12376486/9 | (+0.0000, 0.67, 0.26, 0.06116) | 35 | 1.302877 | 0.144728 | 0.713433 | 73.90 | 1120 |
| 12373525/7 | (-0.0419, 0.70, 0.26, 0.11323) | 35 | 0.117025 | 0.338734 | 1.001256 | 22.46 | 1450 |
| 12377311/8 | (+0.0419, 0.70, 0.26, 0.11323) | 35 | 0.097547 | 0.442211 | 0.973951 | 25.37 | 1606 |

Late deep choices do not put most predicted cut inside the cylinder: none of states 41 to 60 in 12358924 exceeds 50%. The required states 20/41/55/60 give 26.61/22.31/23.31/1.17%. States 5/9 of 12376486 give 65.12/73.90%. The new score cannot create a cylinder-heavy stroke when the candidate set and gates do not admit one. Full-resolution excavation success remains unverified.

Centre dependencies were searched across tracked files. Active centre literals were changed in scene.json, both heuristic notes and the heuristic centre/floor/apron/runout tests. target.py, metrics.py, heuristic.py, cylinder_episode.py, cylinder_check.py and recording.py derive their geometry from the supplied config. bed.py and benchmark.py retain machine-relative physical strokes. target.json and lip_pilot.json inherit first-study configs rather than scene.json and already remain at [0.1,0]. First-study planning, study, simulate, synthetic, validation and lip-pilot centre consumers are unchanged. Historical 0.15-centre records and unrelated 0.15 radii, depths and removal heights remain.

Full tables, exact rejection reasons, fits, scripts and centre searches are in:
`/private/tmp/claude-501/-Users-farhad-work-personal-cnstrction-rob/12ca5789-bd36-4f6c-99e4-72e513010395/scratchpad/codex/b5_fix6/`
Authoritative tables are `load_report.md`, `rechoice_report.md`, `reach_report.md` and `centre_dependencies.md`. `loads.json` contains all 221 measurements; `feedback_replay.json` contains the final measured-history limits. Intermediate diagnostic files are not final validation.

#### Final CPU and offline validation of the local-load rule, 2026-12-15

With the same candidates, terrain, adaptive limit and gates, cylinder-primary scoring increases predicted cylinder cut in nine of ten replay comparisons and ties in one. The ratios range from 1.000 to 31.671. At deep 12358924 states 20/41/55/60 the new versus floor-only inside-cylinder cuts are 0.391052/0.131673, 0.340920/0.099651, 0.401203/0.012668 and 0.002241/0.002177 litres. This supports an exact floor tie-breaker instead of a tunable secondary weight. It does not satisfy a majority-inside condition on late terrain. `score_report.md` and `score_ablation.json` contain the ten comparisons.

The final-code coarse shallow episode used centre [0.1,0], 19,200 particles, 40 mm particle spacing, 10 MPM iterations and the unchanged 16-cycle budget. The CPU harness bypasses only Episode's CUDA assertion in memory; all other assertions remain active. It stopped after two cycles:

| Cycle | Fill % | Removed kg | Entry degrees | Load L m | Limit before / after | Stick Nm | Cut error mm | Feasible / valid |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| 1 | 6.991479 | 5.866667 | 35 | 0.699667 | 0.700 / 0.770 | 278.043 | 3.588 | true / true |
| 2 | 0.119368 | 4.373333 | 35 | 0.724342 | 0.770 / 0.847 | 319.224 | 5.876 | true / false |

Cycle 2 fails `bucket_wall_passage`: 0.106666669 kg, one coarse particle, is 3.2258075% of peak cavity mass, above the unchanged 1% gate. The episode stops at `cycle_failed` with `task_success=false`, despite fill below 2%. This is a simulation validity failure, not a soil result. The raw empty-bucket post-removal momentum flag is also preserved; the pre-existing R9 rest rule excludes that zero-denominator diagnostic, so `rest_valid_physics` is true. No validity rule was altered. Total removed mass is 10.240000248 kg.

Fresh final-code rechoices exactly reproduce every chosen field and rejection row for both coarse cycles. Fill, angle, load, torque, feedback and energy ledgers recompute exactly; particle-count removal matches within 1e-9 kg. Report-only preserves the summary and exits 1. Evidence: `coarse_final/`, `coarse_validation.json`, `coarse_validation.out` and `coarse_report_only.out`. This verifies the code path and failure propagation, not full-resolution qualification. No new GPU episode ran.

The 64 first-study compatibility cases match HEAD 26580c5 bit for bit, including the optional entry defaults. Focused new-rule tests passed 12/12 in 1.66 s, and the saved-trench checks passed 2/2 in 30.72 s. The full CPU selection and final scope-check results follow below.

The exact seven-file Batch 5 CPU pytest selection completed: 1 failed, 140 passed, 3 deselected in 1943.87s (0:32:23). It exits 1 solely for the known HEAD failure `tests/test_earth_hole_robot.py::test_controller_matches_the_cpu_reference_on_its_own_clock`, an energy-sum difference of 2.50349785e-7 J against the unchanged 1e-9 tolerance. All 70 tests in `tests/test_earth_hole_v2_heuristic.py` passed within that selection, including the CPU CLI episode test. The added tests cover the true-cylinder yaw span, cylinder-primary scoring, the local-ground load and 35/45/50 entry-failure ordering. `test_cpu_final.out` is the complete log.

The final source/config/test hashes match the bytes used for this validation. The pre-existing SPECS edit is byte-identical to the initial snapshot. Original PROGRESS.md and RUNBOOK.md byte prefixes are unchanged; heuristic config edits affect only notes. The git index remains empty and `git diff --check` passes. The only modified paths are the authorized files and the untouched pre-existing SPECS edit. No remote machine, package installation, staging, commit or push was used. `final_checks.out` records the branch, HEAD, preservation checks and final `git status --short`.

#### GPU reruns at centre x = 0.10 after review round 7, 2026-12-15

Commit `f847e79`, CPU tests skipped (run on the Mac before the commit), outputs
on Narval scratch, Mac copies checked by file list and size.

Shallow hole, job 12430169, 40 min: passed. 14 cycles, all feasible with valid
physics, fill 1.89 %, 51.9 kg removed, 638 J per kg. Highest stick torque
840 Nm and largest cut-deadline error 27.9 mm (cycle 7). This is slower than
the pass at x = 0.15 (7 cycles, 468 J per kg).

Deep hole, job 12430170, 2 h 30 min: the cylinder passed the 2 % rule at cycle
79 (fill 1.66 %, 215.3 kg removed, 859 J per kg), but cycles 6, 12 and 51 were
infeasible, so the episode counts as failed (`task_success` false, exit 1).
Physics stayed valid in every cycle. The 45 degree entry was used once
(cycle 28).

| Cycle | Fill after (%) | Removed (kg) | Lip z (m) | Load (L m) | Limit in force (L m) | Peak stick torque (Nm) | Error at cut deadline (mm) | Feasible |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 74.55 | 7.54 | 0.178 | 0.667 | 0.700 | 530 | 12.4 | yes |
| 4 | 52.93 | 4.82 | 0.142 | 0.918 | 0.932 | 765 | 21.6 | yes |
| 6 | 44.07 | 5.11 | 0.107 | 0.698 | 0.706 | 997 | 33.1 | no |
| 12 | 33.43 | 6.00 | 0.086 | 0.341 | 0.446 | 1044 | 34.1 | no |
| 28 | 30.50 | 6.44 | 0.057 | 0.066 | 0.200 | 448 | 15.2 | yes |
| 40 | 8.50 | 3.58 | 0.036 | 0.239 | 0.300 | 845 | 28.5 | yes |
| 51 | 7.83 | 5.13 | 0.019 | 0.057 | 0.325 | 1038 | 37.5 | no |
| 60 | 3.47 | 1.72 | 0.026 | 0.100 | 0.476 | 431 | 14.4 | yes |
| 70 | 2.64 | 1.34 | 0.021 | 0.128 | 0.576 | 453 | 14.3 | yes |
| 79 | 1.66 | 1.19 | 0.004 | 0.101 | 0.927 | 409 | 13.9 | yes |

Moving the centre back made the far bottom reachable: the hole now reaches the
2 % rule, against a 6 % stall at x = 0.15. The load number measured from local
ground did not keep the stick torque under the deadline limit. Cycle 51 read
L = 0.057 at 1,038 Nm, as review round 7 warned. With the old load number the
x = 0.15 run had no infeasible cycle in 100.

Diagnosis (read-only, CPU, 314 recorded GPU strokes over ten jobs, five of
them infeasible at 961 to 1,044 Nm):

- The heavy strokes put the lip below every earlier lip along the whole run
  (cycles 4, 6, 12, 40 and 51 of job 12430170, 16 to 28 mm lower). Across all
  jobs, the 38 such strokes after cycle 1 have a median of 698 Nm and include 4
  of the 5 infeasible strokes; the other strokes have a median of 484 Nm. The
  soil under those lips had already moved 22 to 80 mm, so it is not intact soil.
- As a torque predictor, the new load number is the weakest tested (AUC 0.57);
  it lets 1 of the 5 infeasible strokes be rejected. The old load number
  (depth below the original grade) rejects all 5 when the limit rule is
  replayed, but reads thin late strokes heavy (it would have rejected feasible
  cycles 52 to 55 here).
- A hybrid load number rejects all 5 and the fewest feasible strokes (AUC
  0.94): depth below the original grade when the lip goes at least 5 mm below
  the lowest earlier lip, otherwise depth below the local ground. Offline
  rechoices on states 5, 11, 40 and 50 pick lighter strokes that still cut
  inside the cylinder; states 60 and 70 pick the recorded strokes.
- Cycle 28: the 45 degree entry started at radius 1.09 m and cut down through
  the far rim; 7.70 kg fell into the cylinder, 78 % of it from beyond the far
  wall, while the stroke removed 6.44 kg, only 0.08 kg of it from inside. The
  score counts the cut but not the soil pushed in.
- Late strokes never start beyond 0.93 m, although 32 to 37 % of the remaining
  work lies at radius 0.90 m or more; the hole still passed.

Next steps wait for a user decision on the load number.

### Flow valves and elastic phase times, 2026-12-15

Implemented an opt-in speed servo and per-world device progress clock for
second-study shallow/deep heuristic configs. The default PD control kernel
and its pressure/work bookkeeping remain unchanged. Position correction
is 400/s; the clock slows between 10 and 20 mm lip error and each motion
phase has a 2x nominal duration cap. Actual and nominal phase durations
are recorded in motion metrics and cycle ledgers. Earlier bed, lip and
first-study configs retain PD. The chooser and load gate were not changed.

A pure 1000 Nm external stick torque gives 2.322 mm steady lip lag in the
new mode versus 20.107 mm in PD at the test pose; the latter matches its
analytical joint lag. Both 1.25 ms and 0.625 ms rigid steps settle without
sustained oscillation. The sampled rigid model remains stable at twice the
chosen position gain over 1364 replay-path poses. Unloaded timing remains
nominal. A blocked world stalls and fails at 2x while an independent world's
clock finishes at 1x. Nine focused CPU tests pass. All 64 first-study
compatibility cases and the deterministic 960-row PD cycle history and
metrics match HEAD ec6c36a bit for bit. Full-resolution coupled stability
and CUDA graph replay are not established by these CPU checks.

Added `replay_strokes.py` and the Narval replay job for paired PD/flow runs
of deep cycles 6, 12, 51 and light control 60. It restores particle positions
and removal flags, parks at the previous yaw, rests for 1 s and runs the
recorded action and entry angle. The output explicitly calls this an
approximate restart and reports the original PD cut error for comparison.
No GPU job was submitted and no new physical result is claimed.

The matched 19,200-particle CPU coarse stroke completed with feasible, valid
physics in both modes. PD versus flow cut error is 3.588/0.456 mm, maximum
tracking error 13.841/2.035 mm, peak stick torque 278.043/323.018 Nm, removed
mass 5.867/5.440 kg and estimated energy 2259.886/2255.311 J. All three phase
times remain nominal at 2.5/3.0/3.0 s, with two additional 1 s removal holds.
The PD dig and post-removal particle/state/history arrays and metrics match
HEAD ec6c36a exactly. Final-code metrics recompute exactly from both saved
histories. This is code-path evidence only. The nine focused tests pass;
CUDA graph execution and the full-resolution GPU replay remain unverified.

One integration fix is pending permission to extend the file scope:
`simulate.py` cannot currently plot/export a stretched cycle because it
subtracts arrays of actual and nominal length. The 1601-versus-801 sample
failure and a tested in-memory repair are in the evidence folder. The
prepared patch has not changed the out-of-scope file. The standalone replay
module avoids that plotting path; the full cylinder-episode integration
must not be marked ready yet. Finished worlds also hold on the shared soil
clock while slower worlds finish, so clock independence does not imply
independent terminal soil times in a multi-world batch.

The full Batch 5 CPU selection plus the initially collected seven execution
tests completed with 147 passed, 3 deselected and only the known controller
energy-sum failure (2.50349785e-7 J) in 1954.88 s. The final nine-test execution
file is checked separately. The one-cycle CLI episode matches the standalone
flow result and writes the new phase-duration ledger. A coarse replay-restore
check also preserves all 170 removed particles across reset and a coupled
step, with all three flag copies agreeing. Evidence and the read-only reviewer
prompt are in scratchpad/codex/b5_exec. Protected files and original doc
prefixes remain unchanged, syntax/diff checks pass, and the index is empty.

Final execution-only validation: 9 passed in 25.57 s. The export patch remains
unapplied pending the requested scope extension; full-resolution replay and
actual CUDA capture remain unverified.

### Stretched-cycle export completed, 2026-12-15

The user approved the two-function `simulate.py` scope extension. It is now
applied, superseding the pending export blocker above. Saved references and
plots use the executed clock, and unreached deadlines are represented as
null. Cylinder episodes already use this exporter; the replay job now saves
its dig and both holds through it too, retaining its comparison outputs.

All 12 execution tests pass in 30.35 s, including the 1601-versus-801 sample
blocked-arm case and both real orchestration/export paths with stubbed soil
and choice. The plot was also inspected. Fresh first-study comparisons again
match all 64 cases, and the PD air history and metrics match HEAD exactly.
PD trajectory, plot and config export bytes are identical to HEAD's exporter
on the same input; metadata differs only in creation time. No controller,
soil, chooser or config behavior changed in this follow-up. CUDA capture,
full-resolution restart fairness and independent terminal soil times in a
multi-world batch retain the limitations already stated above.

### GPU replay of the overloaded deep strokes, 2026-12-15

Narval job 12466462 (A100, 1 h 24 min, exit 0) ran the CPU selection first:
153 passed, 3 deselected. It then restarted from saved soil states of deep job
12430170 and ran the recorded actions of cycles 6, 12, 51 and 60 once in PD
with fixed times and once in flow mode with stretching times. Output is in
`results/earth_hole_v2/replay_strokes_12466462/` (125 files, copy verified).
The restart is approximate: it keeps particle positions and the removed mask,
starts the arm at park and rests the bed for 1 s.

| Cycle | Recorded cut error mm | PD cut error mm | Flow cut error mm | PD peak stick Nm | Flow peak stick Nm | PD removed kg | Flow removed kg | PD energy J | Flow energy J |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 33.1 | 33.1 | 3.6 | 983 | 992 | 5.18 | 5.74 | 2741 | 2854 |
| 12 | 34.1 | 31.7 | 4.4 | 1048 | 1098 | 5.85 | 6.29 | 2944 | 2990 |
| 51 | 37.5 | 35.4 | 4.7 | 982 | 1202 | 5.05 | 5.62 | 3060 | 3150 |
| 60 | 14.4 | 14.7 | 1.5 | 431 | 453 | 1.82 | 1.88 | 2514 | 2539 |

The PD reruns land within 2.4 mm of the recorded errors and fail cycles 6, 12
and 51 on `deadline_missed` again, so the restart is fair. In flow mode all
four strokes are feasible and valid, with maximum tracking error 5.0 mm or
less. The clock rate never dropped below 1 and the pump scale never below 1:
the lip error stayed under the 10 mm threshold, so phase times stayed at
2.5, 3 and 3 s. The stiffer servo alone removed the misses. No torque,
pressure or flow limit was reached in either mode.

Chatter check on the stick during the cut: the joint speed never changes sign
in either mode. Torque ripple above about 20 Hz is larger in flow mode (8 to
11 Nm RMS against 2 to 6 Nm in PD, peak to peak up to 202 Nm against 115 Nm),
with its dominant content at 10 to 18 Hz in both modes, which points to the
soil rather than the servo. I judge this acceptable and keep the position
gain at 400/s.

The 1 s rest before each stroke reports `unaccounted_soil_momentum` in both
modes (momentum residual fraction about 5e8 over a near-zero reference,
kinetic energy 9e-7 J, bed settled). This is a restart artifact of starting
from zero particle velocities; the strokes themselves report valid physics.

### Full episodes in flow mode, 2026-12-15

Commit `e1226f7`, Narval jobs 12474212 (shallow, 43 min) and 12474213 (deep,
1 h 19 min), both exit 0, tests skipped (they passed in job 12466462), deep
without video. Copies verified: 444 and 596 files.

Shallow hole (0.3 m by 0.10 m): 16 of 16 cycles used, every one feasible and
valid. Final fill 2.04 %, best 2.04 %, against the 2 % pass line, so the hole
did not pass on the cycle budget. Removed 51.1 kg at 724 J per kg. Fill rose
between some late strokes (2.35, 2.75, 2.86 % for cycles 12 to 14), so soil
falls back in. The PD run on the same code passed in 14 cycles at 1.89 %.

Deep hole (0.4 m by 0.25 m): 42 cycles, every one feasible and valid, stopped
at 8.64 % fill on `no_feasible_stroke`. All candidates of the last choice were
rejected by the load gate (1,343 load-limit rejections over the episode). The
gate limit had fallen to its 0.20 floor after cycle 42 drew 858 Nm against the
711 Nm target, while the remaining strokes read L near 0.95. Removed 143.5 kg
at 686 J per kg. Smallest soil depth under the bucket path 0.201 m.

Over the 58 flow-mode strokes the cut-deadline error follows the peak stick
torque at 0.0036 mm per Nm (correlation 0.928), against 0.0313 mm per Nm under
PD. The largest values were 1,118 Nm and 4.3 mm. The 711 Nm torque target in
the load gate came from the PD lag (30 mm at about 966 Nm). Under flow mode the
30 mm limit would need about 8,000 Nm, far above the 1,500 Nm stick limit, so
the target no longer protects the arrival check and now ends the deep episode.
The phase-time stretch never engaged in either episode.

### Filtered early curl implementation, 2026-12-16

The flow-mode load target is now 1200 Nm, 80% of the stick limit. The PD gate
retains 711 Nm. The shallow budget is 20 cycles and the deep budget remains
100. Idle power remains zero. The chooser, soil model and first-study
configuration are unchanged.

During a cut, a device-local 50 ms first-order filter monitors the magnitude
of delivered stick torque. At 1200 Nm it switches that world to a prebuilt
curl from the nearest earlier buildable exit. The template's rising arc,
0.12 m lift, park blend and 3 s curl duration are retained. Branches pass the
existing motion checks. A missing earlier exit leaves the cut running and is
recorded. Cut arrival is measured at the exit; curl arrival, tracking and
stretch limits follow the selected branch. Removal and cycle counting use
the ordinary episode path. The ledger and plot mark the trip and actual exit.
An early curl feeds 1500 Nm back to the gate, so its proposed next load is
70.297% of the attempted load before clips and the growth cap.

Offline filtering of the four GPU flow replay histories changes cut torque
peaks from 992.38/1097.57/1202.32/453.49 Nm to
951.92/1085.85/1181.54/412.58 Nm. Cycle 51 has 20 raw threshold crossings
and none after filtering. The filter passes 30.34% to 17.43% of the amplitude
at 10 to 18 Hz. A CPU device-kernel test rejects a 5 ms, 1500 Nm spike on a
1100 Nm baseline: filtered peak 1138.07 Nm. A sustained 1500 Nm load trips
at 15 ms and 1203.67 Nm. A separate world with no exit continues cutting and
records that condition.

The replay actions build 40/42/46/47 curl branches, rejecting 30/32/35/32
through the existing checks. Candidate and buildable exit gaps are at most
9.97 mm in those four cases. Extra construction time is 0.283 to 0.304 s per
stroke on this CPU. Earlier rejected regions have no available escape;
other strokes can have larger fallback gaps. The selected jump distance and
all branch rejections are recorded rather than hidden.

GPU execution, CUDA recapture and full-resolution early-curl soil behavior
remain unverified. No new GPU episode or cluster command was run.

Compatibility against HEAD e56a518 is exact for all 64 first-study cases,
the 960-row deterministic PD air history and metrics, and the 6800-row
coarse flow history and all metrics without the early-curl key. The latter
also matches all post-removal particle/state arrays. Maximum history
differences are zero. The PD controller kernel itself is unchanged.
The branch-construction optimization preserves all 175 replay branch
references and 1750 arrays exactly while reducing build time to the
0.283 to 0.304 s reported above.

The final coarse CPU trip case passes with all assertions active except the
in-memory CUDA assertion bypass. At the deliberately lowered 260 Nm threshold,
it trips at 3.99625 s and 260.9673 Nm after 49.0507% of the nominal cut path.
Its plan jumps back 8.7046 mm. Cut arrival error is 6.6843 mm, maximum tracking
error 7.0313 mm, and curl duration 3.000 s. It is feasible and valid, removes
0.106667 kg, and estimates 2296.020903 J of pump energy. The next load limit is
0.4918448 L m from an attempted 0.6996666 L m. The ledger, exact pre-trip
reference samples and marked plot are verified in `b5_curl/full_final/coarse_2600/`;
`trip_validation.json` includes the measurements and source-hash check.

The configured 1200 Nm coarse CPU cycle also passes without an early curl:
5.440000 kg removed, 2255.311176 J estimated pump energy, 10.5 s including
rests, and feasible/valid. Maximum dig tracking error is 2.0350 mm, and
constructing its 34 branches adds 0.2047 s.

The final requested CPU selection completes in 3116.17 s with 157 passed,
2 failed and 3 GPU cases deselected. All six early-curl cases and twelve
existing execution cases pass. One failure is the known controller energy
sum difference of 2.50349785e-7 J. The other is the heuristic gate test's
uncapped expectation, now exposed by the 1200 Nm target: the unchanged
growth cap correctly gives 0.77 L m rather than 1.039024 L m. That test is
outside the authorized edit scope, so its one-line correction remains a
proposed patch in the scratch evidence folder. The corrected assertion
passes in a scratch copy. `git diff --check` passes. Full GPU execution and
the 20/100-cycle episodes still require verification.

Follow-up, 2026-12-16. The orchestrator applied the one-line gate-test
correction above; the heuristic gate test passes. A fresh Claude review found
no blockers. Following its suggestions, the graph recapture after the reference
arrays grow now runs inside `wp.ScopedDevice`, like the first capture, and a
GPU smoke config (`configs/earth_hole_v2/early_curl_smoke.json`, trip at
600 Nm, three cycles) checks the trip, jump and recapture under graph replay.
`scripts/narval/heuristic_shallow.sbatch` takes `EARTH_HOLE_CONFIG` and
`EARTH_HOLE_RUN_NAME` overrides for it.


### Early curl escape repair, 2026-12-17

`dig.early_curl_branches` closes while lifting the lip at the exit radius,
then retracts to park after the lip reaches its selected lift height. For
each exit it searches closing fractions in 5% steps across three heights:
the cut entry height, 0.12 m higher and 0.24 m higher. It keeps the greatest
passing closing fraction, breaking ties with the lowest lift. Extra lift
lets the bucket close sooner in time; lower lifts preserve exits near full
reach. Retraction starts only after the lip is above the stroke top.
It checks the underside and back against the rasterized cut so far and
protects their exit heights, allowing for outward movement up a 50 degree
bank, the steepest template entry. During retraction the fixed-pitch escape
bounds this height constraint so elevated back-wall points can descend to
park. This conservative constraint matters because banks behind the bucket
can rise above the stroke top. Every accepted path passes unchanged
`motion.build` gates. A zero fraction retains the safe fixed-pitch escape.
This searches one path family; it is not a global trajectory optimum.

All 65 recorded strokes and all 4,029 exits were measured using each saved
`ground_profile_m`, with the nominal cut prefix and every controller sample.
Coverage minimum / median / maximum is 100 / 100 / 100%. No stroke exceeds
the 5 mm body limit: worst complete-path intrusion is 3.299948 mm, equal to
the nominal-cut maximum; worst branch-only intrusion is 3.166611 mm. Median
per-stroke maximum is 0 mm. Lip overrun past the inner end and inward travel
below the stroke top are zero within roundoff. Maximum inward travel below
saved local ground is 0.764825 mm, entirely above the stroke top where local
ground is higher. These are planned-geometry measurements, not loaded
execution of every exit.

The lift adds closing at 2,941 exits. Interpolating pitch between controller samples at the first
stroke-top crossing, its minimum / median / maximum is
-0.831664 / -0.425338 / +0.348567 rad. Only
637 of 4,029 exits (15.81%) are
level or closed upward then. The 839 exits already above top are measured
at their starting pose; among 3,190 exits that cross from below,
637 are
level. The level-at-top aim remains unmet for most exits. Per-exit pitch,
level flag and closing fraction are retained in the validation ledger.
Short lifts and constrained early exits can retain zero added closing.

28 strokes use 3 s branches and
37 use 4 s branches.
Rate/acceleration failures retry the entire stroke at 4/3 duration, rounded
to controller steps; geometry failures try less closing. Every exit in one
stroke has the same duration, exposed as `early_curl_duration_s`, with the
existing 2x execution deadline. Nominal references and controllers are
unchanged. `early_curl_peak_stick_before_trip_nm` includes the observation
that triggers the trip, through sample `trip_step - 1`, and excludes the
first branch command. The full-cycle stick peak still includes its 1500 Nm
switch transient; the pre-trip field is null when there is no trip.

The 19,200-particle CPU diagnostics use 40 mm spacing and ten MPM iterations.
Both tripped cycles are feasible and physically valid. The natural 260 Nm
early trip at 3.99625 s and 49.0507% of the cut removes
0.533333 kg, compared with 0 kg for the fixed-pitch lift. Peak tracking
error is 7.031 mm and pre-trip stick peak is
323.018 Nm. The controlled late trip at
5.20000 s and 98.1066% of the cut removes
5.333333 kg, compared with 5.013333 kg fixed-pitch. Its tracking peak
is 4.843 mm and pre-trip stick peak is
323.018 Nm. The late harness delays eligibility
to 90% of nominal cut time, then applies the real 80 Nm threshold. It is
not a naturally late overload. Both executed branches last 3 s. The 1200 Nm
nominal cycle does not trip, removes 5.440000 kg, and has
2.035 mm maximum tracking error.

`cylinder_episode.stop_reason` now receives the cycle's early-curl flag and
skips `no_soil_removed` for a trip. Physics, settling, hole-pass and budget
stops remain active. The real 260 Nm fixture completes two feasible, valid
cycles. Its load limit falls to 0.491845 L m; cycle 2's selected load is
0.486256 L m versus 0.699667 L m initially, and it removes 3.733333 kg.
A separate zero-mass
fixture uses the real chooser and ledger with stubbed physics/removal:
cycle 1 removes 0 kg, continues, and reduces the limit from 0.700 to
0.459743 L m. The next selected stroke's load falls from 0.654 to 0.327 L m,
with its lip 25 mm shallower. Both zero-mass cycles count toward the budget.

`simulate.plot_cycle` fixes the production rest-after crash. At yaw zero
an empty bucket can have a plan-view world-y span near 1e-24 m. Equal aspect
collapses that axes transform, and `tight_layout` fails while inverting it.
Before layout, any axis span below 1 mm is widened to its centre plus or
minus 1 mm. The saved empty yaw-zero rest renders without a monkeypatch,
and the regression test exercises that span directly. Plot pixels change
where padding is applied; physical export arrays are unchanged.

The smoke config keeps 550 Nm. Rechecking recorded smoke 12572201 cycle 1
against the final branch set gives 106 samples above threshold and a
predicted trip at 3.91125 s, exit 3107, 43.8271% of cut length, and an
8.8103 mm backward jump. This is an offline trace check, not a new GPU run.

Exact comparisons to the preceding repair match 650 nominal reference
arrays, 64 first-study cases, 9 PD air arrays, 26 no-key flow arrays,
27 post-removal arrays and 121 non-timing non-trip export/state arrays.
Physical metrics match; non-trip ledger comparisons exclude only branch
build timing, count, rejections and duration. All 31 unique cases in the
two v2 execution/early-curl test files pass across partitioned CPU runs.
`git diff --check` passes. No nominal reference, PD control, first-study
source or motion/config limit changed.

GPU graph replay, full-resolution curls, naturally late overloads, loaded
clearance at every exit and full 20/100-cycle episodes remain unverified.
Results are read-only; nothing is staged, committed or pushed.

### GPU runs at commit aebf4c7 (1,200 Nm gate, early curl, shallow budget 20), 2026-12-16

Narval jobs 12572201 (smoke), 12572202 (shallow) and 12572203 (deep), all exit
0, tests skipped (76 passed on the Mac at this commit). Copies verified: 50,
390 and 932 files. These runs used the original escape arc of `aebf4c7`, not
the repaired escape described above.

Smoke (trip lowered to 600 Nm, 3 cycles): all feasible and valid, but no trip.
In cycle 1 the filtered stick torque passed 600 Nm only from 3.922 to 3.993 s,
where every exit had failed to build (31 of 55 exits rejected, mostly
"Unreachable or near-singular tool path"). This led to the escape repair above.

Shallow hole: passed after 14 cycles at 1.36 % fill, every cycle feasible and
valid, 58.4 kg removed at 589 J per kg (724 J per kg in the 711 Nm flow run,
638 in the PD run). The gate limit rose to its 1.40 cap; the largest stick
peak was 801 Nm and the largest cut error 3.1 mm. No early curl.

Deep hole: passed after 66 cycles at 1.77 % fill, every cycle feasible and
valid, 259.4 kg removed at 683 J per kg. Smallest soil depth under the bucket
path 0.148 m. This is the first passing deep episode. The early curl fired
naturally four times, all on GPU graph replay:

| Cycle | Filtered stick at trip Nm | Cut done | Jump mm | Removed kg | Max tracking mm |
|---|---:|---:|---:|---:|---:|
| 7 | 1,200.3 | 83 % | 5.1 | 2.98 | 6.4 |
| 11 | 1,201.3 | 94 % | 3.3 | 6.31 | 6.0 |
| 16 | 1,200.5 | 97 % | 0.5 | 4.30 | 5.5 |
| 25 | 1,202.5 | 95 % | 5.8 | 5.24 | 5.7 |

The ledger's full-cycle stick peak on those cycles (1,267 to 1,323 Nm) includes
the one-sample spike at the switch. The final review compared the repaired
escape with this arc on the 2,500 exits where the arc builds: both stay within
2.96 mm of body intrusion, the arc moves the lip inward up to 5.6 mm below the
stroke top, and at the stroke top the arc is curled further (median 0.46 rad
against 0.16 rad for exits at 90 to 100 % of the cut). Coarse CPU soil kept on
a late trip shows no real difference (5.12 kg arc, 5.33 kg repaired).

### Hybrid early curl escape, 2026-12-17

`dig.early_curl_branches` prefers the original arc when its body clearance,
lip limits and unchanged motion gates pass, otherwise retaining the lift.
The arc explicitly allows up to 10 mm of inward lip travel below the stroke
top, with no inner-end overrun. Branches record their shape; cycle metrics
and the existing cylinder ledger copy report `early_curl_shape`.
Both shapes share one duration per stroke. Rate retry now depends on losing
an exit or the best fallback lift closing fraction, not any rejected option.

All 65 recorded strokes and 4,029 exits have 100% coverage: 2,599 arcs
(64.51%) and 1,430 lifts (35.49%). Worst body intrusion is 3.300 mm overall
and 3.167 mm on the branch, unchanged to reporting precision. Worst inward
lip travel is 5.708 mm; inner-end overrun is zero under both the stroke top
and saved local ground. Pitch medians at the top, for cut-position bands
0-40 / 40-60 / 60-80 / 80-90 / 90-100%, change from
-0.647 / -0.421 / -0.192 / 0.030 / 0.162 rad to
-0.646 / -0.337 / -0.094 / 0.193 / 0.450 rad.
Four-second strokes fall from 37 to 36; the other 29 use three seconds.

Coarse CPU diagnostics are feasible and valid: a natural 180 Nm early lift
at 38.53% cut removes 0 kg with 2.314 mm peak tracking error; the controlled
late arc at 98.11% removes 5.120 kg with 4.843 mm peak error. The late harness
delays eligibility to 90% of cut time and uses an 80 Nm threshold.
At 260 Nm the hybrid takes an arc at 49.05% cut and removes 0.107 kg versus
0.533 kg for HEAD's lift, with identical pre-trip histories. Its next cycle
is feasible and valid and removes 2.987 kg after the load limit shrinks.

Exact comparisons preserve 650 nominal arrays, 64 first-study cases, 9 PD
arrays, 26 no-key flow arrays, 27 post-removal arrays and 121 non-timing
non-trip export/state arrays. The non-trip ledger differs only in build
timing and the new null shape field. All 35 cases in the two v2 test files
pass across partitioned CPU runs, including continuation and plot checks.
The trip assertions were rechecked on the fresh, source-hash-matched output
after correcting their expected shape to arc. `git diff --check` passes.
GPU replay, full-resolution soil, loaded clearance at every exit and full
20/100-cycle hybrid episodes remain unverified.

### Hybrid escape on the GPU, 2026-12-17

Narval jobs 12588937 (smoke, 550 Nm trip, 3 cycles) and 12588938 (deep hole,
1,200 Nm), both at commit `b4b702f` with tests and video skipped. Results are
in `results/earth_hole_v2/early_curl_smoke_12588937` and
`results/earth_hole_v2/heuristic_deep_12588938`; both copies match Narval file
by file and byte count.

Smoke: cycle 1 tripped at 43.8 % of the cut and took the lift. It kept
0.41 kg, its cut error was 4.4 mm, and it was feasible and valid. Cycles 2 and
3 ran normally (4.40 and 3.11 kg) after the gate shrank the load limit from
0.70 to 0.47 L m. Stop reason cycle_budget, 7.92 kg removed, 885 J per kg.

Deep: the hole passed at cycle 57 with 1.92 % fill, every cycle feasible and
valid. It removed 239.5 kg at 608 J per kg. The earlier pass (job 12572203,
arc only) took 66 cycles, ended at 1.77 % and used 683 J per kg.

| Cycle | Cut fraction | Shape | Filtered stick at trip | Peak before trip | Kept |
|---:|---:|---|---:|---:|---:|
| 9 | 0.861 | arc | 1,201 Nm | 1,285 Nm | 4.22 kg |
| 13 | 0.975 | arc | 1,201 Nm | 1,266 Nm | 6.54 kg |
| 18 | 0.988 | arc | 1,200 Nm | 1,232 Nm | 5.01 kg |
| 20 | 0.948 | arc | 1,203 Nm | 1,414 Nm | 5.78 kg |

All four natural trips came late in the cut and took the arc. They kept 4.2 to
6.5 kg, against 3.0 to 6.3 kg for the four arc trips of job 12572203. The only
lift trip on the GPU so far is the smoke cycle at 44 %, which kept 0.41 kg.
Retention by shape below 60 % of the cut therefore rests on one GPU stroke.
Cycle 18 shows 1,500 Nm peak stick, the one-step spike at the switch; its
peak before the trip was 1,232 Nm.

The two deep runs diverge from cycle 2 (peak stick 467 against 469 Nm, same
stroke), and the chooser picks different strokes from cycle 3. Both cycles are
untripped, and the CPU comparisons showed untripped strokes unchanged bit for
bit between the commits, so the cause is most likely GPU run-to-run float
differences. This was not investigated further. The smallest soil depth under
the bucket path over the episode was 0.143 m (0.147 m in job 12572203). The
final cone extent is x -0.50 to 0.62 m, y -0.60 to 0.60 m. The branch body
intrusion against saved ground was checked when the branches were built
(at most 3.3 mm planned); it was not recomputed from the GPU soil.


### Second-design numerical sensitivity harness, 2026-12-17

Implemented Batch 6 step 1 only in `numerics_v2.py`: ten cases including a
nominal repeat, each with the frozen first stroke from shallow job 12572202
and an independent shallow episode of at most 20 cycles. Reporting handles
partial cases, flags fill changes over two points, shows qualified repeat
spread and remeasures nominal particles on a 10 mm metric grid. Bed geometry
gives capacities of 65,536 cells at 40 mm and 131,072 at 30 mm. The Narval array
writes to scratch, with no tests or video. Estimated total is 11.75 GPU hours;
per-case runtime caps total 16.75 hours. No freeze was performed.

Coarse CPU strokes (40 mm particles, ten iterations) are feasible, valid and
settled. Nominal removes 2.986667 kg at 2,343.101 J and 36.7764% fill; seed 1
removes 5.546667 kg at 2,399.380 J and 48.3597% fill. The finer metric reads
nominal at 35.2829%. All 86 nominal arrays match the pre-change stroke byte
for byte; physical metrics match excluding build timing. These are CPU
diagnostics, not GPU qualification.

The new test passes in 2.54 s; heuristic and early-curl regressions pass
70 and 23 tests. Every override, all ten array indices, `bash -n` and
`git diff --check` pass. Existing source/config files and earlier doc entries
are unchanged. Evidence and the reviewer prompt are in `codex/b6_sens`.
No remote machine was contacted, no package installed, and results remain
read-only. GPU execution, graph behavior, repeat spread and the numerical
pass-rule conclusion remain open.

### Second-design numerical sensitivity on the GPU, 2026-12-17

Narval array job 12614390 at commit `1762d32`, 10 cases, each one frozen
stroke (shallow job 12572202 cycle 1) and one full shallow episode. Results in
`results/earth_hole_v2/numerics_12614390`, copy checked file by file; the
table is its `numerics.md`. Nine tasks completed; `ppc_64` failed.

| Case | Stroke fill change | Cycles | Final fill | J per kg | Episode s per cycle |
|---|---:|---:|---:|---:|---:|
| nominal 40 mm | 0 | 13 | 1.43 % | 567 | 123 |
| nominal repeat | 0.00 | 12 | 1.72 % | 549 | |
| coupling 2.5 ms | -5.55 pp | 14 | 1.73 % | 616 | 182 |
| 100 iterations | -0.92 pp | 13 | 1.69 % | 591 | 175 |
| 30 mm grid | -1.07 pp | 8 | 1.18 % | 408 | 163 |
| seed 1 | -0.89 pp | 13 | 1.79 % | 564 | |
| seed 2 | -1.44 pp | 13 | 1.83 % | 584 | |
| graphs off | 0.00 | 11 | 1.74 % | 536 | 194 |
| refined (30 mm, 2.5 ms, 100 it.) | -2.28 pp | 9 | 0.98 % | 430 | 388 |

Every valid case passed the 2 % rule. Final fill spans 0.98 to 1.83 %, 0.85
points, against a repeat spread of 0.29 points. The single frozen stroke, a
mid-episode fill near 44 %, moves by more than 2 points under the 2.5 ms step
(-5.5) and the refined setting (-2.3); the report flags these. The largest
effect is on the cost of the hole, not on pass or fail: both 30 mm runs pass in
8 or 9 cycles at 408 to 430 J per kg, against 11 to 14 cycles and 536 to 616 J
per kg at 40 mm. A 30 mm grid costs 1.3x per cycle; the refined setting 3.2x.

`ppc_64` (40 mm grid, 10 mm particles) is invalid on its first stroke:
0.27 kg, 2.8 % of the bucket's soil, passed through the closed bucket walls
(`bucket_wall_passage`). Ten millimetre particles on a 40 mm grid leak through
the bucket; the 30 mm grid with the same particles does not.

Run to run: the frozen stroke is bit for bit identical on the GPU, graphs on
or off. After cycle 1 the saved particles of the two nominal episodes differ
by at most 9e-8 m; that is enough to flip the heuristic's choice of stroke 2,
and the episodes then differ by one cycle and 0.29 points of final fill.

### 30 mm nominal-grid check harness, 2026-12-17

Added `numerics_v2 --case-set grid30`: nominal, repeat, seeds 1 and 2,
half coupling step, and 25 mm grid, all at 27 particles per cell. The default
ten cases remain unchanged. All six new cases allocate 131,072 cells; measured
job 12614390 timings give caps of 80, 115 and 135 minutes. Expected total is
2.91 GPU hours at eight cycles or 6.82 at the 20-cycle cap, including frozen
strokes. The 25 mm estimate scales by the 1.728 particle-count ratio.

Both report sets now show early curl and cut fraction, and name unqualified
cases with reasons. Re-rendering job 12614390 into `codex/b6_grid30` scratch
retains the reported values and flags and explicitly lists `ppc_64` stroke
and episode as invalid for `bucket_wall_passage`. Both numerics tests and all
70 heuristic tests pass (3.85 s and 1329.42 s respectively). The two index
mappings, `bash -n` and `git diff --check` pass. The runbook
includes the six-task submit command. GPU execution, timings and convergence
remain unverified. No freeze, config edit, results write or remote work.

### 30 mm grid check on the GPU, 2026-12-17

Narval array job 12624038 at commit `2572c93`, six cases on the 30 mm grid
with 27 particles per cell. Results in `results/earth_hole_v2/numerics_12624038`,
copy checked file by file; the table is its `numerics.md`. All six completed.

| Case | Stroke fill change | Cycles | Final fill | J per kg | Episode s per cycle |
|---|---:|---:|---:|---:|---:|
| 30 mm nominal | 0 | 8 | 1.17 % | 409 | 161 |
| 30 mm repeat | 0.00 | 8 | 1.04 % | 411 | |
| seed 1 | -0.67 pp | 8 | 2.00 % | 442 | |
| seed 2 | -0.05 pp | 8 | 0.84 % | 443 | |
| coupling 2.5 ms | +1.09 pp | 8 | 1.65 % | 430 | 265 |
| 25 mm grid | +2.46 pp | 8 | 1.11 % | 435 | 215 |

Every case passed in 8 cycles. Final fill spans 0.84 to 2.00 %, 1.16 points,
with a repeat spread of 0.13 points. Energy per kg spans 409 to 443, 8 %; the
40 mm grid gave 536 to 616 in job 12614390. The frozen stroke moves 2.46
points of mid-episode fill at 25 mm, the only flag, against 5.55 points for
the 2.5 ms step at 40 mm. Halving the coupling step changes the 30 mm stroke
by 1.09 points and the episode by 0.48 points. The 30 mm grid is taken as
converged for the study's pass rule and cycle count; energy per kg carries
about 8 % numerical spread. Seed 1 passed at 1.999 %: the episode stops on the
first cycle at or under 2 %, so final fills sit just under the line by design.

### 30 mm nominal and jobs before the freeze, 2026-12-17

The second-study scene now uses a 30 mm grid, 10 mm particles and 131072
cells per world: 1,280,000 particles against 547,200 at 40 mm. Full stroke
and episode resolution is unchanged for all 10 default and 6 grid30
numerical cases. The default set explicitly preserves its 40 mm settings.
`bed --check world-count` reuses the full-cycle benchmark for three repeats
at 1, 2, 3, 4, 6 and 8 worlds, saving each count and stopping on CUDA OOM.
`bed_grid30.sbatch` writes through a scratch symlink and requests 02:05:00;
the scaled benchmark estimate is 1.41 GPU hours. Shallow/deep jobs now request
04:20:00 and 15:30:00 with tests and video still on. Their episode caps fit
the unchanged 20/100-cycle budgets at the measured 161 s/cycle rate.

A 47,753-particle CPU dig on the new grid, with 30 mm particles and ten MPM
iterations, is feasible, valid and settled. It removes 6.604653 kg, tracks
within 6.934 mm and takes 1243.45 s. Only the CUDA assertion is bypassed.
The old CPU fixtures explicitly retain their 40 mm grid: keeping 40 mm
particles on a 30 mm grid under-sampled the bed and failed the heuristic's
unchanged momentum check. Its corrected fixture passes and removes 5.44 kg.
The benchmark's complete, OOM and non-OOM failure tests pass. Numerical case
diffs are empty; shell syntax and whitespace checks pass. Full test results
are recorded in the local handoff evidence once the integration run finishes.

Commands, output files and cost derivations are in `RUNBOOK.md`. Evidence and
the reviewer prompt are in scratch under `codex/b6_grid_switch/`. No remote
job ran and no package was installed. GPU capacity, the deep cycle count and
new video costs remain unmeasured. Nothing is frozen, staged, committed or
pushed; historical results are untouched.

### 30 mm job preparation resume, 2026-12-20

The interrupted run's failure at test 70 was
`test_cpu_episode_cli_writes_recomputable_cycle_and_report`: its saved config
combined 40 mm particles with the new 30 mm grid and failed the unchanged
`unaccounted_soil_momentum` check. The existing uncommitted fix already pins
that coarse fixture to a 40 mm grid. Its separate JUnit rerun passed in
883.206 s, removing 5.440000 kg with feasible, valid physics. The two numerical
case tests and four benchmark success/failure cases also have passing saved
JUnit results. No further source or test edit was needed. The RUNBOOK coarse
CPU command now pins both spacings too.

The orchestrator rebuilt the CPU environment (`~/.venvs/newton312`) and reran
the four v2 test files: numerics and bed 16 passed (874 s), heuristic and
early curl 93 passed (3,893 s). The world-count job's limit was raised from
02:05:00 to 03:30:00 after review: a saturated GPU scales with particles
(1,280,000 / 547,200 = 2.34), not with the one-world episode ratio.

Dependency-free execution of the repository's pure configuration definitions
rechecks all 32 stroke/episode configurations against the saved baseline:
zero differences across 10 default and 6 grid30 cases. All seven v2 configs
are checked; only the five scene descendants change the three requested
numerical fields. Individual `bash -n` checks for all three jobs, Python source
parsing and `git diff --check` pass. The completed 30 mm coarse dig evidence
is retained, not rerun. The report, reviewer prompt and resumed validation
ledger are under the same `codex/b6_grid_switch/` scratch folder.
GPU capacity, deep cycle count and video timing remain unverified.

### 30 mm runs before the freeze, 2026-12-20

Three Narval jobs at commit `b4fba17`, then a deep rerun at `c2ec255`. Every
copy in `results/earth_hole_v2/` was checked file by file against Narval.

| Job | Run | Stop | Cycles | Final fill | Removed kg | J per kg |
|---|---|---|---:|---:|---:|---:|
| 12816196 | shallow, tests and video | hole passes | 8 | 1.75 % | 45.5 | 429 |
| 12816200 | deep, no tests or video | no feasible stroke | 26 | 8.72 % | 154.1 | 457 |
| 12826045 | deep rerun, no tests or video | hole passes | 42 | 1.64 % | 220.6 | 509 |

The 40 mm deep run (job 12588938) passed in 57 cycles at 608 J/kg.

Deep job 12816200 stalled after cycle 26. The planner's load limit had fallen
to 0.3314 L m and the smallest candidate stroke needed 0.332 L m. The limit
only grew after an executed stroke, so no stroke could run. The user chose
"grow and retry" (SPECS decision block, 2026-12-20). On a stall where some
candidate failed only on the load limit, the planner raises the limit by 10 %
and searches again in the same cycle, up to 1.4 L m. Each cycle records
`load_limit_retries` and `planned_load_limit_l_m`. The rerun used no retries:
its strokes differed from cycle 3 on through GPU run-to-run noise and it never
stalled. The retry rule is tested on CPU only so far.

In the rerun, cycle 36 (end radius 0.86 m, 50° entry, 3.82 kg removed) was
followed by the fill rising from 4.37 % to 23.21 %. The next five cycles
brought it back to 1.64 %. The cause is not yet examined.

The shallow job's episode, report and video completed, but the job ended with
exit code 124: the CPU test step hit its 4500 s cap after 70 passing tests.
Both episode scripts now allow 9000 s for tests (05:35:00 shallow, 16:45:00
deep).

World-count benchmark, job 12816194 (`bed_grid30_12816194`), three repeats
per count, no failures:

| Worlds | Seconds per cycle per world | GPU memory peak |
|---:|---:|---:|
| 1 | 102 | 2.6 GB |
| 2 | 91 | 4.5 GB |
| 3 | 96 | 6.7 GB |
| 4 | 92 | 8.8 GB |
| 6 | 91 | 13.2 GB |
| 8 | 90 | 17.5 GB |

One A100 is nearly saturated by one 30 mm world. From 2 to 8 worlds the
throughput changes by under 1 %, and each world adds about 2.2 GB.

### Freeze and the deep check at the new centre, 2026-12-21

The freeze is commit `5d09038`. `configs/earth_hole_v2/freeze.json` pins the
bed, grid, lip range, blunt lip, heuristic constants, 8 study worlds and the
per-hole cycle budgets (20, 20, 30, 56, 92 for the 0.3 m holes at 0.05 to
0.25 m, 20 for 0.4 x 0.05 m, 114 for 0.4 x 0.25 m).
`tests/test_earth_hole_v2_freeze.py` fails on drift. The planner penalty
weight is set in the pilot. The deep job's caps now fit 114 cycles (18:40:00).

Narval job 12858572 at `5d09038` ran the 0.4 x 0.25 m hole at its new centre
[0.25, 0.0] m (swing radius 1.05 m), with no tests or video. The copy in
`results/earth_hole_v2/heuristic_deep_12858572` was checked file by file.

| Run | Cycles | Final fill | Removed kg | J per kg | Machine-side wall gap |
|---|---:|---:|---:|---:|---:|
| centre 0.1 m, job 12826045 | 42 | 1.64 % | 220.6 | 509 | 0 m (touches) |
| centre 0.25 m, job 12858572 | 40 | 1.98 % | 215.1 | 548 | 0.14 m |

The hole passed. Every cycle was feasible with valid physics, and no
load-limit retry was needed. The cone spans x from -0.36 to 0.76 m, so the far
wall at 1.1 m keeps 0.34 m. The arm reaches the full depth at the new centre,
but reach is now the main source of rejections: 1,650 candidate strokes
failed as "unreachable or near-singular", 467 on toggle and 320 on IK. Energy
per kg is 8 % higher than at the old centre, close to the 8 % numerical spread
measured at 30 mm. Batch 6 is complete.

### Branching with removed soil and the first CEM episode, 2026-12-22

Batch 7 code is commits `84f7e68`, `ebaa5b0` and `bd69eeb`. `branching.save`,
`load` and `branch` now carry all three particle flag arrays. The GPU
continuation check that removes soil and then branches passed
(`continuation_removed.json`): the source world matches the unbranched run bit
for bit, and the destination worlds are exact at the branch point. After that
the destinations drift, because their warm-start buffers reset, as in the
first study.

The first CEM submission, job 12897000, crashed after 5 minutes because the
continuation output folder did not exist. `ebaa5b0` and `bd69eeb` fixed it.

Narval job 12897406 ran Newton CEM (population 8, 3 generations, horizon 2,
execute 1, penalty weight 100, provisional) on the 0.3 x 0.10 m hole. The copy
in `results/earth_hole_v2/cem_shallow_12897406` was checked file by file.

| Run | Cycles | Final fill | Removed kg | Pump energy J | J per kg | Result |
|---|---:|---:|---:|---:|---:|---|
| heuristic, job 12816196 | 8 | 1.75 % | 45.5 | 19,540 | 429 | pass |
| CEM, job 12897406 | 20 (budget) | 4.84 % | 24.4 | 40,764 | 1,669 | fail |

All 20 executed cycles were feasible with valid physics. Compute is counted in
`planning_ledger.json`: 1,096 world-cycles (936 candidate, 160 executed),
96,774 s of cycle wall time, 100,419 s end to end. CEM took 5.4 kg in its
first cycle, then mostly 0.1 to 2 kg a cycle. From cycle 13 on, fill moved
between 8.6 % and 4.8 %, and it rose on cycles 18 and 19. Either the weight
of 100 or the search of 8 candidates over 3 generations is too weak, or both.
The pilot has to settle that before the study.

The replay in the same job ran out of GPU memory: `Planner.commit` kept the
old 7.3 GB checkpoint while cloning the new one. `5f6ddb5` frees it first. The
replay-only job 13003143 (`scripts/narval/cem_replay.sbatch`,
`results/earth_hole_v2/cem_replay_13003143`) reproduced all 20 cycles exactly
(fill, removed mass and energy differences all 0) at a GPU peak of 25.2 GB,
and rendered the video. Batch 7 is complete.
