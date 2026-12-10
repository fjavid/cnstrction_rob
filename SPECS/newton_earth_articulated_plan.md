# NewtonEarth v2 — Articulated excavation, simplified hydraulics and differentiable spline optimization

## 0. Instructions to Codex

Implement this in the existing Newton test repository on Google Cloud Linux with one NVIDIA A100. Read `NewtonEarth_PLAN.md` and `NewtonEarth_EXTENSION_PLAN.md` if present. This document supersedes their scope, defaults and optional-stage priorities where they conflict; preserve existing working bucket-only, UR10 and cable experiments. Articulated excavator dynamics, spline trajectories, simplified hydraulic energy estimation and Newton visualization are now **required**. Keep the original five-parameter trajectory and kinematic bucket as baselines and debugging tools. No RL, MPC, full fluid circuit or custom differentiable MPM solver is required.

Inspect the actual repository, pinned Newton/Warp/MuJoCo Warp versions and tests first. Use official source at the installed version as API authority; the interfaces below are proposed local interfaces, not claims of upstream API signatures. Verify CUDA and run the upstream granular and two-way MPM examples headless before editing. Maintain `PROGRESS.md`, record commands, commits, configuration, failures and actual measurements. Do not fabricate results or silently fall back to kinematic motion when claiming articulated dynamics. Prefer a small working model over a large untested digital twin.

## 1. Problem and workflow

A fixed-base excavator with boom, stick and bucket digs a 3D granular soil bed, curls the bucket, lifts it and holds the load above the original terrain. Optimize a planar bucket pose trajectory (x, z, pitch), with full 3D soil simulation. Initial and final poses must be reachable, the bucket must genuinely retain soil, and forces must feed back into the machine dynamics. Goal: maximize retained mass while minimizing estimated pump input energy, respecting peak loads, cylinder stroke/pressure/flow limits and tracking feasibility.

Workflow: spline parameters -> reference bucket poses -> continuous-branch IK -> joint/cylinder control -> Newton articulated rigid dynamics coupled to implicit MPM -> actual motion, soil loads and actuator effort -> simplified hydraulic power/energy and retained mass -> dataset -> differentiable PyTorch surrogate -> constrained gradient optimization -> Newton re-evaluation of candidates. Train on articulated/hydraulic labels, not kinematic labels. Gradients are through the surrogate; the Newton implicit MPM forward solver is not assumed differentiable. This is offline open-loop trajectory optimization with a feedback tracking controller, not MPC.

## 2. Public excavator models and asset selection

Research checked 2026-12-05. Inspect model files, license and provenance before importing; public access does not automatically grant redistribution rights. Do not bring an incompatible license into the existing project without approval. Pin asset commits and document attribution, original license, modifications, units, joint frames, mass/inertia sources and any assumed parameters in `assets/ASSET_SOURCES.md`.

1. [Kenny Vilella, excavator_simulator_mujoco](https://github.com/KennyVilella/excavator_simulator_mujoco): repository includes `model/excavator`, an XML model and parameterized model generation. Repository declares GPL-3.0. Evaluate as first external candidate for MJCF geometry and articulation; do not copy into a differently licensed repo without resolving licensing. The upstream simulator requires custom MuJoCo and a soil plugin; do NOT install or depend on them. Strip incompatible plugins, terrain hfields and actuation assumptions from a permitted local adaptation. Upstream README lists soil reaction force as unfinished; use Newton MPM instead. Check whether linkages can be simplified to three joints.
2. [ETH Zurich RSL HEAP](https://github.com/leggedrobotics/rsl_heap), [robot information](https://rsl.ethz.ch/robots-media/heap.html): `heap_urdf` contains full collision model of the modified Menzi Muck M545. Useful URDF candidate. No clear repository license was visible in the checked root listing; inspect asset/package notices and obtain permission if needed. Do not assume the meshes or inertia data are complete or redistributable. Lock chassis/legs/swing and retain boom, stick and bucket chain only if permitted.
3. [MathWorks Excavator-Simscape](https://github.com/simscape/Excavator-Simscape): reference for cylinder pin geometry, linkage transmissions, pressure/flow and energy calculations. Inspect license and accessible parameter files. Do not require MATLAB/Simscape or copy proprietary assets. Use only permitted data, label unverified values as assumptions.
4. [HydraSim](https://github.com/LoneWolfDog/hydrasim): optional reference for asymmetric double-acting cylinders and shared pump modeling; verify licensing and equations independently. Not a required dependency.

**Fallback (mandatory):** build an original procedural three-link fixed-base excavator with primitive boom/stick geometry, joint limits, valid positive masses and inertias, and an open bucket built from thin closed wall colliders (back, bottom, two sides, optionally cutting lip). Do not use a convex hull across the cavity. Use simple pin-to-pin virtual cylinders or a documented approximate linkage. This fallback prevents asset licensing/import problems from blocking the project. Start with it if external import exceeds a short timebox (~2 hours). A visual mesh may differ from collision geometry; display both for debugging. Use a single coherent scale, not full-size arm parameters with a miniature bed unless explicitly scaling all quantities. Prefer a small generic mini-excavator for the first experiment; never claim a commercial machine calibration from assumed data.

## 3. Configurable experiment parameters

Use YAML plus validated dataclasses/Pydantic or existing config system. SI units internally; convert degrees and MPa at config boundary. Reject invalid combinations. Every run writes resolved config, version/asset IDs, random seeds and run ID. CLI overrides should support at least spline point count, world count, grid size, objective weights and viewer mode. Example schema (illustrative engineering defaults, NOT manufacturer specifications):

```yaml
simulation:
  device: cuda:0
  seed: 42
  world_count: 1
  rigid_dt_s: 0.002
  mpm_dt_s: 0.01
  duration_s: 6.0
  settle_s: 1.0
  grid_spacing_m: 0.05
  particles_per_cell: 8
  mpm_iterations: 100
  separate_worlds: true
  cuda_graph: false
soil:
  bed_size_m: [1.5, 0.8, 0.35]
  density_kg_m3: 1600
  young_modulus_pa: 1000000
  # solver friction/yield, cohesion, dilatancy, damping, Poisson ratio:
  # populate using actual installed solver material conventions
excavator:
  asset: procedural
  asset_path: null
  base_pose_xyz_m: [-0.5, 0.0, 0.4]
  boom_length_m: 1.2
  stick_length_m: 0.85
  bucket_width_m: 0.35
  bucket_depth_m: 0.30
  bucket_height_m: 0.30
  wall_thickness_m: 0.035
  # illustrative masses; compute consistent inertias from actual geometry
  link_masses_kg: [100, 60, 35]
  # per-joint limits, velocity limits, torque limits, PD gains, COM/inertia,
  # bucket tool frame, cylinder attachment pins and linkage mapping:
  # define explicitly in asset config; validate at startup
hydraulics:
  mode: quasistatic_limited
  pump_architecture: shared_load_sensing_approx
  bore_diameter_m: [0.065, 0.055, 0.045]
  rod_diameter_m: [0.035, 0.030, 0.025]
  pressure_limit_pa: 18000000
  return_pressure_pa: 200000
  valve_margin_pa: 500000
  pump_efficiency: 0.85
  total_flow_limit_m3_s: 0.0008
  regeneration: false
  # cylinder pin coordinates, stroke bounds, per-cylinder flow limits,
  # optional friction, load-holding assumptions: asset-specific required fields
trajectory:
  type: spline
  degree: 3
  num_control_points: 6
  optimize_duration: false
  fix_start_end_pose: true
  # start/end pose, bounds on interior points, depth, speed, acceleration,
  # pitch rate, clearance: derive from reachable workspace and soil domain
objective:
  mass_weight: 1.0
  energy_weight: 0.3
  peak_force_weight: 0.0
  smoothness_weight: 0.01
  # fixed normalization scales from a valid pilot baseline, or explicit values
  mass_ref_kg: null
  energy_ref_j: null
  force_ref_n: null
  force_limit_n: null # explicit assumed capacity or baseline-derived; record choice
  tracking_error_limit_m: 0.05
  # pitch error, torque, stroke, pressure, flow and duration limits also enforced
surrogate:
  pilot_samples: 32
  target_samples: 256
  hidden_width: 64
  hidden_layers: 3
  ensemble_size: 3
  optimizer_restarts: 16
  optimization_steps: 150
visualization:
  viewer: gl # gl, null, file, usd; other supported viewers optional
  fps: 30
  record: true
  show_particles: true
  show_reference_path: true
  show_actual_path: true
  show_cylinder_geometry: true
  show_force_vectors: true
```

Example values are starting points for smoke tests, not guarantees of stability, reachability or pressure capacity. Adjust based on measured baseline; record changes. Provide named presets `smoke`, `nominal`, `benchmark`, and external asset config. Avoid training one surrogate across arbitrary spline dimensions: train separate models per control-point count unless using a fixed-dimensional representation. Changing excavator parameters outside the training support requires new data/retraining unless parameters are included as features.

## 4. Trajectory representation and IK

Use world Z up, fixed Y, pitch about Y with explicitly tested sign conventions. Reference point is a documented bucket pin or tool-frame point. Define mouth outward normal and cutting lip. Mouth faces digging direction during cutting and rotates upward for lifting. Check actual simulation frames and retained mass, not just reference pose plots.

Implement both original five-parameter penetrate/drag/curl/lift baseline and clamped cubic B-splines for x(s), z(s), psi(s), s=t/T in [0,1]. Independent pitch is not necessarily tangent-aligned. For K control points, fix endpoints and optimize 3(K-2) interior values (K=6 -> 12). Parameterize endpoint velocities as zero by additional constraints or repeated endpoint controls (document resulting free dimension); hold final pose during settling. Degree < K; configurable K=4,6,8,10 or larger subject to data budget. Use unwrapped angles, analytic derivatives in physical time, bounds and acceleration/jerk regularization. If duration optimized, include T as bounded parameter and compare actual total energy/time. Start with fixed T.

Solve planar 3R IK using wrist position offset from tool reference, law of cosines and final pitch relation, or verified Newton IK. Select a continuous branch relative to previous state; reject unreachable/singular points instead of clipping them invisibly. Check joint bounds, cylinder strokes, floor/base/soil boundaries (allow intentional soil contact), velocity and acceleration limits across dense time samples. Forward-kinematics and finite-difference derivative tests required. The reference is not actual motion: log actual poses and tracking errors.

## 5. Newton articulated simulation and soil coupling

Build fixed-base 3R articulated model; preferred `SolverMuJoCo` GPU backend. Start in air with gravity, validate masses/inertias, joint directions, FK, inverse kinematics and controller. Disable implicit joint drives if explicit effort control is used, to avoid double actuation. PD plus optional gravity/feedforward torque computes requested joint effort; apply only delivered effort after hydraulic limits. Use actual actuator effort, not PD demand or total joint constraint reaction, for energy accounting. Do not force joint positions or overwrite dynamic states each step.

Create a separately settled 3D MPM soil model using official granular material setup and `SolverImplicitMPM`. Verify material parameter mapping against source. Use upstream `mpm_twoway_coupling` implementation to map collider impulses to body forces and torques. Couple all relevant contacting links; bucket-only collision is acceptable if other links cannot enter soil. For interval dt_c, F=sum(I)/dt_c, torque_COM=sum((contact-COM) cross I)/dt_c. Verify soil-on-body sign, frames and actual accumulation interval. Do not apply the same impulse multiple times across rigid substeps. Use documented staggered update order and log any one-step lag. Clear forces correctly; synchronize collider transforms and velocities. Apply reactions to dynamic articulation through supported body wrench API or equivalent generalized wrench mapping, not both. Test static load, drag, gravity and force-induced deviation from reference. Reduce coupling dt and check convergence. Save complete settled MPM state/history and reset both solvers, controller and caches per candidate.

## 6. Simplified hydraulic actuation and energy (required)

### Geometry and force transmission

For each virtual double-acting cylinder compute length ell(q) from pin locations, Jc=d ell/dq, and ell_dot=Jc qdot. For simple independent joints this is a diagonal transmission; a real linkage may require a non-diagonal Jacobian. Virtual work: tau=Jc^T Fc. Solve for requested cylinder forces, checking rank and conditioning; reject near-toggle/singular configurations and document any redundant-cylinder load sharing. Use actual geometry, not a constant lever arm unless explicitly chosen as a fallback approximation. Compute cap area Ac=pi*D^2/4 and rod annular area Ar=pi*(D^2-d^2)/4. Positive force extends cylinder; positive ell_dot is extension.

### Quasi-static hydraulic feasibility

Force relation Fc=Ac*pc-Ar*pr (minus modeled friction). For resistive extension, use pr=p_return and pc=(Fc+Ar*pr)/Ac. For resistive retraction, pc=p_return and pr=(Ac*pc-Fc)/Ar. Inlet flow is Ac*ell_dot for extension and Ar*(-ell_dot) for retraction; compute return flow separately. Add valve pressure margin to required supply pressure. Enforce nonnegative chamber pressures, pressure relief limit, individual stroke/speed/flow limits and total pump flow. At zero velocity, holding pressure can be nonzero while ideal flow is zero; model holding separately. For overrunning loads, adopt documented non-regenerative meter-out/load-holding approximation: inlet at minimum supply/makeup pressure, outlet backpressure determined by force balance, dissipate returned energy, check pressure/flow bounds; flag unsupported states rather than allowing negative supply power. No claim of dynamic pressure transients.

Implement in two steps: first postprocess actual joint efforts to verify energy and pressure calculations; then implement pressure-limited cylinder force delivery and map back to actual joint torques. For flow limit, use a clearly documented conservative command-speed governor (scale requested cylinder/joint velocities and retime the reference or mark infeasible); actual flow from dynamic velocity can still exceed limit, so record violation and reject candidate. Do not pretend torque clipping alone enforces flow. If command governor not yet implemented, flow constraints in validation are mandatory and label as such. Recompute pressure and flow using delivered force and actual velocity. Log requested vs delivered torque, pressure/flow saturation, tracking errors. Optional full pressure-state ODE, valve spool dynamics and pump control are out of scope.

### Energy model

For a shared approximate load-sensing pump, p_supply=max(required inlet pressures for active cylinders plus valve margin, minimum supply pressure), Q_supply=sum(nonnegative inlet flows). E_hyd=integral p_supply*Q_supply dt. E_pump=integral p_supply*Q_supply/eta_pump dt. For independent ideal circuits use sum(p_supply_i*Q_i)/eta_i instead; make architecture configurable. Document gauge pressure datum, return pressure, minimum supply/idle loss assumptions and no regeneration. If actual force/velocity combination violates hydraulic feasibility, record and reject rather than treating energy as valid. Zero-flow ideal holding consumes zero modeled pumping energy; real leakage/idle losses omitted unless explicitly parameterized. Use nonnegative input energy; never credit negative cylinder work without modeled recovery.

Also report joint positive mechanical work sum_i integral max(0,tau_i*qdot_i)dt; signed cylinder work integral Fc*ell_dot dt; soil-only work integral max(0,-Fsoil dot v - torque_soil dot omega)dt, all at consistent reference frames. These are comparison metrics, not additive energy terms. Hydraulic objective uses E_pump only. Energy is a quasi-static estimate, not measured hydraulic/fuel consumption or calibrated digital twin. Model assumes feasible loads and simplified efficiency/valves; document uncertainties and sensitivity to efficiency and pressure margin.

## 7. Physical metrics and objective

At each coupling/control interval record time, actual/reference tool pose/twist, joints, requested/delivered torque, soil wrench, cylinder length/speed/force, chamber and pump pressures, flows, power, cumulative energies, saturation and solver validity. Retained mass M is sum of particle masses inside the actual bucket local cavity after lifted hold; exclude shell/outside-mouth particles and ground contact. Test empty/full cavity and mass balance; log escaped/spilled soil, floor clearance and final terrain. A particle swept by the bucket is not necessarily retained. Peak soil force Fpeak=max_t norm(Fsoil); also record peak torque, cylinder pressure and flow. Sample at physics/coupling cadence; rendering frames are insufficient. Include tracking and terminal pose errors and failure reasons.

Minimize dimensionless objective:
`L = -wM*M/Mref + wE*E_pump/Eref + wF*Fpeak/Fref + wR*R(theta)`
where R is normalized smoothness (integral acceleration squared or jerk). Objective weights and reference scales are configurable, fixed across methods and positive scales frozen before evaluation. Default peak force weight zero; treat force primarily as a hard constraint. Enforce true force, joint torque, pressure, individual/total flow, stroke, speed, tracking and lifted-end feasibility. Optional minimum retained mass, maximum cycle duration. Distinguish predicted vs true feasibility. If no valid candidate exists report that, not an optimum.

## 8. Parallel simulation and datasets

Start with one world. Use `SolverImplicitMPM.Config.separate_worlds=True` only if supported by installed version, contiguous local-world particles and local dynamic colliders. Replicate rigid and soil world IDs consistently; shared floor static only. Test two overlapping worlds with identical seeds, then perturb one world and verify isolation, correct wrench mapping and selective reset. Scale 1,2,4,8,16,32,64 as memory allows; stop on capacity issues. Use sequential fallback explicitly labeled if coupled batching fails. CUDA graphs optional; verify installed solver capture prerequisites and capacities; do not conflate multi-process with batched worlds. Benchmark headless with GPU warmup, synchronization, >=3 repeats, same simulated horizon, report throughput (rollouts/s), peak GPU memory, speedup N*T1/TN and setup overhead. Avoid host copies inside timing loop; include metric/reset costs separately. Run grid/time/coupling interval sensitivity checks; fine resolution is numerical reference not experimental ground truth.

Sample feasible spline parameters with seeded Latin hypercube or perturbations around a validated nominal path. Pilot 32, then 128–256 or more if needed. Vary soil properties and machine parameters only after nominal problem works; include them as model inputs if varied. Store raw history for selected runs and scalar metrics for all runs. Split by trajectory/soil seed, not individual timesteps. Record infeasible/numerical failure rates; don't use failed simulations as valid regression labels. Save CSV/NPZ/Parquet plus configuration and provenance.

## 9. Differentiable surrogate and constrained optimization

Small smooth PyTorch MLP (SiLU/tanh) predicts retained mass, pump energy, peak force, torque/pressure/flow peaks and tracking error; optionally predict feasibility separately. Normalize on training split only, use held-out MAE/RMSE, constraint false-safe rate, ensemble disagreement (not guaranteed uncertainty bounds). Train separate models per spline count initially. Model outputs in physical units or documented normalized units; require physically meaningful nonnegative energy/mass predictions. Smooth scalar surrogate can learn true max and positive work labels without differentiating those operations. Optional force/pressure history model uses stable logsumexp smooth maximum on normalized values, raw maxima for validation. Check autodiff with central finite differences of surrogate, not claim true physics gradients.

Optimize free spline control points using multistart Adam or bounded gradient optimizer with smooth constraint penalty/augmented Lagrangian. Use conservative margins, trust region inside sampled support and reject extrapolative proposals. Evaluate top candidates in Newton with actual dynamics and hydraulic limits; append samples and retrain if budget permits. Save best validated feasible trajectory, not just best predicted. Compare against original five-parameter baseline, random/CEM directly in Newton and finite-difference gradient optimization where affordable. Compare total Newton calls, offline dataset/training cost, online wall time, final feasible objective, mass, energy, peak loads and success across seeds. Compare K=4/6/8 or practical subset; central FD costs 2D forward evaluations per gradient, but can batch; do not assume AD always wins including data cost. No claim of research novelty without literature comparison.

## 10. Newton visualization and result reporting (required)

Use [official Newton viewer documentation](https://newton-physics.github.io/newton/stable/guide/visualization.html) and the two-way MPM example's particle logging. Provide live `ViewerGL` mode showing actual articulated machine, moving bucket, visible MPM particles, soil bed and cylinder/linkage geometry. Draw desired spline/control points and actual bucket path in distinguishable colors, axes, mouth normal, optional soil force arrow and contacts. Explicitly log both rigid and MPM state/particles; if using separate models use the upstream example's supported custom particle logging, not assume `log_state` of rigid model records soil. Show elapsed time, retained mass, energy, peak force, pressure and tracking error where viewer supports overlays. Verify mouth orientation and retention in side and oblique views.

Google Cloud A100 may lack desktop display. Support `ViewerNull` for headless benchmarks and a separate recorded render/replay workflow using installed Newton `ViewerGL` headless frame capture where supported, or `ViewerUSD`/`ViewerFile` with explicit soil recordings. Use browser viewer (`ViewerViser` or `ViewerRerun`) if supported and useful via SSH tunneling; don't expose unsecured public ports. ViewerFile only records model/state arrays, not custom overlays or separate MPM state automatically: save separate particle snapshots and timestamps or use a verified viewer logging path. Test replay includes moving soil and excavator. Export MP4 via ffmpeg from captured frames if available; fallback to PNG sequence + Newton replay/recording or USD with verified particles. Never make visual render required for batch benchmarking.

Required deliverables: baseline and optimized dig videos or Newton replay artifacts, comparable cameras and times; side-by-side actual versus desired path; force/time, pressure/flow per cylinder, power/cumulative energy, joint tracking, retained mass and objective convergence plots; GPU scaling and held-out surrogate prediction plots; CSV summary of baseline vs optimized with feasibility and units. Save under `results/<run_id>/` with config, metadata, trajectory, metrics, plots, recording and validation status. Include reproducible commands in README.

## 11. Suggested module structure / CLI

Adapt to existing repo conventions instead of duplicating utilities.

```
newton_earth/
  configs/{smoke,nominal,benchmark}.yaml
  assets/ASSET_SOURCES.md
  assets/procedural.py
  trajectories.py
  excavator.py
  ik.py
  hydraulics.py
  soil.py
  coupling.py
  environment.py
  metrics.py
  viewer.py
  dataset.py
  surrogate.py
  optimize.py
  benchmark.py
  cli.py
  tests/
```

Proposed CLI (implement or map to existing CLI and document):

```bash
python -m newton_earth.cli simulate --config configs/smoke.yaml --viewer gl
python -m newton_earth.cli simulate --config configs/nominal.yaml --viewer null --record
python -m newton_earth.cli benchmark --config configs/benchmark.yaml --world-counts 1,2,4,8,16
python -m newton_earth.cli collect --config configs/nominal.yaml --num-spline-points 6 --samples 128
python -m newton_earth.cli train --dataset results/<run_id>/dataset.npz
python -m newton_earth.cli optimize --checkpoint <path> --energy-weight 0.3 --force-limit <N>
python -m newton_earth.cli replay --run <run_id> --viewer gl
```

## 12. Tests and staged acceptance

A. Asset + spline/IK: reachable nominal dig, correct mouth orientation, valid inertias and FK/IK round-trip, spline endpoint and derivative tests, cylinder length Jacobian FD check. Render unloaded articulated motion in Newton.

B. Coupled physics: actual force feedback changes motion, no duplicate impulses, soil mass conserved within documented tolerance, retained mass after lift > 0 for at least one nominal candidate, grid/dt sensitivity reported. Render actual soil and machine together.

C. Hydraulics: extension/retraction cases, unequal piston areas, power identity Fc dot ell_dot = tau dot qdot, zero-speed holding, overrunning load, pressure/flow limits, singular transmission rejection, nonnegative pump power, ideal lossless resistive case energy consistency, no double counting. Demonstrate requested vs delivered effort under pressure limit and reject flow violations. Label postprocessing-only mode separately if necessary.

D. Surrogate + optimization: held-out metric accuracy, AD/FD agreement for surrogate, true Newton validation, best feasible baseline and optimized outcomes, full accounting of compute cost. No guaranteed improvement; report negative results honestly.

E. GPU + visualization: world isolation and reset checks, synchronized scaling benchmark, reproducible headless run, working live viewer and replay showing both soil and machine, saved plots/metadata. Run regression tests for existing tasks.

## 13. Practical schedule and prioritization

Day 1: external model check (timebox), procedural fallback, spline/IK, unloaded dynamic tracking, single-world MPM two-way coupling, actual Newton visualization. Day 2: quasi-static cylinder geometry and hydraulic postprocessing, pressure-limited actuation, feasible digging baseline and metrics, pilot dataset. Day 3: multi-world scaling and surrogate training/optimization, Newton validation, videos and plots. Day 4+ if needed: model fidelity, more samples, spline-count experiments, hydraulic limits and numerical sensitivity. These are engineering estimates, not guarantees; full scope is more realistically 3–5 days after the original baseline, potentially longer if coupling or assets require debugging. If only two days available, prioritize a single-world coupled articulated demo with credible hydraulic estimates, then small surrogate pilot. Do not skip physics checks for a polished video.

## 14. Primary references

- Newton repository/examples: https://github.com/newton-physics/newton
- Two-way MPM coupling (Apache-2.0 source): https://github.com/newton-physics/newton/blob/main/newton/examples/mpm/example_mpm_twoway_coupling.py
- Implicit MPM API: https://newton-physics.github.io/newton/stable/api/_generated/newton.solvers.SolverImplicitMPM.html
- Experimental independent MPM worlds: https://newton-physics.github.io/newton/latest/concepts/worlds.html
- Newton solver guide: https://newton-physics.github.io/newton/stable/solvers/index.html
- Newton viewers: https://newton-physics.github.io/newton/stable/guide/visualization.html
- Warp: https://github.com/NVIDIA/warp
- Granular MPM foundation: https://doi.org/10.1145/2897824.2925877
- Excavator assets and hydraulic references: see Section 2.

Final report should clearly separate actual simulation measurements, assumed model parameters, numerical limitations, estimated hydraulic energy and future work toward calibrated machine-specific hydraulics. No real machine deployment or safety certification is implied.
