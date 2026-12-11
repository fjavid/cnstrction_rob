"""Soil presets and the microbenchmarks that characterize them (Batch 6).

The installed implicit MPM soil (Newton 1.8.0, `implicit_mpm/rheology_solver_kernels.py`,
`YieldParamVec`) bounds the deviatoric stress by `yield_stress + friction * p` on a
Drucker-Prager-type cone, with the normal stress clamped between a tensile limit
(`tensile_yield_ratio * yield_pressure`) and the compressive `yield_pressure`. In its
vector form the cone's slope is `friction / sqrt(3/2)`. The nominal soil block sets
`yield_stress` 0 (no cohesion), a yield pressure of 1e12 Pa that no load here comes near,
and a Young's modulus of 1e15 Pa, so the soil is a rigid-plastic, cohesionless
frictional material. `friction` is that cone slope, not tan(phi) of a Mohr-Coulomb
angle; the benchmarks measure the angle and drag it gives. A preset fixes `friction`;
every other material value stays as in the nominal soil block. Cohesion (`yield_stress`
above 0) is supported by the solver but not used: no preset needs it, and it has not been
verified here. Three small scenes, each soil-only with one prescribed plate,
measure what a preset actually does at a numerical setting:

- slump: a square column released on the floor; the pile's flank angle and runout.
- drag: a vertical plate pulled sideways through the bed at fixed depth; the steady
  horizontal force, against a nominal reference: Rankine's passive force with tan(phi) set to the
  cone slope. That mapping is not Newton's; the reference only shows the scale, and the measured
  flank angles (well below arctan of the slope) show the two are not the same angle.
- press: a plate pushed down into the bed; force against depth, and the bed density
  under the plate, which shows whether the soil compresses.

These run on the GPU and take seconds. They do not use the machine, the rigid solver
or the tray, so they isolate the material from the coupling.
"""

import json
import time
from pathlib import Path

import numpy as np

PRESETS = {
    # Newton's Drucker-Prager cone slope `friction` (not tan(phi)). The medium preset is the soil of every earlier batch.
    "low_friction": {"friction": .45},
    "medium_friction": {"friction": .68},
    "high_friction": {"friction": .9},
}
MATERIAL_KEYS = ["young_modulus", "poisson_ratio", "friction", "yield_pressure", "yield_stress", "tensile_yield_ratio",
                 "hardening", "dilatancy"]


def preset_soil(config, name):
    return {**config["soil"], **PRESETS[name]}


def lattice(lo, hi, spacing, rng, jitter=.1):
    axes = [np.arange(a+spacing/2, b, spacing) for a, b in zip(lo, hi)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return points+rng.uniform(-jitter*spacing, jitter*spacing, points.shape)


def build(points, density, spacing, soil, sim, plate_half, device):
    """Soil particles, a floor and one kinematic box plate; returns (model, solver, state0, state1)."""
    import newton
    import warp as wp
    from newton.solvers import SolverImplicitMPM
    builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
    SolverImplicitMPM.register_custom_attributes(builder)
    mass = density*spacing**3
    builder.add_particles(points.tolist(), np.zeros_like(points).tolist(), [mass]*len(points),
                          radius=[spacing/2]*len(points))
    shape = newton.ModelBuilder.ShapeConfig(mu=soil["collider_friction"], density=0.)
    plate = builder.add_body(is_kinematic=True, xform=wp.transform(wp.vec3(0., 0., 5.), wp.quat_identity()))
    builder.add_shape_box(plate, hx=plate_half[0], hy=plate_half[1], hz=plate_half[2], cfg=shape)
    builder.add_shape_box(-1, xform=wp.transform(wp.vec3(0., 0., -.05), wp.quat_identity()), hx=5., hy=5., hz=.05, cfg=shape)
    model = builder.finalize(device=device)
    for key in MATERIAL_KEYS:
        getattr(model.mpm, key).fill_(soil[key])
    solver = SolverImplicitMPM(model, SolverImplicitMPM.Config(
        voxel_size=sim["grid_spacing_m"], grid_type="sparse", max_active_cell_count=sim["cells_per_world"],
        max_iterations=sim["mpm_iterations"], tolerance=0., strain_basis="P0", collider_basis="pic27",
        warmstart_mode="particles", critical_fraction=soil.get("critical_fraction", 0.)), verbose=False, enable_timers=False)
    return model, solver, model.state(), model.state(), plate


def run(model, solver, state0, state1, plate, path, dt, steps):
    """Advance with the plate on `path(t) -> (position, velocity)`; returns per-step plate force [N] and the states."""
    import warp as wp
    forces = np.zeros((steps, 3))
    for k in range(steps):
        position, velocity = path((k+1)*dt)
        state0.body_q.assign(np.array([[*position, 0., 0., 0., 1.]], dtype=np.float32))
        state0.body_qd.assign(np.array([[*velocity, 0., 0., 0.]], dtype=np.float32))
        state1.body_q.assign(state0.body_q)
        state1.body_qd.assign(state0.body_qd)
        solver.step(state0, state1, None, None, dt)
        impulses, _, ids = solver.collect_collider_impulses(state1)
        impulses, ids = impulses.numpy(), ids.numpy()
        body = solver.collider_body_index.numpy()
        on_plate = (ids >= 0) & (ids < len(body))
        on_plate[on_plate] = body[ids[on_plate]] == plate
        # The collider impulses are those applied to the plate, as in the coupled step (`collect_wrench`).
        forces[k] = impulses[on_plate].sum(axis=0)/dt
        state0, state1 = state1, state0
    wp.synchronize()
    return forces, state0


def settle(points, density, spacing, soil, sim, plate_half, device, seconds=.5):
    model, solver, state0, state1, plate = build(points, density, spacing, soil, sim, plate_half, device)
    dt = sim["coupling_dt_s"]
    park = lambda t: ((0., 0., 5.), (0., 0., 0.))
    _, state0 = run(model, solver, state0, state1, plate, park, dt, int(round(seconds/dt)))
    return state0.particle_q.numpy()


def slump(soil, sim, density, device, rng, side=.2, height=.2, seconds=2.):
    spacing = sim["particle_spacing_m"]
    points = lattice([-side/2, -side/2, 0.], [side/2, side/2, height], spacing, rng)
    model, solver, state0, state1, plate = build(points, density, spacing, soil, sim, (.01, .01, .01), device)
    dt = sim["coupling_dt_s"]
    _, state0 = run(model, solver, state0, state1, plate, lambda t: ((0., 0., 5.), (0., 0., 0.)), dt, int(round(seconds/dt)))
    final = state0.particle_q.numpy()
    radius = np.hypot(final[:, 0], final[:, 1])
    bins = np.arange(0., radius.max()+spacing, spacing)
    top = np.array([final[(radius >= a) & (radius < a+spacing), 2].max(initial=0.) for a in bins])
    peak = top.max()
    flank = (top > .2*peak) & (top < .8*peak) & (bins > bins[top.argmax()])
    slope = -np.polyfit(bins[flank], top[flank], 1)[0] if flank.sum() >= 2 else np.nan
    speed = np.linalg.norm(state0.particle_qd.numpy(), axis=1)
    return {"column_side_m": side, "column_height_m": height, "final_height_m": float(peak),
            "runout_radius_m": float(np.percentile(radius, 99)), "flank_angle_deg": float(np.degrees(np.arctan(slope))),
            "final_p99_speed_m_s": float(np.percentile(speed, 99)), "particles": len(points)}


def bed(sim, density, rng, size=(.8, .5, .16)):
    spacing = sim["particle_spacing_m"]
    return lattice([-size[0]/2, -size[1]/2, 0.], [size[0]/2, size[1]/2, size[2]], spacing, rng), spacing


def drag(soil, sim, density, device, rng, depth=.05, width=.25, speed=.1, travel=.3):
    points, spacing = bed(sim, density, rng)
    half = (.0125, width/2, .1)
    points = settle(points, density, spacing, soil, sim, half, device)
    surface = float(np.percentile(points[np.abs(points[:, 0]) < .2, 2], 99.5))
    model, solver, state0, state1, plate = build(points, density, spacing, soil, sim, half, device)
    dt = sim["coupling_dt_s"]
    centre_z = surface-depth+half[2]
    start = -.3
    lower, duration = .5, travel/speed
    def path(t):
        if t < lower:                       # lowered vertically into the bed at the start line
            z = centre_z+(1-t/lower)*.15
            return (start, 0., z), (0., 0., -.15/lower)
        s = min(t-lower, duration)
        return (start+speed*s, 0., centre_z), ((speed if t-lower < duration else 0.), 0., 0.)
    forces, _ = run(model, solver, state0, state1, plate, path, dt, int(round((lower+duration)/dt)))
    times = (np.arange(len(forces))+1)*dt
    steady = (times > lower+.3*duration) & (times < lower+duration)
    phi = np.arctan(soil["friction"])          # nominal mapping for the reference line only, see the module docstring
    passive = .5*density*9.81*depth**2*width*(1+np.sin(phi))/(1-np.sin(phi))
    # Drag is the force against the motion (-x); lift is the vertical force on the plate.
    return {"depth_m": depth, "width_m": width, "speed_m_s": speed, "surface_z_m": surface,
            "steady_drag_n": float(-forces[steady, 0].mean()), "steady_drag_std_n": float(forces[steady, 0].std()),
            "steady_lift_n": float(forces[steady, 2].mean()), "rankine_passive_n": float(passive),
            "drag_over_rankine": float(-forces[steady, 0].mean()/passive), "force_series_n": (forces[::4, [0, 2]]*[-1, 1]).tolist(),
            "series_dt_s": 4*dt}


def press(soil, sim, density, device, rng, side=.12, speed=.05, depth=.06):
    points, spacing = bed(sim, density, rng, size=(.5, .5, .16))
    half = (side/2, side/2, .02)
    points = settle(points, density, spacing, soil, sim, half, device)
    surface = float(np.percentile(points[np.hypot(points[:, 0], points[:, 1]) < .2, 2], 99.5))
    model, solver, state0, state1, plate = build(points, density, spacing, soil, sim, half, device)
    dt = sim["coupling_dt_s"]
    above = .03
    duration = (above+depth)/speed
    path = lambda t: ((0., 0., surface+above+half[2]-speed*min(t, duration)), (0., 0., -speed if t < duration else 0.))
    forces, state0 = run(model, solver, state0, state1, plate, path, dt, int(round((duration+.3)/dt)))
    times = (np.arange(len(forces))+1)*dt
    plate_depth = speed*np.minimum(times, duration)-above
    final = state0.particle_q.numpy()
    # Mass under the plate footprint and below its final face, against that column's initial mass.
    under = lambda p, top: (np.abs(p[:, 0]) < side/2) & (np.abs(p[:, 1]) < side/2) & (p[:, 2] < top)
    column0 = under(points, surface).sum()
    column1 = under(final, surface-depth).sum()
    volume0, volume1 = side**2*surface, side**2*(surface-depth)
    return {"plate_side_m": side, "speed_m_s": speed, "final_depth_m": depth, "surface_z_m": surface,
            # Mean upward force on the plate while it moves through 5 mm either side of each depth.
            "force_at_depth_n": {f"{d:.3f}": float(forces[(np.abs(plate_depth-d) <= .005) & (times < duration), 2].mean())
                                 for d in (.02, .04, .055)},
            "column_density_ratio": float((column1/volume1)/(column0/volume0)),
            "force_series_n": forces[::4, 2].tolist(), "series_dt_s": 4*dt}


SETTINGS = {"nominal_40mm": {},
            "refined_30mm": {"grid_spacing_m": .03, "particle_spacing_m": .01, "coupling_dt_s": .0025, "mpm_iterations": 100,
                             "cells_per_world": 65536}}
SETTLED_P99_M_S = .02
BETWEEN_SETTINGS = .10


def benchmarks(config, output, settings=SETTINGS):
    """Run slump, drag and press for every preset at every named numerical setting."""
    from ..common import initialize
    from newton_demo.common import write_json
    device = initialize(config["simulation"]["device"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    density = config["site"]["bulk_density_kg_m3"]
    rows = []
    for setting, changes in settings.items():
        sim = {**config["simulation"], **changes}
        for preset in PRESETS:
            soil = preset_soil(config, preset)
            started = time.perf_counter()
            row = {"setting": setting, "preset": preset, "friction": soil["friction"], "simulation": sim}
            for name, test in (("slump", slump), ("drag", drag), ("press", press)):
                row[name] = test(soil, sim, density, device, np.random.default_rng(sim["seed"]))
            row["wall_seconds"] = time.perf_counter()-started
            rows.append(row)
            print(setting, preset, f"flank {row['slump']['flank_angle_deg']:.1f} deg, drag {row['drag']['steady_drag_n']:.1f} N "
                  f"(Rankine {row['drag']['rankine_passive_n']:.1f}), press column density x{row['press']['column_density_ratio']:.3f}", flush=True)
    write_json(output/"soil_benchmarks.json", {"rows": rows, "presets": PRESETS})
    return rows


def validate_soils(output):
    """Checks on `soil_benchmarks.json`: finite and settled, the presets ordered by friction, no compression."""
    output = Path(output)
    data = json.loads((output/"soil_benchmarks.json").read_text())
    rows = data["rows"]
    by = {(row["setting"], row["preset"]): row for row in rows}
    settings = sorted({row["setting"] for row in rows}, key=list(SETTINGS).index)
    order = list(PRESETS)
    measures = {"flank_angle_deg": lambda r: r["slump"]["flank_angle_deg"], "steady_drag_n": lambda r: r["drag"]["steady_drag_n"],
                "press_force_at_0.040_m_n": lambda r: r["press"]["force_at_depth_n"]["0.040"]}
    increasing = {setting: {name: bool(np.all(np.diff([get(by[(setting, preset)]) for preset in order]) > 0))
                            for name, get in measures.items()} for setting in settings}
    between = {preset: {name: get(by[(settings[-1], preset)])/get(by[(settings[0], preset)])-1 for name, get in measures.items()}
               for preset in order} if len(settings) > 1 else {}
    finite = all(np.isfinite([get(row) for get in measures.values()]).all() for row in rows)
    checks = {
        "finite_and_slump_settled": finite and all(row["slump"]["final_p99_speed_m_s"] < SETTLED_P99_M_S for row in rows),
        "presets_ordered_by_friction": all(all(v.values()) for v in increasing.values()),
        "no_compression_under_the_press": all(row["press"]["column_density_ratio"] < 1.02 for row in rows),
        "drag_and_press_within_target_between_settings": all(abs(v) <= BETWEEN_SETTINGS for preset in between.values()
                                                             for name, v in preset.items() if name != "flank_angle_deg"),
    }
    result = {"passed": all(checks.values()), "checks": checks, "increasing_with_friction": increasing,
              "finest_over_nominal_minus_one": between, "settled_p99_limit_m_s": SETTLED_P99_M_S, "between_settings_target": BETWEEN_SETTINGS,
              "rows": [{key: row[key] for key in ("setting", "preset", "friction", "slump", "press", "wall_seconds")}
                       | {"drag": {k: v for k, v in row["drag"].items() if k != "force_series_n"}} for row in rows]}
    from newton_demo.common import write_json
    write_json(output/"soils_validation.json", result)
    plot_soils(rows, settings, output/"soils.png")
    return result


def plot_soils(rows, settings, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors, ink, muted = ["#257de0", "#f47230", "#00b894"], "#191919", "#666666"
    figure, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for preset, color in zip(PRESETS, colors):
        for setting, style in zip(settings, ["-", "--"]):
            row = next(r for r in rows if r["preset"] == preset and r["setting"] == setting)
            drag = np.array(row["drag"]["force_series_n"])
            t = np.arange(len(drag))*row["drag"]["series_dt_s"]
            axes[1].plot(t, drag[:, 0], style, color=color, linewidth=1.6 if style == "-" else 1.1,
                         label=f"{preset.replace('_', ' ')}, {setting}")
            press = np.array(row["press"]["force_series_n"])
            axes[2].plot(np.arange(len(press))*row["press"]["series_dt_s"], press, style, color=color, linewidth=1.6 if style == "-" else 1.1)
        axes[1].axhline(next(r for r in rows if r["preset"] == preset)["drag"]["rankine_passive_n"], color=color, linewidth=.8, linestyle=":")
    for index, setting in enumerate(settings):
        angles = [next(r for r in rows if r["preset"] == p and r["setting"] == setting)["slump"]["flank_angle_deg"] for p in PRESETS]
        axes[0].bar(np.arange(3)+(index-.5*(len(settings)-1))*.38, angles, width=.36, color=colors, alpha=1. if index == 0 else .55,
                    edgecolor="white", label=setting)
        for x, angle in zip(np.arange(3)+(index-.5*(len(settings)-1))*.38, angles):
            axes[0].annotate(f"{angle:.0f}", (x, angle), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5, color=ink)
    axes[0].set_xticks(range(3))
    axes[0].set_xticklabels([f"{p.split('_')[0]}\ncone slope {PRESETS[p]['friction']}" for p in PRESETS], fontsize=8)
    axes[0].set_ylabel("Pile flank angle (deg)", fontsize=8.5, color=muted)
    axes[0].set_title("Column slump: flank angle; solid nominal, faded refined", fontsize=9, loc="left", color=ink)
    axes[1].set_title("Plate drag at 50 mm depth (dotted: Rankine, nominal mapping)", fontsize=9, loc="left", color=ink)
    axes[1].set_xlabel("Time (s)", fontsize=8.5, color=muted)
    axes[1].set_ylabel("Force (N)", fontsize=8.5, color=muted)
    handles, names = axes[1].get_legend_handles_labels()
    axes[2].legend(handles, names, fontsize=6.5, frameon=False, loc="upper left")
    axes[2].set_title("Plate press: vertical force while it sinks 60 mm", fontsize=9, loc="left", color=ink)
    axes[2].set_xlabel("Time (s)", fontsize=8.5, color=muted)
    axes[2].set_ylabel("Force (N)", fontsize=8.5, color=muted)
    for axis in axes:
        axis.tick_params(labelsize=7.5, colors=muted)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)
