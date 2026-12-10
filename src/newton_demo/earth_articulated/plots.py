"""Physical-cadence plots from actual articulated trajectories and estimated power."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .kinematics import forward
from .metrics import joint_field
from .kernels import SCALARS


def plot_run(directory):
    directory = Path(directory)
    result = json.loads((directory/"metrics.json").read_text())
    config, metrics = result["config"], result["metrics"][0]
    def save_figure(fig, name):
        if not metrics["feasible"]:
            status = "NUMERICALLY INVALID" if not metrics["valid_physics"] else "INFEASIBLE"
            title = fig.get_suptitle()
            fig.suptitle(f"{status} diagnostic — failure reasons in metrics.json"+(f"\n{title}" if title else ""), fontsize=10)
        fig.tight_layout(); fig.savefig(directory/name, dpi=150); plt.close(fig)
    data = np.load(directory/"trajectory.npz")
    t, h = data["times"], data["history"][:, 0]
    dt = config["simulation"]["rigid_dt_s"]
    actual = forward(joint_field(h, "q"), config)
    reference = data["reference_poses"][:-1, 0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(reference[:, 0], reference[:, 1], "--", label="Desired lip path")
    axes[0].plot(actual[:, 0], actual[:, 1], label="Actual dynamic lip path")
    axes[0].axhline(config["soil"]["bed_size_m"][2], color="brown", ls=":", label="Initial soil surface")
    axes[0].set(xlabel="World x (m)", ylabel="World z (m)", aspect="equal")
    axes[0].legend()
    axes[1].plot(t, np.linalg.norm(actual[:, :2]-reference[:, :2], axis=1), label="Position error")
    axes[1].axhline(config["objective"]["tracking_error_limit_m"], color="red", ls="--", label="Feasibility limit")
    axes[1].set(xlabel="Time (s)", ylabel="Tool tracking error (m)")
    axes[1].legend()
    save_figure(fig, "path_tracking.png")

    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    q, reference_q = joint_field(h, "q"), joint_field(h, "q_ref")
    request, delivery = joint_field(h, "requested_torque"), joint_field(h, "delivered_torque")
    for j, name in enumerate(["Boom", "Stick", "Bucket"]):
        axes[j, 0].plot(t, q[:, j], label="Actual")
        axes[j, 0].plot(t, reference_q[:, j], "--", label="Reference")
        axes[j, 0].set_ylabel(f"{name} angle (rad)")
        axes[j, 1].plot(t, request[:, j], label="Requested")
        axes[j, 1].plot(t, delivery[:, j], "--", label="Delivered")
        axes[j, 1].set_ylabel(f"{name} effort (N m)")
    for ax in axes[-1]: ax.set_xlabel("Time (s)")
    axes[0, 0].legend(); axes[0, 1].legend()
    save_figure(fig, "joints_actuation.png")

    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    pc, pr = joint_field(h, "cap_pressure"), joint_field(h, "rod_pressure")
    qin, qout = joint_field(h, "inlet_flow"), joint_field(h, "return_flow")
    for j, name in enumerate(["Boom", "Stick", "Bucket"]):
        axes[j, 0].plot(t, pc[:, j]/1e6, label="Cap chamber")
        axes[j, 0].plot(t, pr[:, j]/1e6, "--", label="Rod chamber")
        axes[j, 0].set_ylabel(f"{name} pressure (MPa)")
        axes[j, 1].plot(t, qin[:, j]*60000, label="Inlet")
        axes[j, 1].plot(t, qout[:, j]*60000, "--", label="Return")
        axes[j, 1].axhline(config["hydraulics"]["cylinder_flow_limits_m3_s"][j]*60000, color="red", ls=":", label="Inlet limit")
        axes[j, 1].set_ylabel(f"{name} flow (L/min)")
    for ax in axes[-1]: ax.set_xlabel("Time (s)")
    axes[0, 0].legend(); axes[0, 1].legend()
    fig.suptitle("Quasi-static pressures and actual-velocity flows; no pressure transient model")
    save_figure(fig, "hydraulics.png")

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    power = h[:, SCALARS["pump_power"]]
    axes[0].plot(t, power, label="Estimated pump input")
    axes[0].plot(t, h[:, SCALARS["positive_joint_power"]], label="Joint positive mechanical power")
    axes[0].set_ylabel("Power (W)"); axes[0].legend()
    axes[1].plot(np.r_[0., t+dt], np.r_[0., np.cumsum(power)*dt])
    axes[1].set_ylabel("Estimated pump input energy (J)")
    force = data["body_wrenches"][:, 0, :, :3].sum(axis=1)
    axes[2].plot(data["body_times"], np.linalg.norm(force, axis=-1))
    axes[2].set(xlabel="Time (s)", ylabel="Net soil reaction force (N)")
    fig.suptitle("Hydraulic energy is a model estimate, not measured machine consumption")
    save_figure(fig, "force_energy.png")

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(data["body_times"], data["cavity_mass"][:, 0], label="Mass inside moving cavity")
    ax.axhline(metrics["retained_mass_kg"], color="black", ls="--", label="Final retained mass")
    ax.set(xlabel="Time (s)", ylabel="Cavity mass (kg)", title="During digging this is occupancy; final lifted hold defines retention")
    ax.legend(); save_figure(fig, "retention.png")

    if "final_particles" in data:
        points = data["final_particles"][0]
        below = points[:, 2] < config["soil"]["wall_height_m"]
        soil = points[below]
        bed = np.asarray(config["soil"]["bed_size_m"])
        half = bed[:2]/2+config["soil"]["wall_margin_m"]
        edges = [np.linspace(-half[j], half[j], 41) for j in range(2)]
        ix, iy = [np.searchsorted(edges[j], soil[:, j], side="right")-1 for j in range(2)]
        valid = (ix >= 0) & (ix < 40) & (iy >= 0) & (iy < 40)
        heights = np.zeros((40, 40)); np.maximum.at(heights, (ix[valid], iy[valid]), soil[valid, 2])
        fig, ax = plt.subplots(figsize=(7, 4))
        im = ax.imshow(heights.T, origin="lower", extent=(-half[0], half[0], -half[1], half[1]))
        fig.colorbar(im, ax=ax, label="Particle-center height (m)")
        ax.set(xlabel="x (m)", ylabel="y (m)", title="Terrain below wall top; lifted bucket excluded")
        save_figure(fig, "terrain.png")


def hydraulic_sensitivity(directory):
    """Change estimation assumptions on one measured simulation history."""
    import copy
    from .hydraulics import evaluate
    from newton_demo.common import write_csv
    directory = Path(directory)
    config = json.loads((directory/'config.json').read_text())
    history = np.load(directory/'trajectory.npz')['history'][:, 0].astype(float)
    force, speed = joint_field(history, 'cylinder_force'), joint_field(history, 'cylinder_speed')
    rows = []
    for field, values in [('pump_efficiency', [.65, .75, .85, .95, 1.]),
                          ('valve_margin_pa', [0., .25e6, .5e6, 1.e6])]:
        for value in values:
            case = copy.deepcopy(config); case['hydraulics'][field] = value
            state = evaluate(force, speed, case)
            # Reusing motion is valid only if the changed pressure envelope
            # would deliver the SAME actual force. Otherwise rerun dynamics.
            assert np.allclose(state['force'], force, rtol=1e-5, atol=.01), 'Changed delivery requires a new rollout'
            rows.append({'parameter': field, 'value': value,
                'estimated_pump_energy_j': float(state['pump_power'].sum()*config['simulation']['rigid_dt_s']),
                'scope': 'fixed actual trajectory and efforts; hydraulic-model sensitivity only'})
    write_csv(directory/'hydraulic_sensitivity.csv', rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, field, label, factor in zip(axes, ['pump_efficiency', 'valve_margin_pa'],
                                      ['Pump efficiency', 'Valve margin (MPa)'], [1., 1e-6]):
        subset = [r for r in rows if r['parameter'] == field]
        ax.plot([r['value']*factor for r in subset], [r['estimated_pump_energy_j'] for r in subset], 'o-')
        ax.set(xlabel=label, ylabel='Estimated pump input (J)')
    fig.suptitle('Same simulated motion; changed hydraulic assumptions, not measured consumption')
    fig.tight_layout(); fig.savefig(directory/'hydraulic_sensitivity.png', dpi=150); plt.close(fig)
    return rows
