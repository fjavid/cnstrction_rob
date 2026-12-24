"""Synthetic Batch 8 NPZ files for CPU smoke runs; these are not physics data.

python -m newton_demo.earth_hole.heightnet_synthetic --output /tmp/trenches.npz
"""

from pathlib import Path

import numpy as np


def generate(output, runs=7, worlds=8, cycles=20, seed=0):
    from .planning import save_transitions

    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(-.5+(np.arange(80)+.5)*.02, -.8+(np.arange(80)+.5)*.02, indexing="ij")
    bed = (.26+.002*np.cos(4*x)*np.sin(3*y)).astype(np.float32)
    rows = []
    for run in range(runs):
        for world in range(worlds):
            height = np.zeros((80, 80), dtype=np.float32)
            for cycle in range(cycles):
                u = rng.uniform(size=4)
                yaw = (2*u[0]-1)*np.arcsin(.15/.9)
                end, length, bottom = .67+.32*u[1], .06+.2*u[2], .07+.18*u[3]
                along = (x+.8)*np.cos(yaw)+y*np.sin(yaw)
                across = -(x+.8)*np.sin(yaw)+y*np.cos(yaw)
                # A smooth trench, with action-dependent location, length and depth.
                footprint = .5*(np.tanh((along-end)/.025)-np.tanh((along-end-length)/.025))*np.exp(-(across/.075)**4)
                change = -(.008+.035*(1-u[3]))*footprint
                change = np.maximum(change, -.45-height)
                held = cycle == 1 and (run*worlds+world) % 7 == 0
                valid = not (cycle == cycles-1 and (run*worlds+world) % 11 == 0)
                feasible = not held and u[2] < .85
                if held:
                    change = np.zeros_like(change)
                after = (height+change).astype(np.float32)
                mass = float(-change.sum()*.02**2*1600)
                labels = {"estimated_pump_energy_j": 200+700*mass+200*u[2],
                          "peak_boom_torque_nm": 100+80*u[1]+100*mass,
                          "peak_stick_torque_nm": 150+400*(1-u[3])+100*mass,
                          "peak_bucket_torque_nm": 60+150*u[2]+50*mass,
                          "removed_mass_kg": mass,
                          "cylinder_fill_before": max(0., 1-cycle/cycles),
                          "cylinder_fill_after": max(0., 1-(cycle+1)/cycles),
                          "feasible": float(feasible), "valid_physics": float(valid)}
                rows.append({"source": "synthetic_noisy_heuristic" if world % 2 == 0 else "synthetic_uniform_random",
                             "scene_seed": seed, "hole_depth_m": (.05, .10, .15)[run % 3],
                             "run": run, "world": world, "cycle": cycle, "held": held,
                             "action": [yaw, end, length, bottom, np.nan if held else float((bed+height).max())],
                             "height_before": height, "height_after": after,
                             "surface_before": bed+height, "surface_after": bed+after,
                             "thickness_before": .5+height, "thickness_after": .5+after, "labels": labels})
                height = after
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_transitions(rows, output, {"grid_lo": np.array([-.5, -.8, -.24]), "grid_spacing": .02,
                     "settled_surface": bed, "settled_thickness": np.full((80, 80), .5, dtype=np.float32),
                     "energy_kind": "synthetic quasi-static estimate, not measured consumption"}, cylinder=True)
    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    print(generate(**vars(parser.parse_args())))
