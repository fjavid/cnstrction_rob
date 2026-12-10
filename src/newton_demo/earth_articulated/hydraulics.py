"""Quasi-static double-acting cylinders; gauge pressure, no regeneration.

Moving inlet has makeup pressure; outlet uses at least return pressure. For
overrunning loads, force balance sets outlet backpressure and inlet energy is
still nonnegative. Static loads use closed load-holding valves: zero ideal flow,
nonzero chamber pressure. No leakage, compressibility or pressure transient model.
"""

import numpy as np
import warp as wp


@wp.struct
class CylinderState:
    force: float
    cap_pressure: float
    rod_pressure: float
    inlet_flow: float
    return_flow: float
    inlet_pressure: float


@wp.func
def cylinder_state(force: float, velocity: float, cap: float, annulus: float,
                   maximum: float, back: float, makeup: float, margin: float,
                   limit_force: int):
    result = CylinderState()
    moving = wp.abs(velocity) > 1.0e-8
    extension = velocity > 1.0e-8 or (not moving and force >= 0.0)
    inlet_min = wp.where(moving, makeup, 0.0)
    inlet_max = maximum-wp.where(moving, margin, 0.0)
    delivered = force
    if extension:
        if limit_force != 0:
            delivered = wp.clamp(force, cap*inlet_min-annulus*maximum, cap*inlet_max-annulus*back)
        result.cap_pressure = wp.max(inlet_min, (delivered+annulus*back)/cap)
        result.rod_pressure = (cap*result.cap_pressure-delivered)/annulus
        result.inlet_flow = cap*wp.max(velocity, 0.0)
        result.return_flow = annulus*wp.max(velocity, 0.0)
        result.inlet_pressure = result.cap_pressure
    else:
        if limit_force != 0:
            delivered = wp.clamp(force, cap*back-annulus*inlet_max, cap*maximum-annulus*inlet_min)
        result.rod_pressure = wp.max(inlet_min, (cap*back-delivered)/annulus)
        result.cap_pressure = (delivered+annulus*result.rod_pressure)/cap
        result.inlet_flow = annulus*wp.max(-velocity, 0.0)
        result.return_flow = cap*wp.max(-velocity, 0.0)
        result.inlet_pressure = result.rod_pressure
    result.force = delivered
    if not moving:
        result.inlet_flow = 0.0
        result.return_flow = 0.0
    return result


def evaluate(force, velocity, config, limit_force=True):
    """Vectorized independent CPU reference for hydraulic formulas/tests/plots."""
    hyd = config["hydraulics"]
    cap = np.pi*np.asarray(hyd["bore_diameter_m"])**2/4
    ann = cap-np.pi*np.asarray(hyd["rod_diameter_m"])**2/4
    force, velocity = np.broadcast_arrays(force, velocity)
    moving = np.abs(velocity) > 1e-8
    extension = (velocity > 1e-8) | (~moving & (force >= 0))
    pmin = np.where(moving, hyd["minimum_inlet_pressure_pa"], 0)
    pmax = hyd["pressure_limit_pa"]-np.where(moving, hyd["valve_margin_pa"], 0)
    back, maximum = hyd["return_pressure_pa"], hyd["pressure_limit_pa"]
    low = np.where(extension, cap*pmin-ann*maximum, cap*back-ann*pmax)
    high = np.where(extension, cap*pmax-ann*back, cap*maximum-ann*pmin)
    f = np.clip(force, low, high) if limit_force else force
    pc_ext = np.maximum(pmin, (f+ann*back)/cap)
    pr_ret = np.maximum(pmin, (cap*back-f)/ann)
    pc = np.where(extension, pc_ext, (f+ann*pr_ret)/cap)
    pr = np.where(extension, (cap*pc_ext-f)/ann, pr_ret)
    qin = np.where(extension, cap*np.maximum(velocity, 0), ann*np.maximum(-velocity, 0))
    qout = np.where(extension, ann*np.maximum(velocity, 0), cap*np.maximum(-velocity, 0))
    qin = np.where(moving, qin, 0.)
    qout = np.where(moving, qout, 0.)
    pin = np.where(extension, pc, pr)
    supplies = np.where(moving, pin+hyd["valve_margin_pa"], 0)
    supply = np.maximum(hyd["minimum_inlet_pressure_pa"]+hyd["valve_margin_pa"], supplies.max(axis=-1))
    if hyd["pump_architecture"] == "shared_load_sensing_approx":
        hydraulic_power = supply*qin.sum(axis=-1)
    else:
        hydraulic_power = np.sum(np.maximum(supplies, hyd["minimum_inlet_pressure_pa"])*qin, axis=-1)
    return {"force": f, "cap_pressure": pc, "rod_pressure": pr, "inlet_flow": qin,
            "return_flow": qout, "supply_pressure": supply, "hydraulic_power": hydraulic_power,
            "pump_power": hydraulic_power/hyd["pump_efficiency"]+hyd["idle_power_w"]}
