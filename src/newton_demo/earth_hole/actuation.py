"""Swing motor and the pump shared by the three cylinders and that motor.

Quasi-static, gauge pressure, no regeneration, like the preserved cylinder
model. The motor displacement D [m3/rad] is the effective value at the swing
joint, gearbox included. Driving: |torque| = eta_mech*D*(p_in-p_return) and
Q_in = D*|rate|/eta_vol. Braking or overrunning: the inlet is filled at makeup
pressure with Q_in = D*|rate| and the outlet throttles the load; nothing is
recovered. Stationary: closed valves, no flow. The same torque limit is used
for driving and braking, which is the smaller of the two.

The pump is the preserved shared load-sensing approximation over four
actuators: supply pressure is the highest moving inlet pressure plus the valve
margin, and pump input is supply*total flow/pump efficiency. Actuator
efficiencies enter once, through each actuator's own pressure and flow. All
energies from this model are estimates, not measured consumption.
"""

import numpy as np
import warp as wp

from newton_demo.earth_articulated import hydraulics as cylinders


@wp.struct
class MotorState:
    torque: float
    inlet_pressure: float
    outlet_pressure: float
    inlet_flow: float


@wp.func
def motor_state(torque: float, rate: float, displacement: float, mechanical: float, volumetric: float,
                maximum: float, back: float, makeup: float, margin: float, limit_torque: int):
    result = MotorState()
    moving = wp.abs(rate) > 1.0e-8
    delivered = torque
    if limit_torque != 0:
        bound = mechanical*displacement*(maximum-wp.where(moving, margin, 0.0)-back)
        delivered = wp.clamp(torque, -bound, bound)
    if moving and delivered*rate > 0.0:
        result.inlet_pressure = wp.max(makeup, back+wp.abs(delivered)/(mechanical*displacement))
        result.outlet_pressure = back
        result.inlet_flow = displacement*wp.abs(rate)/volumetric
    elif moving:
        result.inlet_pressure = makeup
        result.outlet_pressure = makeup+wp.abs(delivered)*mechanical/displacement
        result.inlet_flow = displacement*wp.abs(rate)
    else:
        result.inlet_pressure = back+wp.abs(delivered)/(mechanical*displacement)
        result.outlet_pressure = back
        result.inlet_flow = 0.0
    result.torque = delivered
    return result


def evaluate(force, speed, swing_torque, swing_rate, config, limit=True):
    """Vectorized CPU reference for the four actuators and the shared pump.

    force, speed: (..., 3) cylinder force [N] and rod speed [m/s].
    swing_torque, swing_rate: (...) requested joint torque [N m] and rate [rad/s].
    """
    hyd = config["hydraulics"]
    assert hyd["pump_architecture"] == "shared_load_sensing_approx" and not hyd["regeneration"]
    motor = hyd["swing_motor"]
    arm = cylinders.evaluate(force, speed, config, limit)
    d, em, ev = motor["displacement_m3_per_rad"], motor["mechanical_efficiency"], motor["volumetric_efficiency"]
    maximum, back = hyd["pressure_limit_pa"], hyd["return_pressure_pa"]
    makeup, margin = hyd["minimum_inlet_pressure_pa"], hyd["valve_margin_pa"]
    torque, rate = np.broadcast_arrays(np.asarray(swing_torque, dtype=float), np.asarray(swing_rate, dtype=float))
    moving = np.abs(rate) > 1e-8
    bound = em*d*(maximum-np.where(moving, margin, 0)-back)
    delivered = np.clip(torque, -bound, bound) if limit else torque
    driving = moving & (delivered*rate > 0)
    inlet = np.where(driving, np.maximum(makeup, back+np.abs(delivered)/(em*d)),
                     np.where(moving, makeup, back+np.abs(delivered)/(em*d)))
    flow = np.where(driving, d*np.abs(rate)/ev, np.where(moving, d*np.abs(rate), 0.))
    supply = np.maximum(arm["supply_pressure"], np.where(moving, inlet+margin, 0))
    total = arm["inlet_flow"].sum(axis=-1)+flow
    hydraulic = supply*total
    return {"cylinder_force": arm["force"], "cap_pressure": arm["cap_pressure"], "rod_pressure": arm["rod_pressure"],
            "cylinder_inlet_flow": arm["inlet_flow"], "swing_torque": delivered, "swing_inlet_pressure": inlet,
            "swing_inlet_flow": flow, "supply_pressure": supply, "total_flow": total, "hydraulic_power": hydraulic,
            "pump_power": hydraulic/hyd["pump_efficiency"]+hyd["idle_power_w"],
            "flow_exceeded": total > hyd["total_flow_limit_m3_s"]}
