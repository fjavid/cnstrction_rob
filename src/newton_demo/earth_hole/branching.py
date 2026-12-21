"""Save, restore and branch the state of a running `Episode` (Batch 7).

Newton 1.8.0 has no public checkpoint of a coupled MuJoCo and implicit MPM step, so this module
walks the episode's object graph and collects every Warp array that the step can change: the
rigid states and controller buffers, MuJoCo-Warp's `Data` (including its warm start), the soil
state with the solver's per-particle history (`mpm:` attributes), and the MPM solver's own
persistent fields (`LastStepData`: stress and collider-impulse warm starts, previous collider
poses, keyed impulses) and sparse-grid status. Model constants (`newton.Model`, MuJoCo-Warp's
`Model`) are left out, except the three mutable soil particle flag arrays. The per-cycle logs
are left out too: `run_cycle` clears them. So are arrays
that do not own their memory: views into the MPM solver's pooled per-step temporaries.

`save` and `load` copy every collected array, for all worlds. Whether that set is complete is
checked by running the same steps from a restored state and requiring bit-identical particles
and joints (`tests/test_earth_hole_continuation.py`).

`branch` copies one world's state into the other worlds. It copies only an explicit list of
execution state (`BRANCHED`): the rigid states and joint controls, MuJoCo-Warp's `Data` (arrays with
one row per world), the soil state with its per-particle history, the soil wrench, the proxy
velocity, the passage monitor's memory and all three particle flag arrays. Within those, an array is copied block by block when its
leading dimension is a per-world count. Nothing else is touched: index maps such as
`SolverMuJoCo.mjc_body_to_newton` or the particle world labels, and per-body constants such as the
gains, are laid out per body or per world too and must stay as they are (`check_branch` verifies
this). The MPM grid-backed and particle-backed warm starts of the target worlds are cleared by the
solver's own masked reset (`SolverImplicitMPM.reset` with a world mask and no particle flags), which
also refreshes their previous collider poses. A branched world is therefore not bit-identical to its
source; how close it stays is measured, not assumed.
"""

import time

import numpy as np
import warp as wp

PREFIXES = ("newton", "mujoco_warp", "warp", "newton_demo")
RESET_BY_SOLVER = ("mpm._last_step_data.", "mpm._grid_status", "mpm._grid_accumulated_status")
LOGS = ("history", "body_poses", "body_velocities", "body_wrenches", "qref", "vref", "snapshots", "passage_series",
        "passage_depth", "soil_momentum", "collider_impulse", "passage_event", "passage_leave", "floor_event",
        "floor_where", "initial_particles", "config", "statics")


def _skipped():
    import mujoco_warp
    import newton
    return (newton.Model, newton.ModelBuilder, mujoco_warp.Model, wp.Device, wp.Kernel, wp.Function, wp.Graph, type)


def particle_flags(episode):
    """The model flags and both Newton 1.8.0 solver copies; all are mutable state."""
    if getattr(episode, "mpm", None) is None:
        return {}
    return {"soil_model.particle_flags": episode.soil_model.particle_flags,
            "mpm._mpm_model.particle_flags": episode.mpm._mpm_model.particle_flags,
            "mpm._mpm_model.material_particle_flags": episode.mpm._mpm_model.material_particle_flags}


def episode_arrays(episode):
    """Every Warp array the episode's step can change, as {path: array}, one entry per array object."""
    skipped = _skipped()
    found, seen = {}, set()

    def visit(obj, path, depth):
        if id(obj) in seen or depth > 14 or obj is None or isinstance(obj, (str, bytes, int, float, bool, np.ndarray)):
            return
        seen.add(id(obj))
        if isinstance(obj, wp.array):
            # Arrays that do not own their memory are views into pooled solver temporaries (cell and
            # particle-cell indices, colouring, collider scratch), rebuilt every step; their pool may have
            # moved on, and cloning one crashed. Owned arrays hold all persistent state.
            if obj.ptr is not None and obj.size > 0 and obj.deleter is not None:
                found[path] = obj
            return
        if isinstance(obj, skipped) or callable(obj) and not hasattr(obj, "__dict__"):
            return
        if isinstance(obj, dict):
            items = obj.items()
        elif isinstance(obj, (list, tuple)):
            items = enumerate(obj)
        elif type(obj).__module__.startswith(PREFIXES):
            fields = dict(getattr(obj, "__dict__", {}))
            for name in getattr(type(obj), "__slots__", ()):
                if hasattr(obj, name):
                    fields[name] = getattr(obj, name)
            items = fields.items()
        else:
            return
        for key, value in items:
            visit(value, f"{path}.{key}", depth+1)

    for key, value in vars(episode).items():
        if key not in LOGS:
            visit(value, key, 0)
    # Models otherwise contain constants and are skipped. Removal changes these
    # three arrays in place, including the one on newton.Model itself.
    collected = {id(value) for value in found.values()}
    for path, array in particle_flags(episode).items():
        if id(array) not in collected:
            found[path] = array
            collected.add(id(array))
    return found


def save(episode):
    """Copy of the episode's complete changing state, on its device. Returns (snapshot, seconds)."""
    wp.synchronize_device(episode.device)
    start = time.perf_counter()
    arrays = episode_arrays(episode)
    snapshot = {"arrays": [(array, wp.clone(array)) for array in arrays.values()], "elapsed_s": episode.elapsed_s,
                "bytes": int(sum(array.capacity for array in arrays.values()))}
    wp.synchronize_device(episode.device)
    return snapshot, time.perf_counter()-start


def load(episode, snapshot):
    """Put a saved state back into the same arrays (the captured CUDA graph keeps working). Returns seconds."""
    wp.synchronize_device(episode.device)
    start = time.perf_counter()
    for array, copy in snapshot["arrays"]:
        array.assign(copy)
    episode.elapsed_s = snapshot["elapsed_s"]
    wp.synchronize_device(episode.device)
    return time.perf_counter()-start


def branched_arrays(episode):
    """The execution state `branch` copies: {path: (array, per-world block counts it may have)}."""
    roots = {"state0": episode.state0, "state1": episode.state1, "control_data": episode.control_data,
             "rigid.mjw_data": episode.rigid.mjw_data, "wrench": episode.wrench}
    if episode.mpm is not None:
        roots.update({"soil_state": episode.soil_state, "proxy_velocity": episode.proxy_velocity,
                      "passage_last": episode.passage_last})
        roots.update(particle_flags(episode))
    counts = per_world_counts(episode)
    found, seen = {}, set()
    for root, obj in roots.items():
        for path, array in episode_arrays(_Holder(obj)).items():
            if id(array) in seen:          # soil_state.body_q is state0.body_q, soil_state.body_qd the proxy velocity
                continue
            seen.add(id(array))
            allowed = {episode.worlds} if root == "rigid.mjw_data" else counts
            found[root+path[len("value"):]] = (array, allowed)
    return found


class _Holder:
    def __init__(self, value):
        self.value = value


def per_world_counts(episode):
    model = episode.model
    counts = {model.body_count, model.joint_coord_count, model.joint_dof_count, episode.worlds}
    if episode.mpm is not None:
        counts |= {episode.soil_model.particle_count, episode.soil_model.body_count}
    return {count for count in counts if count % episode.worlds == 0}


def branch(episode, source=0):
    """Copy world `source` into every other world. Returns {"copied": paths, "shared": paths, "seconds": s}."""
    worlds = episode.worlds
    assert worlds > 1 and 0 <= source < worlds
    wp.synchronize_device(episode.device)
    start = time.perf_counter()
    copied, shared = [], []
    for path, (array, counts) in branched_arrays(episode).items():
        if array.ndim == 0 or array.shape[0] not in counts:
            shared.append(path)
            continue
        block = array.shape[0]//worlds
        values = array.numpy()
        values[:] = np.concatenate([values[source*block:(source+1)*block]]*worlds)
        array.assign(values)
        copied.append(path)
    if episode.mpm is not None:
        # Grid-backed warm starts and the previous collider poses of the target worlds, from the solver itself.
        mask = np.ones(worlds+1, dtype=bool)
        mask[source] = mask[-1] = False
        episode.mpm.reset(episode.soil_state, world_mask=wp.array(mask, dtype=wp.bool, device=episode.device), flags=0)
    wp.synchronize_device(episode.device)
    return {"copied": copied, "shared": shared, "seconds": time.perf_counter()-start}


def check_branch(episode, source=0):
    """Branch, and list every array outside the branched execution state that the branch changed.

    Expected changes: the solver's warm starts, collider-pose cache and grid rebuild status, which its
    masked reset clears or refreshes for the target worlds (`RESET_BY_SOLVER`). Anything else listed is
    a branching error.
    """
    copied = {id(array) for array, _ in branched_arrays(episode).values()}
    before = {path: (array, array.numpy().copy()) for path, array in episode_arrays(episode).items() if id(array) not in copied}
    result = branch(episode, source)
    changed = [path for path, (array, values) in before.items() if not np.array_equal(array.numpy(), values, equal_nan=True)]
    return {**result, "changed_outside": changed, "unexpected": [path for path in changed if not path.startswith(RESET_BY_SOLVER)]}
