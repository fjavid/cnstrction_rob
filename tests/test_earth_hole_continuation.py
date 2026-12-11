"""Batch 7: exact save and restore of a coupled episode, and branching one world into another."""

import numpy as np
import pytest

from newton_demo.common import ROOT
from newton_demo.earth_hole.config import load_config


def test_restore_is_bit_identical_and_branching_copies_world_0_gpu():
    from newton_demo.common import initialize
    from newton_demo.earth_hole import branching, motion
    from newton_demo.earth_hole.continuation import identical
    from newton_demo.earth_hole.episode import Episode
    if initialize("cuda:0") is None:
        pytest.skip("CUDA required for Newton implicit MPM")
    config = load_config(ROOT/"configs/earth_hole/single_cycle.json", {
        "simulation": {"world_count": 2, "particle_spacing_m": .02}, "visualization": {"record_particles": False}})
    phases = config["cycles"]["scoop"]
    approach, cut = motion.build(phases[:1], config), motion.build(phases[1:2], config)
    episode = Episode(config, config["motion"]["park_pose"], config["motion"]["maximum_cycle_s"])
    episode.settle(.2)
    episode.run_cycle([approach]*2)
    snapshot, _ = branching.save(episode)
    assert snapshot["bytes"] > 0 and snapshot["elapsed_s"] == episode.elapsed_s
    first = episode.run_cycle([cut]*2)
    # The cut moves soil, so a restore that missed part of the state would show.
    assert np.abs(first["particles"][0]-episode.initial_particles.numpy()[:first["particles"].shape[1]]).max() > .05
    branching.load(episode, snapshot)
    again = episode.run_cycle([cut]*2)
    assert identical(first, again)
    # The execution world does not see what another world runs.
    branching.load(episode, snapshot)
    hold = motion.build([{"name": "hold", "duration_s": phases[1]["duration_s"], "points": [phases[1]["points"][0]]*2}], config)
    mixed = episode.run_cycle([cut, hold])
    assert identical(first, mixed, 0)
    # Branching copies world 0 into world 1, changes nothing outside the execution state (model constants,
    # index maps, particle world labels) and leaves world 0 on its own path.
    branching.load(episode, snapshot)
    info = branching.check_branch(episode, 0)
    assert info["unexpected"] == [], info["unexpected"]
    assert any(path.endswith("particle_q") for path in info["copied"]) and any("mjw_data" in path for path in info["copied"])
    now = episode.particles()
    np.testing.assert_array_equal(now["positions"][1], now["positions"][0])
    branched = episode.run_cycle([cut]*2)
    assert identical(first, branched, 0)
    # After a branch each world feels its own soil. World 0 cuts and world 1 holds, as in `mixed` without a
    # branch; world 1's joint torques must match its unbranched hold, not pick up world 0's cutting load
    # (which they would if the branch copied MuJoCo's body index map).
    from newton_demo.earth_hole.episode import joint_field
    branching.load(episode, snapshot)
    branching.branch(episode, 0)
    split = episode.run_cycle([cut, hold])
    assert identical(first, split, 0)
    torque = {name: joint_field(record["history"], "delivered_torque") for name, record in [("split", split), ("mixed", mixed)]}
    cut_load = np.abs(torque["mixed"][:, 0]-torque["mixed"][:, 1]).max()
    assert cut_load > 100 and np.abs(torque["split"][:, 1]-torque["mixed"][:, 1]).max() < .1*cut_load
    # The branched world follows world 0 closely: the same load in the bucket within 5 %.
    from newton_demo.earth_hole.simulate import bucket_mask
    loads = [bucket_mask(branched["particles"][w], branched["body_poses"][-1, w, 3], config).sum() for w in range(2)]
    assert loads[0] > 0 and abs(loads[1]/loads[0]-1) < .05
