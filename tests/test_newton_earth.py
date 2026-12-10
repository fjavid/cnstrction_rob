"""Physical definitions and complete reset/isolation checks for NewtonEarth."""

import numpy as np
import pytest

from newton_demo.newton_earth.rollout import load_settings, physical_metrics
from newton_demo.newton_earth.trajectory import cavity_mask, trajectory


def test_trajectory_geometry_and_velocity():
    config = load_settings()
    bounds = np.array(config["parameter_bounds"])
    for theta in [bounds[:,0], bounds[:,1], config["baseline_parameters"]]:
        times = np.linspace(0, 4.2, 301)
        p, a, v, w = trajectory(times, theta, config)
        eps = 1e-5
        plus = trajectory(times+eps, theta, config)
        minus = trajectory(times-eps, theta, config)
        np.testing.assert_allclose(v, (plus[0]-minus[0])/(2*eps), atol=1e-7)
        np.testing.assert_allclose(w, (plus[1]-minus[1])/(2*eps), atol=1e-7)
        # All bucket corners remain inside side walls and above the floor.
        from newton_demo.newton_earth.scene import bucket_boxes
        from newton_demo.newton_earth.plots import box_faces
        for xyz, angle in zip(p, a):
            pose = np.r_[xyz, 0, np.sin(angle/2), 0, np.cos(angle/2)]
            corners = np.concatenate([np.concatenate(box_faces(c, h, pose)) for c,h in bucket_boxes(config)])
            assert np.abs(corners[:,0]).max() < .38
            assert np.abs(corners[:,1]).max() < .22
            assert corners[:,2].min() > 0


def test_bucket_mass_and_wrench_work():
    config = load_settings()
    # Rotated translated cavity, one particle inside and three outside.
    angle = -np.pi/3
    pose = np.array([.12, 0, .60, 0, np.sin(angle/2), 0, np.cos(angle/2)])
    rotation = np.array([[np.cos(angle),0,np.sin(angle)], [0,1,0], [-np.sin(angle),0,np.cos(angle)]])
    points = np.array([[-.09,0,.06], [.02,0,.06], [-.09,.10,.06], [-.09,0,.14]])@rotation.T+pose[:3]
    np.testing.assert_array_equal(cavity_mask(points, pose, config), [True,False,False,False])
    force = np.tile([-10.,0,0,0,-2.,0], (2,1))
    velocity = np.tile([.1,0,0,0,.5,0], (3,1))
    metrics = physical_metrics(points, np.zeros_like(points), np.array([2.,3.,4.,5.]), pose,
                               force, velocity, np.array([1.,1.01,1.02]), config)
    assert metrics["retained_mass_kg"] == 2
    assert metrics["peak_force_n"] == 10
    assert metrics["positive_work_j"] == pytest.approx(.04)  # (1W translation+1W rotation)*.02s


def test_earth_reset_and_world_isolation():
    import warp as wp
    from newton_demo.newton_earth.rollout import EarthRollout
    from newton_demo.common import initialize
    if initialize("cuda:0") is None:
        pytest.skip("CUDA required for sparse MPM")
    config = load_settings()
    single = EarthRollout(config)
    a = single.run()
    q = single.state.particle_q.numpy().copy()
    b = single.run()
    np.testing.assert_allclose(q, single.state.particle_q.numpy(), atol=2e-6)
    assert a["metrics"][0]["valid"] and b["metrics"][0]["valid"]
    row = a["metrics"][0]
    assert row["retained_mass_kg"] > .1
    assert row["positive_work_j"] > 0 and row["peak_force_n"] > 0
    assert row["total_particle_mass_kg"] == pytest.approx(57.6, rel=1e-6)
    assert row["final_mean_vertical_reaction_n"] == pytest.approx(
        -9.81*row["lifted_mass_including_on_plates_kg"], rel=.02)
    batch = EarthRollout(config, worlds=2)
    c = batch.run()
    qb = batch.state.particle_q.numpy().reshape(2,-1,3).copy()
    # Newton selects a different FEM assembly path for one vs multiple worlds.
    # Individual particles may stay in the bucket versus fall out. Compare RMS
    # positions and aggregate outputs; do not assert identical grain paths.
    for world in range(2):
        error = qb[world]-q
        assert np.sqrt(np.mean(error**2)) < .5*config["voxel_size"]
        for metric in ["positive_work_j", "peak_force_n"]:
            assert c["metrics"][world][metric] == pytest.approx(a["metrics"][0][metric], rel=.05)
        assert c["metrics"][world]["retained_mass_kg"] == pytest.approx(row["retained_mass_kg"], rel=.1)
    theta = np.tile(config["baseline_parameters"], (2,1))
    theta[1,0] = config["parameter_bounds"][0][1]
    batch.run(theta)
    qc = batch.state.particle_q.numpy().reshape(2,-1,3)
    # A neighbor's different motion must not affect this world's solution.
    np.testing.assert_allclose(qb[0], qc[0], atol=2e-6)
    assert np.max(np.abs(qb[1]-qc[1])) > .005
    assert all(row["valid"] for row in c["metrics"])


def test_surrogate_training_and_gradient(tmp_path):
    pytest.importorskip("torch")
    from newton_demo.common import write_json
    from newton_demo.newton_earth.dataset import latin_hypercube
    from newton_demo.newton_earth.surrogate import train
    config = load_settings()
    x = latin_hypercube(96,config["parameter_bounds"],17)
    bounds = np.asarray(config["parameter_bounds"])
    u = (x-bounds[:,0])/(bounds[:,1]-bounds[:,0])
    y = np.column_stack([2*u[:,0]+u[:,1]**2,20+10*u[:,2],200+30*u[:,0]*u[:,1]])
    np.savez_compressed(tmp_path/"dataset.npz",theta=x,values=y,valid=np.ones(96,dtype=bool),
                        trajectory_id=np.arange(96))
    write_json(tmp_path/"metadata.json",{"complete":True,"config":config,
               "physics_calls":0,"end_to_end_seconds":0})
    report = train(tmp_path,tmp_path/"model",epochs=1500)
    assert report["gradient_check"]["passed"]
    assert np.all(np.asarray(report["metrics"]["test"]["rmse"]) < .15*y.std(0))
    ids = report["split_trajectory_ids"]
    assert not set(ids["train"]) & set(ids["test"])
    np.testing.assert_allclose(report["normalization"]["x_mean"],x[ids["train"]].mean(0))


@pytest.mark.parametrize("target",[[.3,.55,.7],[2.,-1.,.7]])
def test_projected_surrogate_optimizer_known_optimum(target):
    torch = pytest.importorskip("torch")
    from newton_demo.newton_earth.optimize import surrogate_candidates
    class Quadratic(torch.nn.Module):
        def forward(self,x):
            mass = 2-(x-x.new_tensor(target)).square().sum(-1)
            return torch.stack([mass,torch.ones_like(mass),torch.ones_like(mass)],dim=-1)
    config = load_settings()
    bounds = np.asarray(config["parameter_bounds"])
    norm = {"x_mean":bounds[:,0].tolist(),"x_std":(bounds[:,1]-bounds[:,0]).tolist(),
            "y_mean":[0,0,0],"y_std":[1,1,1]}
    candidates,_ = surrogate_candidates(Quadratic(),{"normalization":norm},config,1,13)
    observed = (np.array(candidates[0]["parameters"])-bounds[:,0])/(bounds[:,1]-bounds[:,0])
    np.testing.assert_allclose(observed,np.clip(target,0,1),atol=2e-4)


def test_earth_graph_matches_eager():
    from newton_demo.common import initialize
    from newton_demo.newton_earth.rollout import EarthRollout
    if initialize("cuda:0") is None:
        pytest.skip("CUDA required for sparse MPM")
    config = load_settings(smoke=True)
    captured = EarthRollout(config)
    captured.run()
    eager = EarthRollout(config,graph=False)
    eager.run()
    np.testing.assert_allclose(captured.state.particle_q.numpy(),eager.state.particle_q.numpy(),atol=2e-5)
    np.testing.assert_allclose(captured.wrench.numpy(),eager.wrench.numpy(),rtol=1e-4,atol=1e-3)


