"""One-cycle HeightNet search, followed by cylinder Newton verification.

Horizon one matches the training transitions and avoids composing unverified
image predictions. Only the learned score is differentiated, never Newton.
Torch imports are local so scalar reports and ranking checks need no torch.
"""

import math
import time

import numpy as np

from newton_demo.common import write_json
from newton_demo.earth_articulated.metrics import finite_json
from . import dig, heuristic, planning
from .metrics import cylinder_score
from .surrogate_planning import shortlist


GATE_RULE = ("Use shortlists with at least two completed, finite candidates. Rank the full predicted score "
             "against the true cylinder score, among those candidates only. Predicted ties choose the first "
             "shortlist member; any tied verified minimum wins, with chance probability tied_minima/n. "
             "Spearman uses average ranks; a constant ranking contributes zero. Pass iff wins > sum(chance) "
             "and mean Spearman > 0, with at least one eligible shortlist.")


def predicted_fill(surface, target, footprint_weights, width_m=.0005):
    """Smooth height-field fill; surface is absolute z, with arbitrary leading axes.

    Use the metric's fractional XY coverage and cylinder planes. This models a
    soil column from the floor to the supported surface, not loose/bridged soil.
    The absolute fill error versus sharp height-field clipping is bounded by
    width_m * log(2) / depth (0.003466 at 0.10 m depth with a 0.5 mm width).
    """
    import torch
    from torch.nn import functional as F
    area = torch.as_tensor(footprint_weights, dtype=surface.dtype, device=surface.device)
    height = width_m*(F.softplus((surface-target["bottom_z_m"])/width_m)
                      - F.softplus((surface-target["surface_z_m"])/width_m))
    return (height*area).sum(dim=(-2, -1))/(target["depth_m"]*area.sum())


def model_state(planner):
    fields = planner.fields
    grid = fields["grid"]
    assert fields["final_surface"].shape == (80, 80) and np.isclose(grid["spacing"], .02)
    assert np.allclose(grid["lo"][:2], [-.5, -.8])
    x, y = [grid["lo"][a]+(np.arange(80)+.5)*grid["spacing"] for a in (0, 1)]
    return {"images": np.stack([fields["final_surface"]-fields["initial_surface"], fields["initial_surface"]]),
            "target": planner.target, "footprint_weights": fields["footprint_weights"],
            "terrain": {"weights": {"x": x, "y": y}, "final_surface": fields["final_surface"]}}


def model_actions(unit, bounds, state, config):
    """Four searched values plus the same terrain entry height as cylinder.stroke.

    The grid-bin max defining entry height is piecewise constant in the action:
    recompute it at every evaluation, with zero derivative inside each bin.
    Mask/bin boundaries are discontinuous; Newton rebuilds and screens the stroke.
    """
    import torch
    bounds = torch.as_tensor(bounds, dtype=unit.dtype, device=unit.device)
    actions = bounds[:, 0]+unit*(bounds[:, 1]-bounds[:, 0])
    arm = config["excavator"]
    wide = dict(config, excavator=dict(arm, bucket_size_m=[arm["bucket_size_m"][0],
                arm["bucket_size_m"][1]+2*arm["wall_thickness_m"], arm["bucket_size_m"][2]]))
    top = [heuristic.stroke_for(dict(zip(dig.ACTION, row)), state["terrain"], wide)[0]
           for row in actions.detach().cpu().numpy()]
    return torch.cat([actions, actions.new_tensor(top)[:, None]], dim=1)


def score_actions(ensemble, actions, state, search, options):
    """Full differentiable score for five physical model inputs, plus diagnostics."""
    import torch
    from torch.nn import functional as F
    images = torch.as_tensor(state["images"], dtype=actions.dtype, device=actions.device)
    delta, scalars, logits = ensemble.predict(images[None].expand(len(actions), -1, -1, -1),
                                             actions, return_logits=True)
    # HeightNet's field is a cycle delta, not the next height relative to the bed.
    fills = predicted_fill(images[0]+images[1]+delta, state["target"],
                           state["footprint_weights"], options["fill_clip_width_m"])
    fill, energy = fills.mean(0), scalars[..., 0].mean(0)
    spread = ((fills-fill).square().mean(0)+1e-12).sqrt()-1e-6
    infeasible = F.softplus(-logits).mean(0)
    base = energy/search["energy_reference_j"]+search["cylinder_fill_penalty_weight"]*fill
    score = base+options["penalties"]["infeasible"]*infeasible+options["penalties"]["uncertainty"]*spread
    return score, {"predicted_cylinder_score": base, "predicted_energy_j": energy,
                   "predicted_fill": fill, "fill_disagreement": spread,
                   "infeasibility_penalty_unweighted": infeasible}


def gradient_search(ensemble, state, bounds, config, options, seed):
    """Adam from random starts; retain starts as well as endpoints for diversity.

    Each evaluation is one action through the whole ensemble. Member evaluations
    are charged separately by decide. Keeping starts prevents losing all useful
    diversity when endpoints converge to the same unit-box corner.
    """
    import torch
    parameter = next(ensemble.members[0].parameters())
    initial = np.random.default_rng(seed).uniform(.05, .95, (options["starts"], 4))
    logits = torch.tensor(np.log(initial/(1-initial)), dtype=parameter.dtype,
                          device=parameter.device, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=options["learning_rate"])
    units, scores = [], []
    for step in range(options["steps"]+1):
        optimizer.zero_grad()
        unit = logits.sigmoid()
        score, _ = score_actions(ensemble, model_actions(unit, bounds, state, config),
                                 state, config["search"], options)
        assert torch.isfinite(score).all(), "Nonfinite HeightNet search score"
        if step in (0, options["steps"]):
            units.append(unit.detach().cpu().numpy())
            scores.append(score.detach().cpu().numpy())
        if step < options["steps"]:
            score.sum().backward()
            optimizer.step()
    unit, score = np.concatenate(units), np.concatenate(scores)
    order = np.argsort(score, kind="stable")
    return unit[order], score[order], options["starts"]*(options["steps"]+1)


def average_ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts)-(counts-1)/2)[inverse]


def decision_ranking(rows):
    """Same completed-only population as study.prediction_summary, with ties explicit."""
    eligible = [i for i, row in enumerate(rows) if row["completed"]
                and np.isfinite(row["predicted_score"]) and np.isfinite(row["verified_score"])]
    result = {"eligible_candidates": eligible, "compared": len(eligible) >= 2,
              "best_predicted_verified_best": None, "expected_by_chance": 0., "spearman": None}
    if len(eligible) < 2:
        return result
    predicted = np.array([rows[i]["predicted_score"] for i in eligible])
    verified = np.array([rows[i]["verified_score"] for i in eligible])
    best = verified == verified.min()
    pr, vr = average_ranks(predicted), average_ranks(verified)
    pr, vr = pr-pr.mean(), vr-vr.mean()
    denominator = np.linalg.norm(pr)*np.linalg.norm(vr)
    result.update(best_predicted_verified_best=bool(best[np.argmin(predicted)]),
                  expected_by_chance=float(best.mean()),
                  spearman=float(pr@vr/denominator) if denominator else 0.)
    return result


def ranking_summary(decisions):
    rows = [row["ranking"] for row in decisions if row["ranking"]["compared"]]
    wins = sum(row["best_predicted_verified_best"] for row in rows)
    chance = math.fsum(row["expected_by_chance"] for row in rows)
    spearman = math.fsum(row["spearman"] for row in rows)/len(rows) if rows else None
    return {"rule": GATE_RULE, "shortlists_compared": len(rows),
            "best_predicted_verified_best": wins, "expected_by_chance": chance,
            "mean_spearman": spearman,
            "ranks_better_than_chance": bool(rows and wins > chance and spearman > 0)}


def decide(planner, ensemble, seed):
    import torch
    options, config = planner.config["heightnet_search"], planner.config
    begin = time.perf_counter()
    state, bounds = model_state(planner), planning.unit_bounds(config, planner.target)
    unit, scores, evaluations = gradient_search(ensemble, state, bounds, config, options, seed)
    chosen, _ = shortlist(unit, scores, min(options["shortlist"], planner.worlds),
                           distance=options["distinct_distance_unit"])
    parameter = next(ensemble.members[0].parameters())
    with torch.no_grad():
        actions = model_actions(torch.as_tensor(np.array(chosen), dtype=parameter.dtype,
                                                device=parameter.device), bounds, state, config)
        predicted, parts = score_actions(ensemble, actions, state, config["search"], options)
    evaluations += len(chosen)  # shortlisted diagnostics also run the ensemble
    model_seconds = time.perf_counter()-begin
    ledger = planner.ledger
    charges = {"online_search_seconds": model_seconds, "model_plan_evaluations": evaluations,
               "model_member_evaluations": evaluations*len(ensemble.members)}
    for key, value in charges.items():
        ledger[key] = ledger.get(key, 0)+value
    # Persist search work before entering the expensive Newton batch.
    write_json(planner.output/"planning_ledger.json", finite_json(ledger))
    begin = time.perf_counter()
    before = ledger["world_cycles"]
    rows = planner.run([planning.actions_of(u, bounds) for u in chosen], horizon=1, source="verify_heightnet_mpc")
    seconds = time.perf_counter()-begin
    ledger["newton_verification_seconds"] = ledger.get("newton_verification_seconds", 0.)+seconds
    write_json(planner.output/"planning_ledger.json", finite_json(ledger))
    for index, (row, unit) in enumerate(zip(rows, chosen)):
        row.update(unit=np.asarray(unit).tolist(), predicted_score=float(predicted[index]),
                   verified_score=cylinder_score(row["estimated_pump_energy_j"], row["cylinder_fill_fraction"], config),
                   model_action=actions[index].cpu().tolist(),
                   **{key: float(value[index]) for key, value in parts.items()})
    completed = [row for row in rows if row["completed"] and np.isfinite(row["verified_score"])]
    selected = min(completed, key=lambda row: row["verified_score"]) if completed else None
    return selected, {"shortlist": rows, "ranking": decision_ranking(rows), **charges,
                       "newton_verification_seconds": seconds,
                       "verification_world_cycles": ledger["world_cycles"]-before,
                       "held_verification_slots": planner.worlds-len(rows)}
