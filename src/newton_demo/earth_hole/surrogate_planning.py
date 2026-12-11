"""Plan search on the learned model, verified in Newton (Batch 10).

`predicted_merit` rolls the ensemble over a plan of `horizon` dig actions from a mass map: each cycle's
predicted map change is added to the map and fed to the next cycle. It scores the plan as `planning.merit`
scores a simulated one: the predicted remaining required volume, over-excavated volume and soil outside
the spoil zone as fractions of the required amounts, plus the energy term, plus penalties for a
predicted infeasible cycle and for ensemble disagreement on the remaining volume. The entry height of every stroke is the settled
surface, as in the analytic screen; Newton verification reads it from the actual terrain.

`gradient_search` runs Adam on the plan in the unit box (through a sigmoid) from several starts.
`model_cem` runs CEM on the same predicted merit, with the same number of model evaluations as the
gradient search, so the two optimizers are compared on one predictor. Both return a shortlist that the
caller verifies in Newton (`planning.Planner.run`); only verified, completed plans may be selected.
Gradients are those of the learned model; nothing differentiates through Newton MPM.
"""

import time

import numpy as np

from . import dig, planning


def model_actions(unit, bounds, top_z):
    """Unit-box actions (torch, batch x 4) to model action rows (batch x 5) with the entry height appended."""
    import torch
    low, width = (torch.tensor(a, dtype=torch.float64) for a in (bounds[:, 0], np.diff(bounds, axis=1)[:, 0]))
    return torch.cat([low+unit*width, torch.full((unit.shape[0], 1), float(top_z), dtype=torch.float64)], dim=1)


def predicted_merit(ensemble, unit, state, bounds, search, weights):
    """Predicted merit of plans `unit` (batch x horizon x 4, torch) from the current mass-map state.

    `state` holds the current pooled change map `change`, the required volume and mass, the current
    missing volume and soil outside the spoil zone, and the settled surface.
    """
    import torch
    batch, horizon = unit.shape[0], unit.shape[1]
    change = torch.tensor(state["change"], dtype=torch.float64).expand(batch, -1)
    missing = torch.full((batch,), state["missing_m3"], dtype=torch.float64)
    over = torch.full((batch,), state["over_m3"], dtype=torch.float64)
    misplaced = torch.full((batch,), state["misplaced_kg"], dtype=torch.float64)
    energy = torch.zeros(batch, dtype=torch.float64)
    spread = torch.zeros(batch, dtype=torch.float64)
    infeasible = torch.zeros(batch, dtype=torch.float64)
    names = state["labels"]
    for h in range(horizon):
        actions = model_actions(unit[:, h], bounds, state["surface_z_m"])
        field, labels, feasible = ensemble.predict(torch.cat([change, actions], dim=1))
        change = change+field.mean(0)
        missing = missing+labels[..., names.index("missing_change_m3")].mean(0)
        spread = spread+labels[..., names.index("missing_change_m3")].std(0)
        over = over+labels[..., names.index("over_change_m3")].mean(0)
        misplaced = misplaced+labels[..., names.index("misplaced_change_kg")].mean(0)
        energy = energy+labels[..., names.index("estimated_pump_energy_j")].mean(0)
        infeasible = infeasible+torch.relu(.5-feasible.mean(0))
    value = ((torch.relu(missing)+torch.relu(over))/state["required_volume_m3"]+torch.relu(misplaced)/state["required_mass_kg"]
             + search["energy_weight"]*energy/(horizon*search["energy_ref_j_per_cycle"]))
    return value+weights["uncertainty"]*spread/state["required_volume_m3"]+weights["infeasible"]*infeasible


def model_state(planner, ensemble_labels):
    """Current state of the planner's decision point, in the model's terms."""
    from .surrogate import pool
    hole, fields = planner.hole, planner.fields
    return {"change": pool(planning.column_thickness(fields)-planner.settled_thickness).ravel(),
            "missing_m3": hole["missing_volume_m3"], "over_m3": hole["over_excavation_volume_m3"],
            "misplaced_kg": hole["limits"]["material_outside_spoil_zone"]["value"],
            "required_volume_m3": hole["required_volume_m3"], "required_mass_kg": hole["required_mass_kg"],
            "surface_z_m": planner.target["surface_z_m"], "labels": ensemble_labels}


def gradient_search(ensemble, state, bounds, search, options, seed):
    """Adam on the plan from `starts` random points; returns (unit plans best first, predicted merits, evaluations)."""
    import torch
    rng = np.random.default_rng(seed)
    horizon = search["horizon_cycles"]
    logits = torch.tensor(rng.normal(0, 1, (options["starts"], horizon, len(dig.ACTION))), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=options["learning_rate"])
    for _ in range(options["steps"]):
        optimizer.zero_grad()
        merit = predicted_merit(ensemble, torch.sigmoid(logits), state, bounds, search, options["penalties"])
        merit.sum().backward()
        optimizer.step()
    with torch.no_grad():
        unit = torch.sigmoid(logits)
        merit = predicted_merit(ensemble, unit, state, bounds, search, options["penalties"]).numpy()
    order = np.argsort(merit)
    return unit.numpy()[order], merit[order], options["starts"]*(options["steps"]+1)


def model_cem(ensemble, state, bounds, search, options, seed, evaluations):
    """CEM on the same predicted merit with the same number of plan evaluations."""
    import torch
    rng = np.random.default_rng(seed)
    horizon = search["horizon_cycles"]
    population = options["cem_population"]
    centre, spread = np.full((horizon, len(dig.ACTION)), .5), np.full((horizon, len(dig.ACTION)), .25)
    seen_unit, seen_merit, used = [], [], 0
    while used+population <= evaluations:
        unit = np.clip(rng.normal(centre, spread, (population, horizon, len(dig.ACTION))), 0, 1)
        with torch.no_grad():
            merit = predicted_merit(ensemble, torch.tensor(unit), state, bounds, search, options["penalties"]).numpy()
        used += population
        seen_unit.append(unit)
        seen_merit.append(merit)
        elite = unit[np.argsort(merit)[:options["cem_elite"]]]
        centre, spread = elite.mean(0), np.maximum(elite.std(0), search["minimum_std_unit"])
    unit, merit = np.concatenate(seen_unit), np.concatenate(seen_merit)
    order = np.argsort(merit)
    return unit[order], merit[order], used


def shortlist(unit, merit, count, distance=.05):
    """The best `count` plans, skipping near-duplicates (unit-box distance below `distance`)."""
    chosen = []
    for index in range(len(unit)):
        if all(np.abs(unit[index]-unit[j]).max() > distance for j in chosen):
            chosen.append(index)
        if len(chosen) == count:
            break
    return [unit[i] for i in chosen], [float(merit[i]) for i in chosen]


def verify(planner, plans, predicted, bounds, method):
    """Run the shortlisted plans in Newton; returns rows with predicted and verified merit."""
    rows = planner.run([planning.actions_of(u, bounds) for u in plans], source=f"verify_{method}")
    for row, u, p in zip(rows, plans, predicted):
        row.update(unit=np.asarray(u).ravel().tolist(), predicted_merit=p, method=method)
    return rows[:len(plans)]


def search_and_verify(planner, ensemble_path, seed, options):
    """Both optimizers on one predictor from the planner's decision state, each shortlist verified in Newton."""
    from .surrogate import LABELS, load_ensemble
    ensemble, _ = load_ensemble(ensemble_path)
    bounds = planning.unit_bounds(planner.config, planner.target)
    state = model_state(planner, LABELS)
    search = planner.config["search"]
    out = {}
    started = time.perf_counter()
    unit, merit, evaluations = gradient_search(ensemble, state, bounds, search, options, seed)
    gradient_seconds = time.perf_counter()-started
    started = time.perf_counter()
    cem_unit, cem_merit, cem_evaluations = model_cem(ensemble, state, bounds, search, options, seed, evaluations)
    cem_seconds = time.perf_counter()-started
    count = planner.worlds//2
    for method, (u, m, seconds, used) in {"surrogate_gradient": (unit, merit, gradient_seconds, evaluations),
                                          "surrogate_cem": (cem_unit, cem_merit, cem_seconds, cem_evaluations)}.items():
        plans, predicted = shortlist(u, m, count)
        out[method] = {"online_search_seconds": seconds, "model_plan_evaluations": used, "shortlist": plans,
                       "predicted": predicted, "best_offline_predicted_merit": float(m[0])}
    # One Newton batch verifies both shortlists, half the worlds each.
    plans = out["surrogate_gradient"]["shortlist"]+out["surrogate_cem"]["shortlist"]
    predicted = out["surrogate_gradient"]["predicted"]+out["surrogate_cem"]["predicted"]
    started = time.perf_counter()
    rows = verify(planner, plans, predicted, bounds, "shortlist")
    verify_seconds = time.perf_counter()-started
    first = len(out["surrogate_gradient"]["shortlist"])
    for index, row in enumerate(rows):
        row["method"] = "surrogate_gradient" if index < first else "surrogate_cem"
    for method in out:
        mine = [row for row in rows if row["method"] == method]
        completed = [row for row in mine if row["completed"]]
        out[method].update(verified=mine, selected=min(completed, key=lambda r: r["merit"]) if completed else None,
                           failed_in_newton=sum(not row["completed"] for row in mine),
                           newton_verification_seconds_shared=verify_seconds)
        out[method]["shortlist"] = [np.asarray(u).tolist() for u in out[method]["shortlist"]]
    return out
