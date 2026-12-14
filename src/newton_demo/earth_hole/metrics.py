"""Hole geometry, disposal and mass accounting measured from particles.

Everything is evaluated on a metric grid that is independent of the MPM grid.
Particle mass is spread over cells to get an occupied fraction, and the terrain
is the top of the soil stack resting on the floor. Material above a clear gap of
two particle sizes does not set it; a particle closer to the stack than that
still does. Over-excavation and raised ground come from that supported surface: a
cell counts as soil by the part of its height below the surface. The missing
volume is the larger of that reading and the occupied fraction of resting
particles in the required region, so loose soil left in the hole counts. Summing cell-by-cell mass differences
instead turns particle sampling noise into volume: 1 mm of random particle
motion in an undug bed reads as several required volumes of over-excavation.
For the same reason a surface change smaller than a declared dead-band is not
counted as lowered or raised ground, and mass movements are net balances of
whole regions taken from the particle ledger.
"""

from itertools import product

import numpy as np

from .target import LOCATIONS, ORIGINS, classify, coverage, footprint_distance, local_xy, make_target, region_weights


def make_grid(config, spacing=None):
    site, metric = config["site"], config["metric"]
    spacing = spacing or metric["grid_spacing_m"]
    (x_lo, x_hi), (y_lo, y_hi) = site["bounds_xy_m"]
    lo = np.array([x_lo, y_lo, site["floor_z_m"]])
    cells = np.array([x_hi-x_lo, y_hi-y_lo, metric["height_m"]])/spacing
    assert np.allclose(cells, np.round(cells)), "Metric spacing must divide the site box"
    return {"lo": lo, "spacing": float(spacing), "shape": tuple(int(n) for n in np.round(cells))}


def occupancy(points, masses, grid, density):
    """Mass ratio mass/(density*cell volume) per cell, and the mass outside the grid.

    A particle is a cube of its own bulk volume mass/density, divided exactly
    among the cells it overlaps. A regular lattice of such cubes fills space, so
    an undeformed bed has ratio one and a partly covered cell gets its covered
    fraction. The ratio is continuous in particle position (no binning jumps).
    """
    points, masses = np.asarray(points, dtype=float), np.asarray(masses, dtype=float)
    total_mass = masses.sum()
    finite = np.isfinite(points).all(axis=1)
    points, masses = points[finite], masses[finite]
    spacing, shape = grid["spacing"], np.array(grid["shape"])
    side = np.cbrt(masses/density)/spacing
    low = (points-grid["lo"])/spacing-.5*side[:, None]
    high = low+side[:, None]
    first = np.floor(low).astype(int)
    span = int(np.ceil(side.max()))+1
    cells = first[None]+np.arange(span)[:, None, None]
    share = np.clip(np.minimum(high, cells+1)-np.maximum(low, cells), 0, None)/side[:, None]
    inside = (cells >= 0) & (cells < shape)
    deposited = np.zeros(int(np.prod(shape)))
    for i, j, k in product(range(span), repeat=3):
        keep = inside[i, :, 0] & inside[j, :, 1] & inside[k, :, 2]
        index = np.ravel_multi_index((cells[i, keep, 0], cells[j, keep, 1], cells[k, keep, 2]), shape)
        weight = masses[keep]*share[i, keep, 0]*share[j, keep, 1]*share[k, keep, 2]
        deposited += np.bincount(index, weights=weight, minlength=len(deposited))
    outside_mass = float(total_mass-deposited.sum())
    return deposited.reshape(shape)/(density*spacing**3), outside_mass


def gap_cells(masses, density, spacing):
    """Cells in the smallest vertical gap that separates unsupported material: two particle sizes.

    Real MPM beds have voids of about one particle size between disordered
    particles, so a thinner gap is not evidence of flying material.
    """
    return max(1, int(np.ceil(2*np.cbrt(np.max(masses)/density)/spacing-1e-9)))


def supported_surface(fraction, grid, threshold, gap=1):
    """Terrain elevation per column [m] and the occupied volume above it [m^3].

    Walk up from the floor to the first run of `gap` cells whose occupied
    fraction is below `threshold`. Cells under the last one before that run
    count as full; that cell and the next count by their fractions. This is
    exact for a sharp interface in soil at the reference density, and moving a
    particle between the two interface cells does not move the surface.
    Loose soil at the interface reads low by its missing fraction of those two
    cells. Material above the run (flying or bridged) is reported, not counted.
    """
    spacing, floor = grid["spacing"], grid["lo"][2]
    layers = fraction.shape[2]
    low = np.pad(fraction < threshold, ((0, 0), (0, 0), (0, gap-1)), constant_values=True)
    ends = np.all([low[:, :, shift:shift+layers] for shift in range(gap)], axis=0)
    top = np.where(ends.any(axis=2), ends.argmax(axis=2), layers)
    last_full = np.take_along_axis(fraction, np.clip(top-1, 0, None)[..., None], axis=2)[..., 0]
    first_low = np.take_along_axis(fraction, np.clip(top, None, layers-1)[..., None], axis=2)[..., 0]
    band = np.where(top > 0, last_full, 0.)+np.where(top < layers, first_low, 0.)
    surface = floor+np.clip(top-1, 0, None)*spacing+band*spacing
    above = np.arange(layers)[None, None, :] > top[:, :, None]
    return surface, float((fraction*above).sum()*spacing**3)


def mass_ledger(initial_points, final_points, masses, target, grid, in_bucket=None, airborne=None):
    """Mass [kg] by initial origin (rows, ORIGINS) and final location (columns, LOCATIONS)."""
    origin = classify(initial_points, target, grid)
    assert origin.max() < len(ORIGINS), "Initial particles must start inside the site"
    final = classify(final_points, target, grid, in_bucket, airborne)
    flat = np.bincount(origin*len(LOCATIONS)+final, weights=np.asarray(masses, dtype=float),
                       minlength=len(ORIGINS)*len(LOCATIONS))
    return flat.reshape(len(ORIGINS), len(LOCATIONS))


def evaluate_hole(initial_points, final_points, masses, config, in_bucket=None, spacing=None):
    """Measure the final terrain against the target. Returns (metrics, fields).

    `initial_points` is the settled terrain before the first cycle; the same
    particles, in the same order, are in `final_points`. `in_bucket` marks final
    particles carried by the machine: they are excluded from the terrain and
    reported in the ledger. Without that mask, material held more than three
    cells above its column's terrain is still found and reported as airborne.
    `metrics` is JSON-ready; `fields` holds grid arrays.
    """
    initial_points, final_points = np.asarray(initial_points, dtype=float), np.asarray(final_points, dtype=float)
    masses = np.asarray(masses, dtype=float)
    assert len(initial_points) == len(final_points) == len(masses), "Particles may not be created or deleted"
    tolerance, density = config["tolerances"], config["site"]["bulk_density_kg_m3"]
    grid = make_grid(config, spacing)
    dx = grid["spacing"]
    threshold, dead_band = config["metric"]["occupancy_threshold"], config["metric"]["surface_change_dead_band_m"]
    on_ground = np.ones(len(masses), dtype=bool) if in_bucket is None else ~np.asarray(in_bucket, dtype=bool)
    ratio0, outside0 = occupancy(initial_points, masses, grid, density)
    ratio1, outside1 = occupancy(final_points[on_ground], masses[on_ground], grid, density)
    gap = gap_cells(masses, density, dx)
    h0, _ = supported_surface(np.clip(ratio0, 0, 1), grid, threshold, gap)
    h1, unsupported = supported_surface(np.clip(ratio1, 0, 1), grid, threshold, gap)
    # Final particles resting on nothing: centre above the terrain of its own and the eight
    # neighbouring columns by more than the separating gap plus the one cell by which loose
    # soil at the surface can read low. The neighbours keep the face of a steep wall, whose
    # half-covered columns read low, from counting as airborne.
    padded = np.pad(h1, 1, mode="edge")
    near = np.max([padded[i:i+h1.shape[0], j:j+h1.shape[1]] for i in range(3) for j in range(3)], axis=0)
    column = np.clip(np.floor((np.nan_to_num(final_points[:, :2])-grid["lo"][:2])/dx).astype(int),
                     0, np.array(grid["shape"][:2])-1)
    airborne = on_ground & (final_points[:, 2] > near[column[:, 0], column[:, 1]]+(gap+1)*dx)
    x, y = [grid["lo"][axis]+(np.arange(grid["shape"][axis])+.5)*dx for axis in range(2)]
    plan = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)
    in_footprint = footprint_distance(plan, config["target"]["footprint"]) <= 0
    assert in_footprint.any(), "Bottom footprint is smaller than one metric cell"
    target = make_target(config, float(np.median(h0[in_footprint])))
    w = region_weights(grid, target)
    bottom, top, spoil = w["bottom_footprint"], w["top_footprint"], w["spoil"]
    protected = (1-top)*(1-spoil)
    cell_floor = grid["lo"][2]+np.arange(grid["shape"][2])*dx
    solid0 = np.clip((h0[:, :, None]-cell_floor)/dx, 0, 1)
    solid1 = np.clip((h1[:, :, None]-cell_floor)/dx, 0, 1)
    lowered = (h0-h1) > dead_band
    raised = np.where((h1-h0) > dead_band, h1-h0, 0.)
    required_volume = float((w["required"]*solid0).sum()*dx**3)
    assert required_volume > 0, "Empty removal volume: no initial soil inside the required region"
    required_mass = density*required_volume
    # Spec section 4 sums the occupied fraction over C; the supported surface misses loose soil lying above
    # it. A hole must be clear by both readings.
    missing_surface = float((w["required"]*solid1).sum()*dx**3)
    resting = on_ground & ~airborne                  # material held or flying above the hole is reported as airborne
    ratio_resting, _ = occupancy(final_points[resting], masses[resting], grid, density)
    missing_occupied = float((w["required"]*np.clip(ratio_resting, 0, 1)).sum()*dx**3)
    missing = max(missing_surface, missing_occupied)
    over = float(((1-w["allowed"])*np.maximum(solid0-solid1, 0)*lowered[:, :, None]).sum()*dx**3)

    error = h1-target["bottom_z_m"]
    within = np.abs(error) <= tolerance["bottom_height_m"]
    reached = (h1 <= target["bottom_z_m"]+tolerance["bottom_height_m"]) & (top >= .5)
    reached_area = float(reached.sum()*dx**2)
    reached_local = local_xy(plan[reached], target["footprint"])
    extent = (np.ptp(reached_local, axis=0)+dx) if reached.any() else np.zeros(2)
    wall = lowered & (w["distance"] > 0) & (h1 > target["bottom_z_m"]+tolerance["bottom_height_m"])
    slope = np.degrees(np.arctan(np.hypot(*np.gradient(h1, dx))))
    piled = (raised > 0) & (top < .5)

    ledger = mass_ledger(initial_points, final_points, masses, target, grid, in_bucket, airborne)
    row, col = ORIGINS.index, LOCATIONS.index
    total_mass = float(masses.sum())
    dig = ["required", "excavation"]
    net_gain = {name: float(ledger[:, col(name)].sum()-ledger[row(name)].sum()) for name in ORIGINS}
    dig_mass0 = float(sum(ledger[row(name)].sum() for name in dig))
    dig_mass1 = float(sum(ledger[:, col(name)].sum() for name in dig))
    # Compaction: soil of the excavation column that lies under its measured surface, at the column's
    # initial bulk density, against the space under that surface. Soil above the surface is loose (it
    # is reported as unsupported volume or airborne mass); counting it here would read bulking as compaction.
    dig_volume0, dig_volume1 = [float((top*(h-grid["lo"][2])).sum()*dx**2) for h in (h0, h1)]
    dig_codes = [LOCATIONS.index(name) for name in dig]
    under_mass = []
    for points, h, kwargs in ((initial_points, h0, {}), (final_points, h1, {"in_bucket": in_bucket, "airborne": airborne})):
        cell = np.clip(np.floor((np.nan_to_num(points[:, :2])-grid["lo"][:2])/dx).astype(int), 0, np.array(grid["shape"][:2])-1)
        under = np.isin(classify(points, target, grid, **kwargs), dig_codes) & (points[:, 2] <= h[cell[:, 0], cell[:, 1]])
        under_mass.append(float(masses[under].sum()))
    compaction = under_mass[1]*dig_volume0/under_mass[0]-dig_volume1
    # The allowed ring: the top-footprint column outside the bottom footprint, where side slopes may form.
    # Soil dug out of C and left there was deposited outside the spoil zone. Ring soil reshaped into a
    # slope is not, so this counts by origin, not by net balance.
    labels = [classify(points, target, grid, **kwargs) for points, kwargs in
              ((initial_points, {}), (final_points, {"in_bucket": in_bucket, "airborne": airborne}))]
    ring = [(label == LOCATIONS.index("excavation")) & (footprint_distance(np.nan_to_num(points[:, :2]), target["footprint"]) > 0)
            for label, points in zip(labels, (initial_points, final_points))]
    ring_gain = float(masses[ring[1]].sum()-masses[ring[0]].sum())
    required_in_ring = float(masses[(labels[0] == LOCATIONS.index("required")) & ring[1]].sum())
    required_origin = float(ledger[row("required")].sum())
    mass_limit = tolerance["misplaced_mass_fraction"]*required_mass
    limits = {"remaining_required_material": (missing, tolerance["missing_volume_fraction"]*required_volume),
              "over_excavation": (over, tolerance["over_volume_fraction"]*required_volume),
              # Soil deposited outside the spoil zone (spec section 4): the net gain of other ground plus the
              # soil of C that ends in the allowed ring around the hole. A net loss of other ground (soil
              # scraped off it) does not offset soil left in the ring.
              "material_outside_spoil_zone": (max(net_gain["other"], 0.)+required_in_ring, mass_limit),
              # Spec section 4: outside the allowed region A the original terrain is protected. Inside A the side
              # slopes may emerge from the soil, so loosened soil there is not a failure; it is reported below.
              "ground_raised_on_protected_ground": (float((protected*raised).sum()*dx**2), tolerance["misplaced_mass_fraction"]*required_volume),
              "material_in_bucket": (float(ledger[:, col("bucket")].sum()), mass_limit),
              "unsupported_material": (float(ledger[:, col("airborne")].sum()), mass_limit),
              "escaped_material": (float(ledger[:, col("escaped")].sum()), mass_limit),
              "compaction": (compaction, tolerance["compaction_volume_fraction"]*required_volume)}
    coverage_fraction = float((bottom*within).sum()/bottom.sum())
    failures = [name for name, (value, limit) in limits.items() if value > limit]
    if coverage_fraction < tolerance["minimum_bottom_coverage"]:
        failures.append("bottom_coverage")
    metrics = {
        "metric_grid_spacing_m": dx, "surface_change_dead_band_m": dead_band, "target": target,
        "required_volume_m3": required_volume, "required_mass_kg": required_mass,
        "missing_volume_m3": missing, "missing_volume_below_surface_m3": missing_surface,
        "missing_volume_occupied_m3": missing_occupied, "over_excavation_volume_m3": over,
        "compaction_volume_m3": compaction, "unsupported_volume_m3": unsupported,
        "excavation_column_bulk_density_kg_m3": {"initial": under_mass[0]/dig_volume0, "final": under_mass[1]/dig_volume1},
        "excavation_column_mass_above_surface_kg": {"initial": dig_mass0-under_mass[0], "final": dig_mass1-under_mass[1]},
        "bottom_coverage_fraction": coverage_fraction,
        "bottom_error_mean_m": float((bottom*error).sum()/bottom.sum()),
        "bottom_error_rms_m": float(np.sqrt((bottom*error**2).sum()/bottom.sum())),
        "bottom_error_max_abs_m": float(np.abs(error[bottom >= .5]).max()),
        "bottom_area_error_m2": reached_area-target["footprint_area_m2"],
        "bottom_equivalent_diameter_error_m": float(2*np.sqrt(reached_area/np.pi)-2*np.sqrt(target["footprint_area_m2"]/np.pi)),
        "bottom_extent_error_m": (extent-np.asarray(target["footprint"]["size_m"])).tolist(),
        "maximum_top_margin_m": float(w["distance"][lowered].max()) if lowered.any() else 0.,
        "side_slope_mean_deg": float(slope[wall].mean()) if wall.any() else None,
        "side_slope_p95_deg": float(np.percentile(slope[wall], 95)) if wall.any() else None,
        "maximum_surface_change_m": float(np.abs(h1-h0).max()),
        "spoil_pile_volume_m3": float((spoil*raised).sum()*dx**2),
        "spoil_pile_height_m": float(raised[spoil >= .5].max()),
        "pile_footprint_m2": float(piled.sum()*dx**2),
        "pile_footprint_outside_zone_m2": float((piled*protected).sum()*dx**2),
        "raised_outside_spoil_volume_m3": float(((1-spoil)*raised).sum()*dx**2),
        "protected_raised_volume_m3": limits["ground_raised_on_protected_ground"][0],
        "maximum_raise_outside_spoil_m": float(raised[spoil < .5].max()),
        "mass_ledger_kg": {origin: dict(zip(LOCATIONS, ledger[i].tolist())) for i, origin in enumerate(ORIGINS)},
        "total_mass_kg": total_mass, "ledger_residual_kg": float(ledger.sum()-total_mass),
        "mass_outside_metric_grid_kg": {"initial": outside0, "final_ground": outside1},
        "required_origin_mass_kg": required_origin,
        "required_origin_delivered_to_spoil_kg": float(ledger[row("required"), col("spoil")]),
        "required_origin_delivered_fraction": float(ledger[row("required"), col("spoil")]/required_origin) if required_origin else None,
        "excavation_net_loss_kg": dig_mass0-dig_mass1,
        "spoil_net_gain_kg": net_gain["spoil"], "other_ground_net_gain_kg": net_gain["other"],
        "allowed_ring_net_gain_kg": ring_gain, "required_origin_in_ring_kg": required_in_ring,
        "bucket_mass_kg": limits["material_in_bucket"][0], "escaped_mass_kg": limits["escaped_material"][0],
        "airborne_mass_kg": limits["unsupported_material"][0],
        "limits": {name: {"value": value, "limit": limit} for name, (value, limit) in limits.items()},
        "failure_reasons": failures, "geometry_disposal_success": not failures,
    }
    fields = {"grid": grid, "weights": w, "initial_surface": h0, "final_surface": h1,
              "initial_ratio": ratio0, "final_ratio": ratio1}
    return metrics, fields


def cylinder_fill(initial_points, final_points, masses, config, removed=None):
    """Return (JSON-ready metrics, grid fields) for the second study's cylinder.

    Every particle not marked removed contributes its cube's overlap with the
    cylinder, including loose soil above a deep supported floor. Rim mass uses
    evaluate_hole's resting-soil convention. Initial positions of all particles
    still define the undug surface.
    Only cylinder_fill_fraction decides passed; wider/deeper digging and rim
    soil are reported without limits. No spoil zone or allowed envelope is used.
    """
    initial_points = np.asarray(initial_points, dtype=float)
    final_points = np.asarray(final_points, dtype=float)
    masses = np.asarray(masses, dtype=float)
    assert len(initial_points) == len(final_points) == len(masses)
    removed = np.zeros(len(masses), dtype=bool) if removed is None else np.asarray(removed, dtype=bool)
    density = config["site"]["bulk_density_kg_m3"]
    grid = make_grid(config)
    dx = grid["spacing"]
    threshold = config["metric"]["occupancy_threshold"]
    dead_band = config["metric"]["surface_change_dead_band_m"]
    gap = gap_cells(masses, density, dx)
    ratio0, _ = occupancy(initial_points, masses, grid, density)
    # occupancy needs at least one particle to infer its cube stencil.
    ratio1 = occupancy(final_points[~removed], masses[~removed], grid, density)[0] if (~removed).any() else np.zeros(grid["shape"])
    h0, _ = supported_surface(np.clip(ratio0, 0, 1), grid, threshold, gap)
    h1, _ = supported_surface(np.clip(ratio1, 0, 1), grid, threshold, gap)

    x, y, z = [grid["lo"][axis]+(np.arange(grid["shape"][axis])+.5)*dx for axis in range(3)]
    plan = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)
    footprint = config["target"]["footprint"]
    assert footprint["shape"] == "round" and np.isclose(*footprint["size_m"])
    distance = footprint_distance(plan, footprint)
    assert (distance <= 0).any(), "Cylinder footprint is smaller than one metric cell"
    surface = float(np.median(h0[distance <= 0]))
    depth = config["target"]["depth_m"]
    bottom = surface-depth
    assert depth > 0 and bottom >= grid["lo"][2]
    area = coverage(distance, dx)
    cell_floor = z-.5*dx
    height = np.clip((np.minimum(cell_floor+dx, surface)-np.maximum(cell_floor, bottom))/dx, 0, 1)
    weights = area[:, :, None]*height
    volume = float(area.sum()*depth*dx**2)

    # Use evaluate_hole's neighbouring-column test only for rim mass.
    padded = np.pad(h1, 1, mode="edge")
    near = np.max([padded[i:i+h1.shape[0], j:j+h1.shape[1]] for i in range(3) for j in range(3)], axis=0)
    column = np.clip(np.floor((np.nan_to_num(final_points[:, :2])-grid["lo"][:2])/dx).astype(int),
                     0, np.array(grid["shape"][:2])-1)
    airborne = final_points[:, 2] > near[column[:, 0], column[:, 1]]+(gap+1)*dx
    resting = ~removed & ~airborne
    # Clip vertically before gridding. Multiplying two partial-cell fractions
    # would count soil below the bottom and miss soil near the top plane.
    surface_height = np.clip(np.minimum(h1, surface)-bottom, 0, depth)
    filled_surface = float((area*surface_height).sum()*dx**2)
    keep = ~removed & np.isfinite(final_points).all(axis=1)
    points = final_points[keep]
    side = np.cbrt(masses[keep]/density)
    clipped_height = np.maximum(np.minimum(points[:, 2]+.5*side, surface)
                                - np.maximum(points[:, 2]-.5*side, bottom), 0)
    intersects = clipped_height > 0
    points, side, clipped_height = points[intersects], side[intersects], clipped_height[intersects]
    shape = grid["shape"][:2]
    column_volume = np.zeros(int(np.prod(shape)))
    if len(points):
        low = (points[:, :2]-grid["lo"][:2]-.5*side[:, None])/dx
        high = low+side[:, None]/dx
        first = np.floor(low).astype(int)
        span = int(np.ceil(side.max()/dx))+1
        for i, j in product(range(span), repeat=2):
            cells = first+[i, j]
            inside = np.all((cells >= 0) & (cells < shape), axis=1)
            overlap = np.maximum(np.minimum(high, cells+1)-np.maximum(low, cells), 0)*dx
            deposit = overlap[:, 0]*overlap[:, 1]*clipped_height
            index = np.ravel_multi_index(cells[inside].T, shape)
            column_volume += np.bincount(index, weights=deposit[inside], minlength=len(column_volume))
    occupied_height = np.clip(column_volume.reshape(shape)/dx**2, 0, depth)
    filled_occupied = float((area*occupied_height).sum()*dx**2)
    filled = max(filled_surface, filled_occupied)
    lowered = (h0-h1) > dead_band
    lowered_inside = np.clip(np.minimum(h0, surface)-np.maximum(h1, bottom), 0, depth)
    extra = float(((np.maximum(h0-h1, 0)-area*lowered_inside)*lowered).sum()*dx**2)

    origin = ((footprint_distance(initial_points[:, :2], footprint) <= 0)
              & (initial_points[:, 2] >= bottom) & (initial_points[:, 2] <= surface))
    lo, hi = grid["lo"], grid["lo"]+np.asarray(grid["shape"])*dx
    inside_grid = np.all((final_points >= lo) & (final_points < hi), axis=1)
    rim = origin & resting & inside_grid & (footprint_distance(final_points[:, :2], footprint) > 0)
    fraction = filled/volume
    limit = config["tolerances"]["cylinder_fill_fraction"]
    metrics = {
        "metric_grid_spacing_m": dx, "surface_change_dead_band_m": dead_band,
        "target": {"footprint": footprint, "depth_m": depth, "surface_z_m": surface, "bottom_z_m": bottom},
        "cylinder_volume_m3": volume,
        "analytic_cylinder_volume_m3": float(np.pi*(.5*footprint["size_m"][0])**2*depth),
        "filled_volume_m3": filled, "filled_volume_below_surface_m3": filled_surface,
        "filled_volume_occupied_m3": filled_occupied, "cylinder_fill_fraction": fraction,
        "cylinder_fill_fraction_limit": limit, "passed": bool(fraction <= limit),
        "extra_excavation_volume_m3": extra, "rim_soil_mass_kg": float(masses[rim].sum()),
        "removed_mass_kg": float(masses[removed].sum()),
    }
    fields = {"grid": grid, "cylinder_weights": weights, "footprint_weights": area,
              "initial_surface": h0, "final_surface": h1, "initial_ratio": ratio0,
              "final_ratio": ratio1}
    return metrics, fields


def cylinder_score(estimated_energy_j, fill_fraction, config):
    """Dimensionless cost; energy is a quasi-static estimate, not consumption."""
    search = config["search"]
    return float(estimated_energy_j/search["energy_reference_j"]
                 + search["cylinder_fill_penalty_weight"]*fill_fraction)
