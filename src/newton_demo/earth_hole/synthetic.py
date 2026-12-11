"""Synthetic particle scenes with known answers, for checking the hole metrics.

No physics is simulated here. Particles are moved by hand, so every scene
conserves particle count and mass by construction.
"""

import numpy as np

from .target import footprint_distance, make_target


def bed_particles(config, spacing, rng=None, jitter=0.1):
    """Lattice bed filling the site box, as earth_articulated.scene.make_soil builds it."""
    site = config["site"]
    (x_lo, x_hi), (y_lo, y_hi) = site["bounds_xy_m"]
    lo = np.array([x_lo, y_lo, site["floor_z_m"]])
    counts = np.array([x_hi-x_lo, y_hi-y_lo, site["bed_height_m"]])/spacing
    assert np.allclose(counts, np.round(counts)), "Particle spacing must divide the bed"
    axes = [lo[axis]+(np.arange(round(counts[axis]))+.5)*spacing for axis in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    if rng is not None:
        points = points+rng.uniform(-jitter, jitter, points.shape)*spacing
    masses = np.full(len(points), spacing**3*site["bulk_density_kg_m3"])
    return points, masses


def hole_mask(points, target, run_per_rise=0., margin=0., shift_xy=(0., 0.), extra_depth=0.):
    """Particle centres inside a dug frustum.

    The bottom is the footprint grown by `margin`, optionally shifted and
    deepened; walls flare outward by `run_per_rise` metres per metre of height.
    """
    distance = footprint_distance(points[:, :2]-np.asarray(shift_xy), target["footprint"])
    height = points[:, 2]-(target["bottom_z_m"]-extra_depth)
    return (height >= 0) & (distance <= margin+run_per_rise*height)


def pile_positions(center_xy, count, spacing, base_z, slope=1.0):
    """Lattice sites of a cone-shaped pile on a flat surface, filled from the base and centre."""
    radius = (3*count*spacing**3/(np.pi*slope))**(1/3)
    half = int(np.ceil(1.3*radius/spacing))+1
    offsets = (np.arange(-half, half)+.5)*spacing
    layers = (np.arange(int(np.ceil(1.3*slope*radius/spacing))+2)+.5)*spacing
    sites = np.stack(np.meshgrid(offsets, offsets, layers, indexing="ij"), axis=-1).reshape(-1, 3)
    level = sites[:, 2]+slope*np.hypot(sites[:, 0], sites[:, 1])
    chosen = sites[np.argsort(level, kind="stable")[:count]]
    return chosen+np.array([center_xy[0], center_xy[1], base_z])


def scenarios(config, spacing, rng=None):
    """Initial bed, masses and named end states with the failure reasons each must give.

    `must_fail` lists reasons that have to appear; `exact` says no other reason may.
    """
    initial, masses = bed_particles(config, spacing, rng)
    surface = config["site"]["floor_z_m"]+config["site"]["bed_height_m"]
    target = make_target(config, surface)
    spoil_centre = np.asarray(target["spoil"]["center_xy_m"])

    def dig(pile_centre=spoil_centre, **hole):
        final = initial.copy()
        removed = hole_mask(initial, target, **hole)
        final[removed] = pile_positions(pile_centre, int(removed.sum()), spacing, surface)
        return final, removed

    clean = dict(margin=spacing)  # Grown by one particle so no kept cube reaches into C.
    cases = [{"name": "filled", "final": initial.copy(), "must_fail": ["remaining_required_material", "bottom_coverage"], "exact": True}]
    for name, run in [("correct_vertical_walls", 0.), ("correct_mid_slope", .75), ("correct_shallow_slope", 1.5)]:
        cases.append({"name": name, "final": dig(run_per_rise=run, **clean)[0], "must_fail": [], "exact": True})
    cases.append({"name": "wrong_location", "final": dig(shift_xy=(.25, 0.), **clean)[0],
                  "must_fail": ["remaining_required_material", "over_excavation", "bottom_coverage"], "exact": True})
    cases.append({"name": "too_wide", "final": dig(run_per_rise=2.5, **clean)[0], "must_fail": ["over_excavation"], "exact": True})
    cases.append({"name": "too_deep", "final": dig(extra_depth=.06, **clean)[0],
                  "must_fail": ["over_excavation", "bottom_coverage"], "exact": True})
    final, removed = dig(**clean)
    final[removed] = initial[removed]-[0, 0, target["depth_m"]+.5*spacing]
    cases.append({"name": "compacted_not_removed", "final": final, "must_fail": ["compaction"], "exact": True})
    edge = spoil_centre+[.5*target["spoil"]["size_m"][0], 0.]
    cases.append({"name": "spoil_outside_zone", "final": dig(pile_centre=edge, **clean)[0],
                  "must_fail": ["material_outside_spoil_zone", "ground_raised_on_protected_ground"], "exact": True})
    # A correct hole whose spoil is heaped beside it, across the edge of the allowed top footprint.
    rim = np.asarray(target["footprint"]["center_xy_m"])+[.5*target["footprint"]["size_m"][0]+.23, 0.]
    cases.append({"name": "spoil_heaped_on_rim", "final": dig(pile_centre=rim, **clean)[0],
                  "must_fail": ["ground_raised_on_protected_ground"], "exact": False})
    removed = hole_mask(initial, target, **clean)
    carried = np.zeros(len(initial), dtype=bool)
    carried[np.flatnonzero(removed)[::3]] = True
    dumped = removed & ~carried
    final = initial.copy()
    final[dumped] = pile_positions(spoil_centre, int(dumped.sum()), spacing, surface)
    final[carried] = initial[carried]+[0, 0, .3]
    cases.append({"name": "last_load_in_bucket", "final": final, "in_bucket": carried,
                  "must_fail": ["material_in_bucket"], "exact": True})
    # The same held load with no bucket mask from the caller, above the hole and above the spoil zone.
    cases.append({"name": "held_over_hole_no_mask", "final": final, "must_fail": ["unsupported_material"], "exact": True})
    held = final.copy()
    held[carried] = pile_positions(spoil_centre, int(carried.sum()), spacing, surface+.45)
    cases.append({"name": "held_over_spoil_no_mask", "final": held, "must_fail": ["unsupported_material"], "exact": True})
    return initial, masses, target, cases
