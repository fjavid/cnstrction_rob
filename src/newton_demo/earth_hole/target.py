"""Target hole regions: required removal C, allowed removal A and the spoil zone.

World Z is up. A footprint is a plan-view shape with a centre, a rotation about
+Z and full sizes along its own two axes. C is the vertical column above the
bottom footprint, from the bottom elevation up. A is a wider envelope: the
footprint grown by `bottom_margin_m` at the bottom elevation and by
`top_margin_m` at the original surface, extended `overdepth_m` below the bottom.
Any wall slope between vertical and that envelope is acceptable.
"""

import numpy as np
from scipy.special import ellipe

SHAPES = ("round", "ellipse", "rounded_rectangle")
ORIGINS = ("required", "excavation", "spoil", "other")
LOCATIONS = ORIGINS+("bucket", "airborne", "escaped")
ESCAPE_MARGIN_M = 0.02  # Beyond the site box by more than this counts as escaped.


def local_xy(xy, footprint):
    """World XY to the footprint frame: centred, rotated by -rotation."""
    delta = np.asarray(xy, dtype=float)-footprint["center_xy_m"]
    c, s = np.cos(footprint["rotation_rad"]), np.sin(footprint["rotation_rad"])
    return np.stack([c*delta[..., 0]+s*delta[..., 1], -s*delta[..., 0]+c*delta[..., 1]], axis=-1)


def ellipse_distance(p, a, b):
    """Signed distance to an ellipse with semi-axes a, b; negative inside.

    Fixed-point iteration on the closest boundary point, using the local centre
    of curvature (the evolute). Ten iterations agree with a dense boundary
    search to better than 1e-6 m for the aspect ratios used here.
    """
    px, py = np.abs(p[..., 0]), np.abs(p[..., 1])
    tx = ty = np.full(px.shape, np.sqrt(.5))
    for _ in range(10):
        ex, ey = (a*a-b*b)*tx**3/a, (b*b-a*a)*ty**3/b
        rx, ry = a*tx-ex, b*ty-ey
        qx, qy = px-ex, py-ey
        scale = np.hypot(rx, ry)/np.maximum(np.hypot(qx, qy), 1e-30)
        tx, ty = np.clip((qx*scale+ex)/a, 0, 1), np.clip((qy*scale+ey)/b, 0, 1)
        norm = np.hypot(tx, ty)
        tx, ty = tx/norm, ty/norm
    distance = np.hypot(px-a*tx, py-b*ty)
    return np.where((px/a)**2+(py/b)**2 < 1, -distance, distance)


def footprint_distance(xy, footprint):
    """Signed plan-view distance [m] to the footprint boundary; negative inside."""
    p = local_xy(xy, footprint)
    half_x, half_y = .5*np.asarray(footprint["size_m"], dtype=float)
    shape = footprint["shape"]
    if shape == "round":
        return np.hypot(p[..., 0], p[..., 1])-half_x
    if shape == "ellipse":
        return ellipse_distance(p, half_x, half_y)
    assert shape == "rounded_rectangle", f"Unknown footprint shape {shape!r}"
    radius = footprint["corner_radius_m"]
    qx, qy = np.abs(p[..., 0])-(half_x-radius), np.abs(p[..., 1])-(half_y-radius)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))+np.minimum(np.maximum(qx, qy), 0)-radius


def footprint_area_perimeter(footprint):
    half_x, half_y = .5*np.asarray(footprint["size_m"], dtype=float)
    shape = footprint["shape"]
    assert shape in SHAPES, f"Unknown footprint shape {shape!r}"
    assert half_x > 0 and half_y > 0, "Footprint sizes must be positive"
    if shape == "round":
        assert np.isclose(half_x, half_y), "A round footprint needs equal sizes"
        return np.pi*half_x**2, 2*np.pi*half_x
    if shape == "ellipse":
        major, minor = max(half_x, half_y), min(half_x, half_y)
        return np.pi*half_x*half_y, 4*major*ellipe(1-(minor/major)**2)
    radius = footprint["corner_radius_m"]
    assert 0 <= radius <= min(half_x, half_y), "Corner radius exceeds the half size"
    return 4*half_x*half_y-(4-np.pi)*radius**2, 4*(half_x+half_y)-(8-2*np.pi)*radius


def make_target(config, surface_z):
    """Resolve the task regions in SI units.

    `surface_z` is the reference elevation of the initial terrain over the
    footprint. Rejects an empty removal volume, a bottom below the floor
    clearance, and regions that leave the site or overlap the spoil zone.
    """
    site, spec = config["site"], config["target"]
    footprint, spoil = spec["footprint"], spec["spoil"]
    area, perimeter = footprint_area_perimeter(footprint)
    footprint_area_perimeter(spoil)
    depth = spec["depth_m"]
    assert depth > 0 and area > 0, "Empty removal volume"
    assert 0 <= spec["bottom_margin_m"] <= spec["top_margin_m"], "Margins must satisfy 0 <= bottom <= top"
    assert spec["overdepth_m"] >= 0
    bottom_z = surface_z-depth
    lowest = bottom_z-spec["overdepth_m"]
    assert lowest >= site["floor_z_m"]+site["floor_clearance_m"], "Hole bottom is below the floor clearance"
    (x_lo, x_hi), (y_lo, y_hi) = site["bounds_xy_m"]
    edge = np.linspace(0, 1, 400)
    walls = np.concatenate([np.column_stack([x_lo+(x_hi-x_lo)*edge, np.full(400, y)]) for y in (y_lo, y_hi)]
                           +[np.column_stack([np.full(400, x), y_lo+(y_hi-y_lo)*edge]) for x in (x_lo, x_hi)])
    for name, region, margin in [("Allowed top footprint", footprint, spec["top_margin_m"]), ("Spoil zone", spoil, 0.)]:
        centre = np.asarray(region["center_xy_m"])
        assert x_lo < centre[0] < x_hi and y_lo < centre[1] < y_hi, f"{name} centre is outside the site"
        assert footprint_distance(walls, region).min() > margin, f"{name} leaves the site"
    xs, ys = np.arange(x_lo, x_hi, .005), np.arange(y_lo, y_hi, .005)
    plan = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1)
    overlap = (footprint_distance(plan, footprint) <= spec["top_margin_m"]) & (footprint_distance(plan, spoil) <= 0)
    assert not overlap.any(), "Spoil zone overlaps the allowed top footprint"
    return {"footprint": footprint, "spoil": spoil, "depth_m": depth, "surface_z_m": float(surface_z),
            "bottom_z_m": float(bottom_z), "lowest_allowed_z_m": float(lowest),
            "bottom_margin_m": spec["bottom_margin_m"], "top_margin_m": spec["top_margin_m"],
            "overdepth_m": spec["overdepth_m"], "footprint_area_m2": float(area),
            "footprint_perimeter_m": float(perimeter), "flat_surface_required_volume_m3": float(area*depth)}


def allowed_margin(z, target):
    """Horizontal growth of the allowed envelope A at elevation z [m]."""
    rise = np.clip((np.asarray(z)-target["bottom_z_m"])/target["depth_m"], 0, 1)
    return target["bottom_margin_m"]+(target["top_margin_m"]-target["bottom_margin_m"])*rise


def coverage(signed_distance, spacing):
    """Fraction of a cell inside a boundary, from its centre's signed distance.

    Linear across one cell: exact for a straight boundary aligned with the grid
    and second-order in the spacing for a smooth curved one.
    """
    return np.clip(.5-np.asarray(signed_distance)/spacing, 0, 1)


def region_weights(grid, target):
    """Cell fractions inside C and A, and column fractions of the plan-view zones."""
    spacing = grid["spacing"]
    x, y, z = [grid["lo"][axis]+(np.arange(grid["shape"][axis])+.5)*spacing for axis in range(3)]
    plan = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)
    distance = footprint_distance(plan, target["footprint"])
    above_bottom = coverage(target["bottom_z_m"]-z, spacing)
    above_lowest = coverage(target["lowest_allowed_z_m"]-z, spacing)
    required = coverage(distance, spacing)[:, :, None]*above_bottom
    allowed = coverage(distance[:, :, None]-allowed_margin(z, target), spacing)*above_lowest
    return {"required": required, "allowed": allowed, "distance": distance,
            "bottom_footprint": coverage(distance, spacing),
            "top_footprint": coverage(distance-target["top_margin_m"], spacing),
            "spoil": coverage(footprint_distance(plan, target["spoil"]), spacing), "x": x, "y": y, "z": z}


def classify(points, target, grid, in_bucket=None, airborne=None):
    """Index into LOCATIONS for each particle centre.

    Precedence: escaped, bucket, airborne, required (inside C), excavation (rest
    of the allowed top-footprint column), spoil zone, other ground. The region
    labels use plan position at any height, so the caller marks what the machine
    carries and what rests on nothing.
    """
    points = np.asarray(points, dtype=float)
    lo = np.asarray(grid["lo"])
    hi = lo+np.asarray(grid["shape"])*grid["spacing"]
    finite = np.isfinite(points).all(axis=1)
    safe = np.where(finite[:, None], points, lo)
    distance = footprint_distance(safe[:, :2], target["footprint"])
    labels = np.full(len(points), LOCATIONS.index("other"))
    labels[footprint_distance(safe[:, :2], target["spoil"]) <= 0] = LOCATIONS.index("spoil")
    labels[distance <= target["top_margin_m"]] = LOCATIONS.index("excavation")
    labels[(distance <= 0) & (safe[:, 2] >= target["bottom_z_m"])] = LOCATIONS.index("required")
    if airborne is not None:
        labels[np.asarray(airborne, dtype=bool)] = LOCATIONS.index("airborne")
    if in_bucket is not None:
        labels[np.asarray(in_bucket, dtype=bool)] = LOCATIONS.index("bucket")
    outside = (np.any(safe[:, :2] < lo[:2]-ESCAPE_MARGIN_M, axis=1) | np.any(safe[:, :2] > hi[:2]+ESCAPE_MARGIN_M, axis=1)
               | (safe[:, 2] < lo[2]-ESCAPE_MARGIN_M) | (safe[:, 2] > hi[2]))
    labels[outside | ~finite] = LOCATIONS.index("escaped")
    return labels
