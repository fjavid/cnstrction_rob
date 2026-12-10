"""Disjoint terminal mass accounting around the actual bucket and wall slabs."""

import numpy as np

from .kinematics import rotate_y
from .scene import bucket_boxes


def classify_bucket(points, bucket_pose, config):
    """Return strict cavity membership, wall membership and wall depth in metres.

    Cavity arithmetic deliberately matches metrics.cavity_mask, including dtype
    and planar angle extraction. A center on a shared inner face belongs to the
    cavity. Wall depth is distance to the nearest face of its containing closed
    wall box, taking the maximum if boxes share that center; it is not a signed
    distance to a boolean union with the internal box faces removed.
    """
    length, width, height = config["excavator"]["bucket_size_m"]
    angle = 2*np.arctan2(bucket_pose[4], bucket_pose[6])
    local = rotate_y(points-bucket_pose[:3], -angle)
    cavity = ((local[:, 0] >= -length) & (local[:, 0] <= 0) &
              (np.abs(local[:, 1]) <= width/2) &
              (local[:, 2] >= -height) & (local[:, 2] <= 0))
    boxes = bucket_boxes(config)
    centers = np.asarray([center for center, _ in boxes])-np.array([length, 0, height])
    halves = np.asarray([half for _, half in boxes])
    face_distances = halves[None]-np.abs(local[:, None]-centers[None])
    containing = np.all(face_distances >= 0, axis=2)
    wall = containing.any(axis=1) & ~cavity
    depths = np.maximum(0, np.where(containing, face_distances.min(axis=2), 0).max(axis=1))
    return cavity, wall, np.where(wall, depths, 0.0)


def reconcile(points, masses, bucket_pose, initial_flags, config):
    """Account for one world's final particles without changing cavity labels.

    initial_flags is the one-dimensional initial-payload column of the hold
    monitor. Height subsets are geometric subsets, not evidence of mechanical
    support. Wall penetration describes final particle centers only; neither
    shallow depth nor mass reconciliation proves continuous containment.
    """
    points, masses = np.asarray(points), np.asarray(masses)
    initial = np.asarray(initial_flags, dtype=bool)
    cavity, wall, depths = classify_bucket(points, bucket_pose, config)
    thickness = config["excavator"]["wall_thickness_m"]
    sim = config["simulation"]
    tolerance = sim.get("maximum_bucket_wall_penetration_m", min(.25*thickness, .25*sim["grid_spacing_m"]))
    length, width, height = config["excavator"]["bucket_size_m"]
    angle = 2*np.arctan2(bucket_pose[4], bucket_pose[6])
    local = rotate_y(points-bucket_pose[:3], -angle)
    distance_components = np.maximum(np.maximum(np.array([-length, -width/2, -height])-local,
                                                local-np.array([0., width/2, 0.])), 0.)
    distance_to_cavity = np.linalg.norm(distance_components, axis=1)
    inner_skin = wall & (distance_to_cavity <= tolerance)
    remaining_wall = wall & ~inner_skin
    # The five classes are disjoint and exhaustive, with cavity precedence.
    classes = np.full(len(points), 4, dtype=np.int8)
    classes[initial] = 2
    classes[wall & initial] = 1
    classes[wall & ~initial] = 3
    classes[cavity] = 0
    names = ["cavity", "initial_payload_wall", "initial_payload_other",
             "noninitial_wall", "noninitial_other"]

    def partition(selected):
        counts = np.bincount(classes[selected], minlength=5)
        mass = np.bincount(classes[selected], weights=masses[selected].astype(float), minlength=5)
        categories = {name: {"particle_count": int(count), "mass_kg": float(value)}
                      for name, count, value in zip(names, counts, mass)}
        total_count, total_mass = int(selected.sum()), float(masses[selected].sum(dtype=float))
        skin_count, skin_mass = int((selected & inner_skin).sum()), float(masses[selected & inner_skin].sum(dtype=float))
        remaining_count = int((selected & remaining_wall).sum())
        remaining_mass = float(masses[selected & remaining_wall].sum(dtype=float))
        return {"total_particle_count": total_count, "total_mass_kg": total_mass,
                "categories": categories,
                "cavity": categories["cavity"].copy(),
                "wall": {"particle_count": int(counts[1]+counts[3]), "mass_kg": float(mass[1]+mass[3])},
                "inner_skin": {"particle_count": skin_count, "mass_kg": skin_mass},
                "outer_or_deeper_wall": {"particle_count": remaining_count, "mass_kg": remaining_mass},
                "cavity_plus_inner_skin_diagnostic": {"particle_count": int(counts[0])+skin_count,
                                                      "mass_kg": float(mass[0])+skin_mass},
                "other": {"particle_count": int(counts[2]+counts[4]), "mass_kg": float(mass[2]+mass[4])},
                "particle_count_residual": total_count-int(counts.sum()),
                "mass_residual_kg": total_mass-float(mass.sum()),
                "skin_partition_particle_count_residual": total_count-int(counts[0]+counts[2]+counts[4])-skin_count-remaining_count,
                "skin_partition_mass_residual_kg": total_mass-float(mass[0]+mass[2]+mass[4])-skin_mass-remaining_mass}

    wall_mass = float(masses[wall].sum(dtype=float))
    maximum = float(depths.max(initial=0.0))
    deep = wall & (depths > tolerance)
    result = {"all_particles": partition(np.ones(len(points), dtype=bool)),
              "initial_payload_final": partition(initial)}
    for label, level in [("above_bed", config["soil"]["bed_size_m"][2]),
                         ("above_walls", config["soil"]["wall_height_m"])]:
        result[label] = dict(partition(points[:, 2] > level), threshold_world_z_m=float(level))
    result["wall_penetration"] = {
        "particle_count": int(wall.sum()), "mass_kg": wall_mass,
        "maximum_depth_m": maximum,
        "mass_weighted_rms_depth_m": float(np.sqrt(np.sum(masses[wall]*depths[wall]**2, dtype=float)/wall_mass)) if wall_mass else 0.0,
        "maximum_depth_to_thickness_ratio": maximum/thickness,
        "tolerance_m": float(tolerance),
        "tolerance_source": "simulation.maximum_bucket_wall_penetration_m" if "maximum_bucket_wall_penetration_m" in sim else "minimum of quarter wall thickness and quarter grid spacing",
        "particle_count_deeper_than_tolerance": int(deep.sum()),
        "mass_deeper_than_tolerance_kg": float(masses[deep].sum(dtype=float)),
        "inner_skin_particle_count": result["all_particles"]["inner_skin"]["particle_count"],
        "inner_skin_mass_kg": result["all_particles"]["inner_skin"]["mass_kg"],
        "outer_or_deeper_wall_particle_count": result["all_particles"]["outer_or_deeper_wall"]["particle_count"],
        "outer_or_deeper_wall_mass_kg": result["all_particles"]["outer_or_deeper_wall"]["mass_kg"],
        "inner_skin_mass_fraction_of_wall": float(masses[inner_skin].sum(dtype=float)/wall_mass) if wall_mass else 0.0,
        "inner_skin_definition": "Actual wall-box centers outside strict cavity, with Euclidean distance to the closed cavity AABB at most tolerance_m.",
    }
    result["scope"] = ("Final particle centers; cavity has precedence over closed wall-box membership. "
                       "Height subsets do not imply mechanical support. Wall depth uses containing-box faces; "
                       "this end-state accounting does not establish continuous containment or detect every prior wall passage. "
                       "Cavity plus inner skin is a tolerance-dependent diagnostic only; it does not replace strict retained mass or the objective. "
                       "Cavity, inner_skin, outer_or_deeper_wall and other form a disjoint exhaustive partition.")
    return result
