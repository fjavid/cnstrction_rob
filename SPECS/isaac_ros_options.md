# Idea: Isaac ROS with the hole excavation simulator

Status: idea, recorded 2026-12-16. Not started and not approved as a PRD. The
user wants to return to it after the second hole study's current tasks are
done. Run it through `grill` before any planning. Style contract: `mvp`.

## Why

The user wants hands-on experience with NVIDIA Isaac ROS (GPU-accelerated
ROS 2 packages). The hole study gives it a concrete use. Option 1 is the
main interest: it measures how errors in the planner's input change the
excavation result, a step toward sim-to-real.

## Where it runs

Narval compute nodes are Linux with NVIDIA A100 GPUs. Alliance clusters do not
run Docker, but they support Apptainer, which can pull and run the Isaac ROS
Docker images with GPU access (`--nv`). ROS 2 nodes inside one job talk over
localhost, so no cluster networking is needed. The Linux workstation is the
easier place to develop and debug; Narval is for the long runs. Whether the
Isaac ROS images run unchanged under Apptainer is the first thing to check.

## Options

### 1. Terrain mapping with nvblox (main interest)

Today the stroke chooser reads ground heights straight from the soil particles,
an exact map no machine has. Instead, render depth images from one or more
simulated cameras each cycle, feed them with the camera poses to nvblox, and
give the chooser the height map nvblox builds.

What it measures: the same heuristic episode run twice, once on the exact map
and once on the nvblox map. Compare fill share per cycle, cycles used, pass or
fail, energy per kg, feasible cycles and early curls, plus the map's own error
against the particle heights (mean, worst, and inside the cylinder).

Error sources to add one at a time, so each one's effect is visible: depth
noise, camera placement and occlusion by the arm and bucket, map resolution,
camera pose error, and the delay between the image and the stroke.

Note: this is an error in the planner's input. It reaches the controller only
through the stroke it chooses, for example a bite deeper than planned that
raises the stick torque or trips an early curl.

### 2. ROS 2 wrapper around the simulator

A node that publishes joint states, torques, cylinder pressures and soil
removed, and accepts valve speed commands. The flow-valve execution mode maps
onto a ros2_control velocity interface. This is the simplest start and the base
the other options need: option 1 needs the depth images and poses published,
option 3 needs the joint states.

### 3. cuMotion for moves between digs

Plan the approach and return moves with collision checking. Lowest fit: the
dig path is a custom 4-number stroke, and the arm has only 4 joints.

## Suggested order

Option 2 first, then option 1 built on it. Option 3 only if time allows.

## Open questions for `grill`

- Camera count and placement: cab-mounted, fixed on a mast, or both.
- Which error sources and sizes to study, and how many episodes per setting.
- Whether the learned model of the main study should also be tested on the
  nvblox map, or only the heuristic.
- Workstation or Narval for the long runs, after the Apptainer check.
