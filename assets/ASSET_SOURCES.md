# Excavator asset inspection and selection

Inspected 2026-12-05 at the commits below. Public GitHub trees, notices, model
files and parameter documents were read before importing. Downloaded inspection
copies are isolated under ignored `.venv/cache/asset_inspection/`; they are not
runtime assets. URLs and content hashes are in
`results/earth_articulated/asset_inspection.json`.

| Candidate | Pinned commit | License findings and compatibility | Decision |
|---|---|---|---|
| [Kenny Vilella MJCF](https://github.com/KennyVilella/excavator_simulator_mujoco) | `4251c862e0b4e6aec25069d48894d5bd9939813d` | Root GPL-3.0. XML has floating chassis, swing, explicit cylinder rods and closed linkages; custom `mujoco.soil` plugin. Z-up, mesh scale 1. Inertias include 1600 kg boom, 880 kg arm, 450 kg bucket. Author states MeshLab estimates assume solid steel and have low accuracy/overestimated mass. Not a calibrated mini-excavator. | Do not import GPL model, meshes, or plugin. No custom MuJoCo dependency. |
| [ETH RSL HEAP](https://github.com/leggedrobotics/rsl_heap) | `c1b7889d919d162897b191f40d4ca7f4cc74ee23` | No root license; **`heap_urdf/package.xml` explicitly says Proprietary**. Xacro describes many chassis/leg/swing joints and references `asop_urdf`/other ROS dependencies. Public tree contains no mesh files. Inertial parameters exist but provenance/completeness and redistribution permission are not established. | Do not import. |
| [MathWorks Excavator-Simscape](https://github.com/simscape/Excavator-Simscape) | `455c74d1b24f488ab9645b0cde84a710dcf5c674` | `LICENSE.md` restricts software and derivatives to use with MathWorks products/services. CAD, Simscape models and MATLAB energy scripts are not a standalone Newton asset. | Inspect scope only; copy no geometry, code or numerical parameters. |
| [HydraSim](https://github.com/LoneWolfDog/hydrasim) | `74992f744ee41560700566e87374068961981c98` | MIT license verified. Includes planar mechanisms and dynamic hydraulic models with assumptions. Its coordinate conventions and lumped mechanism differ from Newton's 3D articulated inertias. | Reference only. No runtime dependency or copied implementation; derive quasi-static equations independently from the specification and virtual work. |

## Selected original procedural model

An original fixed-base 3R mini-excavator avoids incompatible assets and uncertain
full-machine inertias. Primitive links and separate bucket wall boxes use one
coherent metre/kilogram scale. Positive masses, computed box/composite inertias,
joint bounds, cylinder pin coordinates and stroke limits are explicit in the
configuration. Values are engineering assumptions, not manufacturer data.

World Z is up. Joint axes are +Y. The bucket cutting lip is the tool reference;
the bucket cavity extends behind the mouth in local +X and upward in local +Z.
The local mouth normal is -X. During cutting it points toward the base (-world X),
then rotates upward as pitch increases. The bucket pin is at the back/top of
the cavity. Cylinder pins form three independent geometric transmissions; they
are an approximate mechanism with mounting brackets, not a commercial linkage.

Existing Newton geometry/collider and impulse-mapping patterns are adapted from
the installed Apache-2.0 Newton 1.8.0 examples, preserving attribution in source
and `licenses/newton_earth_attribution.md`. No external excavator mesh, mass or
inertia values are imported into the simulation.
