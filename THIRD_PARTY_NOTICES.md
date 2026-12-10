# Third-party notices

Newton is an external dependency, pinned to version 1.8.0. This project adapts
several of its Apache-2.0 examples and retains the source copyright/SPDX notices.
The license text is included in `licenses/newton-APACHE-2.0.txt`.

| Local code | Newton example / contribution |
| --- | --- |
| `src/newton_demo/ur10.py` | `example_robot_ur10.py`; configuration, fixed-rate control and measurements added. |
| `src/newton_demo/_cable_scene.py` | `example_franka_cable_ik_pick_place.py`; scene adaptation and measurements. |
| `src/newton_demo/newton_earth/` | Granular, two-way coupling and pinch/carry MPM example patterns; original bucket study logic. |
| `src/newton_demo/earth_articulated/scene.py` and `kernels.py` | MPM material/world setup and impulse-to-wrench patterns; original procedural articulation and study logic. |

See `licenses/newton_earth_attribution.md` for the MPM example filenames.
Runtime robot assets are downloaded through Newton into `.venv/cache/` and are
not included in this repository. The original study uses Newton 1.8.0's pinned
`newton-assets` revision `ac1f172b6f53915f9b81aa9ccd765ae792cc264c`; individual
assets retain their own licenses and notices.

The excavator is original primitive geometry with assumed parameters. The asset
survey in `assets/ASSET_SOURCES.md` documents evaluated external models; none of
their geometry, plugins or numerical machine parameters is imported here.

Installed dependencies retain their respective licenses. The Apache-2.0 license
included here covers the identified upstream-derived material; it does not
declare a repository-wide license for all original project code.
