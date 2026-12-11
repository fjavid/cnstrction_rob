"""Batch 6: soil preset benchmarks and the one-factor numerics check."""

import json

import numpy as np

from newton_demo.earth_hole import soils
from newton_demo.earth_hole.numerics import CASES, merge, surface_difference


def soil_rows(scale=1.):
    rows = []
    for setting in soils.SETTINGS:
        for index, preset in enumerate(soils.PRESETS):
            strength = scale**index
            rows.append({"setting": setting, "preset": preset, "friction": soils.PRESETS[preset]["friction"], "wall_seconds": 1.,
                         "slump": {"flank_angle_deg": 20.*strength, "final_p99_speed_m_s": .001},
                         "drag": {"steady_drag_n": 10.*strength, "rankine_passive_n": 12.*strength, "force_series_n": [[1., 0.]]*5,
                                  "series_dt_s": .02},
                         "press": {"force_at_depth_n": {"0.040": 50.*strength}, "column_density_ratio": 1.,
                                   "force_series_n": [1.]*5, "series_dt_s": .02}})
    return rows


def test_soils_check_passes_presets_that_strengthen_with_friction_and_fails_others(tmp_path):
    (tmp_path/"soil_benchmarks.json").write_text(json.dumps({"rows": soil_rows(1.5), "presets": soils.PRESETS}))
    result = soils.validate_soils(tmp_path)
    assert result["passed"] and (tmp_path/"soils.png").exists()
    # Equal responses across presets: the friction parameter would have no measurable effect.
    (tmp_path/"soil_benchmarks.json").write_text(json.dumps({"rows": soil_rows(1.), "presets": soils.PRESETS}))
    result = soils.validate_soils(tmp_path)
    assert not result["checks"]["presets_ordered_by_friction"] and result["checks"]["no_compression_under_the_press"]
    # Soil denser under the press than before: the material compresses.
    rows = soil_rows(1.5)
    rows[0]["press"]["column_density_ratio"] = 1.05
    (tmp_path/"soil_benchmarks.json").write_text(json.dumps({"rows": rows, "presets": soils.PRESETS}))
    assert not soils.validate_soils(tmp_path)["checks"]["no_compression_under_the_press"]


def test_numerics_cases_change_one_factor_and_keep_the_rest():
    base = {"simulation": {"coupling_dt_s": .005, "mpm_iterations": 50, "seed": 42}, "visualization": {"record_particles": True}}
    changed = merge(base, CASES["dt_2p5ms"][1])
    assert changed["simulation"] == {"coupling_dt_s": .0025, "mpm_iterations": 50, "seed": 42}
    assert base["simulation"]["coupling_dt_s"] == .005                 # the base is not modified
    assert CASES["nominal_40mm"][1] == {}
    # Every one-factor case touches one group of settings.
    single = [name for name in CASES if name not in ("nominal_40mm", "refined_30mm", "third_25mm")]
    assert all(len(CASES[name][1]) == 1 for name in single)


def test_surface_difference_reads_the_change_of_each_setting_from_its_own_start():
    shape = (6, 6)
    weights = {"bottom_footprint": np.zeros(shape), "top_footprint": np.ones(shape), "spoil": np.zeros(shape)}
    weights["bottom_footprint"][2:4, 2:4] = 1.
    weights["spoil"][0, :] = 1.
    a = {"initial_surface": np.full(shape, .25), "final_surface": np.full(shape, .25), "weights": weights}
    b = {"initial_surface": np.full(shape, .26), "final_surface": np.full(shape, .26), "weights": weights}
    a["final_surface"][2:4, 2:4] = .15
    b["final_surface"][2:4, 2:4] = .17                               # 1 cm higher start, 9 cm deep instead of 10
    out = surface_difference(a, b)
    assert np.isclose(out["bottom_footprint"]["signed_mean_m"], .01) and np.isclose(out["spoil_zone"]["mean_absolute_m"], 0.)
