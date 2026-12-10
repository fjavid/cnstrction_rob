import pytest

from scripts.analyze_articulated_throughput import interval_union, window_average


def test_telemetry_window_clips_and_weights_irregular_samples():
    # Power increases linearly: exact mean over [1, 5] is 30 W, even though
    # sampling is denser at the beginning. Samples outside that window vanish.
    mean, coverage = window_average([0, .5, 1, 2, 6, 9], [0, 5, 10, 20, 60, 90], 1, 5)
    assert mean == pytest.approx(30)
    assert coverage == 1


def test_missing_telemetry_coverage_is_reported_without_extrapolation():
    mean, coverage = window_average([1, 2, 4], [10, 20, 40], 0, 5)
    assert mean == pytest.approx(25)
    assert coverage == pytest.approx(.6)


def test_gpu_busy_time_merges_overlaps_and_preserves_gaps():
    assert interval_union([(8, 10), (1, 4), (3, 6), (2, 3), (6, 7)]) == 8
    assert interval_union([]) == 0
