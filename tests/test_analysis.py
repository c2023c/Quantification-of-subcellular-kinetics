from dataclasses import replace

import numpy as np
import pytest

from kinetics.analysis import Settings, analyze, polygon_mask, scaled


@pytest.mark.parametrize("mode", ["gfp", "no-gfp"])
def test_matches_legacy_calculation(mode):
    # Independent reference calculation based on the two original scripts.
    rng = np.random.default_rng(7)
    channels = rng.integers(0, 4096, (3, 20, 30), dtype=np.uint16)
    untouched = channels.copy()
    s = Settings(mode, 0 if mode == "gfp" else 1, 1, 2, 90, 150)
    original = channels.astype(float)
    mask = (original[s.cell_channel] / 16).astype(np.uint8) > s.cell_threshold
    lysosomes = (original[2] / 16).astype(np.uint8) > s.lyso_threshold
    noise = original[1].copy()
    noise[mask] = 0
    background = int(noise.mean())
    corrected = original[1].copy()
    corrected[corrected < background] = background
    corrected -= background
    cyto = corrected.copy()
    cyto[lysosomes] = 0
    lyso = corrected.copy()
    lyso[~lysosomes] = 0
    reference = lyso.sum() / lysosomes.sum()
    if mode == "gfp":
        cyto[~mask] = 0
    else:
        cyto[cyto < reference * s.fraction] = 0
    result = analyze(channels, s)
    assert result.background == background
    assert result.measure().ratio == pytest.approx(cyto[cyto > 0].mean() / reference)
    roi = np.zeros(mask.shape, bool)
    roi[2:12, 3:18] = True
    m = result.measure(roi)
    assert m.ratio == pytest.approx(cyto[roi & (cyto > 0)].mean() / lyso[roi & (lyso > 0)].mean())
    np.testing.assert_array_equal(channels, untouched)


def test_whole_and_roi_have_different_lyso_denominators():
    channels = np.array([[[0, 160, 160]], [[0, 100, 300]], [[240, 240, 0]]])
    result = analyze(channels, Settings(cell_channel=0))
    whole = result.measure()
    roi = result.measure(np.ones((1, 3), bool))
    assert (whole.lyso_count, whole.lyso_mean, whole.ratio) == (2, 50, 6)
    assert (roi.lyso_count, roi.lyso_mean, roi.ratio) == (1, 100, 3)


def test_no_gfp_includes_cutoff_and_uses_global_reference():
    channels = np.array([[[299, 300, 1000, 2000]], [[0, 0, 1600, 0]]])
    s = Settings("no-gfp", 0, 0, 1, 0, 0)
    result = analyze(channels, s)
    assert result.cyt.tolist() == [[False, True, False, True]]
    assert result.measure().ratio == pytest.approx(1.15)


def test_scaling_and_threshold_boundaries():
    image = np.array([159, 160, 4095, 4096, 65535], np.uint16)
    assert scaled(image, 16).tolist() == [9, 10, 255, 255, 255]
    channels = np.array([[image], [image], [np.zeros_like(image)]])
    result = analyze(channels, Settings())
    assert result.cyt.tolist() == [[False, True, True, True, True]]


@pytest.mark.parametrize("mode", ["gfp", "no-gfp"])
def test_invalid_regions_do_not_produce_nan(mode):
    channels = np.zeros((3, 5, 5), dtype=np.uint16)
    s = Settings(mode=mode)
    with np.errstate(all="raise"):
        empty = analyze(channels, s).measure()
        assert empty.ratio is None and empty.status == "无有效溶酶体像素"
        channels[2] = 1200
        zero = analyze(channels, s).measure()
        assert zero.ratio is None and zero.status == "溶酶体平均强度为零"
        channels[1] = 1200
        full = analyze(channels, s).measure()
        assert full.ratio is None and full.status == "无有效细胞质像素"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"signal_channel": -1},
        {"lyso_channel": 3},
        {"mode": "bad"},
        {"mode": "no-gfp", "cell_channel": 0},
        {"divisor": 0},
        {"fraction": float("nan")},
        {"fraction": -0.1},
        {"lyso_threshold": 256},
    ],
)
def test_settings_validation(kwargs):
    with pytest.raises(ValueError):
        analyze(np.zeros((3, 2, 2)), replace(Settings(), **kwargs))


def test_missing_data():
    with pytest.raises(ValueError, match="缺失"):
        analyze(np.full((3, 10, 10), np.nan), Settings())


def test_polygon_coordinates_are_xy_and_include_edges():
    mask = polygon_mask((5, 8), [(2, 0), (6, 0), (6, 1), (2, 1)])
    assert mask.sum() == 10
    assert mask[:2, 2:7].all()


@pytest.mark.parametrize("points", [[], [(0, 0), (1, 1)], [(0, 0), (1, 1), (2, 2)], [(0, 0), (1, 0), (0, 5)]])
def test_invalid_polygons(points):
    with pytest.raises(ValueError):
        polygon_mask((5, 5), points)
