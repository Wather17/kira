import numpy as np
import pytest

from kira.preprocess import apply_auto_levels


def test_auto_levels_maps_washed_out_ink_and_paper():
    scan = np.full((20, 40), 220, dtype=np.uint8)
    scan[:, :10] = 45
    scan[:, 10:20] = 130
    result = apply_auto_levels(scan)

    assert np.all(result[:, :10] == 0)
    assert np.all(result[:, 10:20] == 124)
    assert np.all(result[:, 20:] == 255)
    assert scan[0, 0] == 45
    assert scan[0, -1] == 220


@pytest.mark.parametrize("value", [0, 127, 255])
def test_auto_levels_preserves_nearly_uniform_pages(value):
    scan = np.full((30, 40), value, dtype=np.uint8)
    scan[:10, :] = value + 3 if value < 252 else value - 3
    np.testing.assert_array_equal(apply_auto_levels(scan), scan)


def test_auto_levels_preserves_lively_color_and_neutralizes_yellow_tint():
    cover = np.full((20, 20, 3), (220, 80, 0), dtype=np.uint8)
    cover[:10] = (0, 70, 230)
    np.testing.assert_array_equal(apply_auto_levels(cover), cover)

    scan = np.full((20, 20, 3), (192, 219, 224), dtype=np.uint8)
    scan[:8] = (45, 45, 45)
    result = apply_auto_levels(scan)
    assert result.shape == scan.shape
    assert np.all(result[:8] == 0)
    assert np.all(result[8:] == 255)


@pytest.mark.parametrize("limits", [(-1, 98), (2, 1), (1, 101), (50, 50), (float("nan"), 100)])
def test_auto_levels_rejects_invalid_percentiles(limits):
    with pytest.raises(ValueError, match="black_pct"):
        apply_auto_levels(np.zeros((5, 5), dtype=np.uint8), *limits)
