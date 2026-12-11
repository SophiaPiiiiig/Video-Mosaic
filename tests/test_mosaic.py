import numpy as np
import pytest

from modules.mosaic import apply_mosaic, clip_box


def make_pattern_frame(height=40, width=40):
    """建立有明顯圖案的測試影格。"""
    y, x = np.indices((height, width))

    return np.stack(
        (
            (x * 7) % 256,
            (y * 9) % 256,
            ((x + y) * 5) % 256,
        ),
        axis=-1,
    ).astype(np.uint8)


def test_clip_box_clips_negative_origin():
    """測試負座標框會從影格左上邊界裁切。"""
    assert clip_box((-5, -5, 10, 10), 100, 100) == (0, 0, 5, 5)


def test_clip_box_clips_right_and_bottom_edges():
    """測試超出右側及下側邊界的座標框會被裁切。"""
    assert clip_box((8, 7, 5, 6), 10, 10) == (8, 7, 2, 3)


def test_clip_box_returns_empty_box_when_fully_outside():
    """測試完全在影格外的座標框會變成空框。"""
    assert clip_box((20, 20, 5, 5), 10, 10) == (10, 10, 0, 0)


@pytest.mark.parametrize("mode", ["pixel", "blur", "black"])
def test_apply_mosaic_changes_roi_and_preserves_area_outside(mode):
    """測試各種模式會處理指定區域，且不影響區域外的畫面。"""
    frame = make_pattern_frame()
    original = frame.copy()

    result = apply_mosaic(
        frame,
        boxes=[(10, 10, 20, 20)],
        mode=mode,
        strength=60,
    )

    assert result.shape == frame.shape
    assert result.dtype == np.uint8
    assert result is not frame
    np.testing.assert_array_equal(frame, original)

    # 指定區域應已經過處理。
    assert not np.array_equal(result[10:30, 10:30], original[10:30, 10:30])

    # 指定區域以外的像素應保持不變。
    np.testing.assert_array_equal(result[:10, :, :], original[:10, :, :])
    np.testing.assert_array_equal(result[30:, :, :], original[30:, :, :])
    np.testing.assert_array_equal(result[:, :10, :], original[:, :10, :])
    np.testing.assert_array_equal(result[:, 30:, :], original[:, 30:, :])


def test_black_mode_fills_roi_with_black():
    """測試 black 模式會將指定區域完全填黑。"""
    frame = make_pattern_frame()

    result = apply_mosaic(
        frame,
        boxes=[(5, 6, 12, 10)],
        mode="black",
        strength=1,
    )

    np.testing.assert_array_equal(result[6:16, 5:17], 0)


def test_apply_mosaic_handles_multiple_boxes():
    """測試一次可以處理多個座標框。"""
    frame = make_pattern_frame()

    result = apply_mosaic(
        frame,
        boxes=[(0, 0, 5, 5), (30, 30, 5, 5)],
        mode="black",
        strength=60,
    )

    np.testing.assert_array_equal(result[0:5, 0:5], 0)
    np.testing.assert_array_equal(result[30:35, 30:35], 0)

    # 兩個座標框之間的區域應保持不變。
    np.testing.assert_array_equal(result[10:20, 10:20], frame[10:20, 10:20])


def test_apply_mosaic_clips_box_before_processing():
    """測試處理前會先裁切超出影格的座標框。"""
    frame = make_pattern_frame()

    result = apply_mosaic(
        frame,
        boxes=[(-5, -5, 10, 10)],
        mode="black",
        strength=60,
    )

    # 只有座標框與影格重疊的 5x5 區域會被遮蔽。
    np.testing.assert_array_equal(result[:5, :5], 0)
    np.testing.assert_array_equal(result[5:, :, :], frame[5:, :, :])
    np.testing.assert_array_equal(result[:, 5:, :], frame[:, 5:, :])


def test_apply_mosaic_ignores_boxes_with_no_visible_area():
    """測試完全在影格外或沒有面積的座標框會安全略過。"""
    frame = make_pattern_frame()

    result = apply_mosaic(
        frame,
        boxes=[(100, 100, 10, 10), (5, 5, 0, 10)],
        mode="black",
        strength=60,
    )

    np.testing.assert_array_equal(result, frame)
    assert result is not frame


def test_apply_mosaic_with_empty_boxes_returns_independent_copy():
    """測試空座標框清單會回傳內容相同的新影格。"""
    frame = make_pattern_frame()

    result = apply_mosaic(frame, boxes=[], mode="pixel", strength=60)

    np.testing.assert_array_equal(result, frame)
    assert result is not frame


@pytest.mark.parametrize("mode", ["pixel", "blur"])
def test_higher_strength_produces_different_effect(mode):
    """測試較高強度會產生不同於低強度的效果。"""
    frame = make_pattern_frame()

    mild = apply_mosaic(frame, [(5, 5, 30, 30)], mode=mode, strength=1)
    strong = apply_mosaic(frame, [(5, 5, 30, 30)], mode=mode, strength=100)

    assert not np.array_equal(mild[5:35, 5:35], strong[5:35, 5:35])


@pytest.mark.parametrize("mode", ["pixel", "blur", "black"])
@pytest.mark.parametrize("strength", [0, 101, -1, 1.5, True])
def test_apply_mosaic_rejects_invalid_strength(mode, strength):
    """測試強度不是 1 到 100 的整數時會回報錯誤。"""
    frame = make_pattern_frame()

    with pytest.raises(ValueError, match="strength"):
        apply_mosaic(frame, [(5, 5, 10, 10)], mode=mode, strength=strength)


def test_apply_mosaic_rejects_unknown_mode():
    """測試不支援的遮蔽模式會回報錯誤。"""
    frame = make_pattern_frame()

    with pytest.raises(ValueError, match="mode"):
        apply_mosaic(frame, [(5, 5, 10, 10)], mode="unknown", strength=60)


def test_apply_mosaic_rejects_frame_with_wrong_shape():
    """測試影格形狀錯誤時會回報錯誤。"""
    frame = np.zeros((20, 20), dtype=np.uint8)

    with pytest.raises(ValueError, match="形狀"):
        apply_mosaic(frame, [(1, 1, 5, 5)])


def test_apply_mosaic_rejects_frame_with_wrong_dtype():
    """測試影格資料型別不是 uint8 時會回報錯誤。"""
    frame = np.zeros((20, 20, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="uint8"):
        apply_mosaic(frame, [(1, 1, 5, 5)])