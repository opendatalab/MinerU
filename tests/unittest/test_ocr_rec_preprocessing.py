"""验证 CUDA 批量识别输入与原逐图归一化的数值等价性。"""

import numpy as np
import pytest

from mineru.model.ocr.image import resize_text_recognition_batch, resize_text_recognition_image


def test_batch_uint8_is_bit_exact_for_all_values() -> None:
    """穷举像素值并固定原公式，检测运算顺序、通道排列及归一化后补零。"""
    image = np.arange(256, dtype=np.uint8).reshape(1, 256)
    image = np.stack([image, image[:, ::-1], image ^ 85], axis=-1)
    batch = resize_text_recognition_batch([image], 256, (3, 1, 320))
    expected = np.zeros((1, 3, 1, 320), dtype=np.float32)
    expected[0, :, :, :256] = (image / 127.5 - 1).transpose(2, 0, 1)
    assert batch.flags.c_contiguous and batch.dtype == np.float32
    np.testing.assert_array_equal(batch.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("width", [1, 320, 321, 1023, 1024, 1025, 2003, 2560, 3001])
def test_batch_matches_individual_strips(width: int) -> None:
    """包含窄行、非连续视图和宽度上限，混合位深沿用逐图的浮点运算顺序。"""
    random = np.random.default_rng(42)
    inputs = [
        random.integers(0, 256, (37, 3, 3), dtype=np.uint8),
        random.integers(0, 256, (48, width, 3), dtype=np.uint8)[:, ::-1, :],
        random.integers(0, 65536, (17, 63, 3), dtype=np.uint16),
        random.uniform(-20, 300, (21, 72, 3)).astype(np.float32),
    ]
    ratio = max(img.shape[1] / img.shape[0] for img in inputs)
    expected = np.stack([resize_text_recognition_image(img, ratio, (3, 48, 320)) for img in inputs])
    batch = resize_text_recognition_batch(inputs, ratio, (3, 48, 320))
    assert batch.flags.c_contiguous and batch.shape == (len(inputs), 3, 48, min(2560, max(320, width)))
    np.testing.assert_array_equal(batch.view(np.uint32), expected.view(np.uint32))


def test_batch_preserves_custom_limits_and_invalid_inputs() -> None:
    """自定义尺寸时保留上下限，错误输入沿用原有异常。"""
    imgs = [np.zeros((60, 1, 3), dtype=np.uint8), np.full((11, 700, 3), 255, dtype=np.uint8)]
    batch = resize_text_recognition_batch(imgs, 700 / 11, (3, 32, 100), min_width=9, max_width=137)
    assert batch.shape == (2, 3, 32, 137)
    assert np.all(batch[0, :, :, :9] == -1) and np.all(batch[0, :, :, 9:] == 0)
    assert np.all(batch[1] == 1)
    with pytest.raises(ValueError, match="non-empty HWC"):
        resize_text_recognition_batch([np.zeros((10, 10), dtype=np.uint8)], 1, (3, 48, 320))
