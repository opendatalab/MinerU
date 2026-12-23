"""OCR 检测分桶、输入数值与单批预取的生命周期。"""

from contextlib import closing
from threading import Event, Thread, current_thread

import numpy as np
import pytest

from mineru.model._internal.pytorchocr.data.imaug.operators import DetResizeForTest, NormalizeImage
from mineru.model.ocr.batching import detection_batches, prepare_batches


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_det_chw_matches_original_order(dtype: type) -> None:
    """逐字节检查所有灰度值、非连续通道和 FP32 乘减顺序。"""
    norm = NormalizeImage(order="hwc")
    image = np.arange(3 * 256).reshape(16, 16, 3).astype(dtype)[:, :, ::-1]
    expected = norm({"image": image})["image"].transpose(2, 0, 1)
    actual = norm.to_chw(image)
    assert actual.flags.c_contiguous and actual.dtype == np.float32
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize(("limit", "mode"), [(960, "max"), (736, "min")])
def test_detection_plans_exact_batches(limit: int, mode: str) -> None:
    """空图、取整边界与小图放大共用实际缩放尺寸，保留同形状的原始次序。"""
    resize = DetResizeForTest(limit_side_len=limit, limit_type=mode, max_side_limit=1024)
    sizes = [(50, 79), (224, 1120), (50, 79), (0, 48), (50, 79), (48, 80)]
    images = [np.zeros((h, w, 3), np.uint8) for h, w in sizes]
    groups: dict[tuple[int, ...], list[int]] = {}
    for i, image in enumerate(images):
        pixels = resize.resize_image_type0(image)[0] if image.size else image
        groups.setdefault(pixels.shape, []).append(i)
    expected = [ids[j : j + 2] for ids in groups.values() for j in range(0, len(ids), 2)]
    assert detection_batches(images, 2, resize.output_size) == expected


def test_prefetch_is_bounded_and_failure_joins_worker() -> None:
    """推理失败后等待已派发的预取，保留推理错误且不再派发后续工作。"""
    started = Event()
    release = Event()
    workers: list[Thread] = []

    def prepare(index: int) -> int:
        """模拟下一批预处理已经启动并在当前推理失败时抛错。"""
        if index:
            workers.append(current_thread())
            started.set()
            assert release.wait(5)
            raise ValueError("prep")
        return index

    with pytest.raises(RuntimeError, match="infer"), closing(prepare_batches(range(4), prepare, prefetch=True)) as stream:
        assert next(stream) == 0
        try:
            assert started.wait(5)
        finally:
            release.set()
        raise RuntimeError("infer")
    assert len(workers) == 1 and not workers[0].is_alive()


@pytest.mark.parametrize("prefetch", [True, False])
def test_prepare_error_at_input_position(prefetch: bool) -> None:
    """后批预处理异常按原序传递，不跳过前面的有效批。"""
    def prepare(index: int) -> int:
        """第二批模拟缩放失败。"""
        if index == 1:
            raise ValueError("resize")
        return index

    with closing(prepare_batches([0, 1, 2], prepare, prefetch=prefetch)) as stream:
        assert next(stream) == 0
        with pytest.raises(ValueError, match="resize"):
            next(stream)
