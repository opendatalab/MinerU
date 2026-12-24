# Copyright (c) Opendatalab. All rights reserved.
"""Paddle 官方 PP-DocLayoutV4 ONNX 的检测及阅读顺序解码。"""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import yaml
from loguru import logger
from PIL import Image
from tqdm import tqdm

from ..ocr.image import rgb_to_bgr
from ..runtime.onnx import ort_session
from .pp_doclayout_v4_base import (
    DEFAULT_CLASS_THRESHOLDS,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_RESCALE_FACTOR,
    LayoutPagePrediction,
    PPDocLayoutV4PostProcessor,
    preprocess_layout_image,
)
from .reading_order import decode_layout

__all__ = ["PPDocLayoutV4LayoutModelONNX"]


class PPDocLayoutV4LayoutModelONNX(PPDocLayoutV4PostProcessor):
    """PP-DocLayoutV4 的 ONNX 推理封装。

    与 ``PPDocLayoutV4LayoutModel`` 的 ``predict`` / ``batch_predict`` / ``visualize``
    接口完全一致，返回的 box dict 结构也一致（cls_id / label / score / bbox / index）。

    差异：
    - 构造函数接收 onnx 文件路径（单个 ``.onnx``），而非 HF 模型目录
    - 使用 onnxruntime 推理，通过 NumPy 和 Pillow 与 Torch 后端共享 Lanczos 预处理
    - 复用 V4 双头阅读顺序及四边形外接框解码
    """

    def __init__(
        self,
        weight: str,
        device: Optional[str] = None,
        imgsz: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
        use_paddlex_filter_boxes: bool = True,
        intra_op_num_threads: int = 0,
        config_path: str | None = None,
    ) -> None:
        """加载 CPU 检测图及官方预处理配置，输出筛选独立使用共享准入阈值。"""
        self.device = "cpu"
        self.use_paddlex_filter_boxes = use_paddlex_filter_boxes
        self.model_path = str(weight)
        self.imgsz = imgsz
        configuration_path = Path(config_path) if config_path else Path(weight).with_suffix(".yml")
        if config_path or configuration_path.is_file():
            with configuration_path.open(encoding="utf-8") as handle:
                configuration = yaml.safe_load(handle)
            resize = next(item for item in configuration["Preprocess"] if item["type"] == "Resize")
            self.imgsz = tuple(resize["target_size"])
        self.rescale_factor = DEFAULT_RESCALE_FACTOR
        self.session = ort_session(self.model_path, device, intra_op_num_threads, model_kind="layout")
        input_names = [i.name for i in self.session.get_inputs()]
        logger.debug(
            "PPDocLayoutV4LayoutModelONNX loaded: {} (inputs={}, outputs={})",
            Path(self.model_path).name,
            input_names,
            [o.name for o in self.session.get_outputs()],
        )

    def _preprocess_single_image(
        self, image: Union[np.ndarray, Image.Image], *, out: np.ndarray | None = None
    ) -> Tuple[np.ndarray, Tuple[int, int]]:
        """将 ONNX 的 BGR 数组转成 RGB，并把配置中的高宽换成 Pillow 所需的宽高。"""
        if isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] in (3, 4):
            image = rgb_to_bgr(image)
        height, width = self.imgsz
        return preprocess_layout_image(image, (width, height), self.rescale_factor, out=out)

    def _run_session(self, pixel_values: np.ndarray, target_sizes: Sequence[Tuple[int, int]]) -> List[Dict[str, np.ndarray]]:
        """拆分 V4 的六个输出，框已由导出图按 scale_factor 还原为原图像素。"""
        batch = len(target_sizes)
        if not batch or pixel_values.shape[0] != batch:
            raise ValueError("Layout input batch does not match target sizes")
        shapes = np.tile(np.asarray(self.imgsz, dtype=np.float32), (batch, 1))
        feed = {"image": pixel_values, "scale_factor": shapes / np.asarray(target_sizes, dtype=np.float32), "im_shape": shapes}
        outputs = self.session.run(None, feed)
        if len(outputs) != 6:
            raise ValueError("PP-DocLayoutV4 ONNX must return six outputs")
        boxes, counts, queries, relative, successor, warp = outputs
        if warp.ndim != 2 or warp.shape != (batch, 5):
            raise ValueError("Invalid PP-DocLayoutV4 warp_params")
        if boxes.ndim != 2 or boxes.shape[1] != 10:
            raise ValueError("Layout boxes must have shape [N, 10]")
        if counts.shape != (batch,) or counts.dtype.kind not in "iu":
            raise ValueError("Layout box counts must be an integer vector matching input batch")
        if np.any(counts < 0) or sum(map(int, counts)) != len(boxes):
            raise ValueError("Layout box counts must be nonnegative and sum to the box row count")
        if (
            queries.ndim != 2
            or queries.shape[0] != batch
            or queries.dtype.kind not in "iu"
            or np.any(counts > queries.shape[1])
        ):
            raise ValueError("Invalid PP-DocLayoutV4 query batch")
        if (
            relative.ndim != 3
            or relative.shape != successor.shape
            or relative.shape[0] != batch
            or relative.shape[1] != relative.shape[2]
        ):
            raise ValueError("Invalid PP-DocLayoutV4 order logits")
        results = []
        offset = 0
        for page, count in enumerate(counts.tolist()):
            sample = boxes[offset : offset + count]
            prediction = decode_layout(
                sample[:, 0].astype(np.int64),
                sample[:, 1],
                sample[:, 2:].reshape(-1, 4, 2),
                queries[page, :count],
                relative[page],
                successor[page],
                DEFAULT_CLASS_THRESHOLDS,
                retain_candidates=True,
            )
            prediction["warp_params"] = warp[page]
            results.append(prediction)
            offset += count
        return results

    def predict(
        self,
        image: Union[np.ndarray, Image.Image],
        use_paddlex_filter_boxes: Optional[bool] = None,
    ) -> List[Dict]:
        """预测单页版面并返回原图坐标。"""
        return self.batch_predict(
            [image],
            batch_size=1,
            use_paddlex_filter_boxes=use_paddlex_filter_boxes,
        )[0]

    def batch_predict(
        self,
        images: List[Union[np.ndarray, Image.Image]],
        batch_size: int = 1,
        use_paddlex_filter_boxes: Optional[bool] = None,
    ) -> List[List[Dict]]:
        """保持批量接口只返回后处理后的版面框。"""
        return [page.boxes for page in self.batch_predict_with_geometry(images, batch_size, use_paddlex_filter_boxes)]

    def batch_predict_with_geometry(
        self,
        images: List[Union[np.ndarray, Image.Image]],
        batch_size: int = 1,
        use_paddlex_filter_boxes: Optional[bool] = None,
    ) -> List[LayoutPagePrediction]:
        """按调用方批次合并固定尺寸张量，再逐页后处理并保留输入顺序。"""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not images:
            return []

        # Apple 芯片上的 ORT CPU 卷积单页更快，仅在模型内部拆批，保留原窗口供下游跨页合批。
        if (
            batch_size > 1
            and platform.system() == "Darwin"
            and platform.machine() == "arm64"
            and self.session.get_providers() == ["CPUExecutionProvider"]
        ):
            batch_size = 1

        use_filter = self.use_paddlex_filter_boxes if use_paddlex_filter_boxes is None else use_paddlex_filter_boxes
        results: List[LayoutPagePrediction] = []
        # 同步推理结束后复用本次调用的输入缓冲区，避免逐页分配后再堆叠复制。
        pixels = np.empty((min(batch_size, len(images)), 3, *self.imgsz), dtype=np.float32)
        with tqdm(total=len(images), desc="Layout Predict") as pbar:
            for start in range(0, len(images), batch_size):
                sizes = []
                for index, image in enumerate(images[start : start + batch_size]):
                    slot = pixels[index]
                    written, size = self._preprocess_single_image(image, out=slot)
                    if written is not slot:
                        slot[...] = written
                    sizes.append(size)
                predictions = self._run_session(pixels[: len(sizes)], sizes)
                for prediction, image_size in zip(predictions, sizes, strict=True):
                    results.append(self._build_page_prediction(prediction, image_size, use_paddlex_filter_boxes=use_filter))
                pbar.update(len(sizes))
        return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="PP-DocLayoutV4 ONNX local inference smoke test")
    parser.add_argument("image", nargs="?", help="Path to an input image.")
    parser.add_argument("--model", default=None, help="Path to inference.onnx.")
    parser.add_argument("--device", default=None, choices=["cpu"], help="ONNX Runtime CPU.")
    parser.add_argument("--output", default=None, help="Save visualization to this path.")
    args = parser.parse_args()

    if args.model is None:
        from ..registry import MINERU_4_MODELS_ONNX

        args.model = str(MINERU_4_MODELS_ONNX.pp_doclayout_v4.ensure())

    if args.device is None:
        from ..runtime.device import get_device

        args.device = get_device()

    model = PPDocLayoutV4LayoutModelONNX(weight=args.model, device=args.device)
    print(f"model loaded on {model.device}")

    if args.image:
        with Image.open(args.image) as img:
            results = model.predict(img)
            print(f"detected {len(results)} regions")
            for r in results:
                print(f"  [{r['index']}] {r['label']:<20} score={r['score']:.2f} bbox={r['bbox']}")
            if args.output:
                vis = model.visualize(img, results)
                vis.save(args.output)
                print(f"visualization saved to {args.output}")
