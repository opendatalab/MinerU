# Copyright (c) Opendatalab. All rights reserved.
"""复用 Transformers 的官方 PP-DocLayoutV4，保留 MinerU 的预处理和版面后处理。"""

import argparse
import json
import sys
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import PPDocLayoutV4ForObjectDetection

from .pp_doclayout_v4_base import (
    DEFAULT_CLASS_THRESHOLDS,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_RESCALE_FACTOR,
    PP_DOCLAYOUT_V4_LABELS,
    LayoutPagePrediction,
    PPDocLayoutV4PostProcessor,
    load_preprocess_config,
    preprocess_layout_image,
)
from .reading_order import decode_layout

_MPS_SAFETENSORS_INIT_LOCK = Lock()


def _warm_mps_safetensors(model_dir: str) -> None:
    """在并行加载前只读取一个权重元素，初始化 safetensors 首次访问 MPS 所需的状态。"""
    if sys.platform != "darwin" or sys.version_info[:2] != (3, 14):
        return

    import safetensors

    # CPython 3.14 与 safetensors 0.8 的 MPS DLPack 首次探测不能在线程池内并发进行。
    if not safetensors.__version__.startswith("0.8."):
        return
    directory = Path(model_dir)
    checkpoint = directory / "model.safetensors"
    if not checkpoint.is_file():
        checkpoint = next(iter(sorted(directory.glob("model-*-of-*.safetensors"))), None)
        if checkpoint is None:
            return
    with (
        _MPS_SAFETENSORS_INIT_LOCK,
        safetensors.safe_open(checkpoint, framework="pt", device="mps", backend="pread") as weights,
    ):
        for key in weights.keys():
            view = weights.get_slice(key)
            shape = view.get_shape()
            if view.get_dtype() == "F32" and shape and all(shape):
                view[tuple(slice(0, 1) for _ in shape)]
                break


class PPDocLayoutV4LayoutModel(PPDocLayoutV4PostProcessor):
    def __init__(
        self,
        weight: str,
        device: Optional[str] = "cuda",
        imgsz: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
        use_paddlex_filter_boxes: bool = True,
    ) -> None:
        """加载模型及其阅读顺序配置，最终输出另按共享准入阈值筛选。"""
        self.device = device or "cpu"
        self.use_paddlex_filter_boxes = use_paddlex_filter_boxes
        self.model_dir = weight
        self.preprocess_config = load_preprocess_config(self.model_dir)
        size = self.preprocess_config.get("size", {})
        self.imgsz = (
            int(size.get("width", imgsz[0])),
            int(size.get("height", imgsz[1])),
        )
        self.rescale_factor = float(self.preprocess_config.get("rescale_factor", DEFAULT_RESCALE_FACTOR))
        if torch.device(self.device).type == "mps":
            _warm_mps_safetensors(self.model_dir)
        self.model = PPDocLayoutV4ForObjectDetection.from_pretrained(
            self.model_dir,
            device_map={"": self.device},
            dtype=torch.float32,
            local_files_only=True,
            use_safetensors=True,
            use_kernels=False,
        ).eval()
        self.config = self.model.config
        if [self.config.id2label[i] for i in range(len(self.config.id2label))] != list(PP_DOCLAYOUT_V4_LABELS):
            raise ValueError("Unexpected PP-DocLayoutV4 label mapping")

    def _preprocess_single_image(self, image: Union[np.ndarray, Image.Image]) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """复用共享布局预处理，将 CHW 像素作为 Torch 张量返回。"""
        pixels, original_size = preprocess_layout_image(image, self.imgsz, self.rescale_factor)
        return torch.from_numpy(pixels), original_size

    @staticmethod
    def _post_process_object_detection(outputs: Any, target_sizes: Sequence[Tuple[int, int]]) -> list[dict[str, np.ndarray]]:
        """V4 输出归一化中心与四个角点偏移，按查询编号关联两个顺序头。"""
        logits = outputs.logits
        pred = outputs.pred_boxes
        batch, queries, classes = logits.shape
        if batch != len(target_sizes) or pred.shape != (batch, queries, 10):
            raise ValueError("PP-DocLayoutV4 output geometry does not match input")
        scores, idx = torch.topk(logits.sigmoid().flatten(1), queries, dim=-1)
        labels = idx % classes
        ids = idx // classes
        xy = pred[..., None, :2] + (pred[..., 2:].reshape(batch, queries, 4, 2) - 0.5)
        xy = xy.gather(1, ids[..., None, None].expand(-1, -1, 4, 2))
        xy = xy * xy.new_tensor([(width, height) for height, width in target_sizes])[:, None, None, :]
        tensors = (labels, scores, xy, ids, outputs.relative_order_logits, outputs.successor_order_logits)
        arrays = [value.detach().cpu().numpy() for value in tensors]
        raw_warp = getattr(outputs, "warp_params", None)
        predictions = [
            decode_layout(*page, DEFAULT_CLASS_THRESHOLDS, retain_candidates=raw_warp is not None)
            for page in zip(*arrays, strict=True)
        ]
        if raw_warp is not None:
            warp = raw_warp.detach().cpu().numpy()
            if warp.shape != (batch, 5):
                raise ValueError("Invalid PP-DocLayoutV4 warp_params")
            for page, prediction in enumerate(predictions):
                prediction["warp_params"] = warp[page]
        return predictions

    def predict(
        self,
        image: Union[np.ndarray, Image.Image],
        use_paddlex_filter_boxes: Optional[bool] = None,
    ) -> List[Dict]:
        """通过相同批处理路径推理单页。"""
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
        """按调用方批大小推理页面，逐页解码并应用版面过滤。"""
        if len(images) == 0:
            return []

        use_filter = self.use_paddlex_filter_boxes if use_paddlex_filter_boxes is None else use_paddlex_filter_boxes
        results: List[LayoutPagePrediction] = []
        with torch.no_grad():
            with tqdm(total=len(images), desc="Layout Predict") as pbar:
                for start in range(0, len(images), batch_size):
                    batch_images = images[start : start + batch_size]
                    pixel_values_list = []
                    target_sizes = []
                    for image in batch_images:
                        pixel_values, target_size = self._preprocess_single_image(image)
                        pixel_values_list.append(pixel_values)
                        target_sizes.append(target_size)

                    batch_tensor = torch.stack(pixel_values_list, dim=0).to(self.device)
                    outputs = self.model(pixel_values=batch_tensor)
                    predictions = self._post_process_object_detection(outputs, target_sizes)
                    for prediction, image_size in zip(predictions, target_sizes, strict=True):
                        results.append(self._build_page_prediction(prediction, image_size, use_paddlex_filter_boxes=use_filter))
                    pbar.update(len(batch_images))
        return results


__all__ = ["PPDocLayoutV4LayoutModel"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PP-DocLayoutV4 local inference smoke test")
    parser.add_argument("image", nargs="?", help="Path to an input image. If omitted, only model loading is tested.")
    parser.add_argument("--model", default=None, help="Model name or path.")
    parser.add_argument("--device", default=None, help="Runtime device, e.g. cpu/mps/cuda.")
    parser.add_argument("--output", default=None, help="Optional path to save the visualization image.")
    parser.add_argument("--no-show", action="store_true", help="Do not open the visualization window.")
    args = parser.parse_args()

    if args.device is None:
        from ..runtime.device import get_device

        args.device = get_device()

    if args.model is None:
        from ..registry import MINERU_4_MODELS_TORCH

        args.model = str(MINERU_4_MODELS_TORCH.pp_doclayout_v4.ensure())

    model = PPDocLayoutV4LayoutModel(
        weight=args.model,
        device=args.device,
    )
    print(f"model loaded on {model.device}")

    if args.image:
        with Image.open(args.image) as img:
            results = model.predict(img)
            print(json.dumps(results, ensure_ascii=False, indent=2))
            vis_img = model.visualize(img, results)
            if args.output:
                vis_img.save(args.output)
            if not args.no_show:
                vis_img.show()
