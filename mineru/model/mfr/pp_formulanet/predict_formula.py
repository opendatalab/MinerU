# Copyright (c) Opendatalab. All rights reserved.
from contextlib import closing
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from loguru import logger
from tqdm import tqdm

from ..._internal.pytorchocr.base_ocr_v20 import BaseOCRV20
from ..._internal.pytorchocr.modeling.backbones.pphgnetv2_eval import optimize_pphgnetv2_formula_eval
from ...ocr.batching import prepare_batches
from ...runtime.execution import basic_model_lock

from ..plus_m_lite import DRAFT_FILE, LiteVocabulary
from ..utils import build_mfr_batch_groups
from .processors import (
    LatexImageFormat,
    ToBatch,
    UniMERNetDecode,
    UniMERNetImgDecode,
    UniMERNetTestTransform,
    crop_formula_image,
)


# MFR 独立精度策略：auto 为 CPU fp32、非 CPU fp16；可改为 fp32 做精度对照。
MFR_INFERENCE_PRECISION = "auto"


def _load_lite_weights(path: str) -> dict[str, torch.Tensor]:
    """核对词表版本并还原卷积全零通道，保留裁剪后的矩阵形状。"""
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as file:
        if (file.metadata() or {}).get("format") != "mineru-plus-m-v2":
            raise ValueError(f"Unexpected Plus-M Lite safetensors format: {path}")
        weights = {name: file.get_tensor(name) for name in file.keys()}
    for name, tensor in list(weights.items()):
        if tensor.ndim != 4:
            continue
        for axis in (1, 0):
            index = weights.pop(f"{name}.index{axis}", None)
            if index is not None:
                tensor = tensor.index_select(axis, index)
        weights[name] = tensor
    return weights


class FormulaRecognizer(BaseOCRV20):
    _manages_basic_lock = True

    def __init__(
        self,
        weight_dir: str | os.PathLike[str],
        device: str | torch.device = "cpu",
        *,
        lite: LiteVocabulary,
    ) -> None:
        """加载轻量 Plus-M 权重、分词器和配套的草稿头。"""
        from ..._internal.pytorchocr.modeling.heads.formula_draft import FormulaDraft

        model_name = "PP-FormulaNet_plus-M"
        self.weights_path = os.path.join(weight_dir, f"{model_name}.safetensors")
        self.yaml_path = str(
            Path(__file__).resolve().parents[2]
            / "_internal"
            / "pytorchocr"
            / "utils"
            / "resources"
            / "pp_formulanet_arch_config.yaml"
        )
        with open(self.yaml_path, encoding="utf-8") as config_file:
            network_config = yaml.safe_load(config_file)[model_name]["Architecture"]
        original_ids = lite.original_ids
        network_config["Head"]["vocab_size"] = len(original_ids)
        weights = _load_lite_weights(self.weights_path)
        # 只创建结构，避免父类临时解码器及随机初始化占用实际内存。
        with torch.device("meta"):
            super(FormulaRecognizer, self).__init__(network_config)
        self.net.load_state_dict(weights, strict=True, assign=True)
        del weights
        self.net.eval()
        optimize_pphgnetv2_formula_eval(self.net.backbone)
        self.net.head.draft = FormulaDraft(Path(weight_dir) / DRAFT_FILE)
        self.net.head.use_growing_cache = True
        self.device = torch.device(device) if isinstance(device, str) else device
        self.ocr_inference_dtype = self._resolve_inference_dtype(
            self.device, precision_override=MFR_INFERENCE_PRECISION
        )
        self.net.to(device=self.device, dtype=self.ocr_inference_dtype)
        self.net.eval()
        if self.device.type in {"mps", "cuda", "xpu"}:
            # 仅为经过适配的公式解码器启用快速 attention；CPU 和其他模型保持原路径。
            self.net.head.set_fast_attention()
            # 仅对已校验的紧凑 Plus-M 与 NVIDIA FP16 推理启用，不改变其他权重和后端。
            self.net.head.use_cuda_graph = (
                self.device.type == "cuda"
                and torch.version.cuda is not None
                and self.ocr_inference_dtype == torch.float16
                and len(original_ids) == 25600
            )
        logger.debug(
            "MFR loaded: model={}, device={}, dtype={}, attention={}, cache={}, draft={}",
            model_name, self.device, self.ocr_inference_dtype,
            "sdpa" if getattr(self.net.head.decoder.model.decoder.layers[0].self_attn, "use_sdpa", False) else "eager",
            "growing" if getattr(self.net.head, "use_growing_cache", False) else "concat",
            self.net.head.draft.mode,
        )

        data = json.loads((Path(weight_dir) / f"{model_name}_inference.json").read_bytes())
        self.pre_tfs = {
            "UniMERNetImgDecode": UniMERNetImgDecode(input_size=(384, 384), keep_gray=True),
            "UniMERNetTestTransform": UniMERNetTestTransform(),
            "LatexImageFormat": LatexImageFormat(),
            "ToBatch": ToBatch(),
        }
        # 提前物化只读灰度表，避免后台预处理线程首次并发初始化 cached_property。
        _ = self.pre_tfs["UniMERNetTestTransform"]._gray_values

        self.post_op = UniMERNetDecode(
            character_list=data["PostProcess"]["character_dict"], original_ids=original_ids
        )

    @staticmethod
    def _normalize_bbox(bbox: Any, image: np.ndarray) -> tuple[int, int, int, int] | None:
        if bbox is None:
            return None

        xmin, ymin, xmax, ymax = [float(v) for v in bbox]
        xmin = math.floor(xmin)
        ymin = math.floor(ymin)
        xmax = math.ceil(xmax)
        ymax = math.ceil(ymax)
        height, width = image.shape[:2]
        xmin = max(0, min(width, xmin))
        xmax = max(0, min(width, xmax))
        ymin = max(0, min(height, ymin))
        ymax = max(0, min(height, ymax))
        if xmax <= xmin or ymax <= ymin:
            return None
        return xmin, ymin, xmax, ymax

    @staticmethod
    def _item_to_bbox(item: dict, image: np.ndarray) -> tuple[int, int, int, int] | None:
        return FormulaRecognizer._normalize_bbox(item.get("bbox"), image)

    def _build_formula_items(
        self, mfd_res: list, image: np.ndarray, interline_enable: bool = True
    ) -> tuple[list[dict], list[tuple[dict, tuple[int, int, int, int]]]]:
        formula_list = []
        crop_targets = []

        for item in mfd_res or []:
            if not isinstance(item, dict):
                continue
            label = item.get("label")
            if label not in ["inline_formula", "display_formula"]:
                continue
            if not interline_enable and label == "display_formula":
                continue

            new_item = dict(item)
            new_item.setdefault("latex", "")
            formula_list.append(new_item)

            bbox = self._item_to_bbox(new_item, image)
            if bbox is not None:
                crop_targets.append((new_item, bbox))

        return formula_list, crop_targets

    def predict(
        self,
        mfd_res: list,
        image: np.ndarray,
        batch_size: int = 64,
        interline_enable: bool = True,
    ) -> list:
        return self.batch_predict(
            [mfd_res],
            [image],
            batch_size=batch_size,
            interline_enable=interline_enable,
        )[0]

    def batch_predict(
        self,
        images_mfd_res: list,
        images: list,
        batch_size: int = 64,
        interline_enable: bool = True,
    ) -> list:
        """按原有面积分组逐批预处理和识别，并保持原页序与检测字段回填。"""
        if not images_mfd_res:
            return []

        if len(images_mfd_res) != len(images):
            raise ValueError("images_mfd_res and images must have the same length.")

        images_formula_list = []
        backfill_list = []
        image_info = []

        for mfd_res, image in zip(images_mfd_res, images):
            formula_list, crop_targets = self._build_formula_items(
                mfd_res,
                image,
                interline_enable=interline_enable,
            )

            for formula_item, bbox in crop_targets:
                bbox_img = formula_item.pop("_recognition_crop", None)
                if bbox_img is None:
                    bbox_img = crop_formula_image(image, bbox, formula_item["label"])
                area = bbox_img.shape[0] * bbox_img.shape[1]

                image_info.append((area, len(backfill_list), bbox_img))
                backfill_list.append(formula_item)

            images_formula_list.append(formula_list)

        if not image_info:
            return images_formula_list

        image_info.sort(key=lambda x: x[0])
        sorted_areas = [x[0] for x in image_info]
        sorted_indices = [x[1] for x in image_info]
        sorted_images = [x[2] for x in image_info]

        # 直接使用请求上限，后续按面积动态缩小批次。
        formula_requested_batch_size = max(1, batch_size)
        batch_groups = build_mfr_batch_groups(
            sorted_areas,
            formula_requested_batch_size,
        )
        # 公共分组器可能将不足 16 张的尾部整体收下；公式网络严格遵守实际 batch 上限。
        batch_groups = [
            group[start:start + formula_requested_batch_size]
            for group in batch_groups
            for start in range(0, len(group), formula_requested_batch_size)
        ]
        # 参照公共分组器合并较小尾批，最多合并到请求上限。
        # 保留至少两组，避免样本不足请求 batch 时破坏公共分组器的拆分语义。
        while (
            len(batch_groups) >= 3
            and len(batch_groups[-1]) < len(batch_groups[-2])
            and len(batch_groups[-2]) + len(batch_groups[-1]) <= formula_requested_batch_size
        ):
            tail_group = batch_groups.pop()
            batch_groups[-1].extend(tail_group)

        def prepare(batch_group: list[int]) -> np.ndarray:
            """在 CPU 线程完成去白边、缩放和归一化，仅保留当前预取批输入。"""
            batch_imgs = self.pre_tfs["UniMERNetImgDecode"](
                imgs=sorted_images[batch_group[0] : batch_group[-1] + 1]
            )
            batch_imgs = self.pre_tfs["UniMERNetTestTransform"](imgs=batch_imgs)
            batch_imgs = self.pre_tfs["LatexImageFormat"](imgs=batch_imgs)
            return self.pre_tfs["ToBatch"](imgs=batch_imgs)[0]

        test_transform = self.pre_tfs.get("UniMERNetTestTransform")
        if isinstance(test_transform, UniMERNetTestTransform):
            # 提前物化灰度查找表，避免预取线程首次访问 cached_property 产生竞态。
            _ = test_transform._gray_values

        prefetch = torch.device(self.device).type in {"cuda", "mps"} and len(batch_groups) >= 2
        raw_preds: list[np.ndarray] = []
        with torch.inference_mode(), tqdm(total=len(sorted_images), desc="MFR Predict") as pbar:
            with closing(prepare_batches(batch_groups, prepare, prefetch=prefetch)) as prepared:
                for batch_group, inp in zip(batch_groups, prepared, strict=True):
                    with basic_model_lock("formula"):
                        batch_data = torch.from_numpy(inp).to(
                            device=self.device, dtype=self.ocr_inference_dtype
                        )
                        raw_preds.append(self.net(batch_data).cpu().numpy())
                        del batch_data
                    del inp
                    pbar.update(len(batch_group))

        rec_formula: list[str] = []
        for batch_preds in raw_preds:
            rec_formula += self.post_op(batch_preds)
        del raw_preds

        unsorted_results = [""] * len(rec_formula)
        for new_idx, latex in enumerate(rec_formula):
            original_idx = sorted_indices[new_idx]
            unsorted_results[original_idx] = latex

        for res, latex in zip(backfill_list, unsorted_results):
            res["latex"] = latex

        return images_formula_list
