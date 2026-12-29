# Copyright (c) Opendatalab. All rights reserved.
"""ONNX 后端的 PP-FormulaNet-Plus-M 推理封装。

与 ``FormulaRecognizer``（torch/transformers 后端）公开接口完全一致，
内部用 ONNX Runtime 推理从 MinerU Torch 权重导出的 PP-FormulaNet_plus-M ONNX 模型。

编码器一次计算所有交叉注意力 K/V，选中的 NVIDIA GPU 使用定长缓存，其余设备由 CPU 解码。
"""

from __future__ import annotations

import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
from loguru import logger
from tqdm import tqdm

from ..runtime.device_state import resolve_model_device
from ..runtime.device_types import OnnxSelection
from ..runtime.onnx import create_ort_session, ort_session
from ..runtime.onnx_mfr import (
    draft_cpu_options,
    draft_cpu_path,
    draft_cpu_threads,
    preferred_draft_device,
    read_draft_graph,
    try_create_fp16_encoder,
    try_create_gpu_decoder,
)
from ..runtime.platform import is_apple_silicon_cpu, is_mac_environment
from .onnx_draft import CPUBlockDecoder
from .plus_m_lite import LiteVocabulary
from .pp_formulanet.processors import (
    LatexImageFormat,
    UniMERNetDecode,
    UniMERNetImgDecode,
    UniMERNetTestTransform,
    crop_formula_image,
)

__all__ = ["PPFormulaNetPlusMONNX", "CPU_BATCH_SIZE"]

CPU_BATCH_SIZE = 8

_EOS_TOKEN_ID = 2


class PPFormulaNetPlusMONNX:
    """使用发布包的编码图、草稿验证图和原始分词器识别公式。"""

    def __init__(
        self,
        model_path: str,
        config: bytes,
        intra_op_num_threads: int = 0,
        *,
        decoder_path: str,
        lite: LiteVocabulary,
    ) -> None:
        """沿用当前设备预设，按需加载配套的编码和解码会话。"""
        self._intra_op_num_threads = draft_cpu_threads(intra_op_num_threads)
        self._draft_lock = threading.Lock()
        self._encoder_lock = threading.Lock()
        self._selection = resolve_model_device("onnx", intra_op_num_threads=self._intra_op_num_threads).selection
        assert isinstance(self._selection, OnnxSelection)
        self._model_path = model_path
        self._decoder_path = draft_cpu_path(decoder_path, self._selection)
        self._lite = lite
        self._kv_cast = None
        self._gpu_decoder = None
        self._cpu_draft = None
        self._encode_singly = False
        self._encoder_workers = 1
        route = preferred_draft_device(self._selection)
        self._prefer_webgpu = route != self._selection
        if not self._init_fp16(route) and not (self._prefer_webgpu and self._retry_directml()):
            self.session = self._fp32_encoder()
        self._cross_names = [item.name for item in self.session.get_outputs()]
        if self._gpu_decoder is None:
            self._load_cpu_decoder()
        self.input_name = self.session.get_inputs()[0].name
        char_dict = json.loads(config)["PostProcess"]["character_dict"]
        self.decoder = UniMERNetDecode(character_list=char_dict, original_ids=lite.original_ids)
        self.image_decoder = UniMERNetImgDecode(input_size=(384, 384), keep_gray=True)
        self.image_transform = UniMERNetTestTransform()
        self.image_formatter = LatexImageFormat()

    # ------------------------------------------------------------------
    # bbox 工具（与 FormulaRecognizer._normalize_bbox 一致）
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_bbox(bbox: Any, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """裁剪公式坐标到有效图像范围。"""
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
    def _item_to_bbox(item: dict, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """读取并规范化公式条目的坐标。"""
        return PPFormulaNetPlusMONNX._normalize_bbox(item.get("bbox"), image)

    def _build_formula_items(
        self, mfd_res: list, image: np.ndarray, interline_enable: bool = True
    ) -> Tuple[List[dict], List[Tuple[dict, Tuple[int, int, int, int]]]]:
        """复制有效类别的公式，只有可裁剪条目进入推理任务。"""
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

    def _preprocess(self, img: np.ndarray) -> Optional[np.ndarray]:
        """复用现有 Plus-M 去边、缩放、灰度归一化和张量格式化。"""
        if img.size == 0:
            return None
        decoded = self.image_decoder.img_decode(img)
        if decoded is None:
            return None
        return self.image_formatter.format(self.image_transform.transform(decoded))

    # ------------------------------------------------------------------
    # 后处理（tokenizer decode）
    # ------------------------------------------------------------------
    def _decode_tokens(self, token_ids: np.ndarray) -> str:
        """在首个 EOS 截断并调用共享 Plus-M tokenizer 与公式修复。"""
        if token_ids.ndim == 2:
            ids = [int(x) for x in token_ids[0].tolist()]
        else:
            ids = [int(x) for x in token_ids.tolist()]

        # 截断到 eos token
        for i, tid in enumerate(ids):
            if tid == _EOS_TOKEN_ID:
                ids = ids[: i + 1]
                break

        return self.decoder(np.asarray([ids], dtype=np.int64))[0]

    # ------------------------------------------------------------------
    # 推理
    # ------------------------------------------------------------------
    def _init_fp16(self, route: OnnxSelection) -> bool:
        """使用同一适配器创建编码解码对，优先路径缺少 GPU 解码时保留原 DirectML 机会。"""
        half = try_create_fp16_encoder(self._model_path, route)
        if half is None:
            return False
        decoder = try_create_gpu_decoder(self._decoder_path, route, lite=self._lite)
        if route.adapter.vendor_id == 0x10DE and decoder is None:
            # NVIDIA 整对切换，避免复用已释放解码器的同组 DML 编码会话。
            return False
        self.session, self._kv_cast = half
        self._gpu_decoder = decoder
        logger.info(
            "Formula ONNX ready: {} FP16 encoder, {} decoder, gpu={}",
            route.backend,
            "GPU FP16" if decoder is not None else "CPU FP32",
            route.adapter,
        )
        return True

    def _retry_directml(self) -> bool:
        """仅 Windows 的同卡 WebGPU 优选失败时回到进程原先选定的 DML。"""
        self._prefer_webgpu = False
        return self._init_fp16(self._selection)

    def _fp32_encoder(self) -> Any:
        """只在选择 ONNX CPU 时创建 CPU 编码器。"""
        if self._selection.device == "gpu":
            raise RuntimeError("Plus-M ONNX draft requires a working GPU encoder for the selected GPU backend")
        self._encode_singly = is_mac_environment() and is_apple_silicon_cpu()
        threads = self._intra_op_num_threads
        if self._encode_singly:
            # 单图会话只有调用线程，四路编码与四线程解码分时使用同一预算。
            self._encoder_workers = threads
            threads = 1
        options = draft_cpu_options()
        return ort_session(
            read_draft_graph(self._model_path, options),
            intra_op_num_threads=threads,
            model_kind="mfr",
            selection=self._selection,
            sess_options=options,
        )

    def _load_cpu_decoder(self) -> None:
        """按需加载并校验 CPU 解码器，GPU 路径无需同时驻留两套权重。"""
        threads = self._intra_op_num_threads
        options = draft_cpu_options()
        decoder = create_ort_session(
            read_draft_graph(self._decoder_path, options), intra_op_num_threads=threads, sess_options=options
        )
        self._cpu_draft = CPUBlockDecoder(decoder, self._cross_names, self._lite.spacing_patterns())
        logger.info("Formula R4 CPU decoder: graph={}, threads={}", Path(self._decoder_path).name, threads)

    def _encode(self, inputs: np.ndarray, step: int) -> dict[str, np.ndarray]:
        """仅对 DirectML 补齐编码批宽，仅将有效 KV 交给解码器。"""
        count = len(inputs)
        if self.session.get_providers()[0] == "DmlExecutionProvider" and count < step:
            inputs = np.pad(inputs, ((0, step - count), (0, 0), (0, 0), (0, 0)))
        if self._kv_cast is not None:
            inputs = inputs.astype(np.float16)
        if self._encode_singly and count > 1:

            def encode_one(i: int) -> list[np.ndarray]:
                """每个请求使用一个输入切片，同一 CPU 会话只读共享权重。"""
                return self.session.run(None, {self.input_name: inputs[i : i + 1]})

            workers = min(self._encoder_workers, count)
            if workers > 1:
                # 调用线程也编码自己的一份，整个阶段只再启动 workers - 1 个工作线程。
                with ThreadPoolExecutor(max_workers=workers - 1, thread_name_prefix="mfr-encode") as pool:
                    pending = {i: pool.submit(encode_one, i) for i in range(count) if i % workers}
                    local = {i: encode_one(i) for i in range(0, count, workers)}
                    parts = [pending[i].result() if i in pending else local[i] for i in range(count)]
            else:
                parts = [encode_one(i) for i in range(count)]
            cross = [np.concatenate(chunk, axis=0) for chunk in zip(*parts, strict=True)]
        else:
            cross = self.session.run(None, {self.input_name: inputs})
        feeds = {name: value[:count] for name, value in zip(self._cross_names, cross, strict=True)}
        if self._kv_cast is not None and self._gpu_decoder is None:
            values = self._kv_cast.run(None, feeds)
            if not all(np.isfinite(value).all() for value in values):
                raise FloatingPointError("Non-finite FP16 formula encoder output")
            feeds = dict(zip(self._cross_names, values, strict=True))
        return feeds

    def _prepare_staged(self, inputs: np.ndarray, step: int) -> dict[str, np.ndarray] | np.ndarray:
        """在批次锁内完成编码，Windows NVIDIA 优选路径失败时仅重试同卡 DML。"""
        if self._selection.device != "gpu":
            return self._encode(inputs, step)
        with self._encoder_lock:
            while self.session is not None:
                try:
                    feeds = self._encode(inputs, step)
                    return self._gpu_decoder.decode(feeds) if self._gpu_decoder is not None else feeds
                except Exception as error:
                    self._gpu_decoder = None
                    self.session = None
                    self._kv_cast = None
                    if self._prefer_webgpu:
                        logger.warning("Formula WebGPU inference failed, retrying DirectML: {}", error)
                        if self._retry_directml():
                            continue
                    raise RuntimeError("Plus-M ONNX draft GPU inference failed, CPU encoding is disabled") from error
            raise RuntimeError("Plus-M ONNX draft requires a working GPU encoder for the selected GPU backend")

    def _can_pipeline(self) -> bool:
        """仅在 Intel 和 AMD 的四线程预设下让 GPU 编码与独立 CPU 解码重叠。"""
        adapter = self._selection.adapter
        return (
            self._intra_op_num_threads == 4
            and adapter is not None
            and adapter.vendor_id in {0x8086, 0x1002}
            and self._cpu_draft is not None
            and self.session is not None
            and self.session.get_providers()[0] in {"DmlExecutionProvider", "WebGpuExecutionProvider"}
            and self._cpu_draft.session.get_providers() == ["CPUExecutionProvider"]
        )

    def _decode_cpu(self, feeds: dict[str, np.ndarray]) -> np.ndarray:
        """CPU 解码异常直接交给调用方。"""
        return self._cpu_draft.decode(feeds)

    @staticmethod
    def _check_predictions(preds: np.ndarray, count: int) -> np.ndarray:
        """串行和重叠执行均按补位前的有效行数校验结果。"""
        if preds.ndim != 2 or preds.shape[0] != count:
            raise ValueError("Formula ONNX output batch does not match input batch")
        return preds

    def _run_batch(self, inputs: np.ndarray, step: int) -> np.ndarray:
        """在批次内完成设备分流和解码，返回后立即释放本批的交叉注意力缓存。"""
        count = len(inputs)
        prepared = self._prepare_staged(inputs, step)
        preds = self._decode_cpu(prepared) if isinstance(prepared, dict) else prepared
        return self._check_predictions(preds, count)

    def _infer_batch(self, crops: List[np.ndarray], batch_size: int = CPU_BATCH_SIZE) -> List[str]:
        """按原图面积排序，最多 8 张合批。分段 DML 仅补齐编码输入，按真实行数解码和回填。"""
        if not crops:
            return []

        results: List[str] = [""] * len(crops)
        valid_indices: List[int] = []
        valid_inputs: List[np.ndarray] = []

        ordered_indices = sorted(range(len(crops)), key=lambda i: (crops[i].shape[0] * crops[i].shape[1], i))
        for i in ordered_indices:
            inp = self._preprocess(crops[i])
            if inp is not None:
                valid_indices.append(i)
                valid_inputs.append(inp)

        if not valid_inputs:
            return results

        with tqdm(total=len(valid_inputs), desc="MFR Predict") as pbar, ExitStack() as stack:
            step = min(CPU_BATCH_SIZE, max(1, batch_size))

            def collect(start: int, preds: np.ndarray) -> None:
                """仅调用线程按原下标回填文本并更新进度。"""
                for offset, tokens in enumerate(preds):
                    results[valid_indices[start + offset]] = self._decode_tokens(tokens)
                pbar.update(len(preds))

            worker = None
            if len(valid_inputs) > step and self._can_pipeline():
                worker = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="mfr-cpu"))

            pending = None
            for start in range(0, len(valid_inputs), step):
                inputs = np.concatenate(valid_inputs[start : start + step], axis=0).astype(np.float32)
                if worker is None:
                    collect(start, self._run_batch(inputs, step))
                    continue

                # 前一批解码与本批编码重叠。先取回前一批，再提交本批，避免缓存排队。
                try:
                    prepared = self._prepare_staged(inputs, step)
                finally:
                    if pending is not None:
                        collect(start - step, self._check_predictions(pending.result(), step))
                        pending = None
                if isinstance(prepared, dict) and self._can_pipeline() and start + step < len(valid_inputs):
                    pending = worker.submit(self._decode_cpu, prepared)
                else:
                    # 最后一批直接串行完成。
                    worker = None
                    preds = self._decode_cpu(prepared) if isinstance(prepared, dict) else prepared
                    collect(start, self._check_predictions(preds, len(inputs)))
                del prepared

        return results

    # ------------------------------------------------------------------
    # 公开接口（与 FormulaRecognizer 一致）
    # ------------------------------------------------------------------
    def predict(
        self,
        mfd_res: list,
        image: np.ndarray,
        batch_size: int = CPU_BATCH_SIZE,
        interline_enable: bool = True,
    ) -> list:
        """识别单页公式并保留输入公式的顺序。"""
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
        batch_size: int = CPU_BATCH_SIZE,
        interline_enable: bool = True,
    ) -> list:
        """按 CPU batch=8 上限跨页识别公式，并按原目标回填，避免无效框导致错位。"""
        # 同一实例的并发请求不能在另一批解码期间启动裁图或其他推理线程。
        with self._draft_lock:
            return self._predict_images(images_mfd_res, images, batch_size, interline_enable)

    def _predict_images(self, images_mfd_res: list, images: list, batch_size: int, interline_enable: bool) -> list:
        """按原页和公式顺序收集裁图、调用推理并回填有效的预测结果。"""
        if not images_mfd_res:
            return []

        if len(images_mfd_res) != len(images):
            raise ValueError("images_mfd_res and images must have the same length.")

        images_formula_list: List[List[dict]] = []
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        all_crops: List[np.ndarray] = []
        crop_to_formula: list[dict] = []

        for page_idx, (mfd_res, image) in enumerate(zip(images_mfd_res, images)):
            formula_list, crop_targets = self._build_formula_items(
                mfd_res,
                image,
                interline_enable=interline_enable,
            )

            for formula_item, bbox in crop_targets:
                bbox_img = formula_item.pop("_recognition_crop", None)
                if bbox_img is None:
                    bbox_img = crop_formula_image(image, bbox, formula_item["label"])
                all_crops.append(bbox_img)
                crop_to_formula.append(formula_item)

            images_formula_list.append(formula_list)

        if not all_crops:
            return images_formula_list

        # 批量推理
        latex_results = self._infer_batch(all_crops, batch_size=batch_size)

        # 回填 latex
        for formula_item, latex in zip(crop_to_formula, latex_results):
            formula_item["latex"] = latex

        return images_formula_list
