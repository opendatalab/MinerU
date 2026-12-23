# Copyright (c) Opendatalab. All rights reserved.
"""ONNX 后端的 PP-FormulaNet-Plus-M 推理封装。

与 ``FormulaRecognizer``（torch/transformers 后端）公开接口完全一致，
内部用 ONNX Runtime 推理从 MinerU Torch 权重导出的 PP-FormulaNet_plus-M ONNX 模型。

编码器一次计算所有交叉注意力 K/V，选中的 NVIDIA GPU 使用定长缓存，其余设备由 CPU 解码。
仅导出对照工具直接加载历史单图。

预处理/后处理参数与 RapidDoc ``inference.yml`` 一致。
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
import yaml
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
    """PP-FormulaNet-Plus-M 的 ONNX 推理封装。

    与 ``FormulaRecognizer`` 的 ``predict`` / ``batch_predict`` 接口完全一致。

    差异：
    - 构造函数接收 onnx 文件路径 + yml 配置路径，而非 HF 模型目录
    - 不依赖 torch / transformers，使用 onnxruntime、numpy 及共享图像预处理
    - 统一输出 token IDs（非 logits），单步模型和草稿模型共享后处理
    """

    _decoder_path = None
    _decoder_session = None
    _gpu_decoder = None
    _cpu_draft = None
    _draft = False
    _encode_singly = False
    _encoder_workers = 1
    _draft_gpu = False
    _prefer_webgpu = False

    def __init__(
        self,
        model_path: str,
        config_path: str,
        device: Optional[str] = None,
        intra_op_num_threads: int = 0,
        *,
        decoder_path: str | None = None,
        lite: LiteVocabulary | None = None,
        draft: bool = False,
    ) -> None:
        """初始化统一选型的公式模型，并复用 Plus-M 的纯 Python 处理器。"""
        self.device = "cpu"
        if draft:
            intra_op_num_threads = draft_cpu_threads(intra_op_num_threads)
            self._draft_lock = threading.Lock()
        # 导出对照脚本需要直接执行传入的原图，生产路径传入配套的双图。
        self._selection = resolve_model_device("onnx", intra_op_num_threads=intra_op_num_threads).selection
        assert isinstance(self._selection, OnnxSelection)
        self._model_path = model_path
        self._decoder_path = draft_cpu_path(decoder_path, self._selection) if draft and decoder_path else decoder_path
        self._intra_op_num_threads = intra_op_num_threads
        self._kv_cast = None
        self._draft = draft
        self._lite = lite
        if draft and (lite is None or lite.original_ids is None):
            raise ValueError("Formula ONNX draft requires the compact Plus-M vocabulary")
        if lite and decoder_path is None:
            raise ValueError("Plus-M Lite requires both encoder and decoder")
        if decoder_path is None:
            self.session = ort_session(model_path, device, intra_op_num_threads, model_kind="mfr", selection=self._selection)
        else:
            self._encoder_lock = threading.Lock()
            self._draft_gpu = draft and self._selection.device == "gpu"
            route = preferred_draft_device(self._selection) if draft else self._selection
            self._prefer_webgpu = route != self._selection
            if not self._init_fp16(route) and not (self._prefer_webgpu and self._retry_directml()):
                self.session = self._fp32_encoder()
            self._cross_names = [item.name for item in self.session.get_outputs()]
            if self._gpu_decoder is None:
                self._load_cpu_decoder()
        provider = self.session.get_providers()[0]
        self.cpu_tail_enabled = decoder_path is None and provider in {"DmlExecutionProvider", "WebGpuExecutionProvider"}
        self._cpu_tail_session = None
        self._cpu_tail_lock = threading.Lock()
        self.input_name = self.session.get_inputs()[0].name

        # 轻量包把原配置逐项等值转为 JSON，直接读取完整 tokenizer。
        with open(config_path, encoding="utf-8") as f:
            config = json.load(f) if lite else yaml.safe_load(f)
        char_dict = config["PostProcess"]["character_dict"]

        self.decoder = UniMERNetDecode(character_list=char_dict, original_ids=lite.original_ids if lite else None)
        self.tokenizer = self.decoder.tokenizer
        self.image_decoder = UniMERNetImgDecode(input_size=(384, 384), keep_gray=lite is not None)
        self.image_transform = UniMERNetTestTransform()
        self.image_formatter = LatexImageFormat()

        logger.debug(
            "PPFormulaNetPlusMONNX loaded: {} (config={})",
            Path(model_path).name,
            Path(config_path).name,
        )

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
        threads = 1 if self._draft else self._intra_op_num_threads
        half = try_create_fp16_encoder(self._model_path, route, threads, lite=self._lite is not None, draft=self._draft)
        if half is None:
            return False
        decoder = try_create_gpu_decoder(self._decoder_path, route, lite=self._lite, draft=self._draft)
        if self._draft_gpu and route.adapter.vendor_id == 0x10DE and decoder is None:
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
        """草稿包只有选择 ONNX CPU 才能创建 CPU 编码器，旧包保留原有回退规则。"""
        if self._draft_gpu:
            raise RuntimeError("Plus-M ONNX draft requires a working GPU encoder for the selected GPU backend")
        self._encode_singly = self._draft and is_mac_environment() and is_apple_silicon_cpu()
        threads = self._intra_op_num_threads
        if self._encode_singly:
            # 单图会话只有调用线程，四路编码与四线程解码分时使用同一预算。
            self._encoder_workers = threads
            threads = 1
        if self._draft:
            return ort_session(
                self._model_path,
                intra_op_num_threads=threads,
                model_kind="mfr",
                selection=self._selection,
                sess_options=draft_cpu_options(),
            )
        return ort_session(self._model_path, intra_op_num_threads=threads, model_kind="mfr", selection=self._selection)

    def _load_cpu_decoder(self) -> None:
        """按需加载并校验 CPU 解码器，GPU 路径无需同时驻留两套权重。"""
        threads = self._intra_op_num_threads
        if self._draft:
            decoder = create_ort_session(self._decoder_path, intra_op_num_threads=threads, sess_options=draft_cpu_options())
            self._cpu_draft = CPUBlockDecoder(decoder, self._cross_names, self._lite.spacing_patterns())
        else:
            decoder = create_ort_session(self._decoder_path, intra_op_num_threads=threads)
            if [item.name for item in decoder.get_inputs()] != self._cross_names:
                raise ValueError("Formula ONNX encoder and decoder cache names do not match")
        self._decoder_session = decoder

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
        """在原锁内完成半精度推理和重试，返回 GPU 解码结果或交给 CPU 的缓存。"""
        feeds = None
        if self._kv_cast is not None or self.session is None or self._decoder_session is None:
            with self._encoder_lock:
                while self._kv_cast is not None:
                    try:
                        feeds = self._encode(inputs, step)
                        if self._gpu_decoder is not None:
                            return self._gpu_decoder.decode(feeds)
                        break
                    except Exception as error:
                        feeds = None
                        self._gpu_decoder = None
                        self.session = None
                        self._kv_cast = None
                        if self._prefer_webgpu:
                            logger.warning("Formula WebGPU inference failed, retrying DirectML: {}", error)
                            if self._retry_directml():
                                continue
                        if self._draft_gpu:
                            raise RuntimeError("Plus-M ONNX draft GPU inference failed, CPU encoding is disabled") from error
                        logger.warning("Formula FP16 inference failed, retrying FP32 with CPU decoding: {}", error)
                if self.session is None:
                    self.session = self._fp32_encoder()
                if self._decoder_session is None:
                    self._load_cpu_decoder()
        if feeds is None:
            feeds = self._encode(inputs, step)
        return feeds

    def _can_pipeline(self) -> bool:
        """按真实会话判断，只让 GPU 编码与独立的 CPU 解码重叠。"""
        if self._draft:
            # 仅在验证过的四线程预设下预取下一批，不挤占更小的 CPU 解码预算。
            adapter = self._selection.adapter
            if self._intra_op_num_threads != 4 or adapter is None or adapter.vendor_id not in {0x8086, 0x1002}:
                return False
        encoder = self.session
        return (
            self._decoder_path is not None
            and self._gpu_decoder is None
            and self._decoder_session is not None
            and encoder is not None
            and encoder.get_providers()[0] in {"DmlExecutionProvider", "WebGpuExecutionProvider"}
            and self._decoder_session.get_providers() == ["CPUExecutionProvider"]
        )

    def _decode_cpu(self, feeds: dict[str, np.ndarray]) -> np.ndarray:
        """CPU 解码异常交给调用方，不能触发编码器的精度回退。"""
        if self._cpu_draft is not None:
            return self._cpu_draft.decode(feeds)
        return self._decoder_session.run(None, feeds)[0]

    @staticmethod
    def _check_predictions(preds: np.ndarray, count: int) -> np.ndarray:
        """串行和重叠执行均按补位前的有效行数校验结果。"""
        if preds.ndim != 2 or preds.shape[0] != count:
            raise ValueError("Formula ONNX output batch does not match input batch")
        return preds

    def _run_batch(self, inputs: np.ndarray, step: int) -> np.ndarray:
        """在批次内完成设备分流和解码，返回后立即释放本批的交叉注意力缓存。"""
        count = len(inputs)
        if self._decoder_path is not None:
            prepared = self._prepare_staged(inputs, step)
            preds = self._decode_cpu(prepared) if isinstance(prepared, dict) else prepared
        else:
            session = self.session
            if self.cpu_tail_enabled and count < CPU_BATCH_SIZE:
                with self._cpu_tail_lock:
                    if self._cpu_tail_session is None:
                        self._cpu_tail_session = create_ort_session(
                            self._model_path, intra_op_num_threads=self._intra_op_num_threads
                        )
                    session = self._cpu_tail_session
            preds = session.run(None, {self.input_name: inputs})[0]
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
                    # 最后一批或编码器回退 CPU 后直接串行完成。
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
        if self._draft:
            # 同一实例的并发请求不能在另一批解码期间启动裁图或其他推理线程。
            with self._draft_lock:
                return self._predict_images(images_mfd_res, images, batch_size, interline_enable)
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
