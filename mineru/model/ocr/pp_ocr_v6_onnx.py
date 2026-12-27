# Copyright (c) Opendatalab. All rights reserved.
"""ONNX 后端的 PP-OCRv6 推理封装。

与 ``PytorchPaddleOCR``（torch 后端）公开接口一致，
内部用 onnxruntime 推理 PaddlePaddle 官方发布的 PP-OCRv6 ONNX 模型。

限制：
- 仅支持 ch 语系（中英日 + 拉丁系 50 语言），不支持多语种切换
- seal 使用专用检测图、多边形裁剪和共享 Small Rec
- 不支持角度分类（use_angle_cls）

预处理/后处理参数与 PaddlePaddle 官方 ``inference.yml`` 一似。
"""

from __future__ import annotations

import copy
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, closing, nullcontext
from pathlib import Path
from typing import Any, List, Literal, Optional, Tuple, Union

import numpy as np
from loguru import logger
from tqdm import tqdm

from ..runtime.onnx import DirectMLSession, WebGPUSession, ort_session
from ..runtime.onnx_rec import (
    REC_CLASS_PROBS_OUTPUT,
    REC_IDS_OUTPUT,
    REC_SCORES_OUTPUT,
    prepare_rec_model,
    validate_rec_class_probs,
    validate_rec_outputs,
)
from .._internal.pytorchocr.data.imaug.operators import DetResizeForTest, NormalizeImage
from .batching import detection_batches, prepare_batches
from .db_postprocess import DBPostProcess
from .resources import PPOCRV6_DICT_PATH
from .seal_crop import CropByPolys, SortPolyBoxes, filter_valid_seal_crops
from .geometry import merge_det_boxes, sorted_boxes, update_det_boxes
from .image import (
    check_img,
    get_rotate_crop_image_for_text_rec,
    preprocess_image,
    recognition_batches,
    resize_text_recognition_batch,
)
from .turkish_i import restore_turkish_i, turkish_i_class_ids

DetectionBoxes = np.ndarray | list[np.ndarray]

__all__ = ["DetectionBoxes", "PPOCRv6ONNX", "TextDetectorONNX", "TextRecognizerONNX"]


# ------------------------------------------------------------------
# 共享工具
# ------------------------------------------------------------------


def _load_character_dict(dict_path: str) -> List[str]:
    """加载字符表，支持 txt 文件或 inference.yml 格式。"""
    if dict_path.endswith(".yml") or dict_path.endswith(".yaml"):
        import yaml

        with open(dict_path, encoding="utf-8") as f:
            yml = yaml.safe_load(f)
        chars = yml.get("PostProcess", {}).get("character_dict", [])
        if not isinstance(chars, list):
            raise ValueError(f"character_dict in {dict_path} is not a list")
        return chars
    # txt 文件：每行一个字符
    return [line.decode("utf-8").strip("\n").strip("\r\n") for line in Path(dict_path).read_bytes().splitlines()]


# ------------------------------------------------------------------
# 文本检测器（det）
# ------------------------------------------------------------------
class TextDetectorONNX:
    """PP-OCRv6 det 的 ONNX 推理封装。

    预处理: DetResize (limit_side_len=960, limit_type='max') + Normalize (ImageNet) + ToCHW
    后处理: DBPostProcess (thresh/box_thresh/unclip_ratio) + filter
    """

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        limit_side_len: int = 960,
        limit_type: str = "max",
        max_side_limit: int = 4000,
        thresh: float = 0.3,
        box_thresh: float = 0.5,
        unclip_ratio: float = 1.5,
        max_candidates: int = 1000,
        use_dilation: bool = False,
        box_type: Literal["quad", "poly"] = "quad",
        intra_op_num_threads: int = 0,
        model_kind: Literal["ocr_det", "table_det", "seal_det"] = "ocr_det",
    ) -> None:
        """按检测类别选择 ONNX 会话并设置推理参数。"""
        self.session = ort_session(model_path, device, intra_op_num_threads, model_kind=model_kind)
        self.input_name = self.session.get_inputs()[0].name

        self.limit_side_len = limit_side_len
        self.limit_type = limit_type
        self.max_side_limit = max_side_limit
        self.thresh = thresh
        self.box_thresh = box_thresh
        self.unclip_ratio = unclip_ratio
        self.max_candidates = max_candidates
        self.min_size = 3
        self.score_mode = "fast"
        self.use_dilation = use_dilation
        self.box_type = box_type
        self.resize_op = DetResizeForTest(limit_side_len=limit_side_len, limit_type=limit_type, max_side_limit=max_side_limit)
        self.normalize_op = NormalizeImage(
            scale=1.0 / 255.0,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            order="hwc",
        )
        self.postprocess_op = DBPostProcess(
            thresh=thresh,
            box_thresh=box_thresh,
            max_candidates=max_candidates,
            unclip_ratio=unclip_ratio,
            use_dilation=use_dilation,
            box_type=box_type,
        )

    # ---- 预处理 ----
    def _resize_image(self, img: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[Tuple[float, float]]]:
        """复用 Torch 路径的纯 NumPy/OpenCV 缩放逻辑。"""
        if img.size == 0 or min(img.shape[:2]) == 0:
            return None, None
        resized, ratios = self.resize_op.resize_image_type0(img)
        return resized, tuple(ratios)

    def _preprocess(self, img: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """返回 (chw_float32, shape_list) 或 None。"""
        resized, ratios = self._resize_image(img)
        if resized is None:
            return None

        chw = self.normalize_op.to_chw(resized)[np.newaxis]

        src_h, src_w = img.shape[:2]
        ratio_h, ratio_w = ratios
        shape_list = np.array([[src_h, src_w, ratio_h, ratio_w]], dtype=np.float32)
        return chw, shape_list

    def _postprocess(self, pred: np.ndarray, shape_list: np.ndarray) -> np.ndarray | list[np.ndarray]:
        """复用 DB 后处理，印章多边形只裁剪坐标，不转成四边形。"""
        boxes = self.postprocess_op({"maps": pred}, shape_list[np.newaxis, :])[0]["points"]
        src_h, src_w = int(shape_list[0]), int(shape_list[1])
        if self.box_type == "poly":
            return [np.clip(np.asarray(box), 0, [src_w - 1, src_h - 1]).astype(np.int32) for box in boxes]
        return self._filter_det_res(boxes, (src_h, src_w))

    @staticmethod
    def _order_points_clockwise(pts: np.ndarray) -> np.ndarray:
        x_sorted = pts[np.argsort(pts[:, 0]), :]
        left_most = x_sorted[:2, :]
        right_most = x_sorted[2:, :]
        left_most = left_most[np.argsort(left_most[:, 1]), :]
        (tl, bl) = left_most
        right_most = right_most[np.argsort(right_most[:, 1]), :]
        (tr, br) = right_most
        return np.array([tl, tr, br, bl], dtype="float32")

    def _filter_det_res(self, dt_boxes: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
        img_height, img_width = image_shape
        dt_boxes_new: List[np.ndarray] = []
        for box in dt_boxes:
            box = self._order_points_clockwise(box)
            box = np.clip(box, 0, [img_width - 1, img_height - 1]).astype(np.int16)
            rect_width = int(np.linalg.norm(box[0] - box[1]))
            rect_height = int(np.linalg.norm(box[0] - box[3]))
            if rect_width <= 3 or rect_height <= 3:
                continue
            dt_boxes_new.append(box)
        if not dt_boxes_new:
            return np.zeros((0, 4, 2), dtype=np.float32)
        # OpenCV 透视裁剪要求 float32 点集；与 Torch 检测器的输出契约一致。
        return np.asarray(dt_boxes_new, dtype=np.float32)

    # ---- 推理 ----
    def __call__(self, img: np.ndarray) -> tuple[DetectionBoxes | None, float]:
        """单图复用同尺寸合批路径，保持四边形及印章多边形的返回类型。"""
        return self.batch_predict([img], max_batch_size=1)[0]

    def _run_det_batch(
        self, items: list[tuple[int, np.ndarray, np.ndarray, float]], recovered_boxes: dict[int, np.ndarray | None] | None
    ) -> list[tuple[int, DetectionBoxes, float]]:
        """执行同尺寸检测批次；共享推理耗时均摊到各图，后处理使用各自原图信息。"""
        pixels = np.concatenate([item[1] for item in items], axis=0)
        started = time.perf_counter()
        predictions = self.session.run(None, {self.input_name: pixels})[0]
        elapsed = (time.perf_counter() - started) / len(items)
        if predictions.ndim != 4 or predictions.shape[0] != len(items):
            raise ValueError("OCR detector output batch does not match input batch")
        results = []
        for position, (index, _, shape_list, preprocess_seconds) in enumerate(items):
            started = time.perf_counter()
            boxes = self._postprocess(predictions[position : position + 1], shape_list[0])
            if recovered_boxes is not None and index in recovered_boxes and len(boxes) == 0:
                shape = (int(shape_list[0, 0]), int(shape_list[0, 1]))
                recovered = self.postprocess_op.rescore_empty(predictions[position, 0], shape)
                if recovered is not None:
                    recovered_boxes[index] = self._filter_det_res(recovered, shape)
            results.append((index, boxes, preprocess_seconds + elapsed + time.perf_counter() - started))
        return results

    def batch_predict(
        self,
        img_list: List[np.ndarray],
        max_batch_size: int = 8,
        tqdm_enable: bool = False,
        tqdm_desc: str = "OCR-det Predict",
        tqdm_progress_bar: Optional[Any] = None,
        *,
        recovered_boxes: dict[int, np.ndarray | None] | None = None,
    ) -> list[tuple[DetectionBoxes | None, float]]:
        """按尺寸分桶并恢复输入顺序，仅为 recovered_boxes 指定的原图索引单独回填补检框。"""
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        if not img_list:
            return []

        pbar = tqdm_progress_bar
        should_close = False
        if pbar is None:
            pbar = tqdm(total=len(img_list), desc=tqdm_desc, disable=not tqdm_enable)
            should_close = True

        results: list[tuple[DetectionBoxes | None, float]] = [(None, 0.0)] * len(img_list)

        def prepare(indices: list[int]) -> list[tuple[int, np.ndarray, np.ndarray, float]]:
            """准备同尺寸输入，空图保留默认结果，实际会话始终在调用线程执行。"""
            items = []
            for index in indices:
                started = time.perf_counter()
                data = self._preprocess(img_list[index])
                if data is not None:
                    items.append((index, *data, time.perf_counter() - started))
            return items

        try:
            groups = detection_batches(img_list, max_batch_size, self.resize_op.output_size, flush_full=True)
            gpu = isinstance(self.session, (DirectMLSession, WebGPUSession))
            with closing(prepare_batches(groups, prepare, prefetch=gpu)) as prepared:
                for indices, items in zip(groups, prepared, strict=True):
                    if items:
                        for index, boxes, elapsed in self._run_det_batch(items, recovered_boxes):
                            results[index] = (boxes, elapsed)
                    pbar.update(len(indices))
        finally:
            if should_close:
                pbar.close()
        return results


# ------------------------------------------------------------------
# 文本识别器（rec）
# ------------------------------------------------------------------
class TextRecognizerONNX:
    """PP-OCRv6 rec 的 ONNX 推理封装。

    预处理: RecResizeImg (动态宽度, imgH=48) + Normalize (/127.5 - 1) + padding
    后处理: CTC 解码，并恢复被误识为 i/I 的土耳其语 ı/İ
    """

    # 字符表不含 ı/İ 时保持为空，不请求附加输出。
    turkish_i_ids: tuple[int, ...] = ()

    def __init__(
        self,
        model_path: str,
        dict_path: str,
        device: Optional[str] = None,
        rec_image_shape: Tuple[int, int, int] = (3, 48, 320),
        rec_batch_num: int = 6,
        drop_score: float = 0.5,
        intra_op_num_threads: int = 0,
    ) -> None:
        """CPU、DML、WebGPU 共享精简 CTC 输出图，保持原始权重不变。"""
        # 字符表: ["blank"] + dict_chars + [" "]
        # dict_path 可以是 txt 文件（每行一个字符）或 inference.yml（含 character_dict 列表）
        chars = _load_character_dict(dict_path)
        self.character = ["blank"] + chars + [" "]
        self.turkish_i_ids = turkish_i_class_ids(self.character)
        compact = prepare_rec_model(model_path, class_ids=self.turkish_i_ids)
        self.session = ort_session(compact.path, device, intra_op_num_threads, model_kind="ocr_rec")
        self.input_name = self.session.get_inputs()[0].name

        self.img_c, self.img_h, self.img_w = rec_image_shape
        self.rec_batch_num = rec_batch_num
        self.drop_score = drop_score

        if compact.num_classes != len(self.character):
            raise ValueError(f"OCR CTC output has {compact.num_classes} classes but dictionary requires {len(self.character)}")

    def _decode(self, idx: np.ndarray, prob: np.ndarray) -> Tuple[str, float]:
        """解码已在 ONNX 图内归约的 ID/置信度，保留 CTC 和空行语义。"""
        # collapse consecutive duplicates
        selection = np.ones(len(idx), dtype=bool)
        selection[1:] = idx[1:] != idx[:-1]
        # remove blank (index 0)
        selection &= idx != 0
        chars = [self.character[i] for i in idx[selection]]
        text = "".join(chars)
        conf = float(prob[selection].mean()) if selection.any() else 1.0
        return text, conf

    def __call__(
        self,
        img_list: List[np.ndarray],
        tqdm_enable: bool = False,
        tqdm_desc: str = "OCR-rec Predict",
        tqdm_progress_bar: Optional[Any] = None,
        *,
        split_wide_batches: bool = False,
    ) -> Tuple[List[Tuple[str, float]], float]:
        if not img_list:
            return [], 0.0

        t0 = time.perf_counter()
        img_num = len(img_list)

        # 按宽高比排序（加速 batch 内 padding 效率）
        width_list = [img.shape[1] / float(img.shape[0]) for img in img_list]
        batches = recognition_batches(
            width_list,
            self.rec_batch_num,
            split_wide_batches=split_wide_batches,
            image_shape=(self.img_c, self.img_h, self.img_w),
        )

        rec_res: List[Tuple[str, float]] = [("", 0.0)] * img_num

        pbar = tqdm_progress_bar
        should_close = False
        if pbar is None:
            pbar = tqdm(total=img_num, desc=tqdm_desc, disable=not tqdm_enable)
            should_close = True

        names = [REC_IDS_OUTPUT, REC_SCORES_OUTPUT]
        if self.turkish_i_ids:
            names.append(REC_CLASS_PROBS_OUTPUT)

        def prepare_batch(rows: np.ndarray) -> dict[str, np.ndarray]:
            """按当前批最宽的行准备输入，保留原有排序和缩放规则。"""
            ratio = width_list[rows[-1]]
            pixels = resize_text_recognition_batch(
                [img_list[i] for i in rows], ratio, (self.img_c, self.img_h, self.img_w)
            )
            return {self.input_name: pixels}

        def decode_batch(outputs: list[np.ndarray], size: int) -> list[tuple[str, float]]:
            """校验紧凑输出后按批内顺序解码。"""
            ids, scores = validate_rec_outputs(outputs[:2], batch_size=size, num_classes=len(self.character))
            if self.turkish_i_ids:
                class_probs = validate_rec_class_probs(outputs[2], ids=ids, num_selected=len(self.turkish_i_ids))
                ids = [restore_turkish_i(idx, prob, self.turkish_i_ids) for idx, prob in zip(ids, class_probs, strict=True)]
            return [self._decode(idx, prob) for idx, prob in zip(ids, scores, strict=True)]

        def recognize_batch(rows: np.ndarray) -> list[tuple[str, float]]:
            """CPU 线程各自准备和解码一批，只共享同一个推理会话。"""
            return decode_batch(self.session.run(names, prepare_batch(rows)), len(rows))

        def collect(rows: np.ndarray, results: list[tuple[str, float]]) -> None:
            """只在调用线程回填原始行序并更新进度。"""
            for idx, result in zip(rows, results, strict=True):
                rec_res[idx] = result
            pbar.update(len(rows))

        worker = None
        try:
            # 以实际会话为准，GPU 初始化回退到 CPU 时也使用双线程。单批不建线程池。
            gpu = isinstance(self.session, (DirectMLSession, WebGPUSession))
            if len(batches) > 1 and (gpu or self.session.get_providers() == ["CPUExecutionProvider"]):
                worker = ThreadPoolExecutor(max_workers=1 if gpu else 2, thread_name_prefix="ocr-rec")

            # 每次至多提交四批，限制在途任务和临时张量数量。
            for start in range(0, len(batches), 4):
                window = batches[start : start + 4]
                if worker is None:
                    for rows in window:
                        collect(rows, recognize_batch(rows))
                elif gpu:
                    # DML 和 WebGPU 仅让推理与主线程的预处理重叠，保留原有会话锁。
                    pending = []
                    try:
                        for rows in window:
                            pending.append((rows, worker.submit(self.session.run, names, prepare_batch(rows))))
                    finally:
                        # 后批预处理失败时也先读取已提交的批次，按原顺序报告首个错误。
                        for rows, future in pending:
                            collect(rows, decode_batch(future.result(), len(rows)))
                else:
                    for rows, results in zip(window, worker.map(recognize_batch, window), strict=True):
                        collect(rows, results)
        finally:
            if worker is not None:
                worker.shutdown(wait=True, cancel_futures=True)
            if should_close:
                pbar.close()

        return rec_res, time.perf_counter() - t0


# ------------------------------------------------------------------
# 组合类：PPOCRv6ONNX
# ------------------------------------------------------------------
class PPOCRv6ONNX:
    """PP-OCRv6 的 ONNX 推理封装。

    与 ``PytorchPaddleOCR`` 的 ``ocr()`` 接口兼容。
    普通文字和印章分别使用显式检测配置，识别器与字符表共用。
    """

    table_ocr_lock: AbstractContextManager = nullcontext()

    def __init__(
        self,
        det_model_path: str,
        rec_model_path: str,
        dict_path: str = str(PPOCRV6_DICT_PATH),
        device: Optional[str] = None,
        det_db_box_thresh: float = 0.5,
        det_db_unclip_ratio: float = 1.5,
        enable_merge_det_boxes: bool = True,
        drop_score: float = 0.5,
        rec_batch_num: int = 6,
        intra_op_num_threads: int = 0,
        lang: Literal["ch", "seal"] = "ch",
        table_ocr: bool = False,
    ) -> None:
        """按正文、表格或印章用途路由检测器，识别器共用相同的设备选择。"""
        if lang not in {"ch", "seal"}:
            raise ValueError(f"Unsupported ONNX OCR mode: {lang}")
        self.lang = lang
        self.is_seal = lang == "seal"
        self.device = "cpu"
        self.text_detector = TextDetectorONNX(
            model_path=det_model_path,
            device=device,
            limit_side_len=736 if self.is_seal else 960,
            limit_type="min" if self.is_seal else "max",
            thresh=0.2 if self.is_seal else 0.3,
            box_thresh=0.6 if self.is_seal else det_db_box_thresh,
            unclip_ratio=0.5 if self.is_seal else det_db_unclip_ratio,
            box_type="poly" if self.is_seal else "quad",
            model_kind="seal_det" if self.is_seal else ("table_det" if table_ocr else "ocr_det"),
            use_dilation=False,
            intra_op_num_threads=intra_op_num_threads,
        )
        self.text_recognizer = TextRecognizerONNX(
            model_path=rec_model_path,
            dict_path=dict_path,
            device=device,
            rec_batch_num=rec_batch_num,
            drop_score=drop_score,
            intra_op_num_threads=intra_op_num_threads,
        )
        self.drop_score = 0.0 if self.is_seal else drop_score
        self.enable_merge_det_boxes = enable_merge_det_boxes and not self.is_seal
        self._seal_sort_boxes = SortPolyBoxes()
        self._seal_crop_by_polys = CropByPolys(det_box_type="poly")

        logger.debug(
            "PPOCRv6ONNX loaded: det={}, rec={}",
            Path(det_model_path).name,
            Path(rec_model_path).name,
        )

    def ocr(
        self,
        img: Union[np.ndarray, List[np.ndarray], str, bytes],
        det: bool = True,
        rec: bool = True,
        mfd_res: Optional[List[dict]] = None,
        tqdm_enable: bool = False,
        tqdm_desc: str = "OCR-rec Predict",
        tqdm_progress_bar: Optional[Any] = None,
        *,
        det_boxes: np.ndarray | None = None,
        split_wide_batches: bool = False,
    ) -> List[Optional[List]]:
        """保持统一 OCR 调用协议，并按模式执行检测、裁剪和识别。"""
        assert isinstance(img, (np.ndarray, list, str, bytes))
        if isinstance(img, list) and det:
            logger.error("When input a list of images, det must be false")
            return [None]

        img = check_img(img)
        imgs = [img]

        with self.table_ocr_lock, warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)

            if det and rec:
                # 完整 OCR：det + crop + rec
                ocr_res: List[Optional[List]] = []
                for img in imgs:
                    img = preprocess_image(img)
                    dt_boxes, rec_res = self._det_rec(img, mfd_res, det_boxes=det_boxes)
                    if (dt_boxes is None or len(dt_boxes) == 0) and not rec_res:
                        ocr_res.append(None)
                        continue
                    tmp_res = [[box.tolist(), res] for box, res in zip(dt_boxes, rec_res)]
                    ocr_res.append(tmp_res)
                return ocr_res

            elif det and not rec:
                # 仅检测
                ocr_res: List[Optional[List]] = []
                for img in imgs:
                    img = preprocess_image(img)
                    dt_boxes, _elapse = self.text_detector(img)
                    if dt_boxes is None:
                        ocr_res.append(None)
                        continue
                    dt_boxes = self._seal_sort_boxes(dt_boxes) if self.is_seal else sorted_boxes(dt_boxes)
                    if self.enable_merge_det_boxes:
                        dt_boxes = merge_det_boxes(dt_boxes)
                    if mfd_res and not self.is_seal:
                        dt_boxes = update_det_boxes(dt_boxes, mfd_res)
                    tmp_res = [box.tolist() for box in dt_boxes]
                    ocr_res.append(tmp_res)
                return ocr_res

            elif not det and rec:
                # 仅识别
                ocr_res: List[Optional[List]] = []
                for img in imgs:
                    if not isinstance(img, list):
                        img = preprocess_image(img)
                        img = [img]
                    rec_res, _elapse = self.text_recognizer(
                        img,
                        tqdm_enable=tqdm_enable,
                        tqdm_desc=tqdm_desc,
                        tqdm_progress_bar=tqdm_progress_bar,
                        split_wide_batches=split_wide_batches,
                    )
                    ocr_res.append(rec_res)
                return ocr_res

            return [None]

    def _det_rec(
        self,
        img: np.ndarray,
        mfd_res: Optional[List[dict]] = None,
        *,
        det_boxes: np.ndarray | None = None,
    ) -> tuple[DetectionBoxes, list[tuple[str, float]]]:
        """复用同一裁图的检测框时仍统一执行排序、裁剪、识别与置信度过滤。"""
        ori_im = img
        dt_boxes = det_boxes
        if dt_boxes is None:
            dt_boxes, _elapse = self.text_detector(img)
        if dt_boxes is None or len(dt_boxes) == 0:
            return np.array([]), []

        if self.is_seal:
            dt_boxes = self._seal_sort_boxes(dt_boxes)
            img_crop_list = self._seal_crop_by_polys(ori_im, dt_boxes)
            dt_boxes, img_crop_list = filter_valid_seal_crops(dt_boxes, img_crop_list)
        else:
            dt_boxes = sorted_boxes(dt_boxes)
            if self.enable_merge_det_boxes:
                dt_boxes = merge_det_boxes(dt_boxes)
            if mfd_res:
                dt_boxes = update_det_boxes(dt_boxes, mfd_res)
            img_crop_list = []
            crop_boxes = []
            for box in dt_boxes:
                crop = get_rotate_crop_image_for_text_rec(ori_im, copy.deepcopy(box))
                if crop is not None:
                    img_crop_list.append(crop)
                    crop_boxes.append(box)
            dt_boxes = crop_boxes

        if not img_crop_list:
            return np.array([]), []

        rec_res, _elapse = self.text_recognizer(img_crop_list)

        filter_boxes, filter_rec_res = [], []
        for box, rec_result in zip(dt_boxes, rec_res):
            _text, score = rec_result
            if score >= self.drop_score:
                filter_boxes.append(box)
                filter_rec_res.append(rec_result)

        if not filter_boxes:
            return np.array([]), []
        return filter_boxes, filter_rec_res

    def __call__(
        self,
        img: np.ndarray,
        mfd_res: Optional[List[dict]] = None,
    ) -> tuple[DetectionBoxes | None, list[tuple[str, float]] | None]:
        """便捷调用，等价于 ocr(img, det=True, rec=True)。"""
        if img is None:
            return None, None
        boxes, rec_res = self._det_rec(img, mfd_res)
        if len(boxes) == 0:
            return None, None
        return boxes, rec_res


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="PP-OCRv6 ONNX local inference smoke test")
    parser.add_argument("image", help="Path to an input image.")
    parser.add_argument("--det", default=None, help="Path to det inference.onnx.")
    parser.add_argument("--rec", default=None, help="Path to rec inference.onnx.")
    parser.add_argument("--dict", default=None, help="Path to character dict file.")
    parser.add_argument("--device", default="cpu", choices=["cpu"], help="ONNX Runtime CPU.")
    parser.add_argument("--output", default=None, help="Save result JSON to this path.")
    args = parser.parse_args()

    from ..registry import MINERU_4_MODELS_ONNX

    args.det = args.det or str(MINERU_4_MODELS_ONNX.ocr_det.ensure())
    args.rec = args.rec or str(MINERU_4_MODELS_ONNX.ocr_rec.ensure())
    args.dict = args.dict or str(PPOCRV6_DICT_PATH)

    model = PPOCRv6ONNX(
        det_model_path=args.det,
        rec_model_path=args.rec,
        dict_path=args.dict,
        device=args.device,
    )

    from docvortex.image import decode_image

    img = decode_image(Path(args.image).read_bytes(), color=True, apply_orientation=True)
    results = model.ocr(img)
    print(f"\ndetected {len(results[0] or [])} text lines")
    for item in results[0] or []:
        box, (text, score) = item
        print(f"  conf={score:.2f}  {text[:80]}")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nresult saved to {args.output}")
