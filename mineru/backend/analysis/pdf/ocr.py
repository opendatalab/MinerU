# Copyright (c) Opendatalab. All rights reserved.
"""OCR 检测、识别、置信度过滤与印章 OCR。"""

from __future__ import annotations


from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from docvortex.geometry import normalize_to_int_bbox
from tqdm import tqdm

from ....model.ocr.geometry import merge_det_boxes, sorted_boxes, update_det_boxes
from ....model.ocr.image import TEXT_REC_ROTATE_RATIO, mask_formula_regions_for_ocr_det, rgb_to_bgr
from ....model.ocr.results import OcrConfidence, get_adjusted_mfdetrec_res, get_ocr_result_list
from ....model.runtime.execution import basic_model_lock
from ....types import RAW_CAPTION, RAW_FOOTNOTE, BlockType
from .constants import (
    BATCH_RATIO,
    MODEL_JSON_VISUAL_BLOCK_TYPES,
    OCR_DET_BASE_BATCH_SIZE,
    PIPELINE_DET_TYPE,
    VLM_OCR_DET_TYPE,
    VLM_TXT_DET_TYPE,
)
from .images import crop_img
from .model_inputs import _bbox_to_pixel_bbox, _normalize_medium_content
from .seals import prepare_seal_ocr_image

if TYPE_CHECKING:
    from ....model.runtime.hybrid import HybridLocalModelContext
    from .block_crops import BlockCrop, BlockCrops


@dataclass
class _OcrDetCrop:
    """保存一次 OCR det 裁剪的中间数据。"""

    bgr_image: Any
    useful_list: list[Any]
    adjusted_mfdetrec_res: list[Any]
    page_ocr_res_list: list[dict[str, Any]]
    block_index: int
    is_text: bool
    vertical_clockwise: bool = False
    inverse: np.ndarray | None = None


def _build_ocr_det_type_and_mfr_enable(
    parse_mode: Literal["txt", "ocr"],
    effort: Literal["medium", "high", "xhigh"],
) -> tuple[set[str], bool]:
    """返回 OCR 检测块类型，以及是否需要执行小模型公式识别。"""
    if parse_mode not in ("txt", "ocr"):
        raise ValueError(f"Unsupported parse mode: {parse_mode}")
    if effort not in ("medium", "high", "xhigh"):
        raise ValueError(f"Unsupported analyze effort: {effort}")

    if effort == "medium":
        return PIPELINE_DET_TYPE, True
    if parse_mode == "txt":
        return VLM_TXT_DET_TYPE, False
    return VLM_OCR_DET_TYPE, False


def _set_temp_pixel_bbox(res: dict[str, Any], pixel_bbox: list[int]) -> None:
    """临时切换为像素 bbox，便于复用已有裁剪逻辑。"""
    res["_normalized_bbox"] = list(res["bbox"])
    res["bbox"] = pixel_bbox


def _restore_normalized_bbox(res: dict[str, Any]) -> None:
    """恢复归一化 bbox，避免 OCR det 过程污染 Hybrid 输出。"""
    normalized_bbox = res.pop("_normalized_bbox", None)
    if normalized_bbox is not None:
        res["bbox"] = normalized_bbox


def _clockwise_table_annotation(block: dict[str, Any], page_blocks: list[dict[str, Any]]) -> bool:
    """仅当竖长标注紧邻唯一的 270° 表格且位于对应侧时，改用顺时针回正。"""
    if block["type"] not in {RAW_CAPTION, RAW_FOOTNOTE}:
        return False
    x0, y0, x1, y1 = block["bbox"]
    width = x1 - x0
    owner = None
    for visual in page_blocks:
        if visual["type"] not in MODEL_JSON_VISUAL_BLOCK_TYPES or visual.get("bbox") is None:
            continue
        left, top, right, bottom = visual["bbox"]
        if min(y1, bottom) - max(y0, top) < (y1 - y0) / 2:
            continue
        # 以标注宽度限制横向间隔，允许边框略有重叠；两侧都有候选时保留默认方向。
        gap = max(left - x1, x0 - right)
        if -width / 2 <= gap <= width:
            if owner is not None:
                return False
            owner = visual
    if owner is None or owner["type"] != BlockType.TABLE or owner.get("angle") != 270:
        return False
    # 顺时针回正前，表题在表左，表注在表右。90° 表格沿用默认的逆时针回正。
    center_x = (x0 + x1) / 2
    return center_x <= owner["bbox"][0] if block["type"] == RAW_CAPTION else center_x >= owner["bbox"][2]


def _rectify_ocr_crop(
    image: np.ndarray, masks: list[dict[str, Any]], plan: BlockCrop, padding: int
) -> tuple[np.ndarray, list[dict[str, Any]], np.ndarray]:
    """平移补白坐标，遮罩和检测框随局部裁片同步变换，返回带补白的逆变换。"""
    from .rectify import transform_points_projective

    forward = plan.matrix.copy()
    forward[:, 2] -= forward[:, :2] @ (padding, padding)
    forward[:2] += padding * forward[2]
    # 页图拉平先遮罩再采样。原图回取和从原图直接拉平的识别图在自己的坐标系重新遮罩。
    if plan.source is None:
        masked = mask_formula_regions_for_ocr_det(image, masks)
        patch = plan.render(masked[padding:-padding, padding:-padding])
    else:
        patch = rgb_to_bgr(plan.source)
    result = np.pad(patch, ((padding, padding), (padding, padding), (0, 0)), constant_values=255)
    adjusted = []
    for mask in masks:
        bounds = normalize_to_int_bbox(mask["bbox"], image_size=image.shape[:2])
        if bounds is None:
            continue
        x, y, r, d = bounds
        points, valid = transform_points_projective(np.array([[x, y], [r, y], [r, d], [x, d]]), forward)
        if valid.all() and (box := normalize_to_int_bbox(points, image_size=result.shape[:2])):
            adjusted.append({"bbox": list(box)})
    if plan.source is not None:
        result = mask_formula_regions_for_ocr_det(result, adjusted)
    return result, adjusted, np.linalg.inv(forward)


def _collect_ocr_det_crops(
    np_images: list[Any],
    model_list: list[list[dict[str, Any]]],
    mfd_res: list[Any],
    ocr_det_type: set[str],
    *,
    need_rec_img: bool,
    block_crops: list[BlockCrops] | None = None,
) -> tuple[list[list[dict[str, Any]]], list[_OcrDetCrop]]:
    """收集 OCR det 需要处理的裁剪图，并为每页预建 sidecar 结果列表。"""
    ocr_res_list: list[list[dict[str, Any]]] = []
    crops: list[_OcrDetCrop] = []

    for i, (np_image, page_mfd_res, page_results) in enumerate(zip(np_images, mfd_res, model_list)):
        page_ocr_res_list: list[dict[str, Any]] = []
        ocr_res_list.append(page_ocr_res_list)
        img_height, img_width = np_image.shape[:2]
        for block_index, res in enumerate(page_results):
            if res["type"] not in ocr_det_type:
                continue
            x0 = max(0, int(res["bbox"][0] * img_width))
            y0 = max(0, int(res["bbox"][1] * img_height))
            x1 = min(img_width, int(res["bbox"][2] * img_width))
            y1 = min(img_height, int(res["bbox"][3] * img_height))
            if x1 <= x0 or y1 <= y0:
                continue
            if (
                isinstance(np_image, np.ndarray)
                and np_image.dtype == np.uint8
                and np_image.ndim == 3
                and np_image.shape[2] == 3
            ):
                # 一步分配带白边的 BGR 裁片，避免 crop_img 与 rgb_to_bgr 两次整图拷贝。
                paste_x, paste_y = 50, 50
                crop_w = x1 - x0
                crop_h = y1 - y0
                new_w = crop_w + paste_x * 2
                new_h = crop_h + paste_y * 2
                bgr_image = np.full((new_h, new_w, 3), 255, dtype=np_image.dtype)
                bgr_image[paste_y : paste_y + crop_h, paste_x : paste_x + crop_w] = np_image[y0:y1, x0:x1, 2::-1]
                useful_list = [paste_x, paste_y, x0, y0, x1, y1, new_w, new_h]
            else:
                _set_temp_pixel_bbox(res, [x0, y0, x1, y1])
                try:
                    new_image, useful_list = crop_img(res, np_image, crop_paste_x=50, crop_paste_y=50)
                finally:
                    _restore_normalized_bbox(res)
                bgr_image = rgb_to_bgr(new_image)  # type: ignore
            adjusted_mfdetrec_res = get_adjusted_mfdetrec_res(page_mfd_res, useful_list)
            plan = block_crops[i].get((x0, y0, x1, y1)) if block_crops else None
            inverse = None
            if plan is not None:
                bgr_image, adjusted_mfdetrec_res, inverse = _rectify_ocr_crop(
                    bgr_image, adjusted_mfdetrec_res, plan, useful_list[0]
                )
            else:
                bgr_image = mask_formula_regions_for_ocr_det(bgr_image, adjusted_mfdetrec_res, in_place=True)
            crops.append(
                _OcrDetCrop(
                    bgr_image=bgr_image,
                    useful_list=useful_list,
                    adjusted_mfdetrec_res=adjusted_mfdetrec_res,
                    page_ocr_res_list=page_ocr_res_list,
                    block_index=block_index,
                    is_text=res["type"] == BlockType.TEXT,
                    inverse=inverse,
                    vertical_clockwise=(
                        need_rec_img
                        and y1 - y0 >= TEXT_REC_ROTATE_RATIO * (x1 - x0)
                        and _clockwise_table_annotation(res, page_results)
                    ),
                )
            )

    return ocr_res_list, crops


def _normalize_batch_ocr_det_boxes(dt_boxes: Any, adjusted_mfdetrec_res: list[Any]) -> list[Any]:
    """对 batch OCR det 的检测框排序、合并，并按公式位置修正。"""
    if dt_boxes is None or len(dt_boxes) == 0:
        return []

    dt_boxes_sorted = sorted_boxes(dt_boxes)
    dt_boxes_merged = merge_det_boxes(dt_boxes_sorted) if dt_boxes_sorted else []
    if dt_boxes_merged and adjusted_mfdetrec_res:
        return update_det_boxes(dt_boxes_merged, adjusted_mfdetrec_res)
    return dt_boxes_merged


def _append_ocr_det_result(
    crop: _OcrDetCrop,
    ocr_res: Any,
    need_rec_img: bool,
    *,
    recovered: bool = False,
) -> None:
    """将 OCR det 原始框转换为 Hybrid ocr_text sidecar 并写回对应页。"""
    if not ocr_res:
        return
    mapped = None
    if crop.inverse is not None:
        from .rectify import transform_points_projective

        points, valid = transform_points_projective(np.asarray(ocr_res), crop.inverse)
        keep = valid.all(axis=1)
        mapped = points[keep]
        px, py, x, y, r, d, *_ = crop.useful_list
        np.clip(mapped, (px, py), (px + r - x, py + d - y), out=mapped)
        ocr_res = [box for box, ok in zip(ocr_res, keep, strict=True) if ok]
    ocr_result_list = get_ocr_result_list(
        ocr_res,
        crop.useful_list,
        need_rec_img,
        crop.bgr_image,
        vertical_clockwise=crop.vertical_clockwise,
        mapped_boxes=mapped,
    )
    for item in ocr_result_list:
        item["_block_index"] = crop.block_index
        if recovered and need_rec_img:
            item["_recovered"] = True
    crop.page_ocr_res_list.extend(ocr_result_list)


def _deduplicate_ocr_lines(page: list[dict[str, Any]]) -> None:
    """按面积、高度和原序择优，仅用保留行的原框抑制其他版面块的重复检测。"""
    sources = [item.pop("_block_index") for item in page]
    if len(set(sources)) < 2:
        return

    candidates = []
    for i, item in enumerate(page):
        bbox = item.get("bbox")
        if bbox is None:
            points = np.asarray(item["poly"]).reshape(-1, 2)
            bbox = (*points.min(axis=0), *points.max(axis=0))
        x, y, r, b = bbox
        w, h = r - x, b - y
        if w > 0 and h > 0:
            candidates.append((w * h, h, i, x, y, r, b))

    # 桶高取本页最大行高，相交行的上沿至多相隔一个桶。
    bucket_height = max((row[1] for row in candidates), default=1)
    kept = {}
    dropped = set()
    for row in sorted(candidates, key=lambda row: (-row[0], -row[1], row[2])):
        area, h, i, x, y, r, b = row
        bucket = int(y // bucket_height)
        for neighbor in range(bucket - 1, bucket + 2):
            for _, other_h, j, left, top, right, bottom in kept.get(neighbor, ()):
                if sources[i] == sources[j]:
                    continue
                ih = min(b, bottom) - max(y, top)
                iw = min(r, right) - max(x, left)
                # 已保留框面积更大，但仍须覆盖当前行的宽度，避免多行框截掉行尾。
                w, other_w = r - x, right - left
                if (
                    ih >= 0.75 * min(h, other_h)
                    and ih >= 0.65 * max(h, other_h)
                    and iw >= 0.90 * w
                    and iw >= 0.75 * max(w, other_w)
                    and iw * ih >= 0.85 * area
                ):
                    dropped.add(i)
                    break
            if i in dropped:
                break
        else:
            kept.setdefault(bucket, []).append(row)
    if dropped:
        page[:] = [item for i, item in enumerate(page) if i not in dropped]


def _ocr_det(
    local_model_context: HybridLocalModelContext,
    np_images: list[np.ndarray],
    model_list: list[list[dict[str, Any]]],
    mfd_res: list[Any],
    need_rec_img: bool,
    ocr_det_type: set[str],
    *,
    rescore_empty: bool = False,
    block_crops: list[BlockCrops] | None = None,
) -> list[list[dict[str, Any]]]:
    """执行 Hybrid OCR det sidecar 生成，按运行时配置选择单图或 batch 模式。"""
    ocr_res_list, crops = _collect_ocr_det_crops(
        np_images, model_list, mfd_res, ocr_det_type, need_rec_img=need_rec_img, block_crops=block_crops
    )

    if crops:
        batch_images = [crop.bgr_image for crop in crops]
        det_batch_size = min(len(batch_images), BATCH_RATIO * OCR_DET_BASE_BATCH_SIZE)
        # 只补检未遮罩的正文，公式残片和行内图片复核不参与。
        recovered_boxes: dict[int, np.ndarray | None] = {}
        if rescore_empty:
            recovered_boxes = {i: None for i, crop in enumerate(crops) if crop.is_text and not crop.adjusted_mfdetrec_res}
        # 正文和行内图片遮罩复核共用检测与识别模型，只在实际推理期间互斥。
        detector = local_model_context.ocr_model.text_detector
        det_lock = (
            nullcontext()
            if getattr(type(detector), "_manages_basic_lock", False) is True
            else basic_model_lock("det")
        )
        with det_lock:
            batch_results = detector.batch_predict(
                batch_images,
                det_batch_size,
                tqdm_enable=True,
                tqdm_desc="OCR-det",
                recovered_boxes=recovered_boxes or None,
            )

        for i, (crop, (dt_boxes, _)) in enumerate(zip(crops, batch_results)):
            recovered = recovered_boxes.get(i)
            if recovered is not None:
                dt_boxes = recovered
            dt_boxes_final = _normalize_batch_ocr_det_boxes(dt_boxes, crop.adjusted_mfdetrec_res)
            if dt_boxes_final:
                ocr_res = [box.tolist() if hasattr(box, "tolist") else box for box in dt_boxes_final]
                _append_ocr_det_result(crop, ocr_res, need_rec_img, recovered=recovered is not None)
    for page in ocr_res_list:
        _deduplicate_ocr_lines(page)
    return ocr_res_list


def _should_remove_low_confidence_ocr_text(ocr_text: str, ocr_score: float, ocr_res: dict[str, Any]) -> bool:
    """判断 OCR rec 结果是否应因低置信或竖排噪声被丢弃。"""
    if ocr_score < OcrConfidence.min_confidence:
        return True

    layout_res_bbox = ocr_res.get("bbox")
    if layout_res_bbox is None and ocr_res.get("poly") is not None:
        layout_res_bbox = [
            ocr_res["poly"][0],
            ocr_res["poly"][1],
            ocr_res["poly"][4],
            ocr_res["poly"][5],
        ]
    if layout_res_bbox is None:
        return True

    layout_res_width = layout_res_bbox[2] - layout_res_bbox[0]
    layout_res_height = layout_res_bbox[3] - layout_res_bbox[1]
    return (
        ocr_text
        in [
            "（204号",
            "（20",
            "（2",
            "（2号",
            "（20号",
            "号",
            "（204",
            "(cid:)",
            "(ci:)",
            "(cd:1)",
            "cd:)",
            "c)",
            "(cd:)",
            "c",
            "id:)",
            ":)",
            "√:)",
            "√i:)",
            "−i:)",
            "−:",
            "i:)",
        ]
        and ocr_score < 0.8
        and layout_res_width < layout_res_height
    )


def _apply_ocr_rec_results(
    local_model_context: HybridLocalModelContext,
    ocr_res_list: list[list[dict[str, Any]]],
) -> None:
    """把补检行单独组批，避免改变主批次的宽度、补白和识别结果。"""
    primary, recovered = [], []
    for page in ocr_res_list:
        for item in page:
            if "np_img" in item:
                batch = recovered if item.pop("_recovered", False) else primary
                batch.append((page, item, item.pop("np_img")))
    for batch in (primary, recovered):
        if batch:
            _recognize_ocr_batch(local_model_context, batch)


def _recognize_ocr_batch(
    local_model_context: HybridLocalModelContext,
    batch: list[tuple[list[dict[str, Any]], dict[str, Any], np.ndarray]],
) -> None:
    """按批回填 OCR 结果，主批与补检批共用数量校验和低置信度过滤。"""
    with basic_model_lock("rec"):
        ocr_result_list = local_model_context.ocr_model.ocr(
            [image for _, _, image in batch],
            det=False,
            tqdm_enable=True,
            split_wide_batches=True,
        )[0]

    if len(ocr_result_list) != len(batch):
        raise ValueError(
            f"Hybrid OCR rec result count mismatch: ocr_result_list={len(ocr_result_list)}, need_ocr_list={len(batch)}"
        )

    items_to_remove = []
    for index, (page_ocr_res_list, need_ocr_res, _) in enumerate(batch):
        ocr_text, ocr_score = ocr_result_list[index]
        need_ocr_res["text"] = ocr_text
        need_ocr_res["score"] = float(f"{ocr_score:.3f}")
        if _should_remove_low_confidence_ocr_text(ocr_text, ocr_score, need_ocr_res):
            items_to_remove.append((page_ocr_res_list, need_ocr_res))

    for page_ocr_res_list, need_ocr_res in items_to_remove:
        if need_ocr_res in page_ocr_res_list:
            page_ocr_res_list.remove(need_ocr_res)


def _apply_seal_ocr(
    local_model_context: HybridLocalModelContext,
    model_list: list[list[dict[str, Any]]],
    np_images: list[np.ndarray],
) -> None:
    """对本地版面的独立印章逐张执行专用 OCR，并将多段文本按行写回 content。"""
    if len(model_list) != len(np_images):
        raise ValueError(f"Hybrid seal OCR page count mismatch: model_list={len(model_list)}, images={len(np_images)}")

    seal_tasks: list[tuple[dict[str, Any], np.ndarray]] = []
    for page_model_list, np_img in zip(model_list, np_images):
        seals = [b for b in page_model_list if b.get("type") == BlockType.IMAGE and b.get("sub_type") == "seal"]
        if not seals:
            continue
        image_h, image_w = np_img.shape[:2]
        table_boxes = [
            box
            for block in page_model_list
            if block.get("type") == BlockType.TABLE
            and (box := _bbox_to_pixel_bbox(block.get("bbox"), (image_w, image_h))) is not None
        ]
        for block_item in seals:
            box = _bbox_to_pixel_bbox(block_item.get("bbox"), (image_w, image_h))
            if box is None:
                continue
            seal_bbox = normalize_to_int_bbox(box, image_size=(image_h, image_w))
            if seal_bbox is None:
                continue

            x0, y0, x1, y1 = seal_bbox
            seal_crop_rgb = np_img[y0:y1, x0:x1]
            if seal_crop_rgb.size == 0:
                continue

            seal_crop_bgr = prepare_seal_ocr_image(rgb_to_bgr(seal_crop_rgb), box, table_boxes)
            seal_tasks.append((block_item, seal_crop_bgr))

    if not seal_tasks:
        return

    with basic_model_lock("seal"):
        seal_model = local_model_context.seal_model
        for block_item, seal_crop_bgr in tqdm(
            seal_tasks,
            total=len(seal_tasks),
            desc="OCR-seal",
        ):
            seal_ocr_results = seal_model.ocr(seal_crop_bgr)
            seal_ocr_result = seal_ocr_results[0] if seal_ocr_results else []

            seal_texts = []
            for seal_item in seal_ocr_result or []:
                if not isinstance(seal_item, (list, tuple)) or len(seal_item) != 2:
                    continue
                rec_result = seal_item[1]
                if not isinstance(rec_result, (list, tuple)) or not rec_result:
                    continue
                seal_text = _normalize_medium_content(rec_result[0])
                if seal_text:
                    seal_texts.append(seal_text)

            seal_content = "\n".join(seal_texts)
            if seal_content:
                block_item["content"] = seal_content
