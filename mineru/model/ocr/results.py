# Copyright (c) Opendatalab. All rights reserved.
"""OCR 原始输出到 Analyze 检测结果的坐标回投。"""

from __future__ import annotations

from typing import Any

import numpy as np
from docvortex.geometry import normalize_to_int_bbox

from .geometry import calculate_is_angle
from .image import get_rotate_crop_image_for_text_rec


class OcrConfidence:
    """集中保存 OCR 结果过滤阈值。"""

    min_confidence = 0.5
    min_width = 3


def get_adjusted_mfdetrec_res(
    single_page_mfdetrec_res: list[dict[str, Any]],
    useful_list: list[int],
) -> list[dict[str, Any]]:
    """把整页公式框换算为当前 OCR 裁图坐标。"""
    paste_x, paste_y, xmin, ymin, _xmax, _ymax, new_width, new_height = useful_list
    adjusted_mfdetrec_res = []
    for mf_res in single_page_mfdetrec_res:
        mf_xmin, mf_ymin, mf_xmax, mf_ymax = mf_res["bbox"]
        x0 = mf_xmin - xmin + paste_x
        y0 = mf_ymin - ymin + paste_y
        x1 = mf_xmax - xmin + paste_x
        y1 = mf_ymax - ymin + paste_y
        if any([x1 < 0, y1 < 0]) or any([x0 > new_width, y0 > new_height]):
            continue
        adjusted_mfdetrec_res.append({"bbox": [x0, y0, x1, y1]})
    return adjusted_mfdetrec_res


def get_ocr_result_list(
    ocr_res: list[Any],
    useful_list: list[int],
    ocr_enable: bool,
    bgr_image: np.ndarray,
    *,
    vertical_clockwise: bool = False,
    mapped_boxes: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """过滤 OCR 输出并将坐标回投到原始页面。"""
    paste_x, paste_y, xmin, ymin, _xmax, _ymax, _new_width, _new_height = useful_list
    ocr_result_list = []
    for index, box_ocr_res in enumerate(ocr_res):
        img_crop = None
        need_ocr_rec = False
        if len(box_ocr_res) == 2:
            p1, p2, p3, p4 = box_ocr_res[0]
            text, score = box_ocr_res[1]
            if score < OcrConfidence.min_confidence:
                continue
        else:
            p1, p2, p3, p4 = box_ocr_res
            text, score = "", 1
            need_ocr_rec = ocr_enable

        poly = [p1, p2, p3, p4]
        # 公式遮罩拆框可能产生零宽或窄残片；两类结果共用过滤条件，先过滤再裁图。
        if (p3[0] - p1[0]) < OcrConfidence.min_width:
            continue
        if need_ocr_rec:
            # 裁图只读源图且返回独立裁片，无需复制整个输入图或重复复制坐标数组。
            img_crop = get_rotate_crop_image_for_text_rec(
                bgr_image, np.array(poly, dtype=np.float32), vertical_clockwise=vertical_clockwise
            )
            if img_crop is None:
                continue
        # 识别始终使用检测时的像素；只有输出行框回到原矩形，再按既有方式换算页坐标。
        upright_mapped = True
        if mapped_boxes is not None:
            poly = mapped_boxes[index].tolist()
            p1, p2, p3, p4 = poly
            upright_mapped = p2[0] - p1[0] > abs(p2[1] - p1[1]) and p4[1] - p1[1] > abs(p4[0] - p1[0])
            if upright_mapped:
                if p3[0] - p1[0] < OcrConfidence.min_width:
                    continue
            else:
                # 直角回投后首点不再是左上角，按实际跨度过滤并恢复外接框。
                xs, ys = zip(*poly, strict=True)
                left, right = min(xs), max(xs)
                top, bottom = min(ys), max(ys)
                span_w, span_h = right - left, bottom - top
                if max(span_w, span_h) < OcrConfidence.min_width or min(span_w, span_h) < 1:
                    continue
                p1, p2, p3, p4 = [left, top], [right, top], [right, bottom], [left, bottom]
        if upright_mapped and calculate_is_angle(poly):
            x_center = sum(point[0] for point in poly) / 4
            y_center = sum(point[1] for point in poly) / 4
            new_height = ((p4[1] - p1[1]) + (p3[1] - p2[1])) / 2
            new_width = p3[0] - p1[0]
            p1 = [x_center - new_width / 2, y_center - new_height / 2]
            p2 = [x_center + new_width / 2, y_center - new_height / 2]
            p3 = [x_center + new_width / 2, y_center + new_height / 2]
            p4 = [x_center - new_width / 2, y_center + new_height / 2]

        p1 = [p1[0] - paste_x + xmin, p1[1] - paste_y + ymin]
        p2 = [p2[0] - paste_x + xmin, p2[1] - paste_y + ymin]
        p3 = [p3[0] - paste_x + xmin, p3[1] - paste_y + ymin]
        p4 = [p4[0] - paste_x + xmin, p4[1] - paste_y + ymin]
        bbox = normalize_to_int_bbox([p1, p2, p3, p4])
        if bbox is None:
            continue
        ocr_item = {
            "label": "ocr_text",
            "bbox": bbox,
            "score": 1.0 if ocr_enable else float(round(score, 2)),
            "text": text,
        }
        if need_ocr_rec:
            ocr_item["np_img"] = img_crop
        ocr_result_list.append(ocr_item)
    return ocr_result_list


__all__ = ["OcrConfidence", "get_adjusted_mfdetrec_res", "get_ocr_result_list"]
