# Copyright (c) Opendatalab. All rights reserved.
"""PP-DocLayoutV4 的图像预处理、检测后处理与可视化逻辑（与推理引擎无关）。

本模块使用 numpy / PIL 和 DocVortex 公共几何接口，不依赖 torch / transformers，
供 transformers 版（`pp_doclayout_v4.py`）和 ONNX 版（`pp_doclayout_v4_onnx.py`）
共同复用，保证两个后端的输出后处理完全一致。
"""

from __future__ import annotations

import colorsys
import hashlib
import json
import math
import os
from dataclasses import dataclass
from itertools import combinations
from statistics import median
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from docvortex.geometry import normalize_to_int_bbox
from PIL import Image, ImageDraw, ImageFont

DEFAULT_IMAGE_SIZE = (800, 800)
DEFAULT_RESCALE_FACTOR = 1.0 / 255.0

PP_DOCLAYOUT_V4_LABELS = [
    "abstract",  # 0 论文摘要
    "algorithm",  # 1 算法
    "aside_text",  # 2 页边注文本，通常位于页面边缘，提供补充信息或注释，与主内容相关但不直接包含在内
    "chart",  # 3 图表，通常包含数据可视化元素，如柱状图、折线图、饼图等，用于展示数据关系和趋势
    "content",  # 4 只在大的目录块中出现，其他地方未见
    "display_formula",  # 5 独立展示的公式，通常占据整行或多行，具有较大字体和清晰的布局，以突出其重要性和可读性
    "doc_title",  # 6 文章标题，一篇文章的主标题
    "figure_title",  # 7 image/chart/table的caption
    "footer",  # 8 页脚文本
    "footer_image",  # 9 页脚图片
    "footnote",  # 10 page footnote，通常位于页面底部，提供对正文中特定内容的补充说明、引用来源或其他相关信息
    "formula_number",  # 11 公式编号，通常与display_formula配合使用，标识独立展示的公式在文档中的位置和顺序，便于引用和索引
    "header",  # 12 页眉文本
    "header_image",  # 13 页眉图片
    "image",  # 14 图片
    "inline_formula",  # 15 行内公式
    "number",  # 16 页码
    "paragraph_title",  # 17 段落标题，有别与文章标题
    "reference",  # 18 参考文献，list外框
    "reference_content",  # 19 参考文献内容，list item
    "seal",  # 20 印章
    "table",  # 21 表格
    "text",  # 22 一般文本
    "vertical_text",  # 23 竖排文本
    "vision_footnote",  # 24 image/chart/table的footnote
]

PP_DOCLAYOUT_V4_LABEL_TO_ID = {label: index for index, label in enumerate(PP_DOCLAYOUT_V4_LABELS)}

# MinerU 输出准入阈值：默认 0.45，摘要和行内公式使用 0.5，正文、标题和行间公式使用 0.4。
# V4 的两个阅读顺序头共用相同的候选集合。
DEFAULT_CLASS_THRESHOLDS = [
    0.5,  # 0  abstract
    0.45,  # 1  algorithm
    0.45,  # 2  aside_text
    0.45,  # 3  chart
    0.45,  # 4  content
    0.4,  # 5  display_formula
    0.4,  # 6  doc_title
    0.45,  # 7  figure_title
    0.45,  # 8  footer
    0.45,  # 9  footer_image
    0.45,  # 10 footnote
    0.45,  # 11 formula_number
    0.45,  # 12 header
    0.45,  # 13 header_image
    0.45,  # 14 image
    0.5,  # 15 inline_formula
    0.45,  # 16 number
    0.4,  # 17 paragraph_title
    0.45,  # 18 reference
    0.45,  # 19 reference_content
    0.45,  # 20 seal
    0.45,  # 21 table
    0.4,  # 22 text
    0.4,  # 23 vertical_text
    0.45,  # 24 vision_footnote
]


def load_preprocess_config(model_dir: str) -> Dict:
    """读取模型目录中的图像预处理配置。"""
    config_path = os.path.join(model_dir, "preprocessor_config.json")
    if not os.path.exists(config_path):
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def preprocess_layout_image(
    image: Image.Image | np.ndarray, size: tuple[int, int], rescale_factor: float, *, out: np.ndarray | None = None
) -> tuple[np.ndarray, tuple[int, int]]:
    """按目标宽高用 Pillow Lanczos 缩放 RGB 页图，返回 CHW float32 像素及原图高宽。

    若传入 out，它必须是可写且 C 连续的 float32 ndarray，形状为 (3, size[1], size[0])，即 (3, 高, 宽)。
    归一化结果直接写入 out。
    """
    if out is not None:
        if not isinstance(out, np.ndarray):
            raise TypeError(f"Unsupported out buffer type for PP-DocLayoutV4: {type(out)}")
        expected_shape = (3, size[1], size[0])
        if out.shape != expected_shape or out.dtype != np.float32 or not out.flags.c_contiguous or not out.flags.writeable:
            raise ValueError(f"out must be a writeable C-contiguous float32 ndarray with shape {expected_shape}")

    if isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 3 and image.dtype in (np.uint16, np.float32):
        # Pillow 仅对单通道支持这些位深，逐通道缩放以保留原有数值范围。
        original_size = image.shape[:2]
        resized = np.stack(
            [
                np.asarray(Image.fromarray(channel).resize(size, Image.Resampling.LANCZOS))
                for channel in image.transpose(2, 0, 1)
            ]
        )
    else:
        if isinstance(image, np.ndarray):
            if image.ndim == 3 and image.shape[2] == 1:
                image = image[:, :, 0]
            image = Image.fromarray(image)
        if not isinstance(image, Image.Image):
            raise TypeError(f"Unsupported image type for PP-DocLayoutV4: {type(image)}")
        original_size = (image.height, image.width)
        if image.mode != "RGB":
            image = image.convert("RGB")
        resized = np.asarray(image.resize(size, Image.Resampling.LANCZOS)).transpose(2, 0, 1)
    return np.multiply(resized, rescale_factor, dtype=np.float32, order="C", out=out), original_size


def label_to_color(label: str) -> Tuple[int, int, int]:
    """给同名标签分配稳定的可视化颜色。"""
    digest = hashlib.md5(label.encode("utf-8")).digest()
    hue = digest[0] / 255.0
    saturation = 0.65 + (digest[1] / 255.0) * 0.2
    value = 0.85 + (digest[2] / 255.0) * 0.1
    r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
    return int(r * 255), int(g * 255), int(b * 255)


@dataclass(frozen=True)
class LayoutPagePrediction:
    """保留原图高宽、解码后的四角点和页级几何，以便在新坐标系中重新后处理。"""

    boxes: list[dict[str, Any]]
    raw_prediction: dict[str, np.ndarray]
    warp_params: tuple[float, float, float, float, float] | None
    image_size: tuple[int, int]  # (height, width)


class PPDocLayoutV4PostProcessor:
    """PP-DocLayoutV4 检测结果的后处理逻辑。

    所有方法都是纯 numpy/Python 实现，不依赖 torch/transformers。
    子类只需提供 ``use_paddlex_filter_boxes`` 等实例属性，
    并实现 ``predict`` / ``batch_predict`` 即可。
    """

    VISUAL_BODY_LABELS = {"image", "chart", "table", "seal"}
    BODY_TEXT_LABELS = frozenset({"text", "doc_title", "paragraph_title"})
    # 仅平铺文本块允许按同类完整包含去重，公式与视觉/列表容器保留各自层级。
    NESTED_TEXT_LABELS = frozenset(
        {
            "text",
            "vertical_text",
            "abstract",
            "doc_title",
            "paragraph_title",
            "reference_content",
            "header",
            "footer",
            "footnote",
            "aside_text",
            "figure_title",
            "vision_footnote",
        }
    )

    # ------------------------------------------------------------------
    # bbox 几何计算
    # ------------------------------------------------------------------
    @staticmethod
    def _clip_bbox(box: Sequence[float], image_size: Tuple[int, int]) -> Optional[List[int]]:
        """将裁图范围限制在原页面内。"""
        return normalize_to_int_bbox(box, image_size=image_size)

    @staticmethod
    def _calculate_bbox_area(box: Sequence[float]) -> float:
        """计算非负框面积。"""
        xmin, ymin, xmax, ymax = [float(v) for v in box]
        return max(0.0, xmax - xmin) * max(0.0, ymax - ymin)

    @classmethod
    def _calculate_intersection_area(cls, box1: Sequence[float], box2: Sequence[float]) -> float:
        """计算两个矩形的公共面积。"""
        x1_min, y1_min, x1_max, y1_max = [float(v) for v in box1]
        x2_min, y2_min, x2_max, y2_max = [float(v) for v in box2]
        inter_xmin = max(x1_min, x2_min)
        inter_ymin = max(y1_min, y2_min)
        inter_xmax = min(x1_max, x2_max)
        inter_ymax = min(y1_max, y2_max)
        return cls._calculate_bbox_area((inter_xmin, inter_ymin, inter_xmax, inter_ymax))

    @classmethod
    def _calculate_overlap_ratio(cls, box1: Sequence[float], box2: Sequence[float]) -> float:
        """计算交集占较小矩形的比例。"""
        inter_area = cls._calculate_intersection_area(box1, box2)
        ref_area = min(cls._calculate_bbox_area(box1), cls._calculate_bbox_area(box2))
        if ref_area <= 0.0:
            return 0.0
        return inter_area / ref_area

    @classmethod
    def _calculate_iou(cls, box1: Sequence[float], box2: Sequence[float]) -> float:
        """计算交并比，空并集按零处理。"""
        inter_area = cls._calculate_intersection_area(box1, box2)
        union_area = cls._calculate_bbox_area(box1) + cls._calculate_bbox_area(box2) - inter_area
        if union_area <= 0.0:
            return 0.0
        return inter_area / union_area

    @classmethod
    def _calculate_cover_ratio(cls, box1: Sequence[float], box2: Sequence[float]) -> float:
        """计算指定方向的覆盖比例。"""
        box1_area = cls._calculate_bbox_area(box1)
        if box1_area <= 0.0:
            return 0.0
        return cls._calculate_intersection_area(box1, box2) / box1_area

    @staticmethod
    def _is_reference_box(box: Dict) -> bool:
        """判断候选框是否属于参考文献。"""
        return box.get("label") == "reference" or int(box.get("cls_id", -1)) == 18

    @staticmethod
    def _is_display_formula_box(box: Dict) -> bool:
        """识别行间公式候选。"""
        return box.get("label") == "display_formula" or int(box.get("cls_id", -1)) == 5

    @staticmethod
    def _is_inline_formula_box(box: Dict) -> bool:
        """识别行内公式候选。"""
        return box.get("label") == "inline_formula" or int(box.get("cls_id", -1)) == 15

    @staticmethod
    def _is_formula_box(box: Dict) -> bool:
        """判断候选是否属于公式。"""
        return PPDocLayoutV4PostProcessor._is_display_formula_box(box) or PPDocLayoutV4PostProcessor._is_inline_formula_box(box)

    @staticmethod
    def _is_formula_number_box(box: Dict) -> bool:
        """判断候选是否是公式编号。"""
        return box.get("label") == "formula_number" or int(box.get("cls_id", -1)) == 11

    # ------------------------------------------------------------------
    # label 修改
    # ------------------------------------------------------------------
    @staticmethod
    def _set_box_label(box: Dict, label: str) -> None:
        """统一同步设置 layout 检测框的标签名和类别编号。"""
        if label not in PP_DOCLAYOUT_V4_LABEL_TO_ID:
            raise ValueError(f"Unsupported PP-DocLayoutV4 label: {label}")
        box["label"] = label
        box["cls_id"] = PP_DOCLAYOUT_V4_LABEL_TO_ID[label]

    @staticmethod
    def _set_formula_label(box: Dict, label: str) -> None:
        """同步设置公式类别和编号。"""
        if label not in {"inline_formula", "display_formula"}:
            raise ValueError(f"Unsupported formula label: {label}")
        PPDocLayoutV4PostProcessor._set_box_label(box, label)

    def postprocess_prediction(
        self,
        prediction: dict[str, np.ndarray],
        image_size: tuple[int, int],
        *,
        use_paddlex_filter_boxes: bool | None = None,
    ) -> list[dict[str, Any]]:
        """对原图或矫正后的检测框执行相同的裁边、去重和版面整理。"""
        use_filter = self.use_paddlex_filter_boxes if use_paddlex_filter_boxes is None else use_paddlex_filter_boxes
        return self._apply_layout_post_process(
            self._parse_prediction(prediction, image_size), image_size=image_size, use_paddlex_filter_boxes=use_filter
        )

    def _build_page_prediction(
        self,
        prediction: dict[str, np.ndarray],
        image_size: tuple[int, int],
        *,
        use_paddlex_filter_boxes: bool,
    ) -> LayoutPagePrediction:
        """将两种后端的单页输出统一封装，无效几何不影响原始版面。"""
        warp = prediction.get("warp_params")
        params = None
        if warp is not None and warp.shape == (5,) and np.isfinite(warp).all():
            roll, conf, shear, kx, ky = map(float, warp)
            params = (roll, conf, shear, kx, ky)
        boxes = self.postprocess_prediction(prediction, image_size, use_paddlex_filter_boxes=use_paddlex_filter_boxes)
        return LayoutPagePrediction(boxes, prediction, params, image_size)

    def _parse_prediction(self, result: dict[str, np.ndarray], image_size: tuple[int, int]) -> list[dict]:
        """将两个后端解码后的外接框裁到页边界，输出统一的标签和阅读序号。"""
        boxes = []
        for index, (score, label, box) in enumerate(
            zip(result["scores"], result["labels"], result["boxes"], strict=True), start=1
        ):
            bbox = self._clip_bbox(box.tolist(), image_size)
            if bbox is None:
                continue
            cls_id = int(label)
            boxes.append(
                {
                    "cls_id": cls_id,
                    "label": PP_DOCLAYOUT_V4_LABELS[cls_id],
                    "score": round(float(score), 4),
                    "bbox": bbox,
                    "index": index,
                }
            )
        return boxes

    # ------------------------------------------------------------------
    # 后处理主流程
    # ------------------------------------------------------------------
    @classmethod
    def _filter_internal_visual_caption_boxes(
        cls,
        boxes: List[Dict],
        cover_threshold: float = 0.8,
    ) -> List[Dict]:
        """过滤落在最终图、表、印章等视觉主体内部的标题和视觉脚注。

        这类块通常是图内的 (a)/(b) 标号，不应作为外部 caption 参与后续视觉分组。
        """
        visual_boxes = [box for box in boxes if box.get("label") in cls.VISUAL_BODY_LABELS]
        if not visual_boxes:
            return boxes

        filtered_boxes = []
        for box in boxes:
            if box.get("label") not in {"figure_title", "vision_footnote"}:
                filtered_boxes.append(box)
                continue

            caption_bbox = box.get("bbox")
            if not caption_bbox or len(caption_bbox) < 4:
                filtered_boxes.append(box)
                continue

            caption_center_x = (float(caption_bbox[0]) + float(caption_bbox[2])) / 2
            caption_center_y = (float(caption_bbox[1]) + float(caption_bbox[3])) / 2
            is_internal_caption = False
            for visual_box in visual_boxes:
                visual_bbox = visual_box.get("bbox")
                if not visual_bbox or len(visual_bbox) < 4:
                    continue

                visual_xmin, visual_ymin, visual_xmax, visual_ymax = [float(v) for v in visual_bbox]
                if not (visual_xmin <= caption_center_x <= visual_xmax and visual_ymin <= caption_center_y <= visual_ymax):
                    continue

                if cls._calculate_cover_ratio(caption_bbox, visual_bbox) >= cover_threshold:
                    is_internal_caption = True
                    break

            if not is_internal_caption:
                filtered_boxes.append(box)

        return filtered_boxes

    @staticmethod
    def _union_bbox(box1: Sequence[float], box2: Sequence[float]) -> List[int]:
        """合并重叠区域的外接矩形。"""
        x1_min, y1_min, x1_max, y1_max = [float(v) for v in box1]
        x2_min, y2_min, x2_max, y2_max = [float(v) for v in box2]
        return [
            math.floor(min(x1_min, x2_min)),
            math.floor(min(y1_min, y2_min)),
            math.ceil(max(x1_max, x2_max)),
            math.ceil(max(y1_max, y2_max)),
        ]

    @staticmethod
    def _renumber_indices(boxes: List[Dict]) -> List[Dict]:
        """按保留顺序重排输出下标。"""
        for index, box in enumerate(boxes, start=1):
            box["index"] = index
        return boxes

    @classmethod
    def _deduplicate_boxes_by_iou(
        cls,
        boxes: List[Dict],
        iou_threshold: float = 0.9,
    ) -> List[Dict]:
        """按置信度选择重复检测，以冻结坐标判断直接重复并保留所有成员的几何。"""
        if len(boxes) <= 1:
            return boxes

        sorted_candidates = sorted(
            enumerate(boxes),
            key=lambda item: (
                -float(item[1].get("score", 0.0)),
                -cls._calculate_bbox_area(item[1]["bbox"]),
                item[1]["index"],
                item[0],
            ),
        )
        suppressed_indexes = set()
        kept_boxes = []

        for candidate_pos, (current_index, current_box) in enumerate(sorted_candidates):
            if current_index in suppressed_indexes:
                continue
            kept_box = {**current_box, "bbox": list(current_box["bbox"])}
            for other_index, other_box in sorted_candidates[candidate_pos + 1 :]:
                if other_index in suppressed_indexes:
                    continue
                if cls._is_protected_formula_pair(current_box, other_box):
                    continue
                # 始终比较原始 current_box，不能让扩大后的并集继续吞并下一段检测。
                if cls._calculate_iou(current_box["bbox"], other_box["bbox"]) > iou_threshold:
                    suppressed_indexes.add(other_index)
                    kept_box["bbox"] = cls._union_bbox(kept_box["bbox"], other_box["bbox"])
            kept_boxes.append((current_index, kept_box))

        return [box for _, box in sorted(kept_boxes, key=lambda item: (item[1]["index"], item[0]))]

    @classmethod
    def _is_protected_formula_pair(cls, left: Dict, right: Dict) -> bool:
        """保护公式与非公式父块、公式编号与其他块，避免通用去重抢先删除语义成员。"""
        if cls._is_formula_number_box(left) != cls._is_formula_number_box(right):
            return True
        return cls._is_formula_box(left) != cls._is_formula_box(right)

    @classmethod
    def _can_merge_layout_pair(cls, left: Dict, right: Dict) -> bool:
        """保留既有视觉跨类别共存规则，公式与父块独立保留，公式之间允许合并。"""
        if cls._is_protected_formula_pair(left, right):
            return False
        labels = {left["label"], right["label"]}
        if labels & cls.VISUAL_BODY_LABELS and len(labels) > 1:
            return "table" in labels and not labels <= cls.VISUAL_BODY_LABELS
        return True

    @staticmethod
    def _children_are_separate(parent: Sequence[float], children: List[Sequence[float]], gap: float) -> bool:
        """子框两两之间至少有一个方向留出足够间距，避免把连续内容拆成多块。"""
        x_gap = (parent[2] - parent[0]) * gap
        y_gap = (parent[3] - parent[1]) * gap
        return all(
            max(left[0] - right[2], right[0] - left[2]) >= x_gap or max(left[1] - right[3], right[1] - left[3]) >= y_gap
            for left, right in combinations(children, 2)
        )

    @classmethod
    def _prefer_separate_children(cls, parent: Dict, children: List[Dict]) -> bool:
        """只有多个更可靠的独立子块基本覆盖外框时，才舍弃 V4 同时给出的总框。"""
        if len(children) < 2 or "score" not in parent:
            return False
        is_image = parent["label"] == "image"
        if not is_image and parent["label"] not in cls.BODY_TEXT_LABELS:
            return False
        labels = {"image"} if is_image else cls.BODY_TEXT_LABELS
        bbox = parent["bbox"]
        covered = 0.0
        for child in children:
            if child["label"] not in labels or child.get("score", 0.0) < parent["score"] + 0.05:
                return False
            inside = cls._calculate_intersection_area(bbox, child["bbox"])
            if inside < 0.9 * cls._calculate_bbox_area(child["bbox"]):
                return False
            covered += inside
        # 图片需要更宽的间隔，以保留同一张图的连续面板。
        return covered >= cls._calculate_bbox_area(bbox) * 2 / 3 and cls._children_are_separate(
            bbox, [child["bbox"] for child in children], gap=0.10 if is_image else 0.03
        )

    @classmethod
    def _is_weak_table_in_image(cls, table: Dict, image: Dict) -> bool:
        """截图内的小面板可能被重复识别为表格，仅过滤完全落在高分图片内的弱候选。"""
        return (
            image["label"] == "image"
            and image.get("score", 0.0) >= 0.8
            and table.get("score", 1.0) < 0.5
            and cls._calculate_bbox_area(table["bbox"]) <= cls._calculate_bbox_area(image["bbox"]) * 0.25
            and cls._calculate_cover_ratio(table["bbox"], image["bbox"]) == 1.0
        )

    @classmethod
    def _filter_image_labels(cls, boxes: List[Dict]) -> List[Dict]:
        """截图和信息图中的零散标签不应变成正文标题，特别是被读到其他栏时。"""
        texts = [box for box in boxes if box["label"] in cls.BODY_TEXT_LABELS]
        if len(texts) < 3 or all(box["label"] == "text" for box in texts):
            return boxes
        removed = set()
        for image in boxes:
            if image["label"] != "image":
                continue
            bbox = image["bbox"]
            labels = [box for box in texts if cls._calculate_cover_ratio(box["bbox"], bbox) == 1.0]
            if len(labels) < 3 or all(box["label"] == "text" for box in labels):
                continue
            # 保留有可靠段落或大块正文的图文混排，以及包含公式的解题步骤。
            if any(box.get("score", 1.0) >= 0.8 or cls._calculate_cover_ratio(bbox, box["bbox"]) > 1 / 3 for box in labels):
                continue
            if any(cls._is_formula_box(box) and cls._calculate_intersection_area(bbox, box["bbox"]) for box in boxes):
                continue
            removed.update(id(box) for box in labels)
        return [box for box in boxes if id(box) not in removed]

    @staticmethod
    def _group_split_figure_row(boxes: List[Dict], pair: set[int]) -> None:
        """仅对同一总图拆出的并排双图，将两组图和图注排在下方的双栏正文之前。"""
        positions = [i for i, box in enumerate(boxes) if box["index"] in pair and box["label"] == "image"]
        if len(positions) != 2:
            return
        left, right = positions
        if right <= left + 2 or right + 1 >= len(boxes):
            return
        a, b = boxes[left]["bbox"], boxes[right]["bbox"]
        if a[2] > b[0] or min(a[3], b[3]) - max(a[1], b[1]) < 0.8 * max(a[3] - a[1], b[3] - b[1]):
            return
        for i in (left, right):
            image, caption = boxes[i], boxes[i + 1]
            x0, y0, x1, _ = caption["bbox"]
            center = (image["bbox"][0] + image["bbox"][2]) / 2
            if caption["label"] != "figure_title" or y0 < image["bbox"][3] or not x0 <= center <= x1:
                return
        bottom = max(boxes[left + 1]["bbox"][3], boxes[right + 1]["bbox"][3])
        if any(box["label"] != "text" or box["bbox"][1] < bottom for box in boxes[left + 2 : right]):
            return
        boxes[left + 2 : right + 2] = boxes[right : right + 2] + boxes[left + 2 : right]

    @classmethod
    def _order_nested_image_text(cls, boxes: List[Dict]) -> None:
        """让内嵌标题和题干先于对应图片输出，保留原始文字及图片之间的顺序。"""
        # 报纸照片中的竖排小标题可能被排到了整页开头。仅在照片有独立图注时归位。
        for i, image in enumerate(boxes[:-1]):
            if image["label"] != "image" or boxes[i + 1]["label"] not in {"figure_title", "vision_footnote"}:
                continue
            titles = [
                j
                for j, box in enumerate(boxes[:i])
                if box["label"] == "doc_title" and cls._calculate_cover_ratio(box["bbox"], image["bbox"]) == 1.0
            ]
            if len(titles) == 1 and titles[0] < i - 1:
                boxes.insert(i - 1, boxes.pop(titles[0]))

        # 题干与多幅行内小图连续出现时，不让第一幅图跑到上一道题末尾。
        for i, text in enumerate(boxes):
            if text["label"] != "text" or not i or boxes[i - 1]["label"] != "image":
                continue

            def is_embedded(box: Dict) -> bool:
                """只重排文字内的小图，不移动占据大部分文字区域的插图。"""
                return (
                    box["label"] == "image"
                    and cls._calculate_cover_ratio(box["bbox"], text["bbox"]) >= 0.7
                    and cls._calculate_bbox_area(box["bbox"]) <= cls._calculate_bbox_area(text["bbox"]) / 4
                )

            start = i
            while start and is_embedded(boxes[start - 1]):
                start -= 1
            if start < i and (i - start >= 2 or (i + 1 < len(boxes) and is_embedded(boxes[i + 1]))):
                boxes.insert(start, boxes.pop(i))

    @classmethod
    def _filter_composite_table_boxes(cls, boxes: List[Dict]) -> List[Dict]:
        """多个相互分隔的子表已覆盖总表时，仅删除总框，保留子表坐标和阅读顺序。"""
        tables = [
            (i, box["bbox"], cls._calculate_bbox_area(box["bbox"])) for i, box in enumerate(boxes) if box["label"] == "table"
        ]
        if len(tables) < 3:
            return boxes

        removed = set()
        # 先判断较小的总框；已能由子表解释的中间框，不再与这些子表重复计入更大总框。
        for index, parent, parent_area in sorted(tables, key=lambda table: table[2]):
            children = []
            inside_areas = []
            for child_index, child, child_area in tables:
                if child_index in removed or not 0 < child_area < parent_area:
                    continue
                inside_area = cls._calculate_intersection_area(child, parent)
                if inside_area >= 0.90 * child_area:
                    children.append(child)
                    inside_areas.append(inside_area)
            if len(children) < 2:
                continue
            # 两个框也可能是同一张表的表头与表身，要求两块各有足够面积，且合起来几乎铺满总框。
            if len(children) == 2 and min(inside_areas) < 0.15 * parent_area:
                continue
            min_coverage = 0.90 if len(children) == 2 else 0.80
            if sum(inside_areas) < min_coverage * parent_area:
                continue

            # 每对子表至少在一个方向留有间隔；相交或紧贴的行列切片不能作为删除总框的依据。
            if cls._children_are_separate(parent, children, gap=0.01):
                removed.add(index)
        return [box for i, box in enumerate(boxes) if i not in removed]

    @classmethod
    def _merge_overlapping_boxes(
        cls,
        boxes: List[Dict],
        *,
        merge_non_formulas: bool,
        overlap_threshold: float = 0.7,
        area_limit: float = 1.5,
    ) -> tuple[List[Dict], dict[int, list[int]], list[set[int]]]:
        """以冻结的大框为锚执行有界合并，分别记录被吸收和被保留的子图序号。"""
        areas = [cls._calculate_bbox_area(box["bbox"]) for box in boxes]
        anchor_order = sorted(
            range(len(boxes)),
            key=lambda index: (-areas[index], -float(boxes[index].get("score", 0.0)), boxes[index]["index"], index),
        )
        candidate_order = sorted(
            range(len(boxes)),
            key=lambda index: (-float(boxes[index].get("score", 0.0)), -areas[index], boxes[index]["index"], index),
        )
        consumed = set()
        kept_boxes = []
        image_children: dict[int, list[int]] = {}
        split_pairs = []
        for anchor_index in anchor_order:
            if anchor_index in consumed:
                continue
            anchor = boxes[anchor_index]
            consumed.add(anchor_index)
            # 按面积降序，外层图片已决定去留。只对照其原框，跳过弱表时不吞掉表内其他候选。
            if (
                merge_non_formulas
                and anchor["label"] == "table"
                and any(cls._is_weak_table_in_image(anchor, boxes[i]) for i, _ in kept_boxes)
            ):
                continue
            kept_box = {**anchor, "bbox": list(anchor["bbox"])}
            members = []
            child_orders = []
            for candidate_index in candidate_order:
                if candidate_index in consumed:
                    continue
                candidate = boxes[candidate_index]
                if not merge_non_formulas and not (cls._is_formula_box(anchor) and cls._is_formula_box(candidate)):
                    continue
                if not cls._can_merge_layout_pair(anchor, candidate):
                    continue
                if cls._calculate_overlap_ratio(anchor["bbox"], candidate["bbox"]) <= overlap_threshold:
                    continue
                union_bbox = cls._union_bbox(kept_box["bbox"], candidate["bbox"])
                if cls._calculate_bbox_area(union_bbox) > areas[anchor_index] * area_limit:
                    continue
                # 类型和置信度始终属于大框；并集不回流到锚点判断或面积上限。
                kept_box["bbox"] = union_bbox
                members.append(candidate_index)
                if anchor["label"] == candidate["label"] == "image" and areas[candidate_index] < areas[anchor_index]:
                    child_orders.append(candidate["index"])
            # 确认保留总框后再消费子框，否则让子框按自身阅读顺序继续处理。
            if len(members) >= 2 and cls._prefer_separate_children(anchor, [boxes[i] for i in members]):
                if len(child_orders) == 2:
                    split_pairs.append(set(child_orders))
                continue
            consumed.update(members)
            if child_orders:
                image_children[id(kept_box)] = child_orders
            kept_boxes.append((anchor_index, kept_box))
        ordered_boxes = [box for _, box in sorted(kept_boxes, key=lambda item: (item[1]["index"], item[0]))]
        return ordered_boxes, image_children, split_pairs

    @classmethod
    def _filter_nested_text_boxes(cls, boxes: List[Dict]) -> List[Dict]:
        """过滤改标后同类且完全包含的文本框，保留大框并维持其原始阅读顺序。"""
        candidates = sorted(
            (
                (index, box)
                for index, box in enumerate(boxes)
                if box.get("label") in cls.NESTED_TEXT_LABELS
                and not cls._is_formula_box(box)
                and not cls._is_formula_number_box(box)
            ),
            key=lambda item: (
                -cls._calculate_bbox_area(item[1]["bbox"]),
                -float(item[1].get("score", 0.0)),
                item[0],
            ),
        )
        kept_by_label: dict[str, list[Dict]] = {}
        dropped_indexes: set[int] = set()
        for index, box in candidates:
            parents = kept_by_label.setdefault(box["label"], [])
            x0, y0, x1, y1 = box["bbox"]
            if any(
                parent["bbox"][0] <= x0 and parent["bbox"][1] <= y0 and parent["bbox"][2] >= x1 and parent["bbox"][3] >= y1
                for parent in parents
            ):
                dropped_indexes.add(index)
            else:
                parents.append(box)
        return [box for index, box in enumerate(boxes) if index not in dropped_indexes]

    @classmethod
    def _relabel_formula_boxes(
        cls,
        boxes: List[Dict],
        overlap_threshold: float = 0.7,
    ) -> List[Dict]:
        """根据公式和正文区域的相互覆盖关系校正标签。"""
        parent_candidates = [
            box
            for box in boxes
            if (not cls._is_formula_box(box) and not cls._is_formula_number_box(box) and not cls._is_reference_box(box))
        ]

        for box in boxes:
            if not cls._is_formula_box(box):
                continue
            target_label = "display_formula"
            for parent_box in parent_candidates:
                if cls._calculate_cover_ratio(box["bbox"], parent_box["bbox"]) >= overlap_threshold:
                    target_label = "inline_formula"
                    break
            cls._set_formula_label(box, target_label)

        return boxes

    @classmethod
    def _filter_duplicate_image_formulas(cls, boxes: List[Dict]) -> List[Dict]:
        """独立图片与公式完全同框时只保留截图，图内小公式及可能属于正文或表格的候选照常处理。"""
        images = {tuple(box["bbox"]) for box in boxes if box["label"] == "image"}
        if not images:
            return boxes
        kept = []
        for box in boxes:
            if cls._is_inline_formula_box(box) and tuple(box["bbox"]) in images:
                # 只消除孤立同框冲突，避免误删其他块要消费的公式和 OCR 遮罩。
                if not any(
                    other is not box
                    and other["label"] != "image"
                    and cls._calculate_intersection_area(box["bbox"], other["bbox"]) > 0
                    for other in boxes
                ):
                    continue
            kept.append(box)
        return kept

    @classmethod
    def _filter_formula_boxes_inside_page_marginals(
        cls,
        boxes: List[Dict],
        cover_threshold: float = 0.8,
    ) -> List[Dict]:
        """删除被明确页眉页脚父框覆盖的公式框，避免页边小公式生成重叠文本 span。"""

        marginal_labels = {"header", "header_image", "footer", "footer_image"}
        marginal_parents = [box for box in boxes if box.get("label") in marginal_labels]
        if not marginal_parents:
            return boxes

        filtered_boxes = []
        for box in boxes:
            if not cls._is_formula_box(box):
                filtered_boxes.append(box)
                continue
            # 仅按公式自身被明确父框覆盖的比例过滤，不使用页面上下坐标带猜测归属。
            if any(cls._calculate_cover_ratio(box["bbox"], parent["bbox"]) >= cover_threshold for parent in marginal_parents):
                continue
            filtered_boxes.append(box)
        return filtered_boxes

    @classmethod
    def _merge_text_tails(cls, boxes: List[Dict]) -> List[Dict]:
        """按最终阅读顺序吸收跨过同类正文或脚注下沿的重复末行，合并结果不再参与判断。"""
        merged = []
        pos = 0
        while pos < len(boxes):
            block = boxes[pos]
            merged.append(block)
            pos += 1
            if pos == len(boxes) or block["label"] not in {"text", "footnote"}:
                continue
            tail = boxes[pos]
            if tail["label"] != block["label"] or any(
                cls._is_formula_box(box) or cls._is_formula_number_box(box) for box in (block, tail)
            ):
                continue
            a, b = block["bbox"], tail["bbox"]
            x_tol = max(4.0, 0.02 * (a[2] - a[0]))
            if not (
                a[1] < b[1] < a[3] < b[3]
                and a[0] - x_tol <= b[0] < b[2] <= a[2] + x_tol
                and min(a[2], b[2]) - max(a[0], b[0]) >= 0.85 * (b[2] - b[0])
                and cls._calculate_overlap_ratio(a, b) > 0.5
            ):
                continue
            union = cls._union_bbox(a, b)
            if cls._calculate_bbox_area(union) <= 1.25 * cls._calculate_bbox_area(a):
                merged[-1] = {**block, "bbox": union}
                pos += 1
        return merged

    @classmethod
    def _merge_split_table_orphans(cls, boxes: List[Dict]) -> List[Dict]:
        """仅吸收相邻对齐表框之间偏离中线的窄小列内残行，允许同一张表连续断开。"""
        result = boxes.copy()

        def can_merge(first: Dict, mid: Dict, second: Dict) -> bool:
            """排除错栏表格、左右贴边说明、居中标题及缝内的其他对象。"""
            if first["label"] != "table" or mid["label"] not in {"text", "paragraph_title"} or second["label"] != "table":
                return False
            a, m, b = first["bbox"], mid["bbox"], second["bbox"]
            if a[1] >= b[1] or any(cls._calculate_bbox_area(box) <= 0 for box in (a, m, b)):
                return False
            width = max(a[2] - a[0], b[2] - b[0])
            height = m[3] - m[1]
            x_tol = max(15.0, 0.05 * width)
            y_tol = max(15.0, 0.75 * height)
            left, right = min(a[0], b[0]), max(a[2], b[2])
            if not (
                abs(a[0] - b[0]) <= x_tol
                and abs(a[2] - b[2]) <= x_tol
                and -15 <= b[1] - a[3] <= 1.5 * height
                and height <= 0.15 * min(a[3] - a[1], b[3] - b[1])
                and m[1] >= a[3] - y_tol
                and m[3] <= b[1] + y_tol
                and m[2] - m[0] <= 0.15 * width
                and m[0] - max(a[0], b[0]) > max(20.0, 0.05 * width)
                and min(a[2], b[2]) - m[2] > max(20.0, 0.05 * width)
                and abs((m[0] + m[2]) / 2 - (left + right) / 2) > 0.10 * width
            ):
                return False
            band = (left, min(a[3], m[1]), right, max(b[1], m[3]))
            return not any(
                cls._calculate_intersection_area(box["bbox"], band)
                for box in result
                if box is not first and box is not mid and box is not second
            )

        i = 0
        while i + 2 < len(result):
            first, mid, second = result[i : i + 3]
            if not can_merge(first, mid, second):
                i += 1
                continue
            a, m, b = first["bbox"], mid["bbox"], second["bbox"]
            result[i : i + 3] = [
                {
                    **first,
                    "bbox": cls._union_bbox(cls._union_bbox(a, m), b),
                    "score": max(float(first.get("score", 0.0)), float(second.get("score", 0.0))),
                }
            ]
        return result

    @classmethod
    def _apply_layout_post_process(
        cls,
        boxes: List[Dict],
        image_size: Optional[Tuple[int, int]] = None,
        *,
        use_paddlex_filter_boxes: bool = True,
    ) -> List[Dict]:
        """依次执行公式保护、分数去重、总表框过滤、有界合并、嵌套清理和子图中位数排序。"""
        processed_boxes = [{**box, "bbox": list(box["bbox"])} for box in boxes]
        original_inline_ids = {id(box) for box in processed_boxes if cls._is_inline_formula_box(box)}
        # 在任何通用抑制之前修正公式身份；最终再依据实际存活的父块复核。
        processed_boxes = cls._relabel_formula_boxes(processed_boxes, overlap_threshold=0.7)
        if use_paddlex_filter_boxes:
            processed_boxes = [
                box
                for box in processed_boxes
                if not cls._is_reference_box(box)
                and (
                    id(box) in original_inline_ids
                    or cls._is_inline_formula_box(box)
                    or (box["bbox"][2] - box["bbox"][0] >= 6 and box["bbox"][3] - box["bbox"][1] >= 6)
                )
            ]
        processed_boxes = cls._deduplicate_boxes_by_iou(processed_boxes, iou_threshold=0.9)
        if use_paddlex_filter_boxes:
            processed_boxes = cls._filter_composite_table_boxes(processed_boxes)
        processed_boxes, image_children, split_pairs = cls._merge_overlapping_boxes(
            processed_boxes,
            merge_non_formulas=use_paddlex_filter_boxes,
        )
        # 多栏页和长图切片中，页眉、页码或脚注的位置不能决定其他区域的类型。
        processed_boxes = cls._filter_nested_text_boxes(processed_boxes)
        if use_paddlex_filter_boxes:
            processed_boxes = cls._filter_image_labels(processed_boxes)
        processed_boxes = cls._filter_internal_visual_caption_boxes(
            processed_boxes,
            cover_threshold=0.8,
        )
        processed_boxes = cls._filter_formula_boxes_inside_page_marginals(processed_boxes, cover_threshold=0.8)
        processed_boxes = cls._relabel_formula_boxes(processed_boxes, overlap_threshold=0.7)
        processed_boxes = cls._filter_duplicate_image_formulas(processed_boxes)
        # 只调整最终仍为 image 的主体，不把临时来源信息写入公开检测字典。
        processed_boxes.sort(
            key=lambda box: (
                median(image_children[id(box)]) if box["label"] == "image" and id(box) in image_children else box["index"],
                box["index"],
            )
        )
        for pair in split_pairs:
            cls._group_split_figure_row(processed_boxes, pair)
        if use_paddlex_filter_boxes:
            cls._order_nested_image_text(processed_boxes)
            processed_boxes = cls._merge_text_tails(processed_boxes)
            processed_boxes = cls._merge_split_table_orphans(processed_boxes)
        return cls._renumber_indices(processed_boxes)

    # ------------------------------------------------------------------
    # 可视化
    # ------------------------------------------------------------------
    def visualize(
        self,
        image: Union[np.ndarray, Image.Image],
        results: List[Dict],
    ) -> Image.Image:
        """在图像上绘制检测结果，返回 PIL.Image。"""
        if isinstance(image, Image.Image):
            pil_image = image.convert("RGB").copy()
        elif isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image).convert("RGB").copy()
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        draw = ImageDraw.Draw(pil_image)
        font = ImageFont.load_default()
        for res in sorted(
            results,
            key=lambda item: (item.get("index", 10**9), item.get("bbox", [0, 0, 0, 0])[1]),
        ):
            xmin, ymin, xmax, ymax = res["bbox"]
            color = label_to_color(res["label"])
            draw.rectangle([xmin, ymin, xmax, ymax], outline=color, width=3)

            text = f"{res['index']}: {res['label']} {res['score']:.2f}"
            text_top = int(round(ymin))
            text_bbox = draw.textbbox((0, 0), text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
            pad = 3

            if text_top - text_height - pad * 2 >= 0:
                text_bg_top = text_top - text_height - pad * 2
            else:
                text_bg_top = text_top
            text_bg_bottom = text_bg_top + text_height + pad * 2
            text_bg_right = int(round(xmax))
            text_bg_left = text_bg_right - text_width - pad * 2

            draw.rectangle(
                [text_bg_left, text_bg_top, text_bg_right, text_bg_bottom],
                fill=color,
            )
            draw.text(
                (text_bg_left + pad, text_bg_top + pad),
                text,
                fill="white",
                font=font,
            )
        return pil_image


__all__ = [
    "DEFAULT_CLASS_THRESHOLDS",
    "DEFAULT_IMAGE_SIZE",
    "DEFAULT_RESCALE_FACTOR",
    "PP_DOCLAYOUT_V4_LABEL_TO_ID",
    "PP_DOCLAYOUT_V4_LABELS",
    "LayoutPagePrediction",
    "PPDocLayoutV4PostProcessor",
    "label_to_color",
    "load_preprocess_config",
    "preprocess_layout_image",
]
