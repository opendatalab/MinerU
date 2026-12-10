# Copyright (c) Opendatalab. All rights reserved.
"""混合 PDF 逐页自动路由（去噪 + 矢量兜底）。"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

from docvortex.document.pdf import PDFDocument
from loguru import logger

PAGE_AUTO_RULE_VERSION = "v1"

PageParseMode = Literal["txt", "ocr"]
PageRouteReason = Literal["low_text_with_graphics", "content_image", "native_text", "doc_ocr_shortcut"]
ResolvedRouteMode = Literal["txt", "ocr", "mixed"]

_VALID_CHAR_RE = re.compile(r"[一-龥0-9A-Za-z]")


@dataclass(frozen=True, slots=True)
class PageAutoRuleConfig:
    """逐页自动路由可配置参数。"""

    bbox_quant_bins: int = 100
    repeat_min_pages: int = 3
    repeat_min_ratio: float = 0.30
    tiny_area_ratio: float = 0.005
    tiny_side_ratio: float = 0.015
    header_footer_band: float = 0.10
    header_footer_max_area: float = 0.03
    repeat_small_max_area: float = 0.15
    watermark_min_chars: int = 30
    hidden_text_fallback_area: float = 0.40
    low_text_max_chars: int = 20
    vector_paths_min: int = 50
    content_img_max_area: float = 0.015
    content_img_sum_area: float = 0.03
    doc_ocr_shortcut_ratio: float = 0.80


@dataclass(frozen=True, slots=True)
class PageRouteDecision:
    """单页逐页路由决策。"""

    page_index: int
    parse_mode: PageParseMode
    reason: PageRouteReason


@dataclass(frozen=True, slots=True)
class PageRoutingPlan:
    """整份 PDF（请求选中页范围）的逐页路由计划与汇总。"""

    rule_version: str
    decisions: tuple[PageRouteDecision, ...]
    resolved_mode: ResolvedRouteMode
    shortcut_applied: bool
    ocr_pages: int
    txt_pages: int
    elapsed: float

    @property
    def page_modes(self) -> list[PageParseMode]:
        """返回与输入页索引对齐的逐页模式列表。"""
        return [item.parse_mode for item in self.decisions]

    def to_metadata_records(self, page_index_map: list[int] | None = None) -> list[dict[str, Any]]:
        """转换为 1-based 原物理页号的元数据记录。"""
        records: list[dict[str, Any]] = []
        for item in self.decisions:
            physical_idx = (
                page_index_map[item.page_index]
                if page_index_map is not None and item.page_index < len(page_index_map)
                else item.page_index
            )
            records.append(
                {
                    "page_no": physical_idx + 1,
                    "parse_mode": item.parse_mode,
                    "reason": item.reason,
                }
            )
        return records


@dataclass(slots=True)
class _PageFeatures:
    """单页纯 CPU 几何、文本与矢量特征。"""

    page_index: int
    pw: float
    ph: float
    parea: float
    images: list[tuple[float, float, float, float]]
    visible_chars: int
    visible_char_centers: list[tuple[float, float]]
    has_render_mode: bool
    fill_paths: int


def _clip_bbox(
    bbox: tuple[float, float, float, float],
    pw: float,
    ph: float,
) -> tuple[float, float, float, float] | None:
    """将图片框裁切到页面边界内，仅保留正面积矩形。"""
    x0 = max(0.0, min(float(bbox[0]), pw))
    y0 = max(0.0, min(float(bbox[1]), ph))
    x1 = max(0.0, min(float(bbox[2]), pw))
    y1 = max(0.0, min(float(bbox[3]), ph))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _quantize_bbox(
    bbox: tuple[float, float, float, float],
    pw: float,
    ph: float,
    bins: int,
) -> tuple[int, int, int, int]:
    """按页面宽高归一化分箱，用于识别跨页重复装饰。"""
    return (
        round((bbox[0] / pw) * bins),
        round((bbox[1] / ph) * bins),
        round((bbox[2] / pw) * bins),
        round((bbox[3] / ph) * bins),
    )


def _extract_page_features(
    document: PDFDocument,
    page_idx: int,
    config: PageAutoRuleConfig,
) -> _PageFeatures:
    """使用 DocVortex 几何接口提取单页特征；读取报错时附带 1-based 原页号传播。"""
    try:
        pw, ph = document.page_size(page_idx)
        pw = float(pw)
        ph = float(ph)
        parea = max(pw * ph, 1.0)

        raw_images = document.get_page_image_bboxes(page_idx)
        images: list[tuple[float, float, float, float]] = []
        for raw_bbox in raw_images:
            clipped = _clip_bbox(raw_bbox, pw, ph)
            if clipped is not None:
                images.append(clipped)

        raw_chars = document.get_page_chars(page_idx)
        visible_chars = 0
        visible_char_centers: list[tuple[float, float]] = []
        has_render_mode = False
        collect_centers = bool(images)

        for char_info in raw_chars:
            render_mode = char_info.get("text_render_mode")
            if render_mode is not None:
                has_render_mode = True
                if render_mode == 3:
                    continue
            ch = char_info.get("char", "")
            if not ch or not _VALID_CHAR_RE.search(ch):
                continue
            visible_chars += 1
            if collect_centers:
                cbbox = char_info.get("bbox")
                if cbbox is not None:
                    visible_char_centers.append(
                        ((float(cbbox[0]) + float(cbbox[2])) * 0.5, (float(cbbox[1]) + float(cbbox[3])) * 0.5)
                    )

        # 仅在可见字符低于阈值时读取矢量路径，避免原生文本页的额外遍历开销。
        fill_paths = 0
        if visible_chars < config.low_text_max_chars:
            raw_paths = document.get_page_path_infos(page_idx)
            for path_info in raw_paths:
                if not getattr(path_info, "fill_visible", False):
                    continue
                pbbox = getattr(path_info, "bbox", None)
                if pbbox is None:
                    continue
                if _clip_bbox(pbbox, pw, ph) is not None:
                    fill_paths += 1
    except Exception as exc:
        logger.error("Failed to inspect PDF page {} for page_auto routing: {}", page_idx + 1, exc)
        raise RuntimeError(f"page_auto routing failed on page {page_idx + 1}: {exc}") from exc

    return _PageFeatures(
        page_index=page_idx,
        pw=pw,
        ph=ph,
        parea=parea,
        images=images,
        visible_chars=visible_chars,
        visible_char_centers=visible_char_centers,
        has_render_mode=has_render_mode,
        fill_paths=fill_paths,
    )


def _detect_repeated_boxes(
    features: list[_PageFeatures],
    config: PageAutoRuleConfig,
) -> set[tuple[int, int, int, int]]:
    """在选中页范围内统计跨页重复装饰框；选中页数不足阈值时跳过。"""
    n_pages = len(features)
    if n_pages < config.repeat_min_pages:
        return set()

    box_page_counts: Counter[tuple[int, int, int, int]] = Counter()
    for feat in features:
        if not feat.images or feat.pw <= 0 or feat.ph <= 0:
            continue
        seen_on_page = {_quantize_bbox(bbox, feat.pw, feat.ph, config.bbox_quant_bins) for bbox in feat.images}
        for qbox in seen_on_page:
            box_page_counts[qbox] += 1

    min_repeat = (
        config.repeat_min_pages
        if n_pages < 10
        else max(config.repeat_min_pages, int(n_pages * config.repeat_min_ratio))
    )
    return {qbox for qbox, count in box_page_counts.items() if count >= min_repeat}


def _chars_inside_bbox(
    centers: list[tuple[float, float]],
    bbox: tuple[float, float, float, float],
) -> int:
    """统计落入指定图片框内的可见原生有效字符数。"""
    x0, y0, x1, y1 = bbox
    return sum(1 for cx, cy in centers if x0 <= cx <= x1 and y0 <= cy <= y1)


def _decide_page(
    feat: _PageFeatures,
    repeated_boxes: set[tuple[int, int, int, int]],
    config: PageAutoRuleConfig,
) -> PageRouteDecision:
    """按三段去噪与矢量兜底规则为单个物理页确定解析模式与命中原因码。"""
    remaining_ratios: list[float] = []
    pw, ph, parea = feat.pw, feat.ph, feat.parea

    for bbox in feat.images:
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        ar = (w * h) / parea
        wr = w / pw if pw > 0 else 0.0
        hr = h / ph if ph > 0 else 0.0

        # N1. 极小图 / 占位图 / 分割线
        if ar < config.tiny_area_ratio or min(wr, hr) < config.tiny_side_ratio:
            continue

        # N2. 页眉/页脚小 Logo（兼容上原点与下原点坐标，顶部/底部各 band 区域对称）
        if ph > 0 and (bbox[3] / ph <= config.header_footer_band or bbox[1] / ph >= 1.0 - config.header_footer_band):
            if ar < config.header_footer_max_area:
                continue

        # N3. 跨页重复装饰 / 带正常正文的半透明水印
        qbox = _quantize_bbox(bbox, pw, ph, config.bbox_quant_bins) if (pw > 0 and ph > 0) else None
        if qbox is not None and qbox in repeated_boxes:
            if ar < config.repeat_small_max_area:
                continue
            # 若底层未提供 text_render_mode，对超大面积图不做文字豁免，防隐藏 OCR 层误判。
            can_exempt_watermark = feat.has_render_mode or ar < config.hidden_text_fallback_area
            if can_exempt_watermark and feat.visible_chars >= config.watermark_min_chars:
                if _chars_inside_bbox(feat.visible_char_centers, bbox) >= config.watermark_min_chars:
                    continue

        remaining_ratios.append(ar)

    max_rem_ar = max(remaining_ratios, default=0.0)
    sum_rem_ar = sum(remaining_ratios)

    if feat.visible_chars < config.low_text_max_chars and (
        feat.fill_paths >= config.vector_paths_min or bool(remaining_ratios)
    ):
        return PageRouteDecision(feat.page_index, "ocr", "low_text_with_graphics")
    if max_rem_ar >= config.content_img_max_area or sum_rem_ar >= config.content_img_sum_area:
        return PageRouteDecision(feat.page_index, "ocr", "content_image")
    return PageRouteDecision(feat.page_index, "txt", "native_text")


def plan_pdf_page_routing(
    document: PDFDocument,
    config: PageAutoRuleConfig | None = None,
) -> PageRoutingPlan:
    """对选中页生成逐页自动路由计划，并在高 OCR 占比时执行文档级短路。"""
    started_at = time.perf_counter()
    cfg = config or PageAutoRuleConfig()
    page_count = document.page_count
    if page_count <= 0:
        return PageRoutingPlan(
            rule_version=PAGE_AUTO_RULE_VERSION,
            decisions=(),
            resolved_mode="txt",
            shortcut_applied=False,
            ocr_pages=0,
            txt_pages=0,
            elapsed=time.perf_counter() - started_at,
        )

    features = [_extract_page_features(document, idx, cfg) for idx in range(page_count)]
    repeated_boxes = _detect_repeated_boxes(features, cfg)
    raw_decisions = [_decide_page(feat, repeated_boxes, cfg) for feat in features]

    ocr_count = sum(1 for item in raw_decisions if item.parse_mode == "ocr")
    txt_count = page_count - ocr_count
    shortcut_applied = False

    if ocr_count == 0:
        resolved_mode: ResolvedRouteMode = "txt"
        final_decisions = tuple(raw_decisions)
    elif txt_count == 0:
        resolved_mode = "ocr"
        final_decisions = tuple(raw_decisions)
    elif (ocr_count / page_count) >= cfg.doc_ocr_shortcut_ratio:
        resolved_mode = "ocr"
        shortcut_applied = True
        final_decisions = tuple(
            item if item.parse_mode == "ocr" else PageRouteDecision(item.page_index, "ocr", "doc_ocr_shortcut")
            for item in raw_decisions
        )
        ocr_count = page_count
        txt_count = 0
    else:
        resolved_mode = "mixed"
        final_decisions = tuple(raw_decisions)

    elapsed = time.perf_counter() - started_at
    logger.info(
        "PDF page_auto routing ({}): pages={}, resolved_mode={}, txt={}, ocr={}, shortcut={}, elapsed={:.4f}s",
        PAGE_AUTO_RULE_VERSION,
        page_count,
        resolved_mode,
        txt_count,
        ocr_count,
        shortcut_applied,
        elapsed,
    )
    return PageRoutingPlan(
        rule_version=PAGE_AUTO_RULE_VERSION,
        decisions=final_decisions,
        resolved_mode=resolved_mode,
        shortcut_applied=shortcut_applied,
        ocr_pages=ocr_count,
        txt_pages=txt_count,
        elapsed=elapsed,
    )


__all__ = [
    "PAGE_AUTO_RULE_VERSION",
    "PageAutoRuleConfig",
    "PageParseMode",
    "PageRouteDecision",
    "PageRouteReason",
    "PageRoutingPlan",
    "ResolvedRouteMode",
    "plan_pdf_page_routing",
]
