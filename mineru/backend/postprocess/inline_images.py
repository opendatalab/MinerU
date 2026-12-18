# Copyright (c) Opendatalab. All rights reserved.
"""为 PDF 段内裁图生成页内编号和对应的图注锚点。"""

from __future__ import annotations

import unicodedata

from ...types import (
    BlockType,
    HyperlinkSpan,
    ImageAnnotationBlock,
    ImageBlock,
    ImageBodyBlock,
    MiddleJson,
    PageInfo,
    TextBlock,
    TextSpan,
)
from ..analysis.contracts import InlineImageGroup


def _anchor(page_idx: int, number: int | str) -> str:
    """显示编号逐页重置，跳转锚点始终包含映射后的页号。"""
    return f"mineru-inline-p{page_idx + 1}-img-{number}"


def _text_offsets(text: str, group: InlineImageGroup) -> list[int]:
    """反查原始字符边界，只允许空白和全半角规范化，不按比例猜测缺失位置。"""
    positions = [i + 1 for i, char in enumerate(text) if not char.isspace()]
    compact = "".join(text[i - 1] for i in positions)
    if len(compact) != len(group.text) or unicodedata.normalize("NFKC", compact) != unicodedata.normalize("NFKC", group.text):
        return []
    return [positions[offset - 1] for offset in group.offsets]


def _has_unannotated_crop(image: ImageBlock) -> bool:
    """已有图注、图脚或未成功裁图时不创建新引用。"""
    body = image.content[0]
    return (
        len(image.content) == 1
        and isinstance(body, ImageBodyBlock)
        and bool(body.image_base64 or body.image_path or body.image_url)
    )


def attach_inline_images(document: MiddleJson, groups: dict[tuple[int, int], InlineImageGroup]) -> None:
    """只关联同一页内仍然连续且未带原始图注的裁图，整组确认后再写入。"""
    if not groups:
        return
    for page_pos, page in enumerate(document.pages):
        number = 0
        for pos, block in enumerate(page.blocks):
            if not isinstance(block, TextBlock) or block.index is None:
                continue
            group = groups.get((page_pos, block.index))
            if group is None or len(block.content) != 1 or not isinstance(block.content[0], TextSpan):
                continue
            span = block.content[0]
            cuts = _text_offsets(span.content, group)
            if not cuts:
                continue
            images = page.blocks[pos + 1 : pos + 1 + len(cuts)]
            if len(images) != len(cuts) or any(
                not isinstance(image, ImageBlock) or image.bbox != bbox or not _has_unannotated_crop(image)
                for image, bbox in zip(images, group.image_boxes, strict=True)
            ):
                continue
            start = 0
            content = []
            for cut, image in zip(cuts, images, strict=True):
                number += 1
                anchor = _anchor(page.page_idx, number)
                label = TextSpan(type="text", content=f"[IMG-{number}]")
                if cut > start:
                    content.append(span.model_copy(update={"content": span.content[start:cut]}))
                content.append(HyperlinkSpan(type="hyperlink", url=f"#{anchor}", content=[label]))
                image.content.insert(
                    0, ImageAnnotationBlock(type=BlockType.IMAGE_CAPTION, anchor=anchor, content=[label.model_copy()])
                )
                start = cut
            if start < len(span.content):
                content.append(span.model_copy(update={"content": span.content[start:]}))
            block.content = content


def remap_inline_image_anchors(page: PageInfo, page_idx: int) -> None:
    """分批 API 结果恢复原始页号时，只更新本页中成对生成的图注和链接。"""
    captions = {
        child.anchor: child
        for block in page.blocks
        if isinstance(block, ImageBlock)
        for child in block.content
        if isinstance(child, ImageAnnotationBlock) and child.type == BlockType.IMAGE_CAPTION and child.anchor
    }
    if not captions:
        return
    for block in page.blocks:
        if not isinstance(block, TextBlock):
            continue
        for span in block.content:
            if not isinstance(span, HyperlinkSpan) or not span.url.startswith("#"):
                continue
            caption = captions.get(span.url[1:])
            if caption is None or caption.content != span.content or len(span.content) != 1:
                continue
            number = span.url.rsplit("-", 1)[-1]
            if not number.isdecimal() or span.content[0].content != f"[IMG-{number}]":
                continue
            if caption.anchor == _anchor(page.page_idx, number):
                caption.anchor = _anchor(page_idx, number)
                span.url = f"#{caption.anchor}"
