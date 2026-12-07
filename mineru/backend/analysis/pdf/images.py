# Copyright (c) Opendatalab. All rights reserved.
"""共享 PDF 图像服务，并保留 MinerU 的渲染资源配置。"""

from __future__ import annotations
import inspect
import os
from typing import TYPE_CHECKING, Any, Literal
import docvortex.document.pdf.raster as _raster
from docvortex.document.pdf import images as _images
from docvortex.document.pdf.images import DEFAULT_PDF_IMAGE_DPI
from docvortex.document.pdf.images import (
    ImageType,
    pdf_page_to_image,
    shutdown_pdf_render_executor,
    load_images_from_pdf_core,
    crop_img,
    get_crop_img,
    get_crop_np_img,
)


if TYPE_CHECKING:
    from docvortex.document.pdf import PDFDocument, PDFRenderSession


def _positive_int_env(name: str, default: int) -> int:
    """保留现有正整数配置校验与缺省值。"""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _bool_env(name: str, default: bool) -> bool:
    """识别宿主布尔配置，未设置或非法时继承引擎配置。"""
    value = os.environ.get(name, "").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return default


def get_load_images_dpi() -> int:
    """读取宿主页图 DPI，兼容尚未提供配置读取接口的引擎。"""
    getter = getattr(_raster, "get_default_pdf_render_dpi", None)
    return _positive_int_env("MINERU_PDF_RENDER_DPI", getter() if getter else DEFAULT_PDF_IMAGE_DPI)


def get_load_images_auto_upscale() -> bool:
    """读取宿主小页放大开关，缺省时沿用引擎设置。"""
    getter = getattr(_raster, "get_pdf_auto_upscale", None)
    return _bool_env("MINERU_PDF_AUTO_UPSCALE", getter() if getter else True)


def get_load_images_max_upscale_dpi() -> int:
    """读取宿主小页放大上限，缺省时沿用引擎设置。"""
    getter = getattr(_raster, "get_pdf_max_upscale_dpi", None)
    return _positive_int_env("MINERU_PDF_MAX_UPSCALE_DPI", getter() if getter else 320)


def get_load_images_timeout() -> int:
    """读取宿主 PDF 页面渲染超时。"""
    return _positive_int_env("MINERU_PDF_RENDER_TIMEOUT", 300)


def get_load_images_threads() -> int:
    """读取宿主 PDF 页面渲染并发限制。"""
    return _positive_int_env("MINERU_PDF_RENDER_THREADS", 3)


def get_document_render_session(document: PDFDocument) -> PDFRenderSession | None:
    """按共享后端选择复用文档会话，选中新接口但引擎缺失时明确报错。"""
    selector = getattr(_images, "get_pdf_render_backend", None)
    if selector is None:
        if os.environ.get("DOCVORTEX_PDF_RENDER_BACKEND", "legacy").strip().lower() != "legacy":
            raise RuntimeError("Installed DocVortex does not support PDF render sessions")
        return None
    if selector() != "session":
        return None
    factory = getattr(document, "get_render_session", None)
    if not callable(factory):
        raise RuntimeError("PDF document does not support get_render_session; upgrade DocVortex")
    return factory(threads=get_load_images_threads(), timeout=get_load_images_timeout())


def load_images_from_pdf_bytes_range(
    pdf_bytes: bytes,
    dpi: int | None = None,
    start_page_id: int = 0,
    end_page_id: int = 0,
    image_type: Literal["pil_img", "base64_img"] = "pil_img",
    timeout: int | None = None,
    threads: int | None = None,
    *,
    auto_upscale: bool | None = None,
    max_upscale_dpi: int | None = None,
    document: PDFDocument | None = None,
    session: PDFRenderSession | None = None,
) -> list[dict[str, Any]]:
    """向独立引擎传入宿主配置，按后端复用同一文档的渲染会话。"""
    if getattr(_images, "get_pdf_render_backend", None) is None:
        if session is not None or os.environ.get("DOCVORTEX_PDF_RENDER_BACKEND", "legacy").strip().lower() != "legacy":
            raise RuntimeError("Installed DocVortex does not support PDF render sessions")
    if session is None and document is not None:
        session = get_document_render_session(document)
    load = _images.load_images_from_pdf_bytes_range
    parameters = inspect.signature(load).parameters
    accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values())
    adaptive_options = {
        "auto_upscale": get_load_images_auto_upscale() if auto_upscale is None else auto_upscale,
        "max_upscale_dpi": get_load_images_max_upscale_dpi() if max_upscale_dpi is None else max_upscale_dpi,
    }
    supported_options = {
        key: value
        for key, value in adaptive_options.items()
        if accepts_kwargs
        or (
            key in parameters
            and parameters[key].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
    }
    return load(
        pdf_bytes,
        dpi=get_load_images_dpi() if dpi is None else dpi,
        start_page_id=start_page_id,
        end_page_id=end_page_id,
        image_type=image_type,
        timeout=get_load_images_timeout() if timeout is None else timeout,
        threads=get_load_images_threads() if threads is None else threads,
        **supported_options,
        **({"session": session} if session is not None else {}),
    )


__all__ = [
    "ImageType",
    "get_document_render_session",
    "get_load_images_dpi",
    "get_load_images_auto_upscale",
    "get_load_images_max_upscale_dpi",
    "get_load_images_timeout",
    "get_load_images_threads",
    "pdf_page_to_image",
    "shutdown_pdf_render_executor",
    "load_images_from_pdf_bytes_range",
    "load_images_from_pdf_core",
    "crop_img",
    "get_crop_img",
    "get_crop_np_img",
]
