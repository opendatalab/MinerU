"""macOS Pages 和 Keynote 原文预览，只接收系统 Quick Look 生成的逐页 PDF。"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path
from threading import BoundedSemaphore

from loguru import logger

from mineru.parser.file_type import guess_suffix_by_path
from mineru.utils.atomic_file import atomic_output_path

__all__ = ["build_quicklook_preview", "use_quicklook_preview"]

_QLMANAGE = "/usr/bin/qlmanage"
_MAX_PAGES = 1000
_MAX_PDF_BYTES = 64 * 1024 * 1024
_SLOTS = BoundedSemaphore(2)


def use_quicklook_preview(suffix: str) -> bool:
    """只在 Mac 宿主上预览逐页文档，Numbers 保留浏览器工作表切换。"""
    return sys.platform == "darwin" and suffix in {"pages", "key"}


def _merge_pages(directory: Path, target: Path) -> None:
    """只按静态索引中的阅读顺序合并本地单页附件，不执行或公开 Quick Look HTML。"""
    from bs4 import BeautifulSoup
    from pypdf import PdfReader, PdfWriter

    index = directory / "Preview.html"
    if directory.is_symlink() or index.is_symlink() or index.stat().st_size > 1024 * 1024:
        raise ValueError("Invalid Quick Look index")
    document = BeautifulSoup(index.read_bytes(), "html.parser")
    names = [image.get("src", "") for image in document.find_all("img")]
    attachments = {file.name for file in directory.glob("*.pdf")}
    if not 0 < len(names) <= _MAX_PAGES or len(attachments) != len(names) or set(names) != attachments:
        raise ValueError("Incomplete Quick Look preview")

    writer = PdfWriter()
    total = 0
    for name in names:
        if not re.fullmatch(r"Attachment[0-9]+\.pdf", name):
            raise ValueError("Invalid Quick Look attachment")
        attachment = directory / name
        total += attachment.lstat().st_size
        if attachment.is_symlink() or total > _MAX_PDF_BYTES:
            raise ValueError("Invalid Quick Look PDF")
        reader = PdfReader(attachment, strict=True)
        if reader.is_encrypted or len(reader.pages) != 1:
            raise ValueError("Expected a single Quick Look page")
        writer.add_page(reader.pages[0])
    with atomic_output_path(target) as temporary:
        writer.write(str(temporary))


def build_quicklook_preview(source: Path) -> Path | None:
    """仅对身份相符的副本启动系统预览，超时、繁忙或失败时由浏览器回退。"""
    suffix = source.suffix[1:].lower()
    if not use_quicklook_preview(suffix) or not _SLOTS.acquire(blocking=False):
        return None
    try:
        if guess_suffix_by_path(source) != suffix:
            return None
        target = source.with_suffix(".pdf")
        # 中间文件含 HTML 和完整附件，只在站点公开目录外的独立临时目录生成。
        with tempfile.TemporaryDirectory(prefix="mineru-quicklook-") as work:
            subprocess.run(
                [_QLMANAGE, "-p", "-o", work, str(source.resolve())],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=True,
            )
            _merge_pages(Path(work) / f"{source.name}.qlpreview", target)
        return target
    except Exception as exc:
        logger.debug("Quick Look preview unavailable ({})", type(exc).__name__)
        return None
    finally:
        _SLOTS.release()
