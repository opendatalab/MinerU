"""Doclib 持久化缓存的 Middle JSON 协议读取边界。"""

from __future__ import annotations

import json
from pathlib import Path

from ...backend.postprocess.legacy_middle_json import read_legacy_middle_json
from ...types import MiddleJson


def read_cached_middle_json(path: str | Path, *, source_path: str | Path | None = None) -> MiddleJson:
    """读取共享批次并兼容历史协议，仅在调用方明确提供原文件路径时还原后缀。"""
    with open(path, encoding="utf-8") as stream:
        middle = read_legacy_middle_json(json.load(stream))
    # 同一内容可能有多个文件名，不能沿用另一条路径写入的后缀。
    middle.extensions.pop("source_file_suffix", None)
    if source_path is not None and (suffix := Path(source_path).suffix[1:].lower()):
        middle.extensions["source_file_suffix"] = suffix
    return middle


__all__ = ["read_cached_middle_json"]
