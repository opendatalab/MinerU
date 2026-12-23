# Copyright (c) Opendatalab. All rights reserved.
"""小模型使用与客户端一起发布的内容清单。下载并校验后逐个文件原子发布。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from functools import cache
from pathlib import Path

FileSpec = tuple[int, str]


def digest(path: Path) -> str:
    """分块计算文件摘要，避免将整份模型读入内存。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@cache
def manifest(repo_name: str) -> dict[str, FileSpec]:
    """加载固定版本的发布清单，避免旧下载标记或远端清单覆盖预期摘要。"""
    path = Path(__file__).with_name("data") / f"{repo_name}.json"
    return {item["path"]: (item["size"], item["sha256"]) for item in json.loads(path.read_bytes())["files"]}


def requested_files(repo_name: str, paths: Sequence[str]) -> dict[str, FileSpec]:
    """将文件和目录请求展开为清单内的精确文件集合。"""
    files = manifest(repo_name)
    selected = {}
    for path in paths:
        matches = {key: spec for key, spec in files.items() if not path or key == path or key.startswith(path + "/")}
        if not matches:
            raise ValueError(f"Unknown model path in {repo_name}: {path}")
        selected.update(matches)
    return selected


def matches(path: Path, spec: FileSpec, *, verify_hash: bool = True) -> bool:
    """已发布文件日常复用只检查类型和大小，下载及显式校验仍核对摘要。"""
    return path.is_file() and path.stat().st_size == spec[0] and (not verify_hash or digest(path) == spec[1])


def installed_onnx_sha(path: Path) -> str | None:
    """只对安装在当前发布目录且大小正确的 ONNX 文件复用清单摘要，外部输入仍按实际内容识别。"""
    from .registry import MINERU_4_MODELS_ONNX

    root = MINERU_4_MODELS_ONNX.local_dir()
    if not path.is_relative_to(root):
        return None
    spec = manifest(MINERU_4_MODELS_ONNX.name).get(path.relative_to(root).as_posix())
    return spec[1] if spec is not None and matches(path, spec, verify_hash=False) else None


def publish(candidate: Path, target: Path) -> None:
    """在同一文件系统上原子替换已验证的单个资源。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    candidate.replace(target)


def resume_staged(root: Path, staging: Path, missing: dict[str, FileSpec]) -> list[str]:
    """只接管当前仓库中断下载后已通过校验的暂存文件，返回仍需下载的路径。"""
    pending = []
    for name, spec in missing.items():
        candidate = staging / name
        if not candidate.is_symlink() and matches(candidate, spec):
            publish(candidate, root / name)
            continue
        if candidate.is_symlink() or candidate.is_file():
            candidate.unlink()
        pending.append(name)
    return pending
