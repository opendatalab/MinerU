# Copyright (c) Opendatalab. All rights reserved.
"""在目标目录内写临时文件，写完后原子替换。"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_output_path(target: Path) -> Iterator[Path]:
    """交给调用方一个唯一的同目录路径，异常和取消时一并清理。"""
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


__all__ = ["atomic_output_path"]
