# Copyright (c) Opendatalab. All rights reserved.
"""按随包发布的 Plus-M 模板复用已知权重，不在用户环境解析或改写 ONNX 图。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

_ARCHIVE = Path(__file__).with_name("data") / "plus_m.zip"


def digest(path: Path) -> str:
    """分块计算文件摘要，避免将整份模型读入内存。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class GraphTemplate:
    """按顺序交错写入图结构和源权重，FP16 图只转换指定的浮点区间。"""

    source: str
    source_sha: str
    target_sha: str
    fp16: bool
    segments: list[tuple[int, int, int]]
    data: bytes

    @property
    def target_size(self) -> int:
        """模板数据加上各权重段的输出长度，FP32 转 FP16 后权重字节数减半。"""
        weight_bytes = sum(length for _, _, length in self.segments)
        return len(self.data) + (weight_bytes // 2 if self.fp16 else weight_bytes)

    @classmethod
    def load(cls, name: str) -> GraphTemplate:
        """只读取安装包自带的模板，不从模型仓库获取转换指令。"""
        with ZipFile(_ARCHIVE) as archive:
            return cls(**json.loads(archive.read(name + ".json")), data=archive.read(name + ".data"))

    def write(self, source: Path, candidate: Path) -> None:
        """从调用方已校验的源按块构造候选文件，发布前再校验完整输出。"""
        if self.fp16:
            import numpy as np

        cursor = 0
        with source.open("rb") as reader, candidate.open("wb") as writer:
            for prefix, offset, remaining in self.segments:
                writer.write(self.data[cursor : cursor + prefix])
                cursor += prefix
                reader.seek(offset)
                while remaining:
                    block = reader.read(min(remaining, 1024 * 1024))
                    if not block:
                        raise ValueError(f"Truncated formula weights: {source}")
                    remaining -= len(block)
                    if self.fp16:
                        block = np.frombuffer(block, "<f4").astype("<f2").tobytes()
                    writer.write(block)
            writer.write(self.data[cursor:])
        if digest(candidate) != self.target_sha:
            raise ValueError(f"Unexpected formula checksum: {candidate.name}")
