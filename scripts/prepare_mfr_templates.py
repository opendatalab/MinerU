# Copyright (c) Opendatalab. All rights reserved.
"""从已验证的 4 代单图和 4.5 双图构建随包发布的 Plus-M 模板。"""

from __future__ import annotations

import argparse
import json
import mmap
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import onnx

from mineru.model._mfr_templates import GraphTemplate, digest
from mineru.model.mfr.onnx_graph import convert_fp16_decoder, convert_fp16_encoder


def _locations(path: Path) -> dict[str, tuple[int, int]]:
    """通过 ONNX 序列化结果定位原文件中的内嵌浮点权重，拒绝不匹配的存储形式。"""
    model = onnx.load(path, load_external_data=False)
    positions = {}
    offset = 0
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        for tensor in model.graph.initializer:
            if tensor.data_type not in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16):
                continue
            wire = tensor.SerializeToString()
            start = buf.find(wire[:128], offset)
            offset = start + len(wire)
            if start < 0 or buf[start:offset] != wire or not tensor.raw_data or not wire.endswith(tensor.raw_data):
                raise ValueError(f"Cannot locate inline initializer {tensor.name} in {path}")
            positions[tensor.name] = (offset - len(tensor.raw_data), offset)
    return positions


def _add_template(archive: ZipFile, source: Path, target: Path, *, fp16: bool) -> None:
    """单图拆分复用整段连续字节，半精度图按浮点张量记录转换区间。"""
    old, new = _locations(source), _locations(target)
    names = list(new)
    ranges = [(name, name) for name in names] if fp16 else [(names[0], names[-1])]
    data = bytearray()
    segments = []
    with target.open("rb") as stream:
        for first, last in ranges:
            amount = new[first][0] - stream.tell()
            data.extend(stream.read(amount))
            start = old[first][0]
            segments.append((amount, start, old[last][1] - start))
            stream.seek(new[last][1])
        data.extend(stream.read())
    record = {
        "source": source.name,
        "source_sha": digest(source),
        "target_sha": digest(target),
        "fp16": fp16,
        "segments": segments,
    }
    # 用实际客户端逐字节重建验证，避免误把不兼容的权重布局写入安装包。
    with TemporaryDirectory() as temp:
        GraphTemplate(**record, data=bytes(data)).write(source, Path(temp) / target.name)
    for suffix, payload in ((".json", json.dumps(record, separators=(",", ":")).encode()), (".data", bytes(data))):
        archive.writestr(ZipInfo(target.name + suffix), payload, compress_type=ZIP_DEFLATED, compresslevel=9)


def build(source: Path, pair: Path, output: Path) -> None:
    """离线转换两份 FP16 目标并验证四个模板，全部通过才替换发布文件。"""
    with TemporaryDirectory(dir=output.parent) as temp:
        candidate = Path(temp) / output.name
        with ZipFile(candidate, "w") as archive:
            for name, convert in (("encoder", convert_fp16_encoder), ("decoder", convert_fp16_decoder)):
                fp32 = pair / f"{name}.onnx"
                fp16 = Path(temp) / f"{name}.fp16.onnx"
                convert(fp32, fp16)
                _add_template(archive, source, fp32, fp16=False)
                _add_template(archive, fp32, fp16, fp16=True)
        candidate.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("pair", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source, args.pair, args.output)
