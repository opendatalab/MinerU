"""生成 CPU、DirectML、WebGPU 共用的草稿包，或旧 Loop 对照包。"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx

from .build_cpu import build, build_block
from .build_gpu import build as build_gpu


def share_draft_data(graphs: list[Path]) -> Path:
    """按内容共享 CPU 舍入修正和各张图重复的草稿层，原 decoder.data 保持逐字节不变。"""
    data = graphs[0].with_name("draft.data")
    offsets: dict[bytes, int] = {}
    with data.open("xb") as stream:
        for path in graphs:
            model = onnx.load(path, load_external_data=False)
            for tensor in model.graph.initializer:
                raw = tensor.raw_data
                if len(raw) < 1024:
                    continue
                key = hashlib.sha256(raw).digest()
                if key not in offsets:
                    offsets[key] = stream.tell()
                    stream.write(raw)
                onnx.external_data_helper.set_external_data(tensor, location=data.name, offset=offsets[key], length=len(raw))
                tensor.ClearField("raw_data")
            onnx.save(model, path)
    for path in graphs:
        onnx.checker.check_model(str(path))
    return data


def export(source: Path, weights: Path, output: Path, k: int | None = None) -> Path:
    """默认构建双端草稿图，显式指定步数则导出纯 Loop 对照；原模型及既有目录均不覆盖。"""
    target = output / "onnx"
    if target.exists():
        raise FileExistsError(target)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        dest = Path(tmp) / "onnx"
        checks = json.loads((source / "sha256.json").read_bytes())
        del checks["decoder.onnx"]
        if k is None:
            del checks["decoder.fp16.onnx"]
            head = weights / "v512k2.safetensors"
            cpu4 = build_block(source, dest, weights / "v512k4.safetensors", 4).rename(dest / "decoder.draft.k4.onnx")
            cpu = build_block(source, dest, head, 2)
            gpu = build_gpu(source, dest, head, 2, False, fused=True).rename(dest / "decoder.draft.fp16.onnx")
            dml = build_gpu(source, dest, head, 1, False, fused=True).rename(dest / "decoder.dml.draft.onnx")
            graphs = [cpu, cpu4, gpu, dml]
            graphs.append(share_draft_data(graphs))
        else:
            candidate = build(source, dest, weights / f"v512k{k}.safetensors", k)
            graphs = [candidate.rename(dest / "decoder.onnx")]
        for graph in graphs:
            checks[graph.name] = hashlib.sha256(graph.read_bytes()).hexdigest()
        for name, expected in checks.items():
            if name != "decoder.data" and dest / name not in graphs:
                shutil.copyfile(source / name, dest / name)
            if hashlib.sha256((dest / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Wrong {name}")
        (dest / "sha256.json").write_bytes(json.dumps(checks, indent=2, sort_keys=True).encode())
        dest.rename(target)
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "weights", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--k", type=int, choices=(2, 4), help="仅导出整段 Loop 对照包")
    args = p.parse_args()
    print(export(args.source, args.weights, args.output, args.k))
