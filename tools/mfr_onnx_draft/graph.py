"""给固定版本的 Plus-M Lite 图追加第四轮草稿头，不重新导出或复制主模型张量。"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

TEACHER = "b77efb74f8dd9ca3ab50d74faa2d41e7e74fdaa15faaf3599ea0b382badcdbbc"
HEADS = {
    2: "be5bec9046924e4af1743e00a762bd2bf69ee75e098c31ac0198d5137f5d7a30",
    4: "10999d4642e9fd36bbfd0e285b82f52c54085a94533fa8f6f5164cc1c7f1be4c",
}


class Ops:
    """显式命名图中临时变量，常量只在所属图内定义一次。"""

    def __init__(self, graph: onnx.GraphProto, prefix: str) -> None:
        """子图与外层图使用不同的名字，避免捕获同名输入。"""
        self.g = graph
        self.prefix = prefix
        self.constants = {}

    def const(self, data: Any) -> str:
        """复用小型整型索引和标量。"""
        a = np.asarray(data, dtype=np.int64 if isinstance(data, (int, list)) else None)
        key = (a.dtype.str, a.shape, a.tobytes())
        if key not in self.constants:
            name = f"{self.prefix}_c{len(self.constants)}"
            self.g.initializer.append(nh.from_array(a, name))
            self.constants[key] = name
        return self.constants[key]

    def __call__(self, op: str, *args: str, out: str | None = None, **attrs: Any) -> str:
        """把单输出节点加入计算图。"""
        result = out or f"{self.prefix}_{op}_{len(self.g.node)}"
        self.g.node.append(h.make_node(op, list(args), [result], **attrs))
        return result


def prepare(source: Path, dest: Path, weights: Path, k: int, gpu: bool) -> onnx.ModelProto:
    """校验主图和头的版本，同一导出目录内的图共享原始外部数据；CPU 的浮点草稿权重只转换一次。"""
    from safetensors.numpy import load_file

    manifest = (source / "sha256.json").read_bytes()
    # 一步版本只取两步头的第一个输出分支，输入嵌入和隐藏层仍然共享。
    checkpoint = 2 if gpu and k == 1 else k
    if hashlib.sha256(manifest).hexdigest() != TEACHER or hashlib.sha256(weights.read_bytes()).hexdigest() != HEADS.get(
        checkpoint
    ):
        raise ValueError("Wrong Lite teacher or draft checkpoint")
    graph = "decoder.fp16.onnx" if gpu else "decoder.onnx"
    for name in ("original_ids.npy", "decoder.data", graph):
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != json.loads(manifest)[name]:
            raise ValueError(f"Unexpected {name}")
    dest.mkdir(parents=True, exist_ok=True)
    data = dest / "decoder.data"
    if not data.exists():
        shutil.copyfile(source / "decoder.data", data)
    elif hashlib.sha256(data.read_bytes()).hexdigest() != json.loads(manifest)["decoder.data"]:
        raise ValueError("Mismatched decoder.data in output directory")
    model = onnx.load(source / graph, load_external_data=False)
    original = list(model.graph.node)
    del model.graph.node[:]
    ops = Ops(model.graph, "params")
    for key, arr in load_file(weights).items():
        if k == 1 and key.startswith("draft_net.2."):
            arr = arr[:512].copy()
        label = "draft." + key
        if key.startswith("draft_net.") and key.endswith(".weight"):
            arr = arr.T.copy()
        convert = not gpu and arr.dtype == np.float16
        name = label + ".fp16" if convert else label
        model.graph.initializer.append(nh.from_array(arr, name))
        if convert:
            ops("Cast", name, out=label, to=T.FLOAT)
    model.graph.node.extend(original)
    return model


def head(o: Ops, hidden: str, ids: str, k: int, gpu: bool) -> str:
    """以主图确认的词和对应隐藏状态构造下一轮建议，512 项只限制草稿。"""

    def linear(x: str, i: int) -> str:
        """草稿 MLP 的转置参数随模型保存，推理时直接使用。"""
        p = f"draft.draft_net.{i}."
        return o("Add", o("MatMul", x, p + "weight"), p + "bias")

    dtype = np.float16 if gpu else np.float32
    emb = o("Gather", "draft.draft_token.weight", o("Gather", "draft.mapping", ids))
    x = linear(o("Concat", hidden, emb, axis=-1), 0)
    cube = o("Mul", o("Mul", x, x), x)
    poly = o("Add", x, o("Mul", cube, o.const(dtype(0.044715))))
    t = o("Tanh", o("Mul", poly, o.const(dtype(np.sqrt(2 / np.pi)))))
    act = o("Mul", o("Mul", x, o.const(dtype(0.5))), o("Add", t, o.const(dtype(1))))
    shape = [8, k + 1, k, 512] if gpu else [-1, k, 512]
    z = o("Reshape", linear(act, 2), o.const(np.array(shape, dtype=np.int64)))
    return o("Gather", "draft.rev", o("ArgMax", z, axis=-1, keepdims=0))
