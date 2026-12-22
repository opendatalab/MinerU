"""为 NVIDIA 的 DML 和 WebGPU 构建固定批宽、共享缓存的 ONNX 草稿验证图。"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import onnx
from onnx import TensorProto as T
from onnx import helper as h

from .graph import Ops, head, prepare


def split(g: onnx.GraphProto, value: str, width: int) -> list[str]:
    """将多个位置分成与原版相同的单位置张量。"""
    names = [f"{value}.lane{i}" for i in range(width)]
    g.node.append(h.make_node("Split", [value], names, axis=1))
    return names


def fuse_qkv(g: onnx.GraphProto, layer: int, inputs: list[str]) -> None:
    """合并同一层的三次线性投影，保留独立的 Q、K、V 输出以兼容 DirectML 的注意力算子。"""
    nodes = list(g.node[-6:])
    if (
        [n.op_type for n in nodes] != ["MatMul", "Add"] * 3
        or [n.output[0] for n in nodes[1::2]] != inputs
        or len({n.input[0] for n in nodes[::2]}) != 1
    ):
        raise ValueError("Unexpected Plus-M self-attention projections")
    del g.node[-6:]
    key = f"p{layer}"
    # 两个 Concat 的输入只含常量，建图时即可折叠，三个图继续共用 decoder.data。
    g.node.append(h.make_node("Concat", [n.input[1] for n in nodes[::2]], [key + "w"], axis=1))
    g.node.append(h.make_node("Concat", [n.input[0] for n in nodes[1::2]], [key + "b"], axis=0))
    g.node.append(h.make_node("MatMul", [nodes[0].input[0], key + "w"], [key + "p"]))
    g.node.append(h.make_node("Add", [key + "p", key + "b"], [key + "qkv"]))
    g.node.append(h.make_node("Split", [key + "qkv"], inputs, axis=2))


def attention(g: onnx.GraphProto, n: onnx.NodeProto, inputs: list[list[str]], width: int) -> list[str]:
    """逐位置串接自注意力，保持每一行独立的有效长度和每层的 KV 依赖顺序。"""
    past = list(n.input[3:5])
    parts = []
    for i in range(width):
        names = [f"{x}.p{i}" for x in n.output]
        if i == width - 1:
            names[1:] = n.output[1:]
        else:
            for name in names[1:]:
                g.output.append(h.make_tensor_value_info(name, T.FLOAT16, [8, 16, 2560, 32]))
        args = [x[i] for x in inputs] + past + [f"lens{i}", f"total{i}"]
        g.node.append(h.make_node("GroupQueryAttention", args, names, domain="com.microsoft", num_heads=16, kv_num_heads=16))
        past = names[1:]
        parts.append(names[0])
    return parts


def verify(g: onnx.GraphProto, nodes: list[onnx.NodeProto], width: int, aligned: bool, fused: bool) -> str:
    """快速版仅分开自注意力；对齐版按单步形状计算全部投影和交叉注意力。"""
    o = Ops(g, "verify")
    lanes = {}
    layer = 0
    if aligned:
        for key in ("token", "pos"):
            lanes[key] = split(g, key, width)
    for n in nodes:
        name = n.output[0]
        if n.op_type == "MatMul" and "/lm_head/" in name:
            hidden = n.input[0]
        if n.op_type == "GroupQueryAttention":
            if fused:
                fuse_qkv(g, layer, list(n.input[:3]))
            layer += 1
            inputs = [lanes[x] if aligned else split(g, x, width) for x in n.input[:3]]
            chunks = attention(g, n, inputs, width)
            if aligned:
                lanes[name] = chunks
            else:
                o("Concat", *chunks, out=name, axis=1)
        elif aligned and n.op_type != "Constant":
            lanes[name] = []
            for i in range(width):
                sub = deepcopy(n)
                for j, x in enumerate(n.input):
                    if x in lanes:
                        sub.input[j] = lanes[x][i]
                sub.name = ""
                sub.output[0] = f"{name}.part{i}"
                g.node.append(sub)
                lanes[name].append(sub.output[0])
        else:
            g.node.append(n)
    if aligned:
        for key in ("ids", hidden):
            o("Concat", *lanes[key], out=key, axis=1)
    return hidden


def build(
    source: Path, dest: Path, weights: Path, k: int, aligned: bool, *, synchronized: bool = False, fused: bool = False
) -> Path:
    """保留原始 FP16 参数，主模型和草稿预测在同一次 Run 中返回全部分支的候选。"""
    model = prepare(source, dest, weights, k, True)
    g = model.graph
    width = k + 1
    nodes = list(g.node)
    del g.node[:]
    del g.input[2:4]
    for val in [g.input[0], g.input[1], g.output[0]]:
        val.type.tensor_type.shape.dim[0].dim_value = 8
        val.type.tensor_type.shape.dim[1].dim_value = width
    for i in range(width):
        g.input.append(h.make_tensor_value_info(f"lens{i}", T.INT32, [8]))
        g.input.append(h.make_tensor_value_info(f"total{i}", T.INT32, [1]))
    if aligned and fused:
        raise ValueError("Aligned verification uses separate projections")
    hidden = verify(g, nodes, width, aligned, fused)
    draft = head(Ops(g, "head"), hidden, "ids", k, True)
    g.output.append(h.make_tensor_value_info(draft, T.INT32, [8, width, k]))
    tag = "aligned" if aligned else "fused" if fused else "fast"
    path = dest / f"{tag}-k{k}.onnx"
    if synchronized:
        if not aligned or k != 2:
            raise ValueError("Synchronized mode requires the aligned two-step graph")
        g.input[1].type.tensor_type.shape.dim[0].dim_value = 1
        path = dest / "sync-k2.onnx"
    onnx.save(model, path)
    onnx.checker.check_model(str(path))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "dest", "weights"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    for count in (2, 4):
        for flag in (False, True):
            print(build(args.source, args.dest, args.weights / f"v512k{count}.safetensors", count, flag))
    print(build(args.source, args.dest, args.weights / "v512k2.safetensors", 2, True, synchronized=True))
