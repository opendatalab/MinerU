"""构建主机管理 KV 的单块验证图，以及供对比的整段 Loop 参考图。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

from .graph import Ops, head, prepare


def attention_inputs(o: Ops, positions: str, k: int, fixed: bool) -> tuple[str, str, str | None]:
    """固定缓存按实际容量生成因果掩码，Loop 参考图才扩充到本轮最大长度。"""
    c = o.const
    shape = o("Shape", "past_0_0")
    end = o("Gather", shape, c(2))
    pads = None
    if not fixed:
        needed = o("Add", o("ReduceMax", positions, keepdims=0), c(1))
        pads = o("Concat", c([0] * 6), o("Unsqueeze", o("Sub", needed, end), c([0])), c([0]), axis=0)
        end = needed
    columns = o("Range", c(0), end, c(1))
    batch = o("Gather", shape, c(0))
    rows = o("Unsqueeze", o("Range", c(0), batch, c(1)), c([1, 2, 3]))
    target = o("Concat", o("Unsqueeze", batch, c([0])), c([16, k + 1, 1]), axis=0)
    heads = c(np.arange(16, dtype=np.int64).reshape(1, 16, 1, 1))
    cols = o("Unsqueeze", positions, c([1, 3]))
    idx = o("Concat", *(o("Expand", v, target) for v in [rows, heads, cols]), axis=3)
    mask = o("Greater", columns, cols)
    bias = o("Where", mask, c(np.float32(-np.inf)), c(np.float32(0)))
    return idx, bias, pads


def verify(o: Ops, nodes: list[onnx.NodeProto], k: int, positions: str, *, fixed: bool = False) -> str:
    """复用原 FP32 权重和投影，只替换位置、缓存更新、多位置注意力及因果掩码。"""
    c = o.const
    idx, bias, pads = attention_inputs(o, positions, k, fixed)
    tokens = o("Concat", "current_token", "proposals", axis=1)
    pos = o("Min", o("Add", positions, c(2)), c(2561))
    start = next(i for i, n in enumerate(nodes) if n.op_type == "Gather" and n.input[0].endswith("embed_tokens.weight"))
    for n in nodes[start:]:
        name = n.output[0]
        if n.op_type == "Gather" and n.input[0].endswith("embed_tokens.weight"):
            n.input[1] = tokens
        elif "/embed_positions/" in name:
            if n.op_type != "Gather" or not n.input[0].endswith("embed_positions.weight"):
                continue
            n.input[1] = pos
        elif n.op_type == "Concat" and n.input[0].startswith("past_"):
            base = n.input[0] if pads is None else o("Pad", n.input[0], pads)
            o("ScatterND", base, idx, n.input[1], out=name)
            continue
        elif n.op_type == "Reshape" and n.input[1] == "heads":
            o("Transpose", o("Reshape", *n.input), perm=[0, 2, 1, 3], out=name)
            continue
        elif n.op_type == "Softmax" and "/self_attn/" in name:
            n.input[0] = o("Add", n.input[0], bias)
        elif n.op_type == "Reshape" and n.input[1] == "hidden":
            n.input[0] = o("Transpose", n.input[0], perm=[0, 2, 1, 3])
        o.g.node.append(n)
        if n.op_type == "MatMul" and "/lm_head/" in name:
            hidden = n.input[0]
        if n.op_type == "ArgMax":
            return hidden
    raise ValueError("Missing Lite ArgMax")


def spacing_guard(o: Ops, guard: onnx.NodeProto, mid: int, end: str, value: str) -> str:
    """仅在某行到达段中时检查该行最近 256 词；其余行可处于窗口任意一侧。"""
    c = o.const
    at = o("Equal", end, c(mid))
    hit = o("Cast", o("ReduceMax", o("Cast", at, to=T.INT32), keepdims=0), to=T.BOOL)
    o("Squeeze", value, c([1]), out="predicted")
    guard.input[0] = hit
    for a in guard.attribute:
        if a.name == "then_branch":
            for x in a.g.initializer:
                if x.name == "recent_start":
                    x.CopyFrom(nh.from_array(np.array([mid - 255], dtype=np.int64), x.name))
            a.g.node[0].input[0] = "pending_history"
            a.g.node[0].input[2] = c([mid])
    o.g.node.append(guard)
    return o("Where", at, o("Unsqueeze", "guarded", c([1])), value)


def prefix_hits(o: Ops, k: int) -> str:
    """只统计第一个拒绝词或 EOS 之前连续匹配的候选。"""
    c = o.const
    prefix = o("Slice", "lite_argmax", c([0]), c([k]), c([1]))
    ok = o("And", o("Equal", prefix, "proposals"), o("Not", o("Equal", prefix, "eos")))
    miss = o("CumSum", o("Cast", o("Not", ok), to=T.INT32), c(1))
    return o("ReduceSum", o("Cast", o("Equal", miss, c(np.int32(0))), to=T.INT64), c([1]), keepdims=1)


def commit(o: Ops, positions: str, k: int, start: int, guard: onnx.NodeProto | None) -> tuple[str, str]:
    """每行只接收连续命中的候选和第一个主模型纠正词，首轮、EOS 与段落边界单独限长。"""
    c = o.const
    stop = c(start + 512)
    hits = prefix_hits(o, k)
    want = o("Where", o("Equal", "iteration", c(0)), c(1), o("Add", hits, c(1)))
    cap = stop
    if guard is not None:
        mid = c(start + 256)
        cap = o("Where", o("Less", "cursor", mid), mid, stop)
    active = o("Unsqueeze", "active", c([1]))
    n = o("Where", active, o("Min", want, o("Sub", cap, "cursor")), c(0))
    end = o("Add", "cursor", n, out="next_cursor")
    last = o("Max", o("Sub", n, c(1)), c(0))
    token = o("GatherElements", "lite_argmax", last, axis=1)
    written = o("Add", positions, c(1))
    words = o("Where", o("LessOrEqual", written, end), "lite_argmax", "pad")
    padded = o("Pad", "history", c([0, 0, 0, k + 1]), "pad")
    # 段中复读检查必须包含同一验证块内已经命中的前缀。
    updated = o("ScatterElements", padded, written, words, axis=1, out="pending_history")
    if guard is not None:
        token = spacing_guard(o, guard, start + 256, end, token)
    if start == 2048:
        token = o("Where", o("Equal", end, stop), "eos", token)
    tok = o("Where", o("Greater", n, c(0)), token, "current_token", out="next_token")
    live = o("And", active, o("Not", o("Equal", tok, "eos")))
    o("Squeeze", live, c([1]), out="next_active")
    more = o("And", live, o("Less", end, stop))
    o("Cast", o("ReduceMax", o("Cast", more, to=T.INT32), keepdims=0), to=T.BOOL, out="continue")
    if guard is not None:
        updated = o("ScatterElements", updated, end, tok, axis=1)
    width = o("Add", o("ReduceMax", end, keepdims=0), c([1]))
    o("Slice", updated, c([0]), width, c([1]), out="next_history")
    return last, tok


def _teacher(source: Path, dest: Path, weights: Path, k: int) -> onnx.ModelProto:
    """主模型投影一次处理当前词和全部候选，复用原来的参数与紧凑词表。"""
    model = prepare(source, dest, weights, k, False)
    g = model.graph
    values = {"heads": [0, k + 1, 16, 32], "hidden": [0, k + 1, 512]}
    for x in g.initializer:
        if x.name in values:
            x.CopyFrom(nh.from_array(np.array(values[x.name], np.int64), x.name))
    return model


def build_block(source: Path, dest: Path, weights: Path, k: int) -> Path:
    """提取一轮并行验证，直接输出可绑定到输入缓存的 ScatterND 和每行下一组候选。"""
    model = _teacher(source, dest, weights, k)
    g = model.graph
    nodes = list(g.node)
    first = next(i for i, node in enumerate(nodes) if node.op_type == "Loop")
    body = nodes[first].attribute[0].g
    del g.node[:]
    del g.value_info[:]
    del g.output[:]
    g.node.extend(nodes[:first])
    for i in range(6):
        for j in range(2):
            dims = ["batch", 16, "capacity", 32]
            g.input.append(h.make_tensor_value_info(f"past_{i}_{j}", T.FLOAT, dims))
            g.output.append(h.make_tensor_value_info(f"decoder/present_{i}_{j}", T.FLOAT, dims))
    for name, width in (("cursor", 1), ("current_token", 1), ("proposals", k)):
        g.input.append(h.make_tensor_value_info(name, T.INT64, ["batch", width]))
    op = Ops(g, "verify")
    c = op.const
    positions = op("Add", "cursor", c(np.arange(k + 1, dtype=np.int64)))
    hidden = verify(op, list(body.node), k, positions, fixed=True)
    last = op("Where", op("Equal", "cursor", c(0)), c(0), prefix_hits(op, k))
    token = op("GatherElements", "lite_argmax", last, axis=1)
    current = op("GatherND", hidden, last, batch_dims=1)
    draft = head(op, current, op("Squeeze", token, c([1])), k, False)
    op("Cast", draft, to=T.INT64, out="next_proposals")
    for name, width in (("lite_argmax", k + 1), ("next_proposals", k)):
        g.output.append(h.make_tensor_value_info(name, T.INT64, ["batch", width]))

    # 去掉仅由分段 Loop 使用的初始化器和控制节点，保留共享权重还原链。
    needed = {item.name for item in g.output}
    kept = []
    for node in reversed(g.node):
        if needed.intersection(node.output):
            kept.append(node)
            needed.update(node.input)
    params = [x for x in g.initializer if x.name in needed]
    del g.initializer[:]
    g.initializer.extend(params)
    del g.node[:]
    g.node.extend(reversed(kept))
    target = dest / "decoder.draft.onnx"
    onnx.save(model, target)
    onnx.checker.check_model(str(target))
    return target


def build(source: Path, dest: Path, weights: Path, k: int) -> Path:
    """保留原来的 Loop 外层收缩与回填，仅改造段内的缓存写入、验证和提交。"""
    model = _teacher(source, dest, weights, k)
    g = model.graph
    original = list(g.node)
    del g.node[:]
    outer = Ops(g, "outer")
    start = 0
    for loop in original:
        if loop.op_type == "Loop":
            b = loop.attribute[0].g
            nodes = list(b.node)
            del b.node[:]
            batch = f"s{start}_batch"
            shape = outer("Shape", loop.input[2])
            cur = outer("Expand", outer.const(start), shape)
            prop = outer("Concat", *([loop.input[2]] * k), axis=1)
            loop.input.extend([cur, prop])
            for name, w in [("cursor", 1), ("proposals", k)]:
                loop.output.append(f"s{start}_{name}_out")
                b.input.append(h.make_tensor_value_info(name, T.INT64, [batch, w]))
                b.output.append(h.make_tensor_value_info("next_" + name, T.INT64, [batch, w]))
            op = Ops(b, f"block{start}")
            positions = op("Add", "cursor", op.const(np.arange(k + 1, dtype=np.int64)))
            hidden = verify(op, nodes, k, positions)
            guard = next((n for n in nodes if n.op_type == "If"), None)
            last, tok = commit(op, positions, k, start, guard)
            h_last = op("GatherND", hidden, last, batch_dims=1)
            draft = head(op, h_last, op("Squeeze", tok, op.const([1])), k, False)
            op("Cast", draft, to=T.INT64, out="next_proposals")
            start += 512
        g.node.append(loop)
    if start != 2560:
        raise ValueError("Unexpected segment count")
    target = dest / f"cpu-k{k}.onnx"
    onnx.save(model, target)
    onnx.checker.check_model(str(target))
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "dest", "weights"):
        parser.add_argument(name, type=Path)
    opts = parser.parse_args()
    for count in (2, 4):
        print(build(opts.source, opts.dest, opts.weights / f"v512k{count}.safetensors", count))
