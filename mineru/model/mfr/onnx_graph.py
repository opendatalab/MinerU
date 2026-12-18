# Copyright (c) Opendatalab. All rights reserved.
"""按需构建 Plus-M 编码器、CPU 分段解码器、GPU 定长解码器和缓存转型图。"""

from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

__all__ = ["build_cross_kv_cast", "convert_fp16_decoder", "convert_fp16_encoder", "split_formula_model"]

_SEGMENT = 512
_LIMIT = 2560
_WINDOW = 256
_CROSS = [f"encoder/cross_{i}_{j}" for i in range(6) for j in range(2)]
# 仅匹配已验证的单步计算图（不含外部权重）。其他导出版本继续使用其原始注意力。
_STEP_SHA256 = "4c587bcc624b216c14f3d876d37a8c4eeae3d770ae09c9120e086208d5e3922b"


def _convert_float_tensors(graph: onnx.GraphProto) -> None:
    """仅转换浮点权重、常量和接口，保留位置、长度和词表索引的整数类型。"""
    tensors = [*graph.initializer, *(n.attribute[0].t for n in graph.node if n.op_type == "Constant")]
    for tensor in tensors:
        if tensor.data_type != T.FLOAT:
            continue
        values = numpy_helper.to_array(tensor).astype(np.float16)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite FP16 weights: {tensor.name}")
        tensor.CopyFrom(numpy_helper.from_array(values, tensor.name))
    for value in [*graph.input, *graph.output]:
        if value.type.tensor_type.elem_type == T.FLOAT:
            value.type.tensor_type.elem_type = T.FLOAT16


def convert_fp16_encoder(source: Path, target: Path) -> None:
    """仅处理已按摘要验证的 Plus-M 编码器，将浮点权重和输入输出同步转为半精度。"""
    model = onnx.load(source, load_external_data=False)
    _convert_float_tensors(model.graph)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, target)


def convert_fp16_decoder(source: Path, target: Path) -> None:
    """从校验过的五段图提取单步计算，以固定形状的融合注意力在 GPU 上原地更新缓存。"""
    source_model = onnx.load(source, load_external_data=False)
    loop = next(n for n in source_model.graph.node if n.op_type == "Loop")
    body = next(a.g for a in loop.attribute if a.name == "body")
    info = helper.make_tensor_value_info
    inputs = [
        info("token", T.INT64, [8, 1]),
        info("pos", T.INT64, [1, 1]),
        info("lens", T.INT32, [8]),
        info("total", T.INT32, [1]),
    ]
    outputs = [info("ids", T.INT64, [8, 1])]
    replace = {}

    def projection(prefix: str, letter: str) -> str:
        """直接使用投影结果，缩放交由融合算子处理。"""
        return prefix + letter + "_proj/Add_output_0"

    for layer in range(6):
        base = f"decoder//decoder/decoder/layers.{layer}/"
        p = base + "self_attn/"
        cross = base + "encoder_attn/"
        past = [f"past_{layer}_{j}" for j in range(2)]
        present = [f"decoder/present_{layer}_{j}" for j in range(2)]
        memory = [f"encoder/cross_{layer}_{j}_mem" for j in range(2)]
        inputs.extend(info(k, T.FLOAT, [8, 16, _LIMIT, 32]) for k in past)
        outputs.extend(info(k, T.FLOAT, [8, 16, _LIMIT, 32]) for k in present)
        inputs.extend(info(k, T.FLOAT, [8, 144, 512]) for k in memory)
        a = p + "Reshape_7_output_0"
        b = cross + "Reshape_5_output_0"
        replace[a] = helper.make_node(
            "GroupQueryAttention",
            [projection(p, k) for k in "qkv"] + past + ["lens", "total"],
            [a, *present],
            domain="com.microsoft",
            num_heads=16,
            kv_num_heads=16,
        )
        replace[b] = helper.make_node(
            "MultiHeadAttention", [projection(cross, "q"), *memory], [b], domain="com.microsoft", num_heads=16
        )
    # 由输出倒推，去掉自回归控制和动态缓存拼接，保留残差与前馈层。
    keep = []
    required = {v.name for v in outputs}
    for op in reversed(body.node):
        out = op.output[0]
        if out == "decoder/logits":
            op = helper.make_node("ArgMax", [op.input[0]], ["ids"], axis=-1, keepdims=0)
        elif out == "decoder//decoder/decoder/embed_tokens/Gather_output_0":
            op.input[1] = "token"
        elif out == "decoder//decoder/decoder/embed_positions/Gather_1_output_0":
            op.input[1] = "pos"
        elif out in replace:
            op = replace[out]
        if not required.isdisjoint(op.output):
            required.difference_update(op.output)
            required.update(op.input)
            keep.append(op)
    weights = [v for v in source_model.graph.initializer if v.name in required]
    if len(keep) != 201 or len(weights) != 139:
        raise ValueError("Unexpected Plus-M decoder graph")
    model = helper.make_model(
        helper.make_graph(list(reversed(keep)), "plus_m_step", inputs, outputs, weights),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
        ir_version=8,
        producer_name="MinerU",
    )
    _convert_float_tensors(model.graph)
    onnx.checker.check_model(model)
    onnx.save(model, target)


def build_cross_kv_cast() -> bytes:
    """为 CPU 解码器构建无权重转换图，按编码器输出顺序一次升精度，仅转换有效行。"""
    shape = ["batch", 16, 144, 32]
    inputs = [helper.make_tensor_value_info(name, T.FLOAT16, shape) for name in _CROSS]
    outputs = [helper.make_tensor_value_info(name + "_fp32", T.FLOAT, shape) for name in _CROSS]
    nodes = [helper.make_node("Cast", [name], [name + "_fp32"], to=T.FLOAT) for name in _CROSS]
    graph = helper.make_graph(nodes, "cross_kv_cast", inputs, outputs)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9).SerializeToString()


def _simplify_attention(graph: onnx.GraphProto, body: onnx.GraphProto) -> None:
    """单步只有一个 token，按四维分头计算，让 ORT 融合相邻的转置和矩阵乘法。"""
    if hashlib.sha256(body.SerializeToString(deterministic=True)).hexdigest() != _STEP_SHA256:
        return

    node = helper.make_node
    for name, shape in (("heads", [0, 16, 1, 32]), ("hidden", [0, 1, 512])):
        graph.initializer.append(numpy_helper.from_array(np.array(shape, np.int64), name))

    replacements: dict[str, list[onnx.NodeProto]] = {}
    for layer in range(6):
        base = f"decoder//decoder/decoder/layers.{layer}/"
        for j, proj in enumerate(("k", "v")):
            present = f"decoder/present_{layer}_{j}"
            projected = base + f"self_attn/{proj}_proj/Add_output_0"
            replacements[present] = [
                node("Reshape", [projected, "heads"], [present + "_step"]),
                node("Concat", [f"past_{layer}_{j}", present + "_step"], [present], axis=2),
            ]
        for kind in ("self_attn", "encoder_attn"):
            prefix = base + kind + "/"
            # 保留导出图原有的 Q 缩放、投影和残差，只替换注意力计算到输出投影之间的路径。
            is_self = kind == "self_attn"
            result = prefix + ("Reshape_7_output_0" if is_self else "Reshape_5_output_0")
            # 交叉注意力的两个输入都交给 _stage_body 按当前段的活跃行重映射。
            kv = f"decoder/present_{layer}" if is_self else f"encoder/cross_{layer}"
            replacements[result] = [
                node("Reshape", [prefix + "Mul_output_0", "heads"], [prefix + "q"]),
                node("Transpose", [kv + "_0"], [prefix + "kt"], perm=[0, 1, 3, 2]),
                node("MatMul", [prefix + "q", prefix + "kt"], [prefix + "score"]),
                node("Softmax", [prefix + "score"], [prefix + "prob"], axis=-1),
                node("MatMul", [prefix + "prob", kv + "_1"], [prefix + "context"]),
                node("Reshape", [prefix + "context", "hidden"], [result]),
            ]

    # 从所有输出反向保留仍有消费者的节点，避免每步继续执行旧的形状拼装。
    needed = {output.name for output in body.output}
    kept = []
    for original in reversed(body.node):
        for op in reversed(replacements.get(original.output[0], [original])):
            if not needed.isdisjoint(op.output):
                needed.update(op.input)
                kept.append(op)
    del body.node[:]
    body.node.extend(reversed(kept))


def _check_repetition(token: str, history: str, active: str) -> onnx.GraphProto:
    """在仍有活跃行时检查末尾 256 个 token，周期 1 至 32，至少完整重复 8 次。"""
    node = helper.make_node
    info = helper.make_tensor_value_info
    return helper.make_graph(
        [
            node("Slice", [history, "tail_start", "tail_end", "axes_one"], ["recent"]),
            node("Gather", ["recent", "lag"], ["delayed"], axis=1),
            node("Unsqueeze", ["recent", "axes_one"], ["reference"]),
            node("Equal", ["reference", "delayed"], ["matches"]),
            node("Cast", ["matches"], ["bits"], to=T.INT32),
            node("ReduceMin", ["bits"], ["periods"], axes=[2], keepdims=0),
            node("ReduceMax", ["periods"], ["periodic"], axes=[1], keepdims=0),
            node("Cast", ["periodic"], ["repeat"], to=T.BOOL),
            node("And", [active, "repeat"], ["stop"]),
            node("Not", ["stop"], ["allow"]),
            node("And", [active, "allow"], ["keep"]),
            node("Unsqueeze", ["stop", "axes_one"], ["stop_column"]),
            node("Where", ["stop_column", "eos", token], ["last_token"]),
            node("Slice", [history, "zero_index", "minus_one", "axes_one"], ["prefix"]),
            node("Concat", ["prefix", "last_token"], ["corrected"], axis=1),
        ],
        "check_repetition",
        [],
        [info("keep", T.BOOL, [None]), info("corrected", T.INT64, [None, None])],
    )


def _stage_body(template: onnx.GraphProto, prefix: str, cross: list[str]) -> onnx.GraphProto:
    """每段使用自己的符号维度与交叉注意力缓存，避免 ORT 将不同段长的缓冲区复用。"""
    body = deepcopy(template)
    names = dict(zip(_CROSS, cross, strict=True))
    names["forced_iteration"] = prefix + "force_at"
    for node in body.node:
        node.input[:] = [names.get(name, name) for name in node.input]
    for value in [*body.input, *body.output, *body.value_info]:
        for dim in value.type.tensor_type.shape.dim:
            if dim.dim_param:
                dim.dim_param = prefix + dim.dim_param
    return body


def _append_stages(graph: onnx.GraphProto, template: onnx.GraphProto) -> None:
    """用五段顺序 Loop 替换单 Loop。每段仅续写未结束的行，再按原行号回填整批 token。"""
    node = helper.make_node
    info = helper.make_tensor_value_info
    columns = np.arange(_WINDOW)
    periods = np.arange(1, _WINDOW // 8 + 1)[:, None]
    constants = {
        "segment": _SEGMENT,
        "zero": 0,
        "one": 1,
        "minus_one": [-1],
        "tail_start": [-_WINDOW],
        "tail_end": [np.iinfo(np.int64).max],
        "zeros3": [0, 0, 0],
        # 周期内没有前项的列与自身比较，其余列必须逐项相同。
        "lag": np.where(columns >= periods, columns - periods, columns),
    }
    graph.initializer.extend(numpy_helper.from_array(np.asarray(x, np.int64), k) for k, x in constants.items())
    graph.node.extend(
        [
            node("Squeeze", ["batch_dim", "zero_index"], ["batch_size"]),
            node("Range", ["zero", "batch_size", "one"], ["rows"]),
        ]
    )
    _simplify_attention(graph, template)
    rows, history, condition = "rows", "bos", "initial_condition"
    cache = ["empty_cache"] * len(_CROSS)
    for start in range(0, _LIMIT, _SEGMENT):
        prefix = f"s{start}_"
        force = np.asarray(_LIMIT - start - 1, np.int64)
        graph.initializer.append(numpy_helper.from_array(force, prefix + "force_at"))
        local = token = "bos"
        active = "unfinished"
        cross = _CROSS
        if start:
            local, token, active = prefix + "history", prefix + "token", prefix + "active"
            cross = [prefix + name for name in _CROSS]
            graph.node.extend(
                [
                    node("Gather", [history, rows], [local], axis=0),
                    node("Gather", [local, "minus_one"], [token], axis=1),
                    node("Gather", ["unfinished", rows], [active], axis=0),
                    *[node("Gather", [name, rows], [prefix + name], axis=0) for name in _CROSS],
                ]
            )
        outputs = [prefix + key for key in ("token_out", "history_out", "active_out")]
        present = [prefix + f"present_{i}" for i in range(len(cache))]
        graph.node.append(
            node(
                "Loop",
                ["segment", condition, token, local, active, *cache],
                [*outputs, *present],
                body=_stage_body(template, prefix, cross),
            )
        )
        final = start + _SEGMENT == _LIMIT
        _, updated, live = outputs
        if not final:
            # 已全部结束时后续 Loop 执行零次，不能对短历史做 256 列 Gather。
            check = _check_repetition(*outputs)
            passthrough = helper.make_graph(
                [node("Identity", [live], ["keep"]), node("Identity", [updated], ["corrected"])],
                "finished",
                [],
                [info("keep", T.BOOL, [None]), info("corrected", T.INT64, [None, None])],
            )
            graph.node.extend(
                [
                    node("Cast", [live], [prefix + "flags"], to=T.INT64),
                    node("Concat", [prefix + "flags", "zeros3"], [prefix + "padded_flags"], axis=0),
                    node("ReduceMax", [prefix + "padded_flags"], [prefix + "any"], keepdims=0),
                    node("Cast", [prefix + "any"], [prefix + "check"], to=T.BOOL),
                    node(
                        "If", [prefix + "check"], [prefix + "keep", prefix + "safe"], then_branch=check, else_branch=passthrough
                    ),
                ]
            )
            live, updated = prefix + "keep", prefix + "safe"
        if start:
            # 只补齐本段实际生成的列数。空活跃集时增量为零，保留上一段的原始结果。
            result = "token_ids" if final else prefix + "result"
            graph.node.extend(
                [
                    node("Shape", [history], [prefix + "before"]),
                    node("Shape", [updated], [prefix + "after"]),
                    node("Sub", [prefix + "after", prefix + "before"], [prefix + "delta"]),
                    node("Gather", [prefix + "delta", "axes_one"], [prefix + "width"], axis=0),
                    node("Concat", ["zeros3", prefix + "width"], [prefix + "pads"], axis=0),
                    node("Pad", [history, prefix + "pads", "pad"], [prefix + "padded"]),
                    node("Unsqueeze", [rows, "axes_one"], [prefix + "indices"]),
                    node("ScatterND", [prefix + "padded", prefix + "indices", updated], [result]),
                ]
            )
            history = result
        else:
            history = updated
        if not final:
            selected = prefix + "selected"
            condition = prefix + "more"
            graph.node.extend(
                [
                    node("NonZero", [live], [prefix + "nonzero"]),
                    node("Squeeze", [prefix + "nonzero", "zero_index"], [selected]),
                    node("Gather", [rows, selected], [prefix + "rows"], axis=0),
                    node("Size", [selected], [prefix + "count"]),
                    node("Greater", [prefix + "count", "zero"], [condition]),
                ]
            )
            rows = prefix + "rows"
            cache = [prefix + f"past_{i}" for i in range(len(present))]
            for past, current in zip(cache, present, strict=True):
                graph.node.append(node("Gather", [current, selected], [past], axis=0))


def split_formula_model(source: Path, encoder_path: Path, decoder_path: Path) -> bool:
    """仅转换 MinerU 内嵌权重的 Plus-M 导出图，其他来源保留各自的原始推理契约。"""
    model = onnx.load(source, load_external_data=False)
    graph = model.graph
    if (
        graph.name != "PP-FormulaNet_plus-M_from_torch"
        or not graph.node
        or graph.node[-1].op_type != "Loop"
        or list(graph.node[-1].input[:5]) != ["trip_count", "initial_condition", "bos", "bos", "unfinished"]
        or len(graph.node[-1].input) != 5 + len(_CROSS)
    ):
        return False
    if any(onnx.external_data_helper.uses_external_data(t) for t in graph.initializer):
        return False
    boundary = next(i for i, n in enumerate(graph.node) if "image_shape" in n.output)
    cross = [helper.make_tensor_value_info(k, T.FLOAT, ["batch", 16, "memory", 32]) for k in _CROSS]
    encoder = helper.make_model(
        helper.make_graph(
            graph.node[:boundary],
            "encoder",
            graph.input,
            cross,
            [t for t in graph.initializer if t.name.startswith("encoder/")],
        ),
        opset_imports=model.opset_import,
        ir_version=model.ir_version,
    )
    onnx.save(encoder, encoder_path)
    del encoder
    onnx.checker.check_model(str(encoder_path))

    # 原图只用 image 的首维初始化解码状态，此处从第一份交叉注意力 K 取得同一个批宽。
    del graph.node[:boundary]
    graph.node[0].input[0] = _CROSS[0]
    del graph.input[:]
    graph.input.extend(cross)
    graph.name = "decoder"
    for i in reversed(range(len(graph.initializer))):
        name = graph.initializer[i].name
        if name.startswith("encoder/") or name in ("trip_count", "forced_iteration"):
            del graph.initializer[i]
    loop = graph.node.pop()
    _append_stages(graph, next(attr.g for attr in loop.attribute if attr.name == "body"))
    onnx.save(model, decoder_path)
    del model, graph
    onnx.checker.check_model(str(decoder_path))
    return True
