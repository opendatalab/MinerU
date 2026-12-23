# Copyright (c) Opendatalab. All rights reserved.
"""公式编码结果在 GPU 与 CPU 解码器间的精度转换。"""

from onnx import TensorProto as T, helper

__all__ = ["build_cross_kv_cast"]

_CROSS = [f"encoder/cross_{i}_{j}" for i in range(6) for j in range(2)]


def build_cross_kv_cast() -> bytes:
    """为 CPU 解码器构建无权重转换图，按编码器输出顺序一次升精度，仅转换有效行。"""
    shape = ["batch", 16, 144, 32]
    inputs = [helper.make_tensor_value_info(name, T.FLOAT16, shape) for name in _CROSS]
    outputs = [helper.make_tensor_value_info(name + "_fp32", T.FLOAT, shape) for name in _CROSS]
    nodes = [helper.make_node("Cast", [name], [name + "_fp32"], to=T.FLOAT) for name in _CROSS]
    graph = helper.make_graph(nodes, "cross_kv_cast", inputs, outputs)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9).SerializeToString()
