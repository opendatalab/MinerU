# Copyright (c) Opendatalab. All rights reserved.
"""从已验证的 MinerU 4.5 Plus-M 权重离线导出 25,600 行轻量模型或完整词表对照包。"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import yaml

from mineru.model._mfr_templates import digest
from mineru.model._release import manifest
from mineru.model.mfr.plus_m_lite import DRAFT_FILE, LiteVocabulary, validate_draft, validate_original_ids

if TYPE_CHECKING:
    import onnx

_MODEL = "PP-FormulaNet_plus-M"
_CONFIG = f"{_MODEL}_inference.yml"
_PREFIX = "MFR/pp_formulanet_plus_m/"
_TORCH_VOCAB = ("head.decoder.model.decoder.embed_tokens.weight", "head.decoder.lm_head.weight")


def _original_ids() -> np.ndarray:
    """按原 ID 升序展开冻结位图，每字节从低位到高位依次对应八个原词条。"""
    path = Path(__file__).with_name("data") / "plus_m_25600.hex"
    mask = np.frombuffer(bytes.fromhex(path.read_text(encoding="ascii")), dtype=np.uint8)
    ids = np.flatnonzero(np.unpackbits(mask, bitorder="little")).astype("<i4")
    validate_original_ids(ids)
    return ids


def _export_config(source: Path, target: Path) -> None:
    """保留完整推理配置，用 JSON 避免每次启动都解析含五万个词条的 YAML。"""
    data = yaml.safe_load((source / _CONFIG).read_bytes())
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    decoded = json.loads(encoded)
    vocab = decoded["PostProcess"]["character_dict"]["fast_tokenizer_file"]["model"]["vocab"]
    if decoded != data or sorted(vocab.values()) != list(range(50000)):
        raise ValueError("Invalid Plus-M configuration or vocabulary")
    (target / f"{_MODEL}_inference.json").write_bytes(encoded)


def pack_channels(values: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """合并卷积中数值全零的重复通道，保留一条零通道和每个原始位置的索引。"""
    indices = {}
    if values.ndim == 4:
        for axis in (0, 1):
            keep = np.any(values != 0, axis=tuple(i for i in range(4) if i != axis))
            zeros = np.flatnonzero(~keep)
            if len(zeros) < 2:
                continue
            keep[zeros[0]] = True
            positions = keep.cumsum(dtype=np.int32) - 1
            positions[zeros] = positions[zeros[0]]
            reduced = values.compress(keep, axis=axis)
            if reduced.nbytes + positions.nbytes + 256 < values.nbytes:
                if not np.array_equal(np.take(reduced, positions, axis=axis), values):
                    raise ValueError("Plus-M channel packing changed a weight")
                values = reduced
                indices[axis] = positions
    return values, indices


def _half(values: np.ndarray) -> np.ndarray:
    """与原 GPU 运行时一样转为 FP16，并拒绝溢出和非有限数。"""
    result = values.astype(np.float16)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite Plus-M FP16 weights")
    return result


def _export_torch(source: Path, target: Path, ids: np.ndarray | None) -> None:
    """输入嵌入与输出投影同时选行，保留其余状态字典及整数缓冲。"""
    import torch
    from safetensors.torch import save_file

    weights = torch.load(source / f"{_MODEL}.pth", map_location="cpu", weights_only=True, mmap=True)
    packed = {}
    for name, tensor in weights.items():
        if not tensor.is_floating_point():
            packed[name] = tensor
            continue
        values, indices = pack_channels(_half(tensor.numpy()))
        packed[name] = torch.from_numpy(values)
        for axis, positions in indices.items():
            packed[f"{name}.index{axis}"] = torch.from_numpy(positions)
    for name in _TORCH_VOCAB:
        if packed[name].shape != (50000, 512):
            raise ValueError(f"Unexpected Plus-M vocabulary: {name}")
        if ids is not None:
            packed[name] = packed[name].index_select(0, torch.from_numpy(ids))
    version = "mineru-plus-m-v2" if ids is not None else "mineru-plus-m-v1"
    save_file(packed, target / f"{_MODEL}.safetensors", metadata={"format": version})


def _correction_table(*, ulp: bool) -> onnx.TensorProto:
    """低四位和高四位分别修正相邻的两个权重，按图选择以 FP32 间距计的偏移量或相对倍率。"""
    from onnx import numpy_helper

    levels = (np.arange(256)[:, None] >> [0, 4]) & 15
    ratio = (levels - 8) * 512.0 if ulp else 1.0 + (levels - 8) / (1 << 14)
    return numpy_helper.from_array(ratio.astype(np.float32), "lite_ratio")


def _restore_cpu(
    name: str,
    packed: str,
    output: str,
    source: np.ndarray,
    half: np.ndarray,
    indices: dict[int, np.ndarray],
    *,
    ulp: bool,
) -> tuple[list[onnx.TensorProto], list[onnx.NodeProto]]:
    """保存四位舍入修正，建会话时折叠为 FP32 权重。两位修正会使部分长推导式改变系数。"""
    from onnx import TensorProto as T, helper, numpy_helper

    for axis, positions in indices.items():
        _, retained = np.unique(positions, return_index=True)
        source = np.take(source, retained, axis=axis)
    base = half.astype(np.float32)
    if ulp:
        # 还原以 FP16 间距为单位的偏差，小于最小正规数时仍用固定的次正规间距。
        power = np.frexp(np.maximum(np.abs(base), 2.0**-14))[1]
        delta = np.ldexp(source - base, 15 - power)
    else:
        delta = np.divide(source - base, base, out=np.zeros_like(base), where=base != 0) * (1 << 14)
    codes = (np.rint(delta.ravel()) + 8).clip(0, 15).astype(np.uint8)
    pairs = codes[::2].copy()
    pairs[: codes.size // 2] |= codes[1::2] << 4
    constants = [
        numpy_helper.from_array(pairs, name + ".q"),
        numpy_helper.from_array(np.array(half.shape, dtype=np.int64), name + ".shape"),
    ]
    data = name + ".pairs"
    nodes = [
        helper.make_node("Cast", [packed], [name + ".base"], to=T.FLOAT),
        helper.make_node("Cast", [name + ".q"], [name + ".idx"], to=T.INT32),
        helper.make_node("Gather", ["lite_ratio", name + ".idx"], [data], axis=0),
    ]
    if codes.size % 2:
        # 压缩卷积的元素个数可能未对齐，移除最后一个字节中的空位。
        constants.extend(
            [
                numpy_helper.from_array(np.array([-1], dtype=np.int64), name + ".flatshape"),
                numpy_helper.from_array(np.array([0], dtype=np.int64), name + ".start"),
                numpy_helper.from_array(np.array([codes.size], dtype=np.int64), name + ".stop"),
            ]
        )
        nodes.append(helper.make_node("Reshape", [data, name + ".flatshape"], [name + ".flat"]))
        data = name + ".valid"
        nodes.append(helper.make_node("Slice", [name + ".flat", name + ".start", name + ".stop"], [data]))
    nodes.append(helper.make_node("Reshape", [data, name + ".shape"], [name + ".gain"]))
    if ulp:
        # 取绝对值且下限为最小 FP16 正规数。乘以 5/8 × 2^-23 得到 [0.625, 1.25) 个 FP32 间距，
        # 因此加回后恰好舍入到下一个 FP32 数，二者之差就是所需的间距。
        # FP16 正规间距为 FP32 的 8192 倍，修正步长为其 1/16，512 已并入查表。
        constants.extend(
            [
                numpy_helper.from_array(np.array(2**-14, np.float32), name + ".minimum"),
                numpy_helper.from_array(np.array(0.625 * 2**-23, np.float32), name + ".epsilon"),
            ]
        )
        nodes.extend(
            [
                helper.make_node("Abs", [name + ".base"], [name + ".abs"]),
                helper.make_node("Max", [name + ".abs", name + ".minimum"], [name + ".mag"]),
                helper.make_node("Mul", [name + ".mag", name + ".epsilon"], [name + ".inc"]),
                helper.make_node("Add", [name + ".mag", name + ".inc"], [name + ".next"]),
                helper.make_node("Sub", [name + ".next", name + ".mag"], [name + ".ulp"]),
                helper.make_node("Mul", [name + ".ulp", name + ".gain"], [name + ".correction"]),
                helper.make_node("Add", [name + ".base", name + ".correction"], [output]),
            ]
        )
    else:
        nodes.append(helper.make_node("Mul", [name + ".base", name + ".gain"], [output]))
    return constants, nodes


def _reduce_logits_copy(body: onnx.GraphProto) -> None:
    """先取 ArgMax，再取该步 ID，避免逐步复制整张分数表。"""
    from onnx import helper

    # 输入清单锁定的 Plus-M 每步只生成一个位置。Gather 取位置，ArgMax 取词，两者作用在不同轴。
    pos = next(i for i, node in enumerate(body.node) if node.op_type == "ArgMax")
    gather, argmax = body.node[pos - 1 : pos + 1]
    if gather.op_type != "Gather" or gather.output[0] != argmax.input[0] or gather.attribute[0].i != 1:
        raise ValueError("Unexpected Plus-M logits graph")
    select = helper.make_node("ArgMax", [gather.input[0]], ["lite_argmax"], axis=-1, keepdims=0)
    result = helper.make_node("Gather", ["lite_argmax", gather.input[1]], [argmax.output[0]], axis=1)
    gather.CopyFrom(select)
    argmax.CopyFrom(result)


def _restore_zero_signs(graph: onnx.GraphProto, masks: dict[str, tuple[np.ndarray, tuple[int, ...]]]) -> None:
    """AMD 的半精度卷积对零的符号敏感，用每元素一位的掩码在常量折叠时恢复原始位型。"""
    from onnx import TensorProto as T, helper, numpy_helper

    # 只对需要翻转的零乘以 -1，其余权重乘以 +1。按字节查表，一次取出八个符号。
    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little")
    graph.initializer.append(numpy_helper.from_array(1 - bits.astype(np.float32) * 2, "lite_signs"))
    nodes = list(graph.node)
    del graph.node[:]
    for node in nodes:
        key = node.output[0]
        if key not in masks:
            graph.node.append(node)
            continue
        codes, shape = masks.pop(key)
        if node.op_type != "Gather" or codes.size * 8 != np.prod(shape):
            raise ValueError(f"Unexpected Plus-M convolution layout: {key}")
        node.output[0] = key + ".folded"
        graph.node.append(node)
        graph.initializer.extend(
            [
                numpy_helper.from_array(codes, key + ".bits"),
                numpy_helper.from_array(np.array(shape, dtype=np.int64), key + ".size"),
            ]
        )
        graph.node.extend(
            [
                helper.make_node("Cast", [key + ".bits"], [key + ".idx"], to=T.INT32),
                helper.make_node("Gather", ["lite_signs", key + ".idx"], [key + ".values"], axis=0),
                helper.make_node("Reshape", [key + ".values", key + ".size"], [key + ".sign"]),
                helper.make_node("Cast", [key + ".folded"], [key + ".floats"], to=T.FLOAT),
                helper.make_node("Mul", [key + ".floats", key + ".sign"], [key + ".orig"]),
                helper.make_node("Cast", [key + ".orig"], [key], to=T.FLOAT16),
            ]
        )
    if masks:
        raise ValueError("Missing Plus-M convolution channel mapping")


def _share_weights(
    model: onnx.ModelProto, data: Path, locations: dict[str, tuple[int, int, bytes]], *, ulp: bool = False
) -> None:
    """两张标准图共用一份矩阵数据，常量 Gather 和 Cast 只依赖权重，可在建会话时折叠。"""
    import onnx
    from onnx import TensorProto as T, helper, numpy_helper

    graph = model.graph
    nodes, maps, residuals = [], [], []
    signs = {}
    with data.open("ab") as stream:
        for tensor in graph.initializer:
            if tensor.data_type not in (T.FLOAT, T.FLOAT16) or len(tensor.dims) not in (2, 4):
                continue
            original, dtype = tensor.name, tensor.data_type
            source = numpy_helper.to_array(tensor)
            values, indices = pack_channels(_half(source))
            if dtype == T.FLOAT16 and indices:
                # 数值全零的通道可以共用，但 +0/-0 的分布不一定相同。
                restored = np.signbit(values)
                for axis, positions in reversed(indices.items()):
                    restored = np.take(restored, positions, axis=axis)
                changed = np.signbit(source) != restored
                if changed.any():
                    signs[original] = np.packbits(changed, bitorder="little"), source.shape
            checksum = hashlib.sha256(values).digest()
            if original not in locations:
                stream.write(bytes(-stream.tell() % 64))
                locations[original] = (stream.tell(), values.nbytes, checksum)
                stream.write(values)
            offset, size, expected = locations[original]
            if expected != checksum:
                raise ValueError(f"Inconsistent Plus-M graph weights: {original}")

            # 从还原后的原名向前构造压缩轴的 Gather，最终按相反顺序执行。
            name = original
            for axis, positions in indices.items():
                packed = f"{original}.compact{axis}"
                index = f"{original}.index{axis}"
                maps.append(numpy_helper.from_array(positions, index))
                nodes.append(helper.make_node("Gather", [packed, index], [name], axis=axis))
                name = packed
            if dtype == T.FLOAT:
                output, name = name, original + ".half"
                constants, operations = _restore_cpu(original, name, output, source, values, indices, ulp=ulp)
                residuals.extend(constants)
                nodes.extend(reversed(operations))
            tensor.CopyFrom(numpy_helper.from_array(values, name))
            onnx.external_data_helper.set_external_data(tensor, location=data.name, offset=offset, length=size)
            tensor.ClearField("raw_data")
    graph.initializer.extend(maps)
    if residuals:
        graph.initializer.append(_correction_table(ulp=ulp))
    graph.initializer.extend(residuals)
    original_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(reversed(nodes))
    graph.node.extend(original_nodes)
    if signs:
        _restore_zero_signs(graph, signs)


def _compact_decoder(graph: onnx.GraphProto, ids: np.ndarray) -> None:
    """在打包舍入修正前裁剪嵌入行和投影列，确保 CPU、GPU 两张图严格对齐。"""
    from onnx import numpy_helper

    axes = {"decoder/decoder.model.decoder.embed_tokens.weight": 0, "decoder/onnx::MatMul_1680": 1}
    for tensor in graph.initializer:
        if tensor.name not in axes:
            continue
        axis = axes.pop(tensor.name)
        if tensor.dims[axis] != 50000 or tensor.dims[1 - axis] != 512:
            raise ValueError(f"Unexpected Plus-M vocabulary: {tensor.name}")
        values = np.take(numpy_helper.to_array(tensor), ids, axis=axis)
        tensor.CopyFrom(numpy_helper.from_array(values, tensor.name))
    if axes:
        raise ValueError(f"Missing Plus-M vocabulary matrices: {sorted(axes)}")


def _guard_spacing(body: onnx.GraphProto, patterns: np.ndarray) -> None:
    """续写段中点仅检查纯间距循环，复用原图的 EOS、活跃行与缓存处理，不增加分段。"""
    from onnx import TensorProto as T, helper, numpy_helper

    node = helper.make_node
    index = next(i for i, op in enumerate(body.node) if op.output[0] == "next_ids")
    if list(body.node[index].input) != ["active", "predicted", "pad"]:
        raise ValueError("Unexpected Plus-M continuation graph")
    output = helper.make_tensor_value_info("checked", T.INT64, [None])
    # 计入本步尚未写入的预测，窗口总长 256。其余步仅传递预测，不在循环内反复复制历史。
    check = helper.make_graph(
        [
            node("Slice", ["history", "recent_start", "tail_end", "axes_one"], ["recent_ids"]),
            node("Unsqueeze", ["predicted", "axes_one"], ["proposed"]),
            node("Concat", ["recent_ids", "proposed"], ["combined"], axis=1),
            node("Unsqueeze", ["combined", "axes_one"], ["window"]),
            node("Equal", ["window", "spacing"], ["same"]),
            node("Cast", ["same"], ["matches"], to=T.INT32),
            node("ReduceMin", ["matches"], ["exact"], axes=[2], keepdims=0),
            node("ReduceMax", ["exact"], ["either"], axes=[1], keepdims=0),
            node("Cast", ["either"], ["looping"], to=T.BOOL),
            node("Where", ["looping", "eos", "predicted"], ["checked"]),
        ],
        "spacing_check",
        [],
        [output],
        [numpy_helper.from_array(patterns, "spacing"), numpy_helper.from_array(np.array([-255], np.int64), "recent_start")],
    )
    keep = helper.make_graph([node("Identity", ["predicted"], ["checked"])], "pass", [], [output])
    body.initializer.append(numpy_helper.from_array(np.array(255, np.int64), "halfway"))
    body.node[index].input[1] = "guarded"
    body.node.insert(index, node("Equal", ["iteration", "halfway"], ["midpoint"]))
    body.node.insert(index + 1, node("If", ["midpoint"], ["guarded"], then_branch=check, else_branch=keep))


def _export_onnx(source: Path, target: Path, ids: np.ndarray | None) -> None:
    """保留原版 CPU 分段循环和 NVIDIA 单步图，GPU 直接加载半精度图，无需缓存第二份权重。"""
    import onnx

    from mineru.model.mfr.onnx_graph import convert_fp16_decoder, convert_fp16_encoder

    for stem, convert in (("encoder", convert_fp16_encoder), ("decoder", convert_fp16_decoder)):
        src = source / f"{stem}.onnx"
        gpu = target / f"{stem}.fp16.onnx"
        convert(src, gpu)
        locations = {}
        for path in (src, gpu):
            model = onnx.load(path, load_external_data=False)
            if stem == "decoder" and ids is not None:
                _compact_decoder(model.graph, ids)
            if stem == "decoder" and path == src:
                patterns = LiteVocabulary(ids).spacing_patterns()
                loops = [node for node in model.graph.node if node.op_type == "Loop"]
                for index, loop in enumerate(loops):
                    body = loop.attribute[0].g
                    _reduce_logits_copy(body)
                    if index and patterns is not None:
                        _guard_spacing(body, patterns)
            _share_weights(model, target / f"{stem}.data", locations, ulp=ids is not None and stem == "decoder")
            onnx.save_model(model, target / path.name)
            onnx.checker.check_model(str(target / path.name))
            del model


def export(source: Path, output: Path, backend: str, *, full_vocab: bool = False) -> None:
    """只转换随包清单中已校验的模型，在独立目录生成全部文件，成功后一次发布。"""
    if backend not in {"torch", "onnx"}:
        raise ValueError(f"Unknown backend: {backend}")
    specs = manifest(f"MinerU-4.5_models_{backend}")
    files = [key.removeprefix(_PREFIX) for key in specs if key.startswith(_PREFIX)]
    for name in files:
        path = source / name
        size, sha = specs[_PREFIX + name]
        if not path.is_file() or path.stat().st_size != size or digest(path) != sha:
            raise ValueError(f"Unexpected source Plus-M file: {path}")
    output.mkdir(parents=True, exist_ok=True)
    folder = output / backend
    if folder.exists():
        raise FileExistsError(folder)
    with TemporaryDirectory(dir=output) as tmp:
        target = Path(tmp) / backend
        target.mkdir()
        _export_config(source, target)
        ids = None if full_vocab else _original_ids()
        if ids is not None:
            np.save(target / "original_ids.npy", ids, allow_pickle=False)
        if backend == "torch":
            _export_torch(source, target, ids)
            if ids is not None:
                shutil.copyfile(Path(__file__).with_name("data") / DRAFT_FILE, target / DRAFT_FILE)
        else:
            _export_onnx(source, target, ids)
        # 以文件名字符串排序，避免 WindowsPath 与 PosixPath 的大小写排序规则不同。
        checks = {file.name: digest(file) for file in target.iterdir()}
        if DRAFT_FILE in checks:
            validate_draft(checks)
        (target / "sha256.json").write_bytes(json.dumps(checks, indent=2, sort_keys=True).encode())
        target.rename(folder)
    print(backend, folder, sum(path.stat().st_size for path in folder.iterdir()), "bytes")


def main() -> None:
    """可只导出所需后端，不下载模型或覆盖现有权重。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch", type=Path, help="包含原版 .pth 及配置的目录")
    parser.add_argument("--onnx", type=Path, help="包含原版双图及配置的目录")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full-vocab", action="store_true", help="导出 50,000 行完整词表对照包")
    args = parser.parse_args()
    if not (args.torch or args.onnx):
        parser.error("specify --torch or --onnx")
    for backend, source in (("torch", args.torch), ("onnx", args.onnx)):
        if source:
            export(source, args.output, backend, full_vocab=args.full_vocab)


if __name__ == "__main__":
    main()
