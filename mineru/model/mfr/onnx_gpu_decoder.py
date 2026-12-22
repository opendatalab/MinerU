# Copyright (c) Opendatalab. All rights reserved.
"""Plus-M 固定批宽的 FP16 单步和草稿验证，常驻 GPU 的缓存只在有效位置参与计算。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from onnx import TensorProto as T, helper
import onnxruntime as ort

from ..runtime.onnx import DirectMLSession, WebGPUSession, create_ort_session
from ..runtime.webgpu import WebGPUDevice
from ..runtime.windows_gpu import GpuAdapter
from .onnx_draft import LIMIT, commit_block

__all__ = ["FP16Decoder", "FP16BlockDecoder"]

_BATCH = 8


class FP16Decoder:
    """在同一适配器上复用 12 块自注意力缓存，按真实行数返回结果。"""

    def __init__(self, path: Path, adapter: GpuAdapter | WebGPUDevice, *, spacing: np.ndarray | None = None) -> None:
        """沿用编码器选中的设备，避免多卡机器的缓存被分配到默认适配器。"""
        self.ep = "dml" if isinstance(adapter, GpuAdapter) else "webgpu"
        self._spacing = spacing
        self.session = self._session(str(path), adapter)
        if not isinstance(self.session, (DirectMLSession, WebGPUSession)):
            raise RuntimeError("Expected a GPU session for FP16 decoding")
        self.buffers: dict[str, ort.OrtValue] = {}
        self.names = [f"{i}_{j}" for i in range(6) for j in range(2)]
        self.upload = {}
        if isinstance(adapter, GpuAdapter) and adapter.index != 0:
            self.upload = {rank: self._create_upload_session(adapter, rank) for rank in (3, 4)}

    @staticmethod
    def _session(source: str | bytes, adapter: GpuAdapter | WebGPUDevice) -> DirectMLSession | WebGPUSession:
        """单步模型的解码图和上传图沿用既有会话设置。"""
        return create_ort_session(source, adapter=adapter, model_kind="mfr")

    def _create_upload_session(self, adapter: GpuAdapter, rank: int) -> DirectMLSession:
        """非默认 DirectML 设备由绑定同一 DXGI 索引的 Identity 会话分配输出。"""
        x = helper.make_tensor_value_info("x", T.FLOAT16, [None] * rank)
        y = helper.make_tensor_value_info("y", T.FLOAT16, [None] * rank)
        model = helper.make_model(
            helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "upload", [x], [y]),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        session = self._session(model.SerializeToString(), adapter)
        if not isinstance(session, DirectMLSession):
            raise RuntimeError("Expected a DirectML upload session")
        return session

    def _device(self, a: np.ndarray) -> ort.OrtValue:
        """交叉 KV 每批只上传一次，自注意力 KV 仅在首批初始化。"""
        if not self.upload:
            return ort.OrtValue.ortvalue_from_numpy(a, self.ep, 0)
        with self.upload[a.ndim].locked_session() as session:
            binding = session.io_binding()
            binding.bind_cpu_input("x", a)
            binding.bind_output("y", "dml", 0)
            session.run_with_iobinding(binding)
            binding.synchronize_outputs()
            result = binding.get_outputs()[0]
            if result.device_name().lower() != "dml":
                raise RuntimeError("DirectML transfer failed")
            return result

    def decode(self, feeds: dict[str, np.ndarray]) -> np.ndarray:
        """从绑定到生成结束持有会话锁，防止并发覆盖缓存。"""
        with self.session.locked_session() as session:
            return self._generate(session, feeds)

    def _bind_cache(self, binding: ort.IOBinding, feeds: dict[str, np.ndarray], width: int) -> list[ort.OrtValue]:
        """所有位置的写入共用同一层缓存，返回上传的输入以保持其在整个解码期有效。"""
        count = len(feeds["encoder/cross_0_0"])
        memory = []
        for suffix in self.names:
            name = "encoder/cross_" + suffix
            a = np.zeros([_BATCH, 144, 512], np.float16)
            a[:count] = feeds[name].transpose(0, 2, 1, 3).reshape(count, 144, 512)
            if not np.isfinite(a).all():
                raise ArithmeticError("Nonfinite KV")
            memory.append(self._device(a))
            binding.bind_ortvalue_input(name + "_mem", memory[-1])
            if suffix not in self.buffers:
                self.buffers[suffix] = self._device(np.zeros((_BATCH, 16, LIMIT, 32), np.float16))
            binding.bind_ortvalue_input("past_" + suffix, self.buffers[suffix])
            name = "decoder/present_" + suffix
            for i in range(width - 1):
                binding.bind_ortvalue_output(f"{name}.p{i}", self.buffers[suffix])
            binding.bind_ortvalue_output(name, self.buffers[suffix])
        return memory

    def _generate(self, session: ort.InferenceSession, feeds: dict[str, np.ndarray]) -> np.ndarray:
        """用每行有效长度隔离旧缓存。只上传一次交叉注意力输入，每步回读预测。"""
        count = len(feeds["encoder/cross_0_0"])
        if not 1 <= count <= _BATCH:
            raise ValueError("Expected one to eight formulas")
        binding = session.io_binding()
        result = np.empty((_BATCH, 1), np.int64)
        binding.bind_output("ids", "cpu", 0, np.int64, result.shape, result.ctypes.data)
        _memory = self._bind_cache(binding, feeds, 1)
        active = np.ones(count, bool)
        ids = np.ones((count, LIMIT + 1), np.int64)
        ids[:, 0] = 0
        tok = np.ones((_BATCH, 1), np.int64)
        pos = np.empty((1, 1), np.int64)
        lens = np.empty(_BATCH, np.int32)
        total = np.empty(1, np.int32)
        for step in range(1, LIMIT + 1):
            tok[:count, 0] = ids[:, step - 1]
            pos.fill(step + 1)
            lens.fill(step - 1)
            total.fill(step)
            for key, data in (("token", tok), ("pos", pos), ("lens", lens), ("total", total)):
                binding.bind_cpu_input(key, data)
            binding.synchronize_inputs()
            session.run_with_iobinding(binding)
            binding.synchronize_outputs()
            ids[active, step] = result[:count, 0][active] if step < LIMIT else 2
            active &= ids[:, step] != 2
            if step % 512 == 0:
                for j in np.flatnonzero(active):
                    seq = ids[j, step - 255 : step + 1]
                    if any(np.array_equal(seq[p:], seq[:-p]) for p in range(1, 33)):
                        ids[j, step] = 2
                        active[j] = False
            elif self._spacing is not None and step > 512 and step % 256 == 0:
                # 段中只截断纯间距循环，周期矩阵和普通长推导仍交给原有的段末检查。
                tail = ids[:, None, step - 255 : step + 1]
                stop = active & np.all(tail == self._spacing, axis=2).any(axis=1)
                ids[stop, step] = 2
                active[stop] = False
            if not active.any():
                return ids[:, : step + 1].copy()
        raise RuntimeError("Decoder failed to stop")


class FP16BlockDecoder(FP16Decoder):
    """复用项目的 GPU 会话锁、设备选择和缓存分配，拒绝的后缀下轮覆盖。"""

    @staticmethod
    def _session(source: str | bytes, adapter: GpuAdapter | WebGPUDevice) -> DirectMLSession | WebGPUSession:
        """GPU 草稿图和非默认卡的上传图仅保留一个 CPU 调用线程。"""
        return create_ort_session(source, adapter=adapter, model_kind="mfr", intra_op_num_threads=1, inter_op_num_threads=1)

    def __init__(self, path: Path, adapter: GpuAdapter | WebGPUDevice, *, spacing: np.ndarray | None) -> None:
        """由图的固定输入宽度决定每次最多验证多少个位置。"""
        super().__init__(path, adapter, spacing=spacing)
        with self.session.locked_session() as session:
            self.width = session.get_inputs()[0].shape[1]
            self.synchronized = session.get_inputs()[1].shape[0] == 1
            self.head_output = session.get_outputs()[-1].name
            if self.width not in (2, 3, 5) or session.get_outputs()[-1].shape != [8, self.width, self.width - 1]:
                raise ValueError("Expected a Plus-M GPU draft graph")
        self.last_calls = 0

    def _generate(self, session: ort.InferenceSession, feeds: dict[str, np.ndarray]) -> np.ndarray:
        """按位置把同层呈现缓存绑定在同一设备缓冲区，不回读 KV 或全词表 logits。"""
        count = len(feeds["encoder/cross_0_0"])
        if not 1 <= count <= 8:
            raise ValueError(count)
        w = self.width
        binding = session.io_binding()
        main = np.empty((8, w), np.int64)
        proposals = np.empty((8, w, w - 1), np.int32)
        for name, data in [("ids", main), (self.head_output, proposals)]:
            binding.bind_output(name, "cpu", 0, data.dtype, data.shape, data.ctypes.data)
        _memory = self._bind_cache(binding, feeds, w)
        rows = np.arange(count)
        tokens = np.ones((8, w), np.int64)
        tokens[:count, 0] = 0
        ids = np.ones((count, LIMIT + 1), np.int64)
        ids[:, 0] = 0
        active = np.ones(count, bool)
        cursor = np.zeros(8, np.int32)
        steps = np.arange(w, dtype=np.int32)[:, None]
        for step in range(1, LIMIT + 1):
            start = np.full_like(cursor, cursor.max()) if self.synchronized else cursor
            lens = np.minimum(start + steps, LIMIT - 1)
            total = lens.max(axis=1) + np.int32(1)
            pos = np.ascontiguousarray(lens.T, dtype=np.int64) + 2
            binding.bind_cpu_input("token", tokens)
            binding.bind_cpu_input("pos", pos[:1] if self.synchronized else pos)
            for i in range(w):
                binding.bind_cpu_input(f"lens{i}", lens[i])
                binding.bind_cpu_input(f"total{i}", total[i : i + 1])
            binding.synchronize_inputs()
            session.run_with_iobinding(binding)
            binding.synchronize_outputs()
            commit_block(
                ids,
                rows,
                cursor,
                active,
                tokens[:, :1],
                tokens[:, 1:],
                main,
                proposals,
                self._spacing,
                synchronized=self.synchronized,
            )
            if not active.any():
                self.last_calls = step
                return ids[:, : int(cursor.max()) + 1].copy()
        raise RuntimeError("Missing EOS")
