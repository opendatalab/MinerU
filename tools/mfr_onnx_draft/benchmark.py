"""用 Basic 真实裁图测量整条识别路径。每个配置单独启动进程，不计读盘、建图和首次预热。"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image


class Recording:
    """按实际解码顺序保存输出，以便比较首个 EOS 之前的全部 token。"""

    def __init__(self, decoder: Any) -> None:
        """同时支持 CPU 会话和 GPU 解码器的同步调用。"""
        self.decoder = decoder
        self.batches = []
        self.seconds = []
        self.calls = []

    def get_providers(self) -> list[str]:
        """保留原有编码解码流水线判断。"""
        return self.decoder.get_providers()

    def decode(self, feeds: dict[str, np.ndarray]) -> np.ndarray:
        """记录 GPU 解码结果，计时包含绑定和同步。"""
        t = time.perf_counter()
        ids = self.decoder.decode(feeds)
        self.seconds.append(time.perf_counter() - t)
        self.batches.append(ids)
        if hasattr(self.decoder, "last_calls"):
            self.calls.append(self.decoder.last_calls)
        return ids

    def run(self, names: list[str] | None, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        """记录 CPU Loop 结果，不更改工作线程和返回值。"""
        t = time.perf_counter()
        out = self.decoder.run(names, feeds)
        self.seconds.append(time.perf_counter() - t)
        self.batches.append(out[0])
        return out


def selected(ep: str) -> tuple[Any, str]:
    """使用项目的适配器选择规则，并在 Windows 检查交互桌面。"""
    from mineru.model.runtime.device_types import OnnxSelection

    if ep == "cpu":
        return OnnxSelection(), "cpu"
    if ep == "webgpu" and sys.platform == "linux":
        from mineru.model.runtime.webgpu import discover_webgpu_devices, select_webgpu_device

        device = select_webgpu_device(discover_webgpu_devices())
        if device is None:
            raise RuntimeError("No eligible Linux WebGPU device")
        return OnnxSelection("gpu", device, "configured_gpu", ep), str(device)
    from mineru.model.runtime.webgpu import windows_webgpu_device
    from mineru.model.runtime.windows_gpu import discover_gpus, preferred_gpu

    sid = ctypes.c_ulong()
    ctypes.windll.kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(sid))
    if sid.value == 0:
        raise RuntimeError("GPU test requires interactive desktop")
    gpu = preferred_gpu(discover_gpus(classify=True))
    adapter = windows_webgpu_device(gpu) if ep == "webgpu" else gpu
    return OnnxSelection("gpu", adapter, "configured_gpu", ep), gpu.name


def setup(args: argparse.Namespace) -> tuple[Any, Recording, dict[str, Any]]:
    """使用当前 Lite 加载器和原生编码器，仅在显式请求时替换解码图。"""
    from mineru.model.mfr.plus_m_lite import load_plus_m_lite
    from mineru.model.runtime.device_state import model_device_scope
    from mineru.model.runtime.device_types import RuntimeDevice
    from mineru.model.runtime.onnx import create_ort_session

    selection, device = selected(args.ep)
    if args.force_ep:
        selection = replace(selection, reason="explicit_backend")
    graph = args.graphs / (args.mode + ".onnx")
    if args.gpu and args.mode not in ("base", "auto"):
        from .gpu_decoder import load_gpu_draft

        net = load_gpu_draft(args.model, graph, selection)
    else:
        with model_device_scope(RuntimeDevice(selection)):
            net = load_plus_m_lite(str(args.model), "onnx")
    gpu = net._gpu_decoder is not None
    if gpu != args.gpu:
        raise RuntimeError(f"Wrong decoder route: {device} gpu={gpu}")
    if args.mode == "auto":
        if not net._draft or (not gpu and net._cpu_draft is None):
            raise RuntimeError("Expected a deployed ONNX draft package")
    elif net._draft:
        raise RuntimeError("Single-step and experimental comparisons require the original Lite package")
    elif args.mode != "base" and not gpu:
        net._decoder_session = create_ort_session(str(graph), intra_op_num_threads=net._intra_op_num_threads)
    decoder_session = net._decoder_session
    rec = Recording(net._gpu_decoder if gpu else net._cpu_draft or decoder_session)
    if gpu:
        net._gpu_decoder = rec
    elif net._cpu_draft is not None:
        net._cpu_draft = rec
    else:
        net._decoder_session = rec
    meta = {"ort": ort.__version__, "device": device, "ep": args.ep, "mode": args.mode}
    if args.mode == "auto":
        if gpu and args.ep == "dml" and net._prefer_webgpu:
            meta["preferred"] = "webgpu"
        meta["decoder"] = type(rec.decoder).__name__
        meta["draft_steps"] = rec.decoder.width - 1 if gpu and hasattr(rec.decoder, "width") else getattr(rec.decoder, "k", 0)
        meta["single_encoder"] = net._encode_singly
        meta["encoder_workers"] = net._encoder_workers
        meta["pipeline"] = net._can_pipeline()
    if not gpu:
        meta["threads"] = decoder_session.get_session_options().intra_op_num_threads
    else:
        with rec.decoder.session.locked_session() as session:
            meta["threads"] = session.get_session_options().intra_op_num_threads
    if args.ep == "cpu":
        meta["encoder_threads"] = net.session.get_session_options().intra_op_num_threads
    else:
        with net.session.locked_session() as session:
            meta["encoder_threads"] = session.get_session_options().intra_op_num_threads
    return net, rec, meta


def check(net: Any, rec: Recording, ep: str, gpu: bool) -> list[str]:
    """前后均确认编码和解码未发生整会话回退。"""
    expected = {"cpu": "CPUExecutionProvider", "dml": "DmlExecutionProvider", "webgpu": "WebGpuExecutionProvider"}[ep]
    if gpu and net._gpu_decoder is not rec:
        raise RuntimeError("GPU decoder fell back")
    dec = rec.decoder.session if gpu or net._cpu_draft is not None else rec.decoder
    route = [net.session.get_providers()[0], dec.get_providers()[0]]
    if route != [expected, expected if gpu else "CPUExecutionProvider"]:
        raise RuntimeError(route)
    return route


def main() -> None:
    """核对每张图的 RGB 摘要，跨页排序和去灰均走原有 batch_predict。"""
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("src", "model", "graphs", "raw", "samples", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("ep", choices=["cpu", "dml", "webgpu"])
    p.add_argument("mode")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--force-ep", action="store_true", help="直接测量指定的 EP，不启用公式模型的自动优选")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    valid = {"fast-k2", "fast-k4", "aligned-k2", "aligned-k4", "sync-k2"} if args.gpu else {"cpu-k2", "cpu-k4"}
    if args.mode not in ("base", "auto") and args.mode not in valid:
        p.error("Unsupported mode for selected decoder")
    sys.path.insert(0, str(args.src.resolve()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cfg = args.out.with_suffix(".yaml")
    if not cfg.exists():
        cfg.write_text("model:\n  source: local\n", encoding="utf8")
    os.environ.update(
        MINERU_CONFIG=str(cfg.resolve()), MINERU_MODEL_SOURCE="local", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
    )
    start = time.perf_counter()
    net, rec, info = setup(args)
    info["setup"] = time.perf_counter() - start
    jobs = json.loads(args.samples.read_bytes())[: args.limit]
    images = []
    boxes = []
    for j in jobs:
        x = np.array(Image.open(args.raw / j["name"]).convert("RGB"))
        if hashlib.sha256(x.tobytes()).hexdigest() != j["raw"]:
            raise ValueError(j["name"])
        images.append(x)
        boxes.append([{"label": "display_formula", "bbox": [0, 0, x.shape[1], x.shape[0]]}])
    info.update(
        route=check(net, rec, info.get("preferred", args.ep), args.gpu),
        n=len(jobs),
        raw=hashlib.sha256("".join(j["raw"] for j in jobs).encode()).hexdigest(),
    )
    print("START", info, flush=True)
    start = time.perf_counter()
    net.batch_predict(boxes[:8], images[:8], batch_size=8)
    info["warmup"] = time.perf_counter() - start
    rec.batches.clear()
    rec.seconds.clear()
    rec.calls.clear()
    times = []
    cpu_times = []
    text = []
    cuts = {104: [0, 40, 96, 104], 128: [0, 64, 128]}.get(len(jobs), [0, len(jobs)])
    for i, j in zip(cuts, cuts[1:]):
        cpu_start = time.process_time()
        t = time.perf_counter()
        values = net.batch_predict(boxes[i:j], images[i:j], batch_size=8)
        times.append(time.perf_counter() - t)
        cpu_times.append(time.process_time() - cpu_start)
        text.extend(x[0]["latex"] for x in values)
        print("BLOCK", i, j, round(times[-1], 3), flush=True)
    check(net, rec, info.get("preferred", args.ep), args.gpu)
    rows = []
    for batch in rec.batches:
        for row in batch:
            eos = np.flatnonzero(row == 2)
            if not len(eos) or row[0] != 0 or eos[0] > 2560:
                raise ValueError("Bad EOS or BOS")
            rows.append(row[: eos[0] + 1].tolist())
    if len(rows) != len(jobs) or len(text) != len(jobs):
        raise RuntimeError("Missing formula")
    info.update(
        times=times,
        total=sum(times),
        cpu_times=cpu_times,
        mean_cores=sum(cpu_times) / sum(times),
        decode=sum(rec.seconds),
        batches=rec.seconds,
        calls=rec.calls,
        lengths=[len(row) - 1 for row in rows],
    )
    print("END", info["mode"], info["total"], info["decode"], max(info["lengths"]), flush=True)
    args.out.write_text(json.dumps(dict(info, tokens=rows, latex=text), ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
