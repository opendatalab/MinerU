"""验证 API Server 与托管 Router 的空闲模型自动卸载、并发安全与按需重载。"""

from __future__ import annotations

import gc
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnx
import onnxruntime
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from mineru.config import get_config
from mineru.integrations.docvortex import build_metadata
from mineru.kit.main import app as kit_app
from mineru.kit.router.workers import ManagedLocalWorker, RouterSettings
from mineru.model.runtime import hybrid, memory, ownership
from mineru.model.runtime.ownership import runtime_document_scope
from mineru.model.vlm import runtime as vlm_runtime
from mineru.model.vlm.handles import RuntimeHandle
from mineru.parser import api_server
from mineru.parser.base import ParseResult
from mineru.parser.execution_limits import (
    DEFAULT_MODEL_IDLE_TIMEOUT_SECONDS,
    MODEL_IDLE_TIMEOUT_ENV,
    resolve_model_idle_timeout_seconds,
)
from mineru.types import MiddleJson, PageInfo
from mineru_vl_utils.vlm_client.base_client import EngineHealth


def _identity_model() -> bytes:
    """生成无需外部权重的微型 ONNX 模型，用真实原生会话验证回收与重载。"""
    value = onnx.helper.make_tensor_value_info("value", onnx.TensorProto.FLOAT, [1])
    output = onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1])
    graph = onnx.helper.make_graph([onnx.helper.make_node("Identity", ["value"], ["output"])], "identity", [value], [output])
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 9
    return model.SerializeToString()


def _parse_task(client: TestClient, content: bytes) -> None:
    """通过真实 V1 Tasks 创建、上传、执行与轮询流程完成单次文档解析。"""
    created = client.post(
        "/v1/tasks",
        json={"files": [{"file_name": "input.html", "bytes": len(content)}], "tier": "flash"},
    )
    assert created.status_code == 202, created.text
    receipt = created.json()
    upload = receipt["files"][0]["upload"]
    response = client.put(upload["url"], content=content, headers=upload["headers"])
    assert response.status_code == 200, response.text
    deadline = time.monotonic() + 5
    while True:
        response = client.get(f"/v1/tasks/{receipt['task_id']}")
        assert response.status_code == 200, response.text
        task = response.json()
        if task["status"] in {"completed", "failed", "canceled", "partial"}:
            assert task["status"] == "completed", task
            assert client.get(task["files"][0]["result_url"]).status_code == 200
            return
        assert time.monotonic() < deadline, task
        time.sleep(0.01)


def _wait_until(predicate: Any, *, timeout: float = 3.0) -> None:
    """在有限时间内等待后台异步卸载达成预期状态。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    assert predicate()


def _dummy_parse_result() -> ParseResult:
    """构造满足 V1 产物契约的最小解析结果，不引入外部文件或模型依赖。"""
    return ParseResult(
        MiddleJson(
            pages=[PageInfo(page_idx=0)],
            is_full_document=True,
            metadata={"file_suffix": "html", "producer": {"name": "mineru", "version": "test"}},
            extensions=build_metadata(effort="flash", parse_mode="txt"),
        )
    )


@pytest.fixture
def isolated_model_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    """隔离本地原子模型、Hybrid 上下文与 VLM 缓存，避免测试间状态串扰。"""
    monkeypatch.setattr(hybrid.AtomModelSingleton, "_models", {})
    monkeypatch.setattr(hybrid.HybridLocalModelContextSingleton, "_models", {})
    monkeypatch.setattr(vlm_runtime.ModelSingleton, "_models", {})
    monkeypatch.setattr(vlm_runtime.ModelSingleton, "_closing", {})
    monkeypatch.setattr(vlm_runtime.ModelSingleton, "_initializing", {})
    monkeypatch.setattr(get_config().model, "small_backend", "onnx")


def test_model_idle_timeout_config_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    """显式参数优先于环境变量；默认禁用，非法值与布尔值立即报错。"""
    monkeypatch.delenv(MODEL_IDLE_TIMEOUT_ENV, raising=False)
    assert resolve_model_idle_timeout_seconds() == float(DEFAULT_MODEL_IDLE_TIMEOUT_SECONDS) == 0.0

    monkeypatch.setenv(MODEL_IDLE_TIMEOUT_ENV, "600")
    assert resolve_model_idle_timeout_seconds() == 600.0
    assert resolve_model_idle_timeout_seconds(0) == 0.0
    assert resolve_model_idle_timeout_seconds(12.5) == 12.5

    for raw in ("-1", "bad", "nan", "inf", "-inf"):
        monkeypatch.setenv(MODEL_IDLE_TIMEOUT_ENV, raw)
        with pytest.raises(ValueError, match="non-negative"):
            resolve_model_idle_timeout_seconds()

    for bad_value in (-1, -0.5, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="non-negative"):
            resolve_model_idle_timeout_seconds(bad_value)  # type: ignore[arg-type]


def test_api_server_unloads_idle_native_sessions_and_reloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_model_caches: None
) -> None:
    """真实 ORT 会话在空闲超时后自动回收，服务保持健康并在后续请求到来时重新加载。"""
    model_bytes = _identity_model()
    sessions: list[weakref.ReferenceType[onnxruntime.InferenceSession]] = []

    def create_session(model_name: str, **_options: Any) -> onnxruntime.InferenceSession:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = onnxruntime.InferenceSession(model_bytes, options, providers=["CPUExecutionProvider"])
        sessions.append(weakref.ref(session))
        return session

    async def parse_with_local_models(_path: str, **_options: Any) -> ParseResult:
        with runtime_document_scope():
            context = hybrid.HybridLocalModelContextSingleton().get_model()
            output = context.mfr_model.run(None, {"value": np.array([42], dtype=np.float32)})
            np.testing.assert_array_equal(output[0], [42])
            return _dummy_parse_result()

    monkeypatch.setattr(hybrid, "atom_model_init", create_session)
    monkeypatch.setattr(api_server, "parse_async", parse_with_local_models)

    app = api_server.create_app(upload_dir=str(tmp_path), tiers=("flash",), model_idle_timeout_seconds=0.12)
    with TestClient(app) as client:
        _parse_task(client, b"<p>first</p>")
        assert len(sessions) == 3
        assert all(ref() is not None for ref in sessions)

        _wait_until(
            lambda: not hybrid.HybridLocalModelContextSingleton._models
            and not hybrid.AtomModelSingleton._models
            and all(ref() is None for ref in sessions)
        )
        assert client.get("/v1/health").status_code == 200

        # 卸载后再次请求应按需重新加载，且新一轮空闲期结束后仍能再次卸载。
        _parse_task(client, b"<p>second</p>")
        assert len(sessions) == 6
        assert all(ref() is not None for ref in sessions[3:])

        _wait_until(
            lambda: not hybrid.HybridLocalModelContextSingleton._models
            and not hybrid.AtomModelSingleton._models
            and all(ref() is None for ref in sessions[3:])
        )
        assert client.get("/v1/health").status_code == 200


def test_new_task_resets_idle_unload_timer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_model_caches: None
) -> None:
    """空闲期限前到达的新任务会复用既有缓存并重置倒计时，避免提前抖动卸载。"""
    created: list[object] = []

    def create_stub(model_name: str, **_options: Any) -> object:
        obj = SimpleNamespace(name=model_name)
        created.append(obj)
        return obj

    async def parse_with_local_models(_path: str, **_options: Any) -> ParseResult:
        with runtime_document_scope():
            _ = hybrid.HybridLocalModelContextSingleton().get_model().mfr_model
            return _dummy_parse_result()

    monkeypatch.setattr(hybrid, "atom_model_init", create_stub)
    monkeypatch.setattr(api_server, "parse_async", parse_with_local_models)

    app = api_server.create_app(upload_dir=str(tmp_path), tiers=("flash",), model_idle_timeout_seconds=0.25)
    with TestClient(app) as client:
        _parse_task(client, b"<p>first</p>")
        assert len(created) == 3
        time.sleep(0.12)
        assert hybrid.HybridLocalModelContextSingleton._models

        _parse_task(client, b"<p>second</p>")
        assert len(created) == 3
        time.sleep(0.15)
        # 距离首次任务已超过 0.25s，但距离第二次任务不足 0.25s，缓存应仍保留。
        assert hybrid.HybridLocalModelContextSingleton._models

        _wait_until(lambda: not hybrid.HybridLocalModelContextSingleton._models and not hybrid.AtomModelSingleton._models)


def test_idle_unload_disabled_by_default_keeps_models_resident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_model_caches: None
) -> None:
    """默认配置（0）不主动卸载模型，仅在服务关闭时回收。"""
    monkeypatch.delenv(MODEL_IDLE_TIMEOUT_ENV, raising=False)
    monkeypatch.setattr(hybrid, "atom_model_init", lambda model_name, **_options: SimpleNamespace(name=model_name))

    async def parse_with_local_models(_path: str, **_options: Any) -> ParseResult:
        with runtime_document_scope():
            _ = hybrid.HybridLocalModelContextSingleton().get_model()
            return _dummy_parse_result()

    monkeypatch.setattr(api_server, "parse_async", parse_with_local_models)

    app = api_server.create_app(upload_dir=str(tmp_path), tiers=("flash",))
    with TestClient(app) as client:
        assert app.state.execution_store.model_idle_timeout_seconds == 0.0
        _parse_task(client, b"<p>keep warm</p>")
        time.sleep(0.1)
        assert hybrid.HybridLocalModelContextSingleton._models
    gc.collect()
    assert not hybrid.HybridLocalModelContextSingleton._models


def test_idle_unload_closes_vlm_runtime_and_reclaims_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_model_caches: None
) -> None:
    """空闲卸载同时关闭 VLM 运行时并触发设备缓存回收，健康探测不误报死亡。"""
    close_calls = 0
    reclaim_calls = 0

    def fake_reclaim() -> None:
        nonlocal reclaim_calls
        reclaim_calls += 1

    def create_vlm(self: Any, backend: str, model_path: str | None, server_url: str | None, **kwargs: Any) -> RuntimeHandle:
        def close_engine() -> None:
            nonlocal close_calls
            close_calls += 1

        client = SimpleNamespace(
            client=SimpleNamespace(health_probe_mode="sync", probe_health=lambda _timeout: EngineHealth("healthy", "")),
        )
        return RuntimeHandle(
            client,  # type: ignore[arg-type]
            backend=backend,
            close_engine=close_engine,
            probe_engine=client.client.probe_health,
        )

    async def parse_with_vlm(_path: str, **_options: Any) -> ParseResult:
        with runtime_document_scope():
            vlm_runtime.ModelSingleton().get_model("transformers", "fake-model", None)
            return _dummy_parse_result()

    monkeypatch.setattr(vlm_runtime.ModelSingleton, "_create_model", create_vlm)
    monkeypatch.setattr(memory, "reclaim_device_cache", fake_reclaim)
    monkeypatch.setattr(api_server, "parse_async", parse_with_vlm)

    app = api_server.create_app(upload_dir=str(tmp_path), tiers=("flash",), model_idle_timeout_seconds=0.1)
    with TestClient(app) as client:
        _parse_task(client, b"<p>vlm 1</p>")
        assert close_calls == 0
        assert len(vlm_runtime.ModelSingleton._models) == 1

        _wait_until(lambda: close_calls == 1 and reclaim_calls == 1 and not vlm_runtime.ModelSingleton._models)
        assert client.get("/v1/health").status_code == 200
        assert app.state.execution_store.runtime_owner.engine_error is None

        _parse_task(client, b"<p>vlm 2</p>")
        assert len(vlm_runtime.ModelSingleton._models) == 1
        _wait_until(lambda: close_calls == 2 and reclaim_calls == 2 and not vlm_runtime.ModelSingleton._models)


def test_task_arriving_during_idle_unload_waits_for_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_model_caches: None
) -> None:
    """空闲卸载进行期间到达的新任务会等待旧引擎完全释放后再启动，不与旧权重重叠。"""
    teardown_started = threading.Event()
    allow_teardown = threading.Event()
    teardown_finished = threading.Event()
    parse_calls = 0

    def create_vlm(self: Any, backend: str, model_path: str | None, server_url: str | None, **kwargs: Any) -> RuntimeHandle:
        def close_engine() -> None:
            if not teardown_started.is_set():
                teardown_started.set()
                assert allow_teardown.wait(5)
                teardown_finished.set()

        client = SimpleNamespace(client=SimpleNamespace(health_probe_mode="none"))
        return RuntimeHandle(client, backend=backend, close_engine=close_engine)  # type: ignore[arg-type]

    async def parse_with_vlm(_path: str, **_options: Any) -> ParseResult:
        nonlocal parse_calls
        parse_calls += 1
        if parse_calls == 2:
            assert teardown_finished.is_set(), "New task started before previous idle unload finished"
        with runtime_document_scope():
            vlm_runtime.ModelSingleton().get_model("transformers", "fake-model", None)
            return _dummy_parse_result()

    monkeypatch.setattr(vlm_runtime.ModelSingleton, "_create_model", create_vlm)
    monkeypatch.setattr(api_server, "parse_async", parse_with_vlm)

    app = api_server.create_app(upload_dir=str(tmp_path), tiers=("flash",), model_idle_timeout_seconds=0.08)
    with TestClient(app) as client:
        _parse_task(client, b"<p>first</p>")
        assert teardown_started.wait(3)

        created = client.post(
            "/v1/tasks",
            json={"files": [{"file_name": "input.html", "bytes": 13}], "tier": "flash"},
        )
        assert created.status_code == 202
        receipt = created.json()
        upload = receipt["files"][0]["upload"]
        assert client.put(upload["url"], content=b"<p>second</p>", headers=upload["headers"]).status_code == 200

        # 旧引擎释放完成前，第二笔任务不得进入解析体。
        time.sleep(0.08)
        assert parse_calls == 1

        allow_teardown.set()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            task = client.get(f"/v1/tasks/{receipt['task_id']}").json()
            if task["status"] == "completed":
                break
            time.sleep(0.01)
        else:
            pytest.fail("Second task did not complete after idle unload finished")
        assert parse_calls == 2


def test_canceling_waiting_task_preserves_in_flight_idle_unload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_model_caches: None
) -> None:
    """取消等待卸载完成的任务不应中断后台空闲卸载本身。"""
    teardown_started = threading.Event()
    allow_teardown = threading.Event()
    teardown_finished = threading.Event()

    def create_vlm(self: Any, backend: str, model_path: str | None, server_url: str | None, **kwargs: Any) -> RuntimeHandle:
        def close_engine() -> None:
            if not teardown_started.is_set():
                teardown_started.set()
                assert allow_teardown.wait(5)
                teardown_finished.set()

        client = SimpleNamespace(client=SimpleNamespace(health_probe_mode="none"))
        return RuntimeHandle(client, backend=backend, close_engine=close_engine)  # type: ignore[arg-type]

    async def parse_with_vlm(_path: str, **_options: Any) -> ParseResult:
        with runtime_document_scope():
            vlm_runtime.ModelSingleton().get_model("transformers", "fake-model", None)
            return _dummy_parse_result()

    monkeypatch.setattr(vlm_runtime.ModelSingleton, "_create_model", create_vlm)
    monkeypatch.setattr(api_server, "parse_async", parse_with_vlm)

    app = api_server.create_app(upload_dir=str(tmp_path), tiers=("flash",), model_idle_timeout_seconds=0.08)
    with TestClient(app) as client:
        _parse_task(client, b"<p>first</p>")
        assert teardown_started.wait(3)

        created = client.post(
            "/v1/tasks",
            json={"files": [{"file_name": "input.html", "bytes": 13}], "tier": "flash"},
        )
        receipt = created.json()
        upload = receipt["files"][0]["upload"]
        assert client.put(upload["url"], content=b"<p>cancel</p>", headers=upload["headers"]).status_code == 200
        time.sleep(0.05)

        cancel_response = client.post(f"/v1/tasks/{receipt['task_id']}/cancel")
        assert cancel_response.status_code == 200
        _wait_until(lambda: client.get(f"/v1/tasks/{receipt['task_id']}").json()["status"] == "canceled")

        allow_teardown.set()
        assert teardown_finished.wait(3)
        _wait_until(lambda: not vlm_runtime.ModelSingleton._models)


def test_preloaded_models_unload_after_idle_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_model_caches: None
) -> None:
    """启动预加载的模型在无请求且空闲超时后也应自动卸载。"""
    monkeypatch.setattr(api_server, "_preflight_tier_dependencies", lambda *args: None)
    monkeypatch.setattr(hybrid, "atom_model_init", lambda model_name, **_options: SimpleNamespace(name=model_name))

    app = api_server.create_app(
        upload_dir=str(tmp_path),
        tiers=("basic",),
        preload_models=True,
        model_idle_timeout_seconds=0.1,
    )
    with TestClient(app) as client:
        assert hybrid.HybridLocalModelContextSingleton._models
        assert hybrid.AtomModelSingleton._models

        _wait_until(lambda: not hybrid.HybridLocalModelContextSingleton._models and not hybrid.AtomModelSingleton._models)
        assert client.get("/v1/health").status_code == 200


def test_idle_unload_does_not_clear_fatal_engine_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_model_caches: None
) -> None:
    """致命引擎故障（503 engine_dead）不得被空闲卸载静默掩盖。"""
    monkeypatch.setattr(hybrid, "atom_model_init", lambda model_name, **_options: SimpleNamespace(name=model_name))

    async def parse_with_local_models(_path: str, **_options: Any) -> ParseResult:
        with runtime_document_scope():
            _ = hybrid.HybridLocalModelContextSingleton().get_model()
            return _dummy_parse_result()

    monkeypatch.setattr(api_server, "parse_async", parse_with_local_models)

    app = api_server.create_app(upload_dir=str(tmp_path), tiers=("flash",), model_idle_timeout_seconds=0.08)
    with TestClient(app) as client:
        _parse_task(client, b"<p>ok</p>")

        async def trigger_fatal() -> None:
            app.state.execution_store.fail_engine("fatal backend crash")

        client.portal.call(trigger_fatal)
        time.sleep(0.15)
        health = client.get("/v1/health")
        assert health.status_code == 503
        assert health.json()["error"]["code"] == "engine_dead"


def test_has_runtime_owner_models_tracks_local_and_vlm_owners(
    monkeypatch: pytest.MonkeyPatch, isolated_model_caches: None
) -> None:
    """has_runtime_owner_models 精确反映当前租约是否仍持有本地或 VLM 缓存。"""
    monkeypatch.setattr(hybrid, "atom_model_init", lambda model_name, **_options: SimpleNamespace(name=model_name))
    owner = ownership.RuntimeOwner()
    assert not ownership.has_runtime_owner_models(owner)

    token = ownership.runtime_owner.set(owner)
    try:
        hybrid.HybridLocalModelContextSingleton().get_model()
    finally:
        ownership.runtime_owner.reset(token)

    assert ownership.has_runtime_owner_models(owner)
    assert ownership.release_runtime_owner(owner) is True
    assert not ownership.has_runtime_owner_models(owner)


def test_reclaim_device_cache_falls_back_to_torch_device_when_small_model_is_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ONNX 小模型快照为 cpu 但进程已加载 Torch 加速器时，仍应清理 Torch 设备缓存。"""
    import sys

    from mineru.model.runtime import device as runtime_device
    from mineru.model.runtime import device_state

    emptied: list[str] = []
    trimmed: list[bool] = []
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setattr(device_state, "cached_runtime_device", lambda: SimpleNamespace(model_device="cpu"))
    monkeypatch.setattr(runtime_device, "get_device", lambda: "cuda:0")
    monkeypatch.setattr(memory, "_empty_torch_cache", lambda dev, *, allow_import=True: emptied.append(dev))
    monkeypatch.setattr(memory, "trim_process_heap", lambda: trimmed.append(True) or True)

    memory.reclaim_device_cache()
    assert emptied == ["cuda:0"]
    assert trimmed == [True]


def test_cli_and_router_model_idle_timeout_forwarding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI 参数优先于环境变量，Router 将配置稳定透传到托管 api-server worker。"""
    captured: list[list[str]] = []

    def fake_main(*, args: list[str], prog_name: str, standalone_mode: bool) -> None:
        captured.append(args)

    monkeypatch.setattr(api_server.main, "main", fake_main)
    runner = CliRunner()
    result = runner.invoke(
        kit_app,
        ["api-server", "--tier", "flash", "--model-idle-timeout", "0"],
        env={MODEL_IDLE_TIMEOUT_ENV: "600"},
    )
    assert result.exit_code == 0, result.output
    assert captured and captured[0][captured[0].index("--model-idle-timeout") + 1] == "0"

    monkeypatch.setenv(MODEL_IDLE_TIMEOUT_ENV, "300")
    settings = RouterSettings.from_env()
    assert settings.model_idle_timeout_seconds == 300
    worker = ManagedLocalWorker("local-0", "127.0.0.1", None, settings)
    command = worker.command(18000, tmp_path)
    assert command[command.index("--model-idle-timeout") + 1] == "300"

    explicit = RouterSettings(local_gpus="none", model_idle_timeout_seconds=0)
    assert explicit.model_idle_timeout_seconds == 0
    explicit.apply_to_env()
    assert RouterSettings.from_env().model_idle_timeout_seconds == 0
