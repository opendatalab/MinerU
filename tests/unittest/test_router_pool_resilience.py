"""验证 Router 续租、探测与流式关闭在超时和取消下的资源生命周期。"""

from __future__ import annotations

import asyncio
import socket
import time
from collections import Counter
from collections.abc import AsyncIterator
from contextvars import ContextVar, Token
from unittest.mock import AsyncMock, Mock

import anyio
import httpcore
import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from loguru import logger
from starlette.types import Message
from task_test_utils import router_execution

from mineru.kit.router import tasks, workers
from mineru.kit.router.app import create_app
from mineru.kit.router.proxy import RouterProxyError, _close_upstream_response, request_upstream, stream_upstream
from mineru.kit.router.resources import ResourceRegistry
from mineru.kit.router.workers import JobReservation, RouterSettings, WorkerPool
from mineru.tasks.contracts import TaskFileItem, UploadTaskOptions
from mineru.tasks.errors import ApiServerError

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    """按 Router 生产运行时使用 asyncio，覆盖原生任务取消。"""
    return "asyncio"


@pytest.fixture
async def upstream(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[tuple[str, Counter[str], asyncio.Event]]:
    """用独占的临时回环端口启动 Uvicorn，以事件控制慢请求何时允许返回。"""
    for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    app = FastAPI()
    calls: Counter[str] = Counter()
    release = asyncio.Event()

    async def drip(path: str) -> AsyncIterator[bytes]:
        """持续发送小块正文，让每次读取都能在传输超时前取得数据。"""
        while not release.is_set():
            calls[f"{path}/chunks"] += 1
            yield b"x"
            await asyncio.sleep(0.01)

    @app.get("/v1/{path:path}")
    async def respond(path: str) -> Response:
        """记录真正到达服务端的请求，提供可控的阻塞、已结束租约和探测响应。"""
        calls[path] += 1
        if path == "tasks/ended":
            return JSONResponse({"error": {"code": "task_lease_ended"}}, status_code=409)
        if path == "tasks/slow":
            await release.wait()
        if path.startswith("tasks/drip-"):
            return StreamingResponse(drip(path))
        return JSONResponse({"status": "ok"} if path == "health" else {"data": []})

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        base_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, lifespan="off", ws="none", log_config=None, access_log=False))
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if serving.done():
                        serving.result()
                        pytest.fail("Uvicorn exited before startup")
                    await asyncio.sleep(0.01)
            yield base_url, calls, release
        finally:
            release.set()
            server.should_exit = True
            await asyncio.wait_for(serving, timeout=5)


async def test_real_http_lease_rounds_return_connections(
    upstream: tuple[str, Counter[str], asyncio.Event],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """真实连接反复经历续租成功、失效与读超时后，池内只允许留下可复用的空闲连接。"""
    base_url, calls, _ = upstream
    monkeypatch.setattr(tasks, "_TASK_LEASE_REFRESH_TIMEOUT_SECONDS", 0.2)
    pool = WorkerPool(RouterSettings(local_gpus="none", managed_webui=True))
    worker, _ = pool.register_remote(base_url)
    registry = ResourceRegistry(retention_seconds=60)
    routes = {
        name: router_execution(registry, worker_id=worker.worker_id, upstream_id=name) for name in ("ended", "ok", "slow")
    }
    for route in routes.values():
        route.lease.held = True
    try:
        connections = pool.client._transport._pool
        for _ in range(4):
            await tasks.maintain_task_result_leases(registry, pool)
            assert all(connection.is_idle() for connection in connections.connections)
            assert len(connections._requests) == 0
            assert worker.active_requests == 0
        assert calls["tasks/ended"] == 1 and not routes["ended"].lease.held
        assert calls["tasks/ok"] >= 2 and routes["ok"].lease.refreshed_at > 0
        assert calls["tasks/slow"] >= 2 and routes["slow"].lease.refreshed_at == 0
        await pool.refresh(worker)
        assert worker.healthy
    finally:
        await pool.close()


async def test_trickling_lease_requests_respect_deadlines(
    upstream: tuple[str, Counter[str], asyncio.Event],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """首条慢流超时后同一节点仍能续租，第二条慢流只能使用本轮剩余时间。"""
    base_url, calls, _ = upstream
    request_budget, round_budget = 0.7, 1.05
    monkeypatch.setattr(tasks, "_TASK_LEASE_REQUEST_TIMEOUT_SECONDS", request_budget)
    monkeypatch.setattr(tasks, "_TASK_LEASE_REFRESH_TIMEOUT_SECONDS", round_budget)
    pool = WorkerPool(RouterSettings(local_gpus="none", managed_webui=True))
    worker, _ = pool.register_remote(base_url)
    registry = ResourceRegistry(retention_seconds=60)
    first, healthy, second, pending = routes = [
        router_execution(registry, worker_id=worker.worker_id, upstream_id=name)
        for name in ("drip-first", "ok", "drip-second", "pending")
    ]
    for route in routes:
        route.lease.held = True
    try:
        started = time.monotonic()
        with anyio.fail_after(3):
            await tasks.maintain_task_result_leases(registry, pool)
        # 留出调度余量，同时确保第二条慢流不能再占用一个完整的请求预算。
        assert time.monotonic() - started < round_budget + 0.2
        assert healthy.lease.attempted_at - first.lease.attempted_at < request_budget + 0.2
        assert calls["tasks/drip-first/chunks"] >= 2 and calls["tasks/drip-second/chunks"] >= 2
        assert first.lease.refreshed_at == second.lease.refreshed_at == 0
        assert calls["tasks/ok"] == 1 and healthy.lease.refreshed_at > 0
        assert calls["tasks/pending"] == 0 and pending.lease.attempted_at == 0
        connections = pool.client._transport._pool
        assert all(connection.is_idle() for connection in connections.connections)
        assert len(connections._requests) == worker.active_requests == 0
    finally:
        await pool.close()


class _TricklingLeaseStream(httpcore.AsyncMockStream):
    """提供持续返回正文的连接，并通过跟踪回调控制 HTTP/1.1 关闭时机。"""

    def __init__(self) -> None:
        """初始化没有指定长度的响应和用于同步读取、关闭的事件。"""
        super().__init__([b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n"])
        self.reading = asyncio.Event()
        self.closing = asyncio.Event()
        self.finish_close = asyncio.Event()

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        """发送成功响应头后持续返回短数据块，直到续租截止时间触发。"""
        if self._buffer:
            return await super().read(max_bytes, timeout)
        await asyncio.sleep(0.01)
        self.reading.set()
        return b"x"

    async def trace(self, name: str, info: dict[str, object]) -> None:
        """在 HTTPcore 即将关闭响应时暂停，验证连接仍由当前请求持有。"""
        if name == "http11.response_closed.started":
            self.closing.set()
            await self.finish_close.wait()

    async def attach_trace(self, request: httpx.Request) -> None:
        """把关闭观察点传给 HTTPcore 的真实 HTTP/1.1 实现。"""
        request.extensions["trace"] = self.trace


@pytest.mark.parametrize(("request_budget", "round_budget"), [(0.1, 5), (5, 0.1)])
async def test_lease_deadline_finishes_httpcore_close(
    request_budget: float, round_budget: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """请求或整轮预算在正文中耗尽时，HTTP/1.1 的异步关闭必须先于续租返回完成。"""
    monkeypatch.setattr(tasks, "_TASK_LEASE_REQUEST_TIMEOUT_SECONDS", request_budget)
    monkeypatch.setattr(tasks, "_TASK_LEASE_REFRESH_TIMEOUT_SECONDS", round_budget)
    pool = WorkerPool(RouterSettings(local_gpus="none", managed_webui=True))
    worker, _ = pool.register_remote("http://worker")
    registry = ResourceRegistry(retention_seconds=60)
    route = router_execution(registry, worker_id=worker.worker_id, upstream_id="partial")
    route.lease.held = True
    stream = _TricklingLeaseStream()
    backend = httpcore.AsyncMockBackend([])
    monkeypatch.setattr(backend, "connect_tcp", AsyncMock(return_value=stream))
    connections = pool.client._transport._pool
    monkeypatch.setattr(connections, "_network_backend", backend)
    pool.client.event_hooks["request"].append(stream.attach_trace)
    operation = asyncio.create_task(tasks.maintain_task_result_leases(registry, pool))
    try:
        await asyncio.wait_for(stream.closing.wait(), 3)
        assert stream.reading.is_set() and not operation.done()
        assert len(connections._requests) == worker.active_requests == 1
        stream.finish_close.set()
        await asyncio.wait_for(operation, 3)
        assert stream._closed and route.lease.refreshed_at == 0
        assert len(connections._requests) == worker.active_requests == 0
        assert all(connection.is_idle() for connection in connections.connections)
    finally:
        stream.finish_close.set()
        operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)
        await pool.close()


async def test_shutdown_drains_lease_deadline_close(monkeypatch: pytest.MonkeyPatch) -> None:
    """停机取消须等待截止时间触发的关闭完成，随后释放过期租约并保留首次取消原因。"""
    monkeypatch.setattr(tasks, "_TASK_LEASE_REQUEST_TIMEOUT_SECONDS", 0.08)
    pool = WorkerPool(RouterSettings(local_gpus="none", managed_webui=True))
    worker, _ = pool.register_remote("http://worker")
    registry = ResourceRegistry(retention_seconds=60)
    live, later, expired = (
        router_execution(registry, worker_id=worker.worker_id, upstream_id=name) for name in ("live", "later", "expired")
    )
    result = registry.register_file(owner_scope=expired.owner_scope, worker_id=worker.worker_id, upstream_id="zip")
    live.lease.held = later.lease.held = expired.lease.held = result.lease.held = True
    expired.lease.retain_until = time.time() - 1
    expired.state.result_file_id = result.public_id

    stream = _TricklingLeaseStream()
    healthy = httpcore.AsyncMockStream([b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"])
    connections = pool.client._transport._pool
    backend = httpcore.AsyncMockBackend([])
    monkeypatch.setattr(backend, "connect_tcp", AsyncMock(side_effect=[stream, healthy]))
    monkeypatch.setattr(connections, "_network_backend", backend)
    pool.client.event_hooks["request"].append(stream.attach_trace)
    operation = asyncio.create_task(tasks.maintain_task_result_leases(registry, pool))
    try:
        await asyncio.wait_for(stream.closing.wait(), 3)
        assert stream.reading.is_set()
        for reason in ("shutdown", "second"):
            operation.cancel(reason)
            await asyncio.sleep(0)
            assert not operation.done() and worker.active_requests == 1
        stream.finish_close.set()
        with pytest.raises(asyncio.CancelledError, match="^shutdown$"):
            await asyncio.wait_for(operation, 3)
        assert stream._closed and live.lease.refreshed_at == 0
        assert len(connections._requests) == worker.active_requests == 0
        assert connections.connections == []
        assert later.lease.attempted_at == later.lease.refreshed_at == 0
        assert not expired.lease.held and not result.lease.held
    finally:
        stream.finish_close.set()
        operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)
        await pool.close()


async def test_lease_response_already_past_deadline_closes_unread_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """响应头到达时预算已耗尽，应直接关闭未读正文并继续为同节点的健康任务续租。"""
    monkeypatch.setattr(tasks, "_TASK_LEASE_REQUEST_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(tasks, "_TASK_LEASE_REFRESH_TIMEOUT_SECONDS", 5)
    pool = WorkerPool(RouterSettings(local_gpus="none", managed_webui=True))
    worker, _ = pool.register_remote("http://worker")
    registry = ResourceRegistry(retention_seconds=60)
    late, healthy = (
        router_execution(registry, worker_id=worker.worker_id, upstream_id=name) for name in ("late", "healthy")
    )
    late.lease.held = healthy.lease.held = True
    stream = httpcore.AsyncMockStream([b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\n", b"x"])
    healthy_stream = httpcore.AsyncMockStream([b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"])

    async def late_headers(max_bytes: int, timeout: float | None = None) -> bytes:
        """让首次传输读取仅返回迟到的响应头，后续读取次数用于检查正文是否被触碰。"""
        await asyncio.sleep(0.12)
        return await httpcore.AsyncMockStream.read(stream, max_bytes, timeout)

    read = AsyncMock(side_effect=late_headers)
    monkeypatch.setattr(stream, "read", read)
    backend = httpcore.AsyncMockBackend([])
    monkeypatch.setattr(backend, "connect_tcp", AsyncMock(side_effect=[stream, healthy_stream]))
    connections = pool.client._transport._pool
    monkeypatch.setattr(connections, "_network_backend", backend)
    try:
        await tasks.maintain_task_result_leases(registry, pool)
        read.assert_awaited_once()
        assert stream._closed and late.lease.refreshed_at == 0
        assert healthy.lease.refreshed_at > 0
        assert len(connections._requests) == worker.active_requests == 0
    finally:
        await pool.close()


@pytest.mark.parametrize("late_headers", [False, True], ids=["eof", "late-headers"])
async def test_lease_close_error_maps_to_proxy_error_and_continues(
    late_headers: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """关闭失败在 EOF 时映射为 502，在响应头迟到时保留 504，同一节点的下一条租约仍能刷新。"""
    budget = 0.05 if late_headers else 5.0
    monkeypatch.setattr(tasks, "_TASK_LEASE_REQUEST_TIMEOUT_SECONDS", budget)
    closed = 0

    class BrokenCloseStream(httpx.AsyncByteStream):
        """提供可读正文，但在归还连接时失败。"""

        async def __aiter__(self) -> AsyncIterator[bytes]:
            """响应头迟到时正文应保持未读。"""
            assert not late_headers
            yield b"x"

        async def aclose(self) -> None:
            """记录底层关闭次数并模拟传输错误。"""
            nonlocal closed
            closed += 1
            raise httpx.CloseError("connection close failed")

    async def respond(request: httpx.Request) -> httpx.Response:
        """为第一条路由返回关闭失败的流，为后续路由正常续租。"""
        if request.url.path == "/v1/tasks/healthy":
            return httpx.Response(200)
        assert request.url.path == "/v1/tasks/broken"
        if late_headers:
            await asyncio.sleep(budget)
        return httpx.Response(200, stream=BrokenCloseStream())

    pool = WorkerPool(RouterSettings(local_gpus="none"), transport=httpx.MockTransport(respond))
    worker, _ = pool.register_remote("http://worker")
    registry = ResourceRegistry(retention_seconds=60)
    broken, healthy = (
        router_execution(registry, worker_id=worker.worker_id, upstream_id=name) for name in ("broken", "healthy")
    )
    broken.lease.held = healthy.lease.held = True
    try:
        if not late_headers:
            with pytest.raises(RouterProxyError) as unbounded:
                await request_upstream(pool, worker, "GET", "/v1/tasks/broken")
            assert (unbounded.value.status_code, unbounded.value.code) == (502, "upstream_unavailable")
            assert worker.active_requests == 0

        with pytest.raises(RouterProxyError) as bounded:
            await request_upstream(pool, worker, "GET", "/v1/tasks/broken", read_deadline=time.monotonic() + budget)
        expected = (504, "upstream_timeout") if late_headers else (502, "upstream_unavailable")
        assert (bounded.value.status_code, bounded.value.code) == expected
        assert worker.active_requests == 0

        closes_before_renewal = closed
        await tasks.maintain_task_result_leases(registry, pool)
        assert closed == closes_before_renewal + 1
        assert 0 < broken.lease.attempted_at <= healthy.lease.attempted_at
        assert broken.lease.refreshed_at == 0 and healthy.lease.refreshed_at > 0
        assert worker.active_requests == 0
    finally:
        await pool.close()


async def test_shutdown_survives_late_response_close_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """迟到响应关闭失败时仍须传播停机取消，并停止同一节点后续路由的续租。"""
    budget = 0.05
    monkeypatch.setattr(tasks, "_TASK_LEASE_REQUEST_TIMEOUT_SECONDS", budget)
    closing, release = asyncio.Event(), asyncio.Event()

    class BrokenCloseStream(httpx.AsyncByteStream):
        """模拟响应头迟到、正文未读且关闭失败的流。"""

        async def aclose(self) -> None:
            """停在关闭阶段，等测试发出停机取消后再报告传输错误。"""
            closing.set()
            await release.wait()
            raise httpx.CloseError("connection close failed")

    async def respond(request: httpx.Request) -> httpx.Response:
        """延迟首条路由的响应头，后续路由可正常续租。"""
        if request.url.path == "/v1/tasks/late":
            await asyncio.sleep(budget)
            return httpx.Response(200, stream=BrokenCloseStream())
        assert request.url.path == "/v1/tasks/healthy"
        return httpx.Response(200)

    pool = WorkerPool(RouterSettings(local_gpus="none"), transport=httpx.MockTransport(respond))
    worker, _ = pool.register_remote("http://worker")
    registry = ResourceRegistry(retention_seconds=60)
    late, healthy = (
        router_execution(registry, worker_id=worker.worker_id, upstream_id=name) for name in ("late", "healthy")
    )
    late.lease.held = healthy.lease.held = True
    operation = asyncio.create_task(tasks.maintain_task_result_leases(registry, pool))
    try:
        await asyncio.wait_for(closing.wait(), 3)
        operation.cancel("shutdown")
        await asyncio.sleep(0)
        assert not operation.done() and worker.active_requests == 1
        release.set()
        with pytest.raises(asyncio.CancelledError, match="^shutdown$"):
            await asyncio.wait_for(operation, 3)
        assert healthy.lease.attempted_at == healthy.lease.refreshed_at == 0
        assert worker.active_requests == 0
    finally:
        release.set()
        operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)
        await pool.close()


async def test_native_lease_cancellation_releases_expired_routes() -> None:
    """外部取消在请求进行中向上传播，并清理尚未轮到的过期任务及其结果租约。"""
    started = asyncio.Event()

    async def respond(request: httpx.Request) -> httpx.Response:
        """确保取消发生在仍有请求引用的健康租约上。"""
        started.set()
        await anyio.sleep_forever()

    pool = WorkerPool(RouterSettings(local_gpus="none"), transport=httpx.MockTransport(respond))
    worker, _ = pool.register_remote("http://worker")
    registry = ResourceRegistry(retention_seconds=60)
    live = router_execution(registry, worker_id=worker.worker_id, upstream_id="live")
    expired = router_execution(registry, worker_id=worker.worker_id, upstream_id="expired")
    result = registry.register_file(owner_scope=expired.owner_scope, worker_id=worker.worker_id, upstream_id="zip")
    live.lease.held = expired.lease.held = result.lease.held = True
    expired.lease.retain_until = time.time() - 1
    expired.state.result_file_id = result.public_id
    operation = asyncio.create_task(tasks.maintain_task_result_leases(registry, pool))
    try:
        await asyncio.wait_for(started.wait(), 3)
        assert worker.active_requests == 1
        operation.cancel("shutdown")
        with pytest.raises(asyncio.CancelledError, match="shutdown"):
            await asyncio.wait_for(operation, 3)
        assert live.lease.held and live.lease.refreshed_at == 0
        assert expired.lease.attempted_at == 0 and not expired.lease.held and not result.lease.held
        assert worker.active_requests == 0
    finally:
        operation.cancel()
        await asyncio.gather(operation, return_exceptions=True)
        await pool.close()


async def test_saturated_data_pool_keeps_probes_available(
    upstream: tuple[str, Counter[str], asyncio.Event],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """两个真实请求占满业务池时，第三个业务请求超时而三个能力探测均成功。"""
    base_url, calls, release = upstream
    monkeypatch.setattr(workers, "_ROUTER_CLIENT_LIMITS", httpx.Limits(max_connections=2, max_keepalive_connections=2))
    pool = WorkerPool(RouterSettings(local_gpus="none", managed_webui=True))
    worker, _ = pool.register_remote(base_url)
    pending = [asyncio.create_task(pool.client.get(f"{base_url}/v1/tasks/slow")) for _ in range(2)]
    try:
        async with asyncio.timeout(5):
            while calls["tasks/slow"] != 2:
                await asyncio.sleep(0.01)
        with pytest.raises(httpx.PoolTimeout):
            await pool.client.get(f"{base_url}/v1/health", timeout=httpx.Timeout(5, pool=0.05))
        await pool.refresh(worker)
        assert worker.healthy and all(not request.done() for request in pending)
        assert [calls[path] for path in ("health", "tiers", "models")] == [1, 1, 1]
    finally:
        release.set()
        try:
            await asyncio.gather(*pending)
        finally:
            await pool.close()


async def test_default_connection_limits() -> None:
    """验证实际构造的两个连接池分别采用完整的空闲容量和四秒保活。"""
    pool = WorkerPool(RouterSettings(local_gpus="none", managed_webui=True))
    try:
        assert pool.client is not pool.probe_client
        data, probes = (client._transport._pool for client in (pool.client, pool.probe_client))
        assert data is not probes
        for connections in (data, probes):
            assert connections._max_connections == connections._max_keepalive_connections == 100
            assert connections._keepalive_expiry == 4.0
    finally:
        await pool.close()


@pytest.mark.parametrize(
    ("status", "body", "ended"),
    [
        (409, b'{"error":{"code":"task_lease_ended"}}', True),
        (404, b"", True),
        (503, b"", False),
        (409, b'{"error":{"code":"other_conflict"}}', False),
        (409, b"not JSON", False),
        (409, b"[]", False),
        (409, b'{"error":"task_lease_ended"}', False),
    ],
)
@pytest.mark.parametrize("reserved", [False, True])
async def test_lease_cleanup(status: int, body: bytes, ended: bool, reserved: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """只对明确失效的租约同步释放结果，保留未完成对账所需的认证及预占。"""
    seen: list[bytes] = []
    monkeypatch.setattr(tasks, "_TASK_LEASE_REFRESH_TIMEOUT_SECONDS", 0.5)

    def respond(request: httpx.Request) -> httpx.Response:
        """记录实际发送的路径以校验特殊标识转义和后续轮次是否重试。"""
        seen.append(request.url.raw_path)
        assert all(0 < timeout <= 0.5 for timeout in request.extensions["timeout"].values())
        return httpx.Response(status, content=body)

    pool = WorkerPool(RouterSettings(local_gpus="none"), transport=httpx.MockTransport(respond))
    worker, _ = pool.register_remote("http://worker")
    registry = ResourceRegistry(retention_seconds=60)
    reservation = JobReservation(worker, worker.generation) if reserved else None
    route = router_execution(registry, worker_id=worker.worker_id, upstream_id="a/b ?#", reservation=reservation)
    result = registry.register_file(owner_scope=route.owner_scope, worker_id=worker.worker_id, upstream_id="zip")
    route.state.result_file_id = result.public_id
    route.state.upstream_headers = {"authorization": "Bearer test"}
    route.lease.held = result.lease.held = True
    try:
        for _ in range(2):
            await tasks.maintain_task_result_leases(registry, pool)
        assert seen == [b"/v1/tasks/a%2Fb%20%3F%23"] * (1 if ended else 2)
        assert route.lease.held is result.lease.held is (not ended)
        assert route.state.upstream_headers == ({} if ended and not reserved else {"authorization": "Bearer test"})
        assert route.state.reservation is reservation
    finally:
        await pool.close()


@pytest.mark.parametrize(("status", "fail_headers"), [(200, False), (409, False), (200, True)])
async def test_cancel_during_stream_close(status: int, fail_headers: bool) -> None:
    """读完正文自动关闭或响应头发送失败显式关闭时，反复取消也要归还连接及引用。"""
    closing, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class Stream(httpx.AsyncByteStream):
        """将关闭停在可观察的等待点。"""

        async def __aiter__(self) -> AsyncIterator[bytes]:
            """提供完整正文，触发 HTTPX 的自动关闭路径。"""
            yield b'{"error":{"code":"test","message":"test"}}'

        async def aclose(self) -> None:
            """只有测试主动放行后才标记实际关闭完成。"""
            closing.set()
            await release.wait()
            closed.set()

    async def receive() -> Message:
        """提供空 ASGI 请求。"""
        return {"type": "http.request", "body": b""}

    async def send(message: Message) -> None:
        """模拟发送响应头失败，以及正常发送到正文末尾两个出口。"""
        if fail_headers and message["type"] == "http.response.start":
            raise OSError("disconnected")

    pool = WorkerPool(
        RouterSettings(local_gpus="none"),
        transport=httpx.MockTransport(lambda request: httpx.Response(status, stream=Stream())),
    )
    worker, _ = pool.register_remote("http://worker")
    scope = {"type": "http", "method": "GET", "headers": [], "asgi": {"spec_version": "2.4"}}

    async def download() -> None:
        """从代理入口取得响应并发送，覆盖两个清理引用的出口。"""
        response = await stream_upstream(pool, worker, "GET", "/download", request=Request(scope))
        await response(scope, receive, send)

    operation = asyncio.create_task(download())
    try:
        await asyncio.wait_for(closing.wait(), 5)
        for reason in ("first", "second"):
            operation.cancel(reason)
            await asyncio.sleep(0)
            assert worker.active_requests == 1 and not operation.done()
        release.set()
        with pytest.raises(asyncio.CancelledError, match="first"):
            await asyncio.wait_for(operation, 5)
        assert closed.is_set() and worker.active_requests == 0
    finally:
        release.set()
        await asyncio.gather(operation, return_exceptions=True)
        await pool.close()


@pytest.mark.parametrize("http_failure", [False, True])
async def test_probe_logs_transitions_and_waits_for_siblings(http_failure: bool) -> None:
    """空消息异常保留类型，慢探测随本轮归队，相同失败只告警一次且恢复可见。"""
    fail = True
    waiting, release = asyncio.Event(), asyncio.Event()

    async def probe(request: httpx.Request) -> httpx.Response:
        """健康端点立即失败，模型端点等待测试放行。"""
        if fail and request.url.path == "/v1/health":
            if http_failure:
                return httpx.Response(503, json={"error": {"code": "engine_dead"}})
            raise httpx.PoolTimeout("", request=request)
        if request.url.path == "/v1/models":
            waiting.set()
            await release.wait()
        return httpx.Response(200, json={"status": "ok", "data": []})

    pool = WorkerPool(RouterSettings(local_gpus="none"), transport=httpx.MockTransport(probe))
    worker, _ = pool.register_remote("http://worker")
    worker.healthy = True
    messages: list[str] = []
    sink = logger.add(messages.append, format="{level} {message}", filter="mineru.kit.router.workers")
    refresh = asyncio.create_task(pool.refresh(worker))
    try:
        await asyncio.wait_for(waiting.wait(), 5)
        await asyncio.sleep(0)
        assert not refresh.done() and worker.active_requests == 1
        assert not worker.healthy and worker not in pool.healthy_workers()
        release.set()
        await refresh
        await pool.refresh(worker)
        error = "engine_dead" if http_failure else "PoolTimeout"
        assert not worker.healthy and worker.last_error == error
        fail = False
        await pool.refresh(worker)
        assert worker.healthy and worker.last_error is None
        assert [message.strip() for message in messages] == [
            f"WARNING Router worker {worker.worker_id} became unhealthy: {error}",
            f"INFO Router worker {worker.worker_id} became healthy",
        ]
    finally:
        logger.remove(sink)
        release.set()
        await asyncio.gather(refresh, return_exceptions=True)
        await pool.close()


@pytest.mark.parametrize("transport_error", [False, True])
async def test_probe_cancellation_takes_precedence_over_transport_errors(transport_error: bool) -> None:
    """取消优先传播；纯取消保留健康状态，真实超时立即停止接单。"""

    def probe(request: httpx.Request) -> httpx.Response:
        """在按顺序收集的结果中，让超时排在取消之前。"""
        if transport_error and request.url.path == "/v1/health":
            raise httpx.PoolTimeout("", request=request)
        if request.url.path == "/v1/tiers":
            raise asyncio.CancelledError
        return httpx.Response(200, json={"data": []})

    pool = WorkerPool(RouterSettings(local_gpus="none"), transport=httpx.MockTransport(probe))
    worker, _ = pool.register_remote("http://worker")
    worker.healthy = True
    try:
        with pytest.raises(asyncio.CancelledError):
            await pool.refresh(worker)
        assert worker.healthy is (not transport_error)
        assert worker.last_error is None and worker.active_requests == 0
    finally:
        await pool.close()


async def test_anyio_timeout_during_stream_close(monkeypatch: pytest.MonkeyPatch) -> None:
    """超时时关闭任务只等待一次，作用域能正常收回自己的取消。"""
    closed = asyncio.Event()

    class Stream(httpx.AsyncByteStream):
        async def aclose(self) -> None:
            """让外层超时先触发，再标记关闭完成。"""
            await asyncio.sleep(0.01)
            closed.set()

    wait = Mock(wraps=asyncio.wait)
    monkeypatch.setattr(asyncio, "wait", wait)
    with anyio.move_on_after(0) as scope:
        await _close_upstream_response(Stream())
        await anyio.sleep(0)
    assert scope.cancelled_caught and closed.is_set()
    assert wait.call_count == 1


@pytest.mark.parametrize("cancel_at", ["body", "premature-eof-close", None])
async def test_httpcore_interrupted_body_read(cancel_at: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """在真实 HTTP/1.1 正文读取和关闭阶段中断，验证连接、排队项和节点引用均归还。"""
    reading, finish_body = asyncio.Event(), asyncio.Event()
    closing, finish_close = asyncio.Event(), asyncio.Event()

    class Stream(httpcore.AsyncMockStream):
        async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
            """先送出响应头，随后停在正文读取，直到取消或收到提前 EOF。"""
            if self._buffer:
                return await super().read(max_bytes, timeout)
            reading.set()
            await finish_body.wait()
            return b""

    async def trace(name: str, info: dict[str, object]) -> None:
        """在 HTTPcore 更新连接状态之前停住收尾，精确控制后续取消时机。"""
        if name == "http11.response_closed.started":
            closing.set()
            await finish_close.wait()

    async def attach_trace(request: httpx.Request) -> None:
        """使用 HTTPcore 的请求跟踪接口观察真实的关闭路径。"""
        request.extensions["trace"] = trace

    pool = WorkerPool(RouterSettings(local_gpus="none", managed_webui=True))
    worker, _ = pool.register_remote("http://worker")
    connections = pool.client._transport._pool
    stream = Stream([b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n"])
    backend = httpcore.AsyncMockBackend([])
    monkeypatch.setattr(backend, "connect_tcp", AsyncMock(return_value=stream))
    monkeypatch.setattr(connections, "_network_backend", backend)
    pool.client.event_hooks["request"].append(attach_trace)
    scope = {"type": "http", "method": "GET", "headers": [], "asgi": {"spec_version": "2.4"}}

    async def download() -> None:
        """通过 Router 流式响应入口执行一次下载。"""
        response = await stream_upstream(pool, worker, "GET", "/download", request=Request(scope))
        await response(scope, AsyncMock(), AsyncMock())

    operation = asyncio.create_task(download())
    try:
        await asyncio.wait_for(reading.wait(), 5)
        assert len(connections._requests) == worker.active_requests == 1
        if cancel_at == "body":
            operation.cancel("first")
            await asyncio.sleep(0)
            operation.cancel("second")
        else:
            finish_body.set()
        await asyncio.wait_for(closing.wait(), 5)
        assert any("ACTIVE" in connection.info() for connection in connections.connections)
        if cancel_at is not None:
            operation.cancel("disconnect")
            await asyncio.sleep(0)
        finish_close.set()
        if cancel_at is not None:
            with pytest.raises(asyncio.CancelledError, match="first" if cancel_at == "body" else "disconnect"):
                await asyncio.wait_for(operation, 5)
        else:
            with pytest.raises(httpx.RemoteProtocolError):
                await asyncio.wait_for(operation, 5)
        assert stream._closed
        assert worker.active_requests == 0
        assert len(connections._requests) == 0
        assert all("ACTIVE" not in connection.info() for connection in connections.connections)
    finally:
        finish_body.set()
        finish_close.set()
        await asyncio.gather(operation, return_exceptions=True)
        await pool.close()


async def test_httpcore_body_trace_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """多块正文和 EOF 的跟踪回调须在同一上下文中配对设置和重置令牌。"""
    context = ContextVar[str]("body_trace")
    token: Token[str] | None = None
    completed = False

    async def trace(name: str, info: dict[str, object]) -> None:
        """在真实 HTTP/1.1 正文开始和结束处校验上下文身份。"""
        nonlocal token, completed
        if name == "http11.receive_response_body.started":
            token = context.set("reading")
        elif name == "http11.receive_response_body.complete":
            assert token is not None
            context.reset(token)
            completed = True

    async def attach_trace(request: httpx.Request) -> None:
        """将跟踪回调传入底层 HTTPcore 请求。"""
        request.extensions["trace"] = trace

    pool = WorkerPool(RouterSettings(local_gpus="none", managed_webui=True))
    worker, _ = pool.register_remote("http://worker")
    connections = pool.client._transport._pool
    backend = httpcore.AsyncMockBackend([b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\n", b"a", b"bc"])
    monkeypatch.setattr(connections, "_network_backend", backend)
    pool.client.event_hooks["request"].append(attach_trace)
    scope = {"type": "http", "method": "GET", "headers": [], "asgi": {"spec_version": "2.4"}}
    send = AsyncMock()
    try:
        response = await stream_upstream(pool, worker, "GET", "/download", request=Request(scope))
        await asyncio.wait_for(response(scope, AsyncMock(), send), 5)
        messages = [call.args[0] for call in send.await_args_list]
        assert [msg["body"] for msg in messages if msg["type"] == "http.response.body"] == [b"a", b"bc", b""]
        assert completed and worker.active_requests == 0
        assert len(connections._requests) == 0
    finally:
        await pool.close()


@pytest.mark.parametrize("status", [200, 409], ids=["send-headers", "read-error-body"])
async def test_first_cancellation_survives_response_close(status: int) -> None:
    """分别在发送响应头和读取错误正文时取消，关闭响应期间再次取消仍保留最初原因。"""
    interrupted_stage, closing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            """让错误响应停在 HTTPX 的正文读取阶段。"""
            assert status == 409
            interrupted_stage.set()
            await release.wait()
            yield b""

    class Response(httpx.Response):
        async def aclose(self) -> None:
            """把两个入口的显式响应关闭停在第二次取消之前。"""
            closing.set()
            await release.wait()
            await super().aclose()

    async def send(message: Message) -> None:
        """在首个 ASGI 响应消息发送期间等待断连。"""
        assert message["type"] == "http.response.start"
        interrupted_stage.set()
        await release.wait()

    upstream = Response(status, stream=Stream())
    pool = WorkerPool(
        RouterSettings(local_gpus="none"),
        transport=httpx.MockTransport(lambda request: upstream),
    )
    worker, _ = pool.register_remote("http://worker")
    scope = {"type": "http", "method": "GET", "headers": [], "asgi": {"spec_version": "2.4"}}

    async def download() -> None:
        """成功响应进入 ASGI 发送，错误响应在代理入口直接读取。"""
        response = await stream_upstream(pool, worker, "GET", "/download", request=Request(scope))
        await response(scope, AsyncMock(), send)

    operation = asyncio.create_task(download())
    try:
        await asyncio.wait_for(interrupted_stage.wait(), 5)
        operation.cancel("first")
        await asyncio.wait_for(closing.wait(), 5)
        operation.cancel("second")
        assert worker.active_requests == 1
        release.set()
        with pytest.raises(asyncio.CancelledError, match="^first$"):
            await asyncio.wait_for(operation, 5)
        assert upstream.is_closed and worker.active_requests == 0
    finally:
        release.set()
        await asyncio.gather(operation, return_exceptions=True)
        await pool.close()


@pytest.mark.parametrize(("batch", "direct"), [(40, 0), (32, 2)])
async def test_refresh_all_bounds_probe_fanout(batch: int, direct: int) -> None:
    """批量和直接刷新的节点共用三十二组探测名额，额外请求在传输层外等待。"""
    calls = active = peak = 0
    saturated, release = asyncio.Event(), asyncio.Event()

    async def probe(request: httpx.Request) -> httpx.Response:
        """记录实际进入传输层的并发请求数，在第一批占满后统一放行。"""
        nonlocal calls, active, peak
        calls += 1
        active += 1
        peak = max(peak, active)
        if active == 96:
            saturated.set()
        try:
            await release.wait()
            return httpx.Response(200, json={"status": "ok", "data": []})
        finally:
            active -= 1

    pool = WorkerPool(RouterSettings(local_gpus="none"), transport=httpx.MockTransport(probe))
    for index in range(batch):
        pool.register_remote(f"http://worker-{index}")
    pending = [asyncio.create_task(pool.refresh_all())]
    try:
        await asyncio.wait_for(saturated.wait(), 5)
        for index in range(direct):
            extra, _ = pool.register_remote(f"http://extra-{index}")
            pending.append(asyncio.create_task(pool.refresh(extra)))
        await anyio.wait_all_tasks_blocked()
        assert calls == 96
        release.set()
        await asyncio.wait_for(asyncio.gather(*pending), 5)
        assert peak == 96 and calls == 3 * (batch + direct) and active == 0
        assert len(pool.healthy_workers()) == batch + direct
    finally:
        release.set()
        await asyncio.gather(*pending, return_exceptions=True)
        await pool.close()


async def test_worker_invalidation_after_lease_404_clears_headers() -> None:
    """先由续租 404 清除租约，再由节点失效归还预占并清除无限期保留路由上的认证头。"""
    app = create_app(
        RouterSettings(local_gpus="none", retention_seconds=0),
        transport=httpx.MockTransport(lambda request: httpx.Response(404)),
    )
    pool, registry = app.state.worker_pool, app.state.registry
    worker, _ = pool.register_remote("http://worker")
    worker.healthy = True
    reservation = pool.reserve_job(tier=None, required_sources=set())
    assert reservation is not None
    route = router_execution(registry, worker_id=worker.worker_id, upstream_id="expired", reservation=reservation)
    route.lease.held = True
    route.state.upstream_headers["authorization"] = "Bearer test"
    try:
        await tasks.maintain_task_result_leases(registry, pool)
        assert not route.lease.held and worker.active_jobs == 1
        assert route.state.upstream_headers == {"authorization": "Bearer test"}
        await pool._invalidate_worker(worker)
        assert route.state.upstream_lost and reservation.released and worker.active_jobs == 0
        assert route.state.upstream_headers == {}
    finally:
        app.state.source_store.close()
        await pool.close()


@pytest.mark.parametrize("lease_status", [200, 404])
async def test_submit_rollback_releases_headers_after_lease_ends(lease_status: int) -> None:
    """提交回滚期间执行真实续租，只有租约与预占均已释放时才清理认证头。"""
    headers = {"authorization": "Bearer test"}
    checking, release = asyncio.Event(), asyncio.Event()

    async def respond(request: httpx.Request) -> httpx.Response:
        """暂停提交的首次状态查询，让独立的续租请求先返回。"""
        if request.url.path == "/v1/tasks" and request.method == "POST":
            file = {"file_id": "remote-file", "file_name": "input.html", "status": "pending"}
            return httpx.Response(200, json={"task_id": "remote", "status": "pending", "files": [file]})
        if request.url.path == "/v1/tasks/remote/cancel" and request.method == "POST":
            return httpx.Response(200)
        assert request.method == "GET" and request.url.path == "/v1/tasks/remote"
        assert request.headers["authorization"] == headers["authorization"]
        if not checking.is_set():
            checking.set()
            await release.wait()
            return httpx.Response(404, json={"error": {"code": "task_not_found", "message": "Task expired"}})
        return httpx.Response(lease_status)

    app = create_app(RouterSettings(local_gpus="none"), transport=httpx.MockTransport(respond))
    pool, registry = app.state.worker_pool, app.state.registry
    worker, _ = pool.register_remote("http://worker")
    worker.healthy = True
    worker.features = {"sources": ["url"], "task_output_formats": ["default"]}
    request = Request({"type": "http", "app": app, "headers": [(b"authorization", b"Bearer test")]})
    backend = tasks.RouterTaskBackend(request, "owner", AsyncMock())
    item = TaskFileItem(file_id="file", file_name="input.html", url="https://source/input.html")
    submission = asyncio.create_task(backend.submit("public", UploadTaskOptions(tier="flash"), item, None))
    try:
        await asyncio.wait_for(checking.wait(), 5)
        await tasks.maintain_task_result_leases(registry, pool)
        route = registry.get("job", "public")
        assert route.lease.held is (lease_status == 200)
        assert route.state.reservation is not None and route.state.upstream_headers == headers
        release.set()
        with pytest.raises(ApiServerError, match="Task expired"):
            await asyncio.wait_for(submission, 5)
        assert route.state.execution.status == "failed"
        assert route.state.reservation is None and worker.active_jobs == 0
        assert route.lease.held is (lease_status == 200)
        assert route.state.upstream_headers == (headers if route.lease.held else {})
    finally:
        release.set()
        await asyncio.gather(submission, return_exceptions=True)
        app.state.source_store.close()
        await pool.close()
