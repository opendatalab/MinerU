# Copyright (c) Opendatalab. All rights reserved.
"""Router 到 V1 upstream 的 HTTP 转发、资源重写与流式响应。"""

from __future__ import annotations

import asyncio
import copy
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import suppress
from typing import Any

import anyio
import httpx
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from ...tasks.contracts import ErrorResponse
from .resources import ResourceRegistry
from .workers import WorkerPool, WorkerRequest, WorkerState

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)
_PROXY_REQUEST_HEADERS = frozenset({"forwarded", "x-real-ip"})
_TERMINAL_JOB_STATUSES = frozenset({"completed", "partial", "failed", "canceled"})


class RouterProxyError(RuntimeError):
    """表示 Router 自身产生且应使用 V1 error shape 返回的错误。"""

    def __init__(self, status_code: int, code: str, message: str, param: str | None = None) -> None:
        """保存 HTTP 状态、稳定错误码、消息和可选参数路径。"""
        self.status_code = status_code
        self.code = code
        self.message = message
        self.param = param
        super().__init__(message)


def router_error_response(exc: RouterProxyError) -> JSONResponse:
    """把 RouterProxyError 转成统一 V1 error response。"""
    error: dict[str, Any] = {
        "code": exc.code,
        "message": exc.message,
    }
    if exc.param is not None:
        error["param"] = exc.param
    return JSONResponse(status_code=exc.status_code, content={"error": error})


def forwarded_headers(request: Request) -> dict[str, str]:
    """保留认证和业务请求头，移除属于客户端到 Router 这一跳的代理来源信息。"""
    return {
        name: value
        for name, value in request.headers.items()
        if name.lower() not in _HOP_BY_HOP_HEADERS
        and name.lower() not in _PROXY_REQUEST_HEADERS
        and not name.lower().startswith("x-forwarded-")
    }


def response_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """过滤 upstream response 中不应由 Router 原样返回的 hop-by-hop 头。"""
    return {name: value for name, value in headers.items() if name.lower() not in _HOP_BY_HOP_HEADERS}


async def request_upstream(
    pool: WorkerPool,
    worker: WorkerState,
    method: str,
    path: str,
    *,
    request: Request | None = None,
    json_body: Any = None,
    content: bytes | AsyncIterator[bytes] | None = None,
    headers: Mapping[str, str] | None = None,
    follow_redirects: bool = False,
    timeout: float | httpx.Timeout | None = None,
    read_deadline: float | None = None,
) -> httpx.Response:
    """执行普通 upstream 请求，并把连接失败与超时转成稳定 Router 错误。"""
    generation = worker.generation
    outgoing_headers = forwarded_headers(request) if request is not None else {}
    outgoing_headers.pop("expect", None)
    if json_body is not None:
        outgoing_headers["content-type"] = "application/json"
    outgoing_headers.update(headers or {})
    reference = worker.acquire_request()
    upstream: httpx.Response | None = None
    active_error: BaseException | None = None
    try:
        if read_deadline is None:
            response = await pool.client.request(
                method,
                f"{worker.base_url}{path}",
                json=json_body,
                content=content,
                headers=outgoing_headers,
                follow_redirects=follow_redirects,
                timeout=httpx.USE_CLIENT_DEFAULT if timeout is None else timeout,
            )
        else:
            upstream_request = pool.client.build_request(
                method,
                f"{worker.base_url}{path}",
                json=json_body,
                content=content,
                headers=outgoing_headers,
                timeout=httpx.USE_CLIENT_DEFAULT if timeout is None else timeout,
            )
            upstream = await pool.client.send(upstream_request, stream=True, follow_redirects=follow_redirects)
            if isinstance(upstream.stream, httpx.AsyncByteStream) and not upstream.is_closed:
                upstream.stream = _CloseProtectedStream(upstream.stream, read_deadline=read_deadline)
            if not upstream.is_closed and read_deadline <= time.monotonic():
                raise RouterProxyError(504, "upstream_timeout", f"Upstream {worker.worker_id} timed out")
            try:
                await upstream.aread()
            except TimeoutError as exc:
                raise RouterProxyError(504, "upstream_timeout", f"Upstream {worker.worker_id} timed out") from exc
            response = upstream
        if response.status_code == 503 and worker.generation == generation:
            try:
                if (response.json().get("error") or {}).get("code") == "engine_dead":
                    pool.notify_engine_dead(worker)
            except (ValueError, AttributeError):
                pass
        return response
    except httpx.TimeoutException as exc:
        active_error = RouterProxyError(504, "upstream_timeout", f"Upstream {worker.worker_id} timed out")
        raise active_error from exc
    except httpx.HTTPError as exc:
        active_error = RouterProxyError(502, "upstream_unavailable", f"Upstream {worker.worker_id} is unavailable")
        raise active_error from exc
    except BaseException as exc:
        # 保留首次取消或读取失败，避免关闭响应时的传输错误覆盖它。
        active_error = exc
        raise
    finally:
        try:
            if upstream is not None and not upstream.is_closed:
                await _close_upstream_response(upstream)
        except asyncio.CancelledError:
            if not isinstance(active_error, asyncio.CancelledError):
                raise
        except httpx.TimeoutException as exc:
            if active_error is None:
                raise RouterProxyError(504, "upstream_timeout", f"Upstream {worker.worker_id} timed out") from exc
        except httpx.HTTPError as exc:
            if active_error is None:
                raise RouterProxyError(502, "upstream_unavailable", f"Upstream {worker.worker_id} is unavailable") from exc
        finally:
            reference.release()


async def _drain_shielded(task: asyncio.Task[Any], *, propagate_task_error: bool = True) -> None:
    """等待独立任务收尾，屏蔽 AnyIO 重复取消并保留第一次原生取消的身份。"""
    cancelled_exc: asyncio.CancelledError | None = None
    with anyio.CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.wait((task,))
            except asyncio.CancelledError as exc:
                if cancelled_exc is None:
                    cancelled_exc = exc
    if not task.cancelled():
        if propagate_task_error and cancelled_exc is None:
            task.result()
        else:
            task.exception()
    if cancelled_exc is not None:
        raise cancelled_exc
    if propagate_task_error and task.cancelled():
        task.result()


async def _close_upstream_response(upstream: httpx.Response | httpx.AsyncByteStream) -> None:
    """在独立任务中关闭流，等连接归还后再传播取消。"""
    await _drain_shielded(asyncio.create_task(upstream.aclose()))


class _CloseProtectedStream(httpx.AsyncByteStream):
    """保护 HTTPX 在正文读完时触发的自动关闭，包括读取错误响应的路径。"""

    def __init__(self, stream: httpx.AsyncByteStream, *, read_deadline: float | None = None) -> None:
        """保留原始字节流及其连接归还逻辑。"""
        self._stream = stream
        self._read_deadline = read_deadline
        self._reader_task: asyncio.Task[None] | None = None
        self._receive_stream: MemoryObjectReceiveStream[bytes] | None = None
        self._read_scope: anyio.CancelScope | None = None
        self._stop_requested = False
        self._read_error: BaseException | None = None
        self._close_task: asyncio.Task[None] | None = None

    async def _read_loop(self, send_stream: MemoryObjectSendStream[bytes]) -> None:
        """在同一上下文读至 EOF，让 HTTPcore 的内部关闭屏蔽断连取消。"""
        iterator: AsyncIterator[bytes] | None = None
        try:
            with anyio.CancelScope() as scope:
                self._read_scope = scope
                if self._stop_requested:
                    scope.cancel()
                remaining: float | None = None
                if self._read_deadline is not None:
                    remaining = self._read_deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Upstream response body timed out")
                with anyio.fail_after(remaining):
                    iterator = self._stream.__aiter__()
                    async for chunk in iterator:
                        await send_stream.send(chunk)
        except BaseException as exc:
            self._read_error = exc
        finally:
            self._read_scope = None
            with anyio.CancelScope(shield=True):
                send_stream.close()
                try:
                    if hasattr(iterator, "aclose"):
                        await iterator.aclose()
                finally:
                    await self._close_stream_once()

    def _request_stop(self) -> None:
        """唤醒等候发送的读取任务，通过其作用域取消仍在等待的上游读取。"""
        self._stop_requested = True
        if self._receive_stream is not None:
            self._receive_stream.close()
        if self._read_scope is not None:
            self._read_scope.cancel()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        """用单槽缓冲转发正文，退出时等读取任务归还连接并保留原始异常。"""
        send_stream: MemoryObjectSendStream[bytes]
        send_stream, receive_stream = anyio.create_memory_object_stream(1)
        self._receive_stream = receive_stream
        self._reader_task = asyncio.create_task(self._read_loop(send_stream))
        try:
            async for chunk in receive_stream:
                yield chunk
            await _drain_shielded(self._reader_task, propagate_task_error=False)
        except BaseException as active_exc:
            self._request_stop()
            with suppress(asyncio.CancelledError):
                await _drain_shielded(self._reader_task, propagate_task_error=False)
            try:
                with suppress(asyncio.CancelledError):
                    await self._close_stream_once()
            except Exception as close_error:
                raise active_exc from close_error
            raise
        finally:
            receive_stream.close()
        if self._read_error is not None:
            raise self._read_error
        self._reader_task.result()  # 正常读完时仍需传播底层关闭错误。

    async def _close_stream_once(self) -> None:
        """让读取失败和响应结束共用同一次关闭，并等待连接归还。"""
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._stream.aclose())
        await _drain_shielded(self._close_task)

    async def aclose(self) -> None:
        """停止正文转发；即使尚未开始读取，也要关闭已取得的上游响应。"""
        self._request_stop()
        if self._reader_task is not None:
            await _drain_shielded(self._reader_task, propagate_task_error=False)
        await self._close_stream_once()


class _UpstreamStreamingResponse(StreamingResponse):
    """把节点引用持有到 ASGI 响应结束，响应头发送失败或 body 未启动也能回收。"""

    def __init__(self, upstream: httpx.Response, reference: WorkerRequest) -> None:
        """接管已打开的 HTTP 流及其节点引用，避免下载过程中注销节点。"""
        self._upstream = upstream
        self._reference = reference
        super().__init__(
            self._body(),
            status_code=upstream.status_code,
            headers=response_headers(upstream.headers),
            media_type=upstream.headers.get("content-type"),
        )

    async def _body(self) -> AsyncIterator[bytes]:
        """兼容已缓冲的测试响应，并直接转发真实 upstream 原始字节流。"""
        if self._upstream.is_stream_consumed:
            yield self._upstream.content
            return
        async for chunk in self._upstream.aiter_raw():
            yield chunk

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """无论正常完成、断连或发送异常，都关闭 upstream 并归还节点引用。"""
        active_cancel: asyncio.CancelledError | None = None
        try:
            await super().__call__(scope, receive, send)
        except asyncio.CancelledError as exc:
            active_cancel = exc
            raise
        finally:
            try:
                await _close_upstream_response(self._upstream)
            except asyncio.CancelledError:
                if active_cancel is None:
                    raise
            finally:
                self._reference.release()


async def stream_upstream(
    pool: WorkerPool,
    worker: WorkerState,
    method: str,
    path: str,
    *,
    request: Request,
) -> Response:
    """以流式方式代理 upstream 文件内容并在完成后关闭响应。"""
    upstream_request = pool.client.build_request(
        method,
        f"{worker.base_url}{path}",
        headers=forwarded_headers(request),
    )
    reference = worker.acquire_request()
    upstream: httpx.Response | None = None
    transferred = False
    active_cancel: asyncio.CancelledError | None = None
    try:
        upstream = await pool.client.send(upstream_request, stream=True)
        if isinstance(upstream.stream, httpx.AsyncByteStream) and not upstream.is_closed:
            upstream.stream = _CloseProtectedStream(upstream.stream)
        if upstream.status_code >= 400:
            await upstream.aread()
            return passthrough_response(upstream)
        response = _UpstreamStreamingResponse(upstream, reference)
        transferred = True
        return response
    except asyncio.CancelledError as exc:
        active_cancel = exc
        raise
    except httpx.TimeoutException as exc:
        raise RouterProxyError(504, "upstream_timeout", f"Upstream {worker.worker_id} timed out") from exc
    except httpx.HTTPError as exc:
        raise RouterProxyError(502, "upstream_unavailable", f"Upstream {worker.worker_id} is unavailable") from exc
    finally:
        if not transferred:
            try:
                if upstream is not None:
                    await _close_upstream_response(upstream)
            except asyncio.CancelledError:
                if active_cancel is None:
                    raise
            finally:
                reference.release()


def passthrough_response(upstream: httpx.Response) -> Response:
    """保留成功响应，严格校验上游错误并省略空参数，避免转发旧协议或畸形错误。"""
    if upstream.status_code >= 400:
        try:
            error = ErrorResponse.model_validate_json(upstream.content)
        except ValueError as exc:
            raise RouterProxyError(502, "invalid_upstream_response", "Upstream returned an invalid error response") from exc
        headers = response_headers(upstream.headers)
        # 错误正文已经解码并重新序列化，不能沿用上游的内容编码和媒体类型。
        headers.pop("content-encoding", None)
        headers.pop("content-type", None)
        return JSONResponse(error.model_dump(exclude_none=True), status_code=upstream.status_code, headers=headers)
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        headers=response_headers(upstream.headers),
        media_type=upstream.headers.get("content-type"),
    )


def json_or_error(upstream: httpx.Response) -> dict[str, Any]:
    """读取成功 JSON；非成功响应或非法 JSON 直接转成代理错误。"""
    if upstream.status_code >= 400:
        message = upstream.text or f"Upstream returned HTTP {upstream.status_code}"
        try:
            payload = upstream.json()
            message = str((payload.get("error") or {}).get("message") or message)
        except ValueError:
            pass
        raise RouterProxyError(upstream.status_code, "upstream_error", message)
    try:
        payload = upstream.json()
    except ValueError as exc:
        raise RouterProxyError(502, "invalid_upstream_response", "Upstream returned invalid JSON") from exc
    if not isinstance(payload, dict):
        raise RouterProxyError(502, "invalid_upstream_response", "Upstream JSON response must be an object")
    return payload


def rewrite_file_payload(
    payload: dict[str, Any],
    worker: WorkerState,
    registry: ResourceRegistry,
    owner_scope: str,
    *,
    public_id: str | None = None,
) -> dict[str, Any]:
    """注册 upstream file 并把响应中的 file ID 改成 Router 公共 ID。"""
    rewritten = copy.deepcopy(payload)
    upstream_id = str(rewritten.get("id") or rewritten.get("file_id") or "")
    if not upstream_id:
        return rewritten
    route = registry.register_file(
        owner_scope=owner_scope,
        worker_id=worker.worker_id,
        upstream_id=upstream_id,
        public_id=public_id,
    )
    if "id" in rewritten:
        rewritten["id"] = route.public_id
    if "file_id" in rewritten:
        rewritten["file_id"] = route.public_id
    route.payload = copy.deepcopy(rewritten)
    return rewritten


def require_worker_generation(worker: WorkerState, generation: int) -> None:
    """阻止 replacement 期间的迟到响应发布旧进程的资源标识。"""
    if worker.generation != generation or not worker.base_url:
        raise RouterProxyError(503, "upstream_unavailable", "Worker changed while the request was being submitted")


__all__ = [
    "RouterProxyError",
    "forwarded_headers",
    "json_or_error",
    "passthrough_response",
    "request_upstream",
    "require_worker_generation",
    "rewrite_file_payload",
    "router_error_response",
    "stream_upstream",
]
