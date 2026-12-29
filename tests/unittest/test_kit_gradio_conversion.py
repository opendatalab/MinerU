"""完整响应、任务隔离和不可取消输出线程的回归测试。"""

from __future__ import annotations

import asyncio
import inspect
import json
import shutil
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock
from urllib.parse import unquote

import pytest
from PIL import Image

from mineru_webui import document_io
from mineru_webui import app as gradio_app
from mineru_webui.client import V1ArtifactError, V1ServerCapabilities
from mineru_webui.conversion import ConversionRun, SessionConversions
from mineru_webui.status import STATUS_COMPLETED, STATUS_PROCESSING_ON_SERVER
from mineru.parser.base import ParseResult
from tests.unittest.test_kit_gradio import _middle_json, _pdf_bytes


def _application(tmp_path: Path, client: Any) -> Any:
    """使用真实组件注册转换和轮询事件，仅替换解析服务。"""
    return gradio_app.build_gradio_app(
        client,
        V1ServerCapabilities("http://unused.test", ("flash", "basic"), ("zip",), ("file_id",)),
        output_root=tmp_path / "output",
        enable_example=False,
    )


def _callback(app: Any, name: str) -> Any:
    """按名称读取事件，避免依赖组件数量和内部编号。"""
    return next(fn.fn for fn in app.fns.values() if fn.name == name)


def _ticket(index: int) -> str:
    """生成有序浏览器提交，用于模拟响应乱序和取消先到。"""
    return json.dumps({"run_id": f"{index:032x}", "revision": index})


def _conversions(app: Any) -> SessionConversions:
    """读取公开回调持有的注册表，验证请求结束后的资源所有权。"""
    return inspect.getclosurevars(_callback(app, "convert_handler")).nonlocals["conversions"]


def test_embedded_conversion_limit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """直接构建界面时省略参数可读取环境，显式 None 始终交给后端。"""
    monkeypatch.delenv("MINERU_WEBUI_CONCURRENCY", raising=False)
    assert SessionConversions().slot is not None
    monkeypatch.setenv("MINERU_WEBUI_CONCURRENCY", "2")
    demo = _application(tmp_path, Mock())
    slot = _conversions(demo).slot
    assert slot is not None

    async def acquire_both() -> None:
        """通过实际获取槽位确认环境配置的并发数。"""
        assert slot is not None
        async with slot:
            assert not slot.locked()
            async with slot:
                assert slot.locked()

    try:
        asyncio.run(acquire_both())
    finally:
        demo.close()
    for invalid in ("0", "-1", "1.5", ""):
        monkeypatch.setenv("MINERU_WEBUI_CONCURRENCY", invalid)
        with pytest.raises(ValueError, match="MINERU_WEBUI_CONCURRENCY"):
            SessionConversions()
        assert SessionConversions(conversion_concurrency=None).slot is None


@pytest.mark.parametrize("with_session", [False, True])
@pytest.mark.parametrize("outcome", ["success", "input_error", "prepare_error", "parse_error", "cancelled"])
@pytest.mark.parametrize("extension", ["pdf", "png"])
def test_public_conversion_releases_runs(tmp_path: Path, with_session: bool, outcome: str, extension: str) -> None:
    """公开请求的所有退出路径都释放任务，成功响应中的素材仍能独立下载。"""
    source = tmp_path / f"source.{extension}"
    if extension == "pdf":
        source.write_bytes(_pdf_bytes())
    else:
        Image.new("RGB", (20, 30), "red").save(source)
    client = SimpleNamespace(parse_file=AsyncMock(return_value=ParseResult(middle_json=_middle_json(with_image=False))))
    if outcome == "parse_error":
        client.parse_file.side_effect = V1ArtifactError("controlled failure")
    elif outcome == "cancelled":
        client.parse_file.side_effect = asyncio.CancelledError()
    app = _application(tmp_path, client)
    convert = _callback(app, "convert_handler")
    downloader = _callback(app, "handler")
    conversions = _conversions(app)
    sources = inspect.getclosurevars(convert).nonlocals["conversion_service"].sources
    if outcome == "prepare_error":
        sources.document_io.prepare_source = Mock(side_effect=OSError("controlled preparation failure"))

    async def scenario() -> None:
        """连续使用不同 API 会话，确认注册表不会随请求数量增长。"""
        for index in range(3):
            request = SimpleNamespace(session_hash=f"api-{index}") if with_session else None
            response = await convert(None if outcome == "input_error" else str(source), 0, "", False, request)
            assert len(response) == 16
            assert conversions.runs == {}
            assert conversions.revisions == {}
            if not with_session:
                assert sources.current == {}
                assert sources.revisions == {}
                directories = list((tmp_path / "output/gradio/sources").glob("*"))
                assert len(directories) == (index + 1 if outcome == "success" else 0)
            if outcome == "success":
                state = response[6]
                assert state and Path(state["root"]).is_dir()
                assert Path(state["prepared_source"]["preview_pdf_path"]).is_file()
                path, receipt = downloader(state, json.dumps({"run_id": response[7]}), request)
                assert path and Path(path).is_file() and not json.loads(receipt)["error"]
            elif outcome != "cancelled":
                assert "Failed:" in response[0] and response[6] is None

    asyncio.run(scenario())


def test_public_conversion_recovers_preparation_in_same_session(tmp_path: Path) -> None:
    """公开 API 在准备故障恢复后可用同一会话和上传路径再次转换。"""
    source = tmp_path / "source.pdf"
    source.write_bytes(_pdf_bytes())
    client = SimpleNamespace(parse_file=AsyncMock(return_value=ParseResult(middle_json=_middle_json(with_image=False))))
    app = _application(tmp_path, client)
    convert = _callback(app, "convert_handler")
    sources = inspect.getclosurevars(convert).nonlocals["conversion_service"].sources
    prepare = Mock(wraps=sources.document_io.prepare_source, side_effect=OSError("temporary copy failure"))
    sources.document_io.prepare_source = prepare
    request = SimpleNamespace(session_hash="api-retry")

    async def scenario() -> None:
        """第一次返回原始错误，第二次重做准备并产出可用预览和下载记录。"""
        failure = await convert(str(source), 0, "", False, request)
        assert "temporary copy failure" in failure[0] and failure[6] is None
        client.parse_file.assert_not_awaited()
        prepare.side_effect = None
        success = await convert(str(source), 0, "", False, request)
        assert "Completed" in success[0] and success[6]
        assert prepare.call_count == 2
        client.parse_file.assert_awaited_once()
        await sources.retire(request.session_hash)
        assert sources.current == {} and sources.revisions == {}
        assert Path(success[6]["prepared_source"]["preview_pdf_path"]).is_file()

    asyncio.run(scenario())


def test_public_cleanup_preserves_replacement_ui_run(tmp_path: Path) -> None:
    """旧公开请求结束时只清理自身，不能删除同会话的新浏览器任务。"""
    source = tmp_path / "source.pdf"
    source.write_bytes(_pdf_bytes())
    first_started, second_started, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = 0

    async def parse_file(*_args: Any, **_kwargs: Any) -> ParseResult:
        """让旧请求等待取消，新任务保持运行直到检查完旧请求的清理。"""
        nonlocal calls
        calls += 1
        if calls == 1:
            first_started.set()
            await asyncio.Future()
        second_started.set()
        await release.wait()
        return ParseResult(middle_json=_middle_json(with_image=False))

    app = _application(tmp_path, SimpleNamespace(parse_file=parse_file))
    public, ui, poll = (_callback(app, name) for name in ("convert_handler", "convert_ui", "read_conversion_status"))
    request = SimpleNamespace(session_hash="replacement")

    async def scenario() -> None:
        """以真实回调触发替换，并验证新任务完成后的快照仍可轮询。"""
        first = asyncio.create_task(public(str(source), 0, "", False, request))
        second = None
        try:
            await asyncio.wait_for(first_started.wait(), 3)
            second = asyncio.create_task(ui(str(source), 0, "", False, _ticket(1), request))
            await asyncio.wait_for(second_started.wait(), 3)
            await asyncio.wait_for(first, 3)
            assert _conversions(app).current("replacement", f"{1:032x}") is not None
            assert not second.done()
            release.set()
            receipt = json.loads(await asyncio.wait_for(second, 3))
            snapshot = json.loads(poll(_ticket(1), request))
            assert snapshot["terminal"] and snapshot["sequence"] == receipt["sequence"]
            assert "Completed" in receipt["outputs"][0]
        finally:
            release.set()
            first.cancel()
            if second is not None:
                second.cancel()
            await asyncio.gather(first, *([second] if second is not None else []), return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("status", ["failed", "canceled"])
@pytest.mark.parametrize("browser", [False, True])
def test_final_error_replaces_provisional_failure(tmp_path: Path, status: str, browser: bool) -> None:
    """失败通知先到达时，公开响应和浏览器回执仍包含最终错误详情。"""
    source = tmp_path / "source.pdf"
    source.write_bytes(_pdf_bytes())
    provisional = f"Failed: server task {status}"
    detail = "page_range_invalid: requested page does not exist"

    async def parse_file(*_args: Any, status_callback: Any, **_kwargs: Any) -> ParseResult:
        """模拟 HTTP 客户端关闭时让出事件循环，确保通用失败先被发布。"""
        status_callback(provisional)
        await asyncio.sleep(0)
        raise V1ArtifactError(detail, code="page_range_invalid")

    app = _application(tmp_path, SimpleNamespace(parse_file=parse_file))
    request = SimpleNamespace(session_hash="failure-detail")

    async def scenario() -> None:
        """最终回执可覆盖已到达的失败快照，随后普通通知不能覆盖错误。"""
        if browser:
            receipt = json.loads(await _callback(app, "convert_ui")(str(source), 0, "", False, _ticket(1), request))
            response = receipt["outputs"]
            run = _conversions(app).runs[request.session_hash]
            assert detail in run.snapshot and run.state.message == f"Failed: {detail}"
            snapshot = json.loads(_callback(app, "read_conversion_status")(_ticket(1), request))
            assert snapshot["sequence"] == receipt["sequence"] and snapshot["terminal"]
            run.publish(provisional)
            assert run.state.message == f"Failed: {detail}"
        else:
            response = await _callback(app, "convert_handler")(str(source), 0, "", False, request)
        assert detail in response[0] and "server task" not in response[0]
        assert response[6] == ("" if browser else None)

    asyncio.run(scenario())


@pytest.mark.parametrize("terminal", ["failed", "completed", "cancelled"])
def test_final_failure_respects_terminal_boundaries(terminal: str) -> None:
    """明确的最终失败只能替换失败，成功和取消终态仍拒绝任何更新。"""
    run = ConversionRun("terminal-boundary")
    if terminal == "cancelled":
        run.cancel()
    else:
        run.publish("Failed: provisional" if terminal == "failed" else STATUS_COMPLETED)
    previous_snapshot = run.snapshot
    previous_sequence = run.state.sequence
    run.publish("Failed: final detail", final_failure=True)
    if terminal == "failed":
        assert run.state.message == "Failed: final detail"
        assert run.state.sequence == previous_sequence + 1
        assert json.loads(run.snapshot)["terminal"]
    else:
        assert run.snapshot == previous_snapshot and run.state.sequence == previous_sequence
    final_snapshot = run.snapshot
    run.publish(STATUS_PROCESSING_ON_SERVER, final_failure=True)
    run.publish("Failed: late callback")
    assert run.snapshot == final_snapshot


def test_frontend_conversion_receipts() -> None:
    """执行真实前端脚本，覆盖迟到状态、清除、失败和重复回执。"""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node unavailable")
    result = subprocess.run([node, str(Path(__file__).with_suffix(".cjs"))], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr


def test_source_preview_and_conversion_follow_frontend_preparation(tmp_path: Path) -> None:
    """预览和转换均在匹配票据生成后串联，票据更新自身不能额外触发任务。"""
    app = _application(tmp_path, SimpleNamespace())
    dependencies = {item["id"]: item for item in app.config["dependencies"]}
    for name in ("prepare_uploaded_source", "update_file_preview", "prepare_source_preview", "convert_ui"):
        callback = next(fn for fn in app.fns.values() if fn.name == name)
        event = dependencies[callback._id]
        begin = dependencies[event["trigger_after"]]
        ticket = callback.inputs[-1]
        assert begin["backend_fn"] is False and begin["queue"] is False and begin["js"]
        assert ticket._id in begin["outputs"]
        assert event["api_visibility"] == "private"
        assert not any((ticket._id, "change") in item["targets"] for item in dependencies.values())


def test_local_selection_resets_results_before_upload_finishes(tmp_path: Path) -> None:
    """本地替换尚无服务端路径时就清空旧正文、JSON 和下载，上传失败也不残留旧结果。"""
    app = _application(tmp_path, SimpleNamespace())
    preview = _callback(app, "update_file_preview")
    request = SimpleNamespace(session_hash="local-replacement")
    old = json.dumps({"id": "a" * 32, "revision": 1, "path": "/cache/old.pdf"})
    preview("/cache/old.pdf", request, old)
    selected = json.dumps({"id": "b" * 32, "revision": 2, "path": ""})
    updates = preview(None, request, selected)
    assert updates[0]["value"] is None
    assert updates[5] == updates[-1] == ""
    assert updates[6] is None and updates[7] == ""
    assert all(update["interactive"] is False for update in updates[8:15])
    assert all(update == {"__type__": "update"} for update in preview(None, request, selected))


@pytest.mark.parametrize("extension", ["docx", "csv"])
def test_native_example_ready_does_not_wait_for_previous_preparation(tmp_path: Path, extension: str) -> None:
    """原生示例就绪不等待旧图片准备，关闭会话仍等待自身后台清理且不阻塞其他会话。"""
    from mineru_webui.sources import PreparedSource

    image = tmp_path / "previous.png"
    Image.new("RGB", (20, 30), "red").save(image)
    example = tmp_path / f"example.{extension}"
    example.write_bytes(b"native example")
    started, finish = threading.Event(), threading.Event()
    app = _application(tmp_path, SimpleNamespace())
    prepare = _callback(app, "prepare_uploaded_source")
    sources = inspect.getclosurevars(prepare).nonlocals["conversion_service"].sources
    original = sources.document_io.prepare_source
    request = SimpleNamespace(session_hash="native-example")

    def delayed(path: Path, *, source_id: str, output_root: Path) -> PreparedSource:
        """保持旧图片的同步准备未完成，以检测就绪回执和关闭回收的等待边界。"""
        started.set()
        assert finish.wait(10)
        return original(path, source_id=source_id, output_root=output_root)

    sources.document_io.prepare_source = delayed

    async def scenario() -> None:
        """通过真实上传和关闭回调交错请求，确认旧任务安全退出后才删除目录。"""
        first = json.dumps({"id": "a" * 32, "revision": 1, "path": str(image)})
        replacement = json.dumps({"id": "b" * 32, "revision": 2, "path": str(example)})
        old = asyncio.create_task(prepare(str(image), first, request))
        pending: list[asyncio.Task[Any]] = [old]
        try:
            assert await asyncio.to_thread(started.wait, 2)
            native = asyncio.create_task(prepare(str(example), replacement, request))
            pending.append(native)
            ready, _ = await asyncio.wait({native}, timeout=1)
            assert native in ready, "Native example is blocked by the old preparation"
            assert json.loads(native.result()) == {"id": "b" * 32, "path": str(example), "pdf": None, "error": ""}
            assert not old.done() and not finish.is_set()
            unrelated = asyncio.create_task(sources.retire("unrelated-session"))
            pending.append(unrelated)
            ready, _ = await asyncio.wait({unrelated}, timeout=1)
            assert unrelated in ready, "Another session is blocked by the old preparation"
            closing = asyncio.create_task(_callback(app, "unload_session")(request))
            pending.append(closing)
            await asyncio.sleep(0)
            assert not closing.done()
        finally:
            finish.set()
            await asyncio.gather(*pending, return_exceptions=True)
        assert "expired" in json.loads(old.result())["error"]
        closing.result()
        assert not (tmp_path / "output/gradio/sources" / ("a" * 32)).exists()
        assert request.session_hash not in sources.current and request.session_hash not in sources.revisions

    asyncio.run(scenario())


def test_conversion_and_poll_are_full_non_generator_responses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """通过 Gradio process_api 反复序列化，确认结果不会创建生成器差分缓存。"""
    from gradio import Request
    from gradio.data_classes import FileData
    from gradio.state_holder import SessionState

    upload_dir = tmp_path / "uploads"
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(upload_dir))
    upload_dir.mkdir()
    uploaded = upload_dir / "中文 #1.pdf"
    uploaded.write_bytes(_pdf_bytes())
    client = SimpleNamespace(parse_file=AsyncMock(return_value=ParseResult(middle_json=_middle_json(with_image=False))))
    app = _application(tmp_path, client)
    ui = next(fn for fn in app.fns.values() if fn.name == "convert_ui")
    poll = next(fn for fn in app.fns.values() if fn.name == "read_conversion_status")
    public = next(fn for fn in app.fns.values() if fn.name == "convert_handler")
    assert all(inspect.iscoroutinefunction(fn.fn) for fn in (ui, public))
    assert all(not inspect.isasyncgenfunction(fn.fn) for fn in (ui, public, poll))
    assert poll.queue is False and len(public.inputs) == 4 and len(public.outputs) == 16
    # 模拟已上传的文件，保留 Gradio 实际输入预处理和输出序列化。
    file_input = FileData(path=str(uploaded)).model_dump()
    request = Request(session_hash="serial", headers={"host": "localhost:7860"})
    session = SessionState(app)

    async def scenario() -> None:
        """连续成功和失败仍只返回完整回执，并保持终态及下载所有权。"""
        for index in range(1, 31):
            failed = index % 5 == 0
            client.parse_file.side_effect = RuntimeError("controlled failure") if failed else None
            response = await app.process_api(
                ui,
                [file_input, index % 2, "", False, _ticket(index)],
                state=session,
                request=request,
                session_hash="serial",
                event_id=str(index),
            )
            assert response["is_generating"] is False and response["iterator"] is None
            receipt = json.loads(response["data"][0])
            assert receipt["run_id"] == f"{index:032x}"
            assert len(receipt["outputs"]) == 15
            status = await app.process_api(poll, [_ticket(index)], state=session, request=request, session_hash="serial")
            snapshot = json.loads(status["data"][0])
            assert snapshot["terminal"] and snapshot["sequence"] == receipt["sequence"]
            if failed:
                assert "Failed:" in receipt["outputs"][0]
            else:
                file = receipt["outputs"][2]["value"]
                assert file["meta"]["_type"] == "gradio.FileData"
                assert unquote(file["url"]).endswith(file["path"]) and Path(file["path"]).is_file()
                downloader = next(fn.fn for fn in app.fns.values() if fn.name == "handler")
                path, download_receipt = downloader(None, json.dumps({"run_id": receipt["outputs"][6]}), request)
                assert path and not json.loads(download_receipt)["error"]
            assert not app.pending_diff_streams

    asyncio.run(scenario())


def test_cancelled_sync_output_keeps_slot_until_thread_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """输出线程被取消后继续持槽，旧回执失效且新任务只能在线程退出后开始。"""
    source = tmp_path / "source.pdf"
    source.write_bytes(_pdf_bytes())
    started, release = threading.Event(), threading.Event()
    persist = document_io.artifacts.persist_parse_result
    client = SimpleNamespace(parse_file=AsyncMock(return_value=ParseResult(middle_json=_middle_json(with_image=False))))
    calls = 0

    def slow_output(*args: Any, **kwargs: Any) -> Any:
        """第一次输出停在同步线程中，取消也不能提前释放该工作。"""
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            assert release.wait(10)
        return persist(*args, **kwargs)

    monkeypatch.setattr(document_io.artifacts, "persist_parse_result", slow_output)
    app = _application(tmp_path, client)
    convert, poll, cancel = (_callback(app, name) for name in ("convert_ui", "read_conversion_status", "cancel_ui_conversion"))
    request = SimpleNamespace(session_hash="same-session")

    async def scenario() -> None:
        """多次取消不能使同步工作逃逸到执行槽外，也不能取消较新的任务。"""
        first = asyncio.create_task(convert(str(source), 0, "", False, _ticket(1), request))
        pending: list[asyncio.Task[Any]] = [first]
        try:
            assert await asyncio.to_thread(started.wait, 3)
            assert "Preparing outputs" in poll(_ticket(1), request)
            cancellation = asyncio.create_task(cancel(_ticket(1), request))
            pending.append(cancellation)
            await asyncio.sleep(0.01)
            assert poll(_ticket(1), request) == "" and not first.done()
            second = asyncio.create_task(convert(str(source), 0, "", False, _ticket(2), request))
            pending.append(second)
            await asyncio.sleep(0.01)
            assert "Queued locally" in poll(_ticket(2), request)
            # 模拟 Gradio 取消与显式取消同时到达。
            first.cancel()
            await cancel(_ticket(1), request)
            await asyncio.sleep(0.01)
            assert client.parse_file.await_count == 1 and not first.done()
            release.set()
            assert await first == ""
            await cancellation
            result = json.loads(await second)
            assert result["run_id"] == f"{2:032x}" and "Completed" in result["outputs"][0]
            assert client.parse_file.await_count == 2
            # 取消先于排队提交到达时，旧提交不能重新建立状态。
            await cancel(_ticket(3), request)
            assert await convert(str(source), 0, "", False, _ticket(3), request) == ""
            assert client.parse_file.await_count == 2
        finally:
            release.set()
            await asyncio.gather(*pending, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("legacy", [False, True])
def test_public_image_range_uses_prepared_pdf(tmp_path: Path, legacy: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """公开转换入口对已知页数与旧宿主均校验派生 PDF，并传递相同范围给解析和保存。"""
    from dataclasses import replace

    from mineru_webui.sources import PreparedSource, prepare_source
    from test_kit_gradio_document_io import _RecordingDocumentIO
    from test_long_page_pagination_integration import _image

    source = tmp_path / "long.png"
    source.write_bytes(_image(5400))
    monkeypatch.setenv("MINERU_LONG_PAGE_PAGINATION", "auto")
    monkeypatch.delenv("MINERU_LONG_PAGE_MAX_HEIGHT_PX", raising=False)
    host = _RecordingDocumentIO()
    if legacy:

        def legacy_prepare(path: Path, *, source_id: str, output_root: Path) -> PreparedSource:
            """模拟能生成正确 PDF，但未回传页数的宿主。"""
            return replace(prepare_source(path, source_id=source_id, output_root=output_root), output_page_count=None)

        monkeypatch.setattr(host, "prepare_source", legacy_prepare)
    client = SimpleNamespace(parse_file=AsyncMock(return_value=ParseResult(middle_json=_middle_json(with_image=False))))
    app = gradio_app.build_gradio_app(
        client,
        V1ServerCapabilities("http://unused.test", ("flash",), ("zip",), ("file_id",)),
        output_root=tmp_path,
        enable_example=False,
        max_pages=20,
        document_io=host,
    )
    convert = _callback(app, "convert_handler")

    async def scenario() -> None:
        """先拒绝超限或语法错误的请求，再通过同一入口检查三个合法选区。"""
        request = SimpleNamespace(session_hash="range-test")
        for raw in ("all", "1-21"):
            outputs = await convert(str(source), 0, raw, False, request)
            assert "单次最多解析 20 页，当前选择了 21 页。" in outputs[0]
            client.parse_file.assert_not_awaited()
        outputs = await convert(str(source), 0, "bad range", False, request)
        assert "page_range_invalid" in outputs[0] and "Invalid page range" in outputs[0]
        assert "单次最多解析 20 页" not in outputs[0]
        client.parse_file.assert_not_awaited()
        for raw, expected in (("", "1-20"), ("2-21", "2-21"), ("21", "21")):
            outputs = await convert(str(source), 0, raw, True, request)
            state = outputs[6]["prepared_source"]
            assert state["output_page_count"] == "21"
            path = Path(state["parse_path"])
            call = client.parse_file.await_args
            assert call.args == (path,) and call.kwargs["page_range"] == expected and call.kwargs["ocr_mode"] == "auto"
            assert host.calls[-1] == ("persist", source.resolve(), tmp_path, expected)
            saved = json.loads(Path(outputs[6]["middle_json_path"]).read_text(encoding="utf-8"))
            assert saved["metadata"]["file_suffix"] == "pdf"
            assert saved["extensions"]["source_file_suffix"] == "png"
            assert (("metadata", str(path)) in host.calls) == legacy

    try:
        asyncio.run(scenario())
    finally:
        app.close()
