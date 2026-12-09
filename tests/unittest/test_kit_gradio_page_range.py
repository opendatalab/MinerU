"""Gradio 双滑块的页数预检、请求约束和前端状态回归。"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pypdfium2 as pdfium
import pytest
from click import unstyle
from pypdf import PdfWriter
from typer.testing import CliRunner

from mineru.errors import InvalidRequestError
from mineru.filetypes import FLASH_ONLY_PARSE_EXTENSIONS, IMAGE_EXTENSIONS, TIERED_PARSE_EXTENSIONS
from mineru.kit.gradio import app as gradio_app
from mineru.kit.gradio.i18n import MESSAGES
from mineru.kit.gradio import page_range as ranges
from mineru.kit.gradio.client import V1ArtifactError, V1ServerCapabilities
from mineru.kit.main import app
from docvortex.document.pdf.pdfium import _pdfium_lock


def _pdf(tmp_path: Path, page_count: int = 100, *, encrypted: bool = False) -> Path:
    """生成测试用 PDF，可选密码保护及空文档。"""
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=200, height=300)
    if encrypted:
        writer.encrypt("required-password")
    path = tmp_path / "report.PDF"
    writer.write(path)
    return path


@pytest.mark.parametrize(("args", "expected"), [([], None), (["--max-pages", "20"], 20)])
def test_command_forwards_max_pages(monkeypatch: pytest.MonkeyPatch, args: list[str], expected: int | None) -> None:
    """验证省略或显式配置上限时的启动参数透传。"""
    launch = Mock()
    monkeypatch.setattr(gradio_app, "launch_gradio", launch)
    result = CliRunner().invoke(app, ["webui", *args])
    assert result.exit_code == 0, result.output
    assert launch.call_args.kwargs["max_pages"] == expected
    # 比较可见文本，避免终端颜色设置影响参数名断言。
    assert "--max-pages" in unstyle(CliRunner().invoke(app, ["webui", "--help"]).output)


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "invalid"])
def test_command_rejects_invalid_max_pages(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    """验证非正整数配置在启动任何服务前报错。"""
    launch = Mock()
    monkeypatch.setattr(gradio_app, "launch_gradio", launch)
    result = CliRunner().invoke(app, ["webui", "--max-pages", value])
    assert result.exit_code != 0
    launch.assert_not_called()


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "20"])
def test_programmatic_max_pages_validation(value: object) -> None:
    """验证直接构建或启动界面也不能绕过整数配置检查。"""
    with pytest.raises(ValueError, match="positive integer"):
        ranges.validate_max_pages(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize(("env", "args", "expected"), [
    (None, [], None),
    ("3", [], 3),
    ("3", ["--concurrency", "1"], 1),
    ("invalid", ["--api-server-concurrency", "4"], 4),
])
def test_webui_concurrency_from_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, external: bool, env: str | None, args: list[str], expected: int | None
) -> None:
    """经过真实 CLI 与启动函数验证两种模式、旧别名和显式值的优先级。"""
    if env is None:
        monkeypatch.delenv("MINERU_WEBUI_CONCURRENCY", raising=False)
    else:
        monkeypatch.setenv("MINERU_WEBUI_CONCURRENCY", env)
    router = Mock()
    cap = V1ServerCapabilities("test", ("flash",), ("default",), ("upload",))
    client = SimpleNamespace(discover=AsyncMock(), capabilities=cap)
    build = Mock(return_value=Mock(_mineru_kit_launch_kwargs={}))
    monkeypatch.setattr(gradio_app, "ManagedLocalRouter", router)
    monkeypatch.setattr(gradio_app, "V1ArtifactClient", Mock(return_value=client))
    monkeypatch.setattr(gradio_app, "build_gradio_app", build)
    url_args = ["--api-url", "http://remote.test"] if external else []
    result = CliRunner().invoke(app, ["webui", "--output-dir", str(tmp_path), *url_args, *args])
    assert result.exit_code == 0, result.output
    limit = expected if external or expected is not None else 1
    assert build.call_args.kwargs["conversion_concurrency"] == limit
    if external:
        router.assert_not_called()
    else:
        assert router.call_args.kwargs["concurrency"] == limit


def test_launch_forwards_limit_and_versioned_assets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """验证外部 API 已有 Flash 时不启动本地服务，并传入页数上限和资源参数。"""
    capabilities = V1ServerCapabilities("http://127.0.0.1:1", ("flash", "standard"), ("zip",), ("file_id",))
    client = SimpleNamespace(discover=AsyncMock(return_value=capabilities), capabilities=capabilities)
    demo = SimpleNamespace(launch=Mock(), _mineru_kit_launch_kwargs={"css": "test-css", "js": "test-js"})
    build = Mock(return_value=demo)
    managed_server = Mock()
    monkeypatch.setattr(gradio_app, "ManagedLocalRouter", managed_server)
    monkeypatch.setattr(gradio_app, "V1ArtifactClient", Mock(return_value=client))
    monkeypatch.setattr(gradio_app, "build_gradio_app", build)
    gradio_app.launch_gradio(
        api_url="http://127.0.0.1:1",
        api_key=None,
        server_name="127.0.0.1",
        server_port=None,
        output_dir=str(tmp_path),
        enable_example=False,
        enable_api=True,
        tier="standard",
        api_server_concurrency=1,
        api_server_disable_image_analysis=False,
        api_server_preload_models=False,
        max_pages=20,
    )
    assert build.call_args.kwargs["max_pages"] == 20
    assert demo.launch.call_args.kwargs["css"] == "test-css"
    assert demo.launch.call_args.kwargs["js"] == "test-js"
    managed_server.assert_not_called()


def test_launch_forwards_managed_options_and_stops_server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """验证无远程地址时托管 API server 沿用配置、不禁用档位并在退出时停止。"""
    captured: dict[str, object] = {}

    class FakeManagedLocalRouter:
        """记录托管 API server 的构造参数和生命周期。"""

        def __init__(self, **kwargs: object) -> None:
            """保存 Gradio 向托管进程传入的配置。"""
            captured["options"] = kwargs

        def start(self) -> str:
            """返回测试用 API 地址。"""
            captured["started"] = True
            return "http://127.0.0.1:18000"

        def stop(self) -> None:
            """记录启动器执行了托管进程清理。"""
            captured["stopped"] = True

    capabilities = V1ServerCapabilities("http://127.0.0.1:18000", ("flash", "standard"), ("zip",), ("file_id",))
    client = SimpleNamespace(discover=AsyncMock(return_value=capabilities), capabilities=capabilities)
    demo = SimpleNamespace(launch=Mock(), _mineru_kit_launch_kwargs={})
    monkeypatch.setattr(gradio_app, "ManagedLocalRouter", FakeManagedLocalRouter)
    monkeypatch.setattr(gradio_app, "V1ArtifactClient", Mock(return_value=client))
    monkeypatch.setattr(gradio_app, "build_gradio_app", Mock(return_value=demo))

    gradio_app.launch_gradio(
        api_url=None,
        api_key=None,
        server_name="127.0.0.1",
        server_port=None,
        output_dir=str(tmp_path),
        enable_example=False,
        enable_api=True,
        tier="standard",
        api_server_concurrency=2,
        api_server_disable_image_analysis=False,
        api_server_preload_models=False,
    )

    assert captured["options"] == {
        "tier": "standard",
        "concurrency": 2,
        "task_timeout_seconds": 3600,
        "disable_image_analysis": False,
        "preload_models": False,
        "api_key": None,
    }
    assert captured["started"] is True
    assert captured["stopped"] is True


@pytest.mark.parametrize("remote_tiers", [("standard",), ("basic", "standard"), ("flash", "standard")])
@pytest.mark.parametrize("failure_stage", [None, "remote", "build", "launch"])
def test_launch_remote_preserves_capabilities_without_local_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, remote_tiers: tuple[str, ...], failure_stage: str | None
) -> None:
    """所有远端档位集合均使用唯一服务，发现或界面失败也不会补起本地进程。"""
    events: list[str] = []
    failure = V1ArtifactError("startup failure", code="server_start_failed")
    remote_cap = V1ServerCapabilities("http://remote.test", remote_tiers, ("default",), ("upload",))

    async def discover_remote() -> V1ServerCapabilities:
        """记录主服务完成能力发现的时间点。"""
        events.append("remote")
        if failure_stage == "remote":
            raise failure
        return remote_cap

    remote = SimpleNamespace(capabilities=remote_cap, discover=AsyncMock(side_effect=discover_remote))
    factory = Mock(return_value=remote)
    server_factory = Mock(side_effect=AssertionError("must not start local fallback"))
    demo = SimpleNamespace(launch=Mock(), _mineru_kit_launch_kwargs={})
    build = Mock(return_value=demo)
    if failure_stage == "build":
        build.side_effect = failure
    if failure_stage == "launch":
        demo.launch.side_effect = failure
    monkeypatch.setenv("MINERU_API_KEY", "remote-secret")
    monkeypatch.setattr(gradio_app, "V1ArtifactClient", factory)
    monkeypatch.setattr(gradio_app, "ManagedLocalRouter", server_factory)
    monkeypatch.setattr(gradio_app, "build_gradio_app", build)
    options = {
        "api_url": remote_cap.base_url,
        "api_key": None,
        "server_name": "127.0.0.1",
        "server_port": None,
        "output_dir": str(tmp_path),
        "enable_example": False,
        "enable_api": True,
        "tier": "standard",
        "api_server_concurrency": 2,
        "api_server_disable_image_analysis": True,
        "api_server_preload_models": True,
    }
    if failure_stage is not None:
        with pytest.raises(V1ArtifactError):
            gradio_app.launch_gradio(**options)
    else:
        gradio_app.launch_gradio(**options)
        assert build.call_args.args[1].tiers == remote_tiers
    assert remote.capabilities is remote_cap
    assert factory.call_args_list[0].kwargs == {"api_url": remote_cap.base_url, "api_key": "remote-secret"}
    server_factory.assert_not_called()
    assert factory.call_count == 1 and events == ["remote"]
    if failure_stage in {"remote", "build"}:
        demo.launch.assert_not_called()


@pytest.mark.parametrize("count", [1, 12, 20, 100])
def test_pdf_metadata_and_default_range(tmp_path: Path, count: int) -> None:
    """验证真实页数、大小写后缀和不足上限时的默认选区。"""
    source = _pdf(tmp_path, count)
    assert ranges.pdf_page_metadata(str(source)) == {"path": str(source), "page_count": count, "error": ""}
    expected = "1" if count == 1 else f"1-{min(count, 20)}"
    assert ranges.effective_page_range(source, "", max_pages=20) == expected
    assert ranges.effective_page_range(source, "") == ""
    assert ranges.effective_page_range(source, "all") == "all"


@pytest.mark.parametrize(
    ("raw", "expected"), [("20-35", "20-35"), (" 1, 1-20 ", "1-20"), ("r20-r1", "r20-r1"), ("95-200", "95-200")]
)
def test_existing_range_syntax_and_unique_page_count(tmp_path: Path, raw: str, expected: str) -> None:
    """保留既有语法，按求值后的去重页数限制，不按字符串跨度计数。"""
    source = _pdf(tmp_path)
    assert ranges.effective_page_range(source, raw, max_pages=20) == expected


@pytest.mark.parametrize("raw", ["all", "1-21", "r30-r1", "1-10,90-100", "999", "20-1", "~", "0"])
def test_invalid_or_oversized_range_is_rejected_before_submission(tmp_path: Path, raw: str) -> None:
    """验证直接调用 Gradio 转换事件也无法提交超限或非法范围。"""
    source = _pdf(tmp_path)
    client = SimpleNamespace(parse_file=AsyncMock())
    capabilities = V1ServerCapabilities("http://127.0.0.1:1", ("flash", "standard"), ("zip",), ("file_id",))
    demo = gradio_app.build_gradio_app(client, capabilities, output_root=tmp_path, max_pages=20, enable_example=False)
    handler = next(fn.fn for fn in demo.fns.values() if fn.name == "convert_handler")

    async def collect() -> list[tuple[object, ...]]:
        """收集错误事件并确认没有启动实际解析。"""
        return [await handler(str(source), 1, raw)]

    updates = asyncio.run(collect())
    assert "page_range_invalid" in str(updates[-1][0])
    assert updates[-1][6] is None
    client.parse_file.assert_not_called()


@pytest.mark.parametrize("path", ["report.docx", "image.png", None])
def test_whole_document_modes_never_read_pdf_metadata(monkeypatch: pytest.MonkeyPatch, path: str | None) -> None:
    """非 PDF 和空输入直接清空范围，不因残留的坏页码而失败。"""
    read_count = Mock(side_effect=AssertionError("unexpected PDF access"))
    monkeypatch.setattr(ranges, "read_pdf_page_count", read_count)
    assert ranges.effective_page_range(path, "bad range", max_pages=1) == ""
    read_count.assert_not_called()


@pytest.mark.parametrize("kind", ["broken", "encrypted", "empty", "missing"])
def test_unreadable_pdf_is_not_treated_as_all_pages(tmp_path: Path, kind: str) -> None:
    """损坏、加密、空页和丢失文件均反馈错误，不能降级为全部解析。"""
    source = tmp_path / "report.PDF"
    if kind == "broken":
        source.write_bytes(b"not a PDF")
    elif kind != "missing":
        source = _pdf(tmp_path, 0 if kind == "empty" else 1, encrypted=kind == "encrypted")
    metadata = ranges.pdf_page_metadata(str(source))
    assert metadata["path"] == str(source)
    assert metadata["page_count"] == 0
    assert "无法读取 PDF 页数" in metadata["error"]
    with pytest.raises(InvalidRequestError, match="无法读取 PDF 页数"):
        ranges.effective_page_range(source, "", max_pages=20)


@pytest.mark.parametrize("fail", [False, True])
def test_pdfium_access_is_locked_and_document_is_closed(monkeypatch: pytest.MonkeyPatch, fail: bool) -> None:
    """验证页数读取和异常路径都持有共享锁并且恰好关闭文档一次。"""
    closed: list[bool] = []

    class Document:
        """检查文档生命周期内的锁状态。"""

        def __init__(self, _path: str) -> None:
            """确认打开时已持有共享锁。"""
            assert _pdfium_lock._is_owned()

        def __len__(self) -> int:
            """模拟正常页数或读取页数失败。"""
            assert _pdfium_lock._is_owned()
            if fail:
                raise RuntimeError("count failed")
            return 10

        def close(self) -> None:
            """确认清理时仍然持有共享锁。"""
            closed.append(_pdfium_lock._is_owned())

    monkeypatch.setattr(pdfium, "PdfDocument", Document)
    if fail:
        with pytest.raises(InvalidRequestError):
            ranges.read_pdf_page_count("report.pdf")
    else:
        assert ranges.read_pdf_page_count("report.pdf") == 10
    assert closed == [True]


def test_metadata_does_not_read_non_pdf(monkeypatch: pytest.MonkeyPatch) -> None:
    """非 PDF 和清除文件不触发 PDFium 读取。"""
    count = Mock()
    monkeypatch.setattr(ranges, "read_pdf_page_count", count)
    assert ranges.pdf_page_metadata(None) == {"path": "", "page_count": 0, "error": ""}
    assert ranges.pdf_page_metadata("report.docx")["page_count"] == 0
    count.assert_not_called()


def test_native_range_components_and_frontend_only_events(tmp_path: Path) -> None:
    """选页手势原子提交且不请求 Python，公开转换输入仍保持四个参数。"""
    capabilities = V1ServerCapabilities("http://127.0.0.1:1", ("flash", "standard"), ("zip",), ("file_id",))
    demo = gradio_app.build_gradio_app(Mock(), capabilities, output_root=tmp_path, max_pages=20, enable_example=False)
    control = next(block for block in demo.blocks.values() if "mineru-page-control" in (block.elem_classes or []))
    assert control.__class__.__name__ == "HTML"
    assert control.html_template.count('type="range"') == 2
    events = [event for event in demo.config["dependencies"] if (control._id, "input") in event["targets"]]
    assert len(events) == 1 and events[0]["backend_fn"] is False and events[0]["queue"] is False
    assert events[0]["trigger_mode"] == "always_last"
    assert len(events[0]["targets"]) == 9
    assert events[0]["outputs"][0] == control._id
    numbers = [block for block in demo.blocks.values() if "mineru-page-number" in (block.elem_classes or [])]
    assert len(numbers) == 2
    for number in numbers:
        assert number.minimum == 1 and number.precision == 0
        events = [event for event in demo.config["dependencies"] if (number._id, "blur") in event["targets"]]
        assert len(events) == 1 and (number._id, "submit") in events[0]["targets"]
        assert events[0]["backend_fn"] is False and events[0]["queue"] is False
    preset = next(block for block in demo.blocks.values() if "mineru-page-preset" in (block.elem_classes or []))
    preset_event = next(event for event in demo.config["dependencies"] if (preset._id, "click") in event["targets"])
    assert preset_event["backend_fn"] is False and preset_event["queue"] is False
    handler = next(fn for fn in demo.fns.values() if fn.name == "convert_handler")
    assert len(handler.inputs) == 4
    assert handler.inputs[2].__class__.__name__ == "Textbox" and handler.inputs[2].visible is False
    assert handler.inputs[3].__class__.__name__ == "Checkbox" and handler.inputs[3].value is False
    metadata_handler = next(fn for fn in demo.fns.values() if fn.name == "read_page_metadata")
    assert metadata_handler.outputs[0].__class__.__name__ == "Textbox"
    metadata = json.loads(metadata_handler.fn(str(_pdf(tmp_path, 12))))
    assert metadata["page_count"] == 12 and metadata["error"] == ""
    load_events = [event for event in demo.config["dependencies"] if any(target[1] == "load" for target in event["targets"])]
    assert any(event["js"] == demo._mineru_kit_js and not event["backend_fn"] for event in load_events)
    assert set(demo._mineru_kit_launch_kwargs) == {"css", "js", "i18n"}


def test_frontend_page_range_state_machine() -> None:
    """通过 Node 执行实际前端脚本，覆盖联动、竞态、键盘等共享状态转换。"""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for frontend state tests")
    result = subprocess.run(
        [
            node,
            str(Path(__file__).with_suffix(".cjs")),
            json.dumps(sorted(FLASH_ONLY_PARSE_EXTENSIONS)),
            json.dumps(sorted(TIERED_PARSE_EXTENSIONS)),
            json.dumps(sorted(IMAGE_EXTENSIONS)),
        ],
        input=json.dumps(MESSAGES),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_frontend_tier_capsule_interactions() -> None:
    """执行胶囊交互回归，覆盖吸附、整数提交、文件锁档竞态及缺档服务。"""
    node = shutil.which("node")
    assert node is not None
    subprocess.run([node, str(Path(__file__).with_name("test_kit_gradio_tier.cjs"))], check=True)


def test_frontend_page_range_gestures() -> None:
    """执行真实手势控制器，验证最近端点选择、连续拖动、原子提交和取消竞态。"""
    node = shutil.which("node")
    assert node is not None
    subprocess.run([node, str(Path(__file__).with_name("test_kit_gradio_page_control.cjs"))], check=True)
