"""验证 API 服务正常中断、异常传播和三个入口的真实信号退出。"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import click
import pytest
import httpx
from click.testing import CliRunner
from fastapi.testclient import TestClient

from mineru.parser import api_server
from mineru.parser.process_control import CONTROL_ENV


@pytest.mark.parametrize("value", [None, "", "uploads", "."], ids=["omitted", "empty", "relative", "cwd"])
def test_api_server_upload_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    """省略或传空值时清理临时目录，显式指定的目录（包括当前目录）应保留。"""
    monkeypatch.chdir(tmp_path)
    args = [] if value is None else ["--upload-dir", value]
    with api_server.main.make_context("mineru-api", args) as ctx:
        if not value:
            assert ctx.params["upload_dir"] is None
        app = api_server.create_app(upload_dir=ctx.params["upload_dir"], tiers=("flash",))

    with TestClient(app):
        root = app.state.upload_dir
        assert (root / "blobs").is_dir()
        if value:
            assert root == tmp_path.resolve() / value
        else:
            assert root != tmp_path.resolve()
            assert list(tmp_path.iterdir()) == []

    assert root.exists() is bool(value)


def test_api_server_upload_directory_rejects_file(tmp_path: Path) -> None:
    """上传目录参数仍须拒绝已有文件。"""
    file_path = tmp_path / "file"
    file_path.touch()
    with pytest.raises(click.BadParameter):
        api_server.main.make_context("mineru-api", ["--upload-dir", str(file_path)])


def test_invalid_max_url_bytes_skips_temp_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    """无效的下载大小限制应在创建临时上传目录之前被拒绝。"""
    mkdtemp = MagicMock(side_effect=AssertionError("unexpected temporary directory"))
    monkeypatch.setattr(api_server.tempfile, "mkdtemp", mkdtemp)
    with pytest.raises(ValueError, match="max_url_bytes must be non-negative"):
        api_server.create_app(max_url_bytes=-1, tiers=("flash",))
    mkdtemp.assert_not_called()


@pytest.mark.parametrize("explicit", [False, True], ids=["temporary", "explicit"])
def test_server_config_failure_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit: bool
) -> None:
    """配置失败时应关闭托管控制通道，且只清理自动创建的上传目录。"""
    watcher = MagicMock()
    error = ValueError("invalid WEB_CONCURRENCY")
    config = MagicMock(side_effect=error)
    monkeypatch.setattr(api_server.ManagedProcessControlWatcher, "from_environment", lambda callback: watcher)
    monkeypatch.setattr(api_server.uvicorn, "Config", config)
    args = ["--tier", "flash"]
    if explicit:
        args.extend(["--upload-dir", str(tmp_path / "uploads")])

    result = CliRunner().invoke(api_server.main, args)

    assert result.exception is error
    root = config.call_args.args[0].state.upload_dir
    if explicit:
        assert root == tmp_path.resolve() / "uploads"
        assert (root / "blobs").is_dir()
    else:
        assert not root.exists()
    watcher.start.assert_called_once_with()
    watcher.close.assert_called_once_with()


@pytest.mark.parametrize("error", [None, KeyboardInterrupt(), RuntimeError("server failed")])
def test_server_run_closes_control_watcher(monkeypatch: pytest.MonkeyPatch, error: BaseException | None) -> None:
    """正常中断应成功退出，真实服务异常继续传播，所有路径均关闭托管控制通道。"""
    watcher = MagicMock()
    server = SimpleNamespace(run=MagicMock(side_effect=error), should_exit=False)
    monkeypatch.setattr(api_server, "create_app", MagicMock(return_value=SimpleNamespace(openapi_url="/openapi.json")))
    monkeypatch.setattr(api_server.uvicorn, "Config", MagicMock())
    monkeypatch.setattr(api_server, "ServerWithDocs", MagicMock(return_value=server))
    monkeypatch.setattr(api_server.ManagedProcessControlWatcher, "from_environment", lambda callback: watcher)

    result = CliRunner().invoke(api_server.main, ["--tier", "flash"])

    watcher.start.assert_called_once_with()
    watcher.close.assert_called_once_with()
    server.run.assert_called_once_with()
    if isinstance(error, RuntimeError):
        assert result.exit_code != 0
        assert result.exception is error
    else:
        assert result.exit_code == 0, result.output
        assert result.exception is None


@pytest.mark.skipif(sys.platform == "win32", reason="Windows 不支持通过 send_signal 模拟终端 Ctrl+C")
@pytest.mark.parametrize("docs_enabled", [True, False])
@pytest.mark.parametrize(
    "entrypoint",
    [
        ["-m", "mineru.parser.api_server"],
        ["-c", "from mineru.kit.main import main; main()", "api-server"],
        ["-c", "from mineru.kit.commands.api_server import main; main()"],
    ],
    ids=["module", "kit", "alias"],
)
def test_api_server_sigint_exits_cleanly(tmp_path: Path, entrypoint: list[str], docs_enabled: bool) -> None:
    """验证文档日志中的链接可访问、关闭文档时隐藏链接，以及真实 SIGINT 正常退出。"""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("{}\n", encoding="utf-8")
    env = os.environ.copy()
    env.pop(CONTROL_ENV, None)
    env.update(
        MINERU_CONFIG=str(config_path),
        PYTHONUNBUFFERED="1",
        CI="1",
        MINERU_API_ENABLE_FASTAPI_DOCS=str(docs_enabled).lower(),
    )
    log_path = tmp_path / "server.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                *entrypoint,
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--tier",
                "flash",
                "--upload-dir",
                str(tmp_path / "uploads"),
            ],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                output = log_path.read_text(encoding="utf-8")
                if ("API documentation available at" if docs_enabled else "Uvicorn running on") in output:
                    break
                assert process.poll() is None, output
                time.sleep(0.05)
            else:
                pytest.fail(f"API 服务未在预期时间内启动：\n{output}")

            if docs_enabled:
                match = re.search(r"API documentation available at (http://127\.0\.0\.1:\d+/docs)", output)
                assert match is not None, output
                assert httpx.get(match[1], timeout=5, trust_env=False).status_code == 200

            process.send_signal(signal.SIGINT)
            process.wait(timeout=15)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)

    output = log_path.read_text(encoding="utf-8")
    assert "Application shutdown complete." in output
    assert "Finished server process" in output
    assert process.returncode == 0, output
    assert ("API documentation available at" in output) is docs_enabled
    for marker in ("Traceback", "CancelledError", "KeyboardInterrupt", "Abort"):
        assert marker not in output, output
