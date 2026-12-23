from __future__ import annotations

import asyncio
import inspect
import json
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import pytest
import typer
from fastapi.testclient import TestClient
from typer.main import get_command
from typer.testing import CliRunner

import mineru.kit.main as kit_main
from mineru.cli.main import app as mineru_app
from mineru.cli.version_command import version_cmd
from mineru.kit.commands import api_server, models, parse, router, vlm_server, webui
from mineru.kit.main import app
from mineru.kit.vlm_server import mlx_vlm_server
from mineru.parser.base import ParseResult
from mineru.model import _release
from mineru.model.registry import MODEL_COMPLETE_MARKER, ModelRepo
from mineru.types import Tier
from mineru.version import __version__

runner = CliRunner()

_REMOVED_DISABLE_TABLE_OPTION = "--disable-" + "table"
_REMOVED_DISABLE_FORMULA_OPTION = "--disable-" + "formula"


def _prepare_model_directory(directory: Path, files: list[str], *, legacy: bool = False) -> None:
    """为命令行测试准备真实文件，以及旧空标记或独立构造的新版完成清单。"""
    for name in files:
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")
    if legacy:
        (directory / MODEL_COMPLETE_MARKER).touch()
        return
    (directory / MODEL_COMPLETE_MARKER).write_text(
        json.dumps({"version": 1, "files": dict.fromkeys(files, 1)}), encoding="utf-8"
    )


def _prepare_model_repo(repo: ModelRepo, *, legacy: bool = False) -> None:
    """按实际仓库的下载范围准备就绪资源，目录均需有效完成清单。"""
    if repo.download_mode == "full":
        _prepare_model_directory(
            repo.local_dir(), list(repo.paths.values()) or ["config.json", "model.safetensors"], legacy=legacy
        )
        return
    if repo.has_release_manifest:
        for relative in _release.manifest(repo.name):
            target = repo.local_dir() / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x")
        return
    for model_path in repo.required_paths():
        target = model_path.local_path()
        if Path(model_path.relative_path).suffix:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x")
        else:
            _prepare_model_directory(
                target, ["model.safetensors", "config.json", "inference.yml", "preprocessor_config.json"], legacy=legacy
            )


def test_kit_main_configures_standard_streams_before_running_app(monkeypatch: pytest.MonkeyPatch) -> None:
    """控制台入口先设置编码，再把日志初始化标记交给实际命令。"""
    calls: list[str] = []

    def run_app(*, obj: kit_main.KitContext) -> None:
        """检查仅控制台入口启用进程日志初始化。"""
        assert obj.configure_logging
        calls.append("app")

    monkeypatch.setattr(kit_main, "configure_standard_streams", lambda: calls.append("configure"))
    monkeypatch.setattr(kit_main, "app", run_app)

    kit_main.main()

    assert calls == ["configure", "app"]


@pytest.mark.parametrize("installed", [None, "0.0.1"])
def test_webui_requires_matching_extension(monkeypatch: pytest.MonkeyPatch, installed: str | None) -> None:
    """扩展缺失或错配时给出当前核心版本的安装命令，不进入 UI 启动过程。"""
    def read_version(package: str) -> str:
        """模拟未安装或版本不匹配的 WebUI 发行包。"""
        assert package == "mineru-webui"
        if installed is None:
            raise webui.PackageNotFoundError(package)
        return installed

    monkeypatch.setattr(webui, "version", read_version)
    result = runner.invoke(app, ["webui"])
    assert result.exit_code == 1
    assert f"mineru[webui]=={webui.__version__}" in result.output
    if installed:
        assert installed in result.output


def test_webui_main_runs_modern_command(monkeypatch: pytest.MonkeyPatch) -> None:
    """校验独立入口复用 Web UI 命令且先配置标准流。"""
    calls: list[object] = []
    monkeypatch.setattr(webui, "configure_standard_streams", lambda: calls.append("configure"))
    monkeypatch.setattr(webui, "webui_cmd", lambda: calls.append("command"))

    code = _invoke_standalone_command(monkeypatch, webui.main, "mineru-webui", [])

    assert code == 0
    assert calls == ["configure", "command"]


def test_webui_console_script_targets_modern_command() -> None:
    """校验独立 Web UI 入口及旧命令移除。"""
    project = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8"))

    assert "mineru-gradio" not in project["project"]["scripts"]
    assert project["project"]["scripts"]["mineru-webui"] == "mineru.kit.commands.webui:main"


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], {"api_server_preload_models": False, "api_server_disable_image_analysis": False}),
        (["--preload-models"], {"api_server_preload_models": True}),
        (["--api-server-preload-models"], {"api_server_preload_models": True}),
        (["--disable-image-analysis"], {"api_server_disable_image_analysis": True}),
        (["--api-server-disable-image-analysis"], {"api_server_disable_image_analysis": True}),
    ],
)
def test_webui_managed_server_bool_flags_parse_short_spellings_on(
    monkeypatch: pytest.MonkeyPatch, args: list[str], expected: dict[str, bool]
) -> None:
    """校验短拼写是正向别名而非斜杠反拼写，避免静默关闭托管 server 选项。"""
    calls: list[dict[str, Any]] = []

    def _fake_launch(**kwargs: Any) -> None:
        """记录解析后的启动参数，不启动真实 Gradio。"""
        calls.append(kwargs)

    monkeypatch.setattr("mineru_webui.app.launch_gradio", _fake_launch)

    result = runner.invoke(app, ["webui", *args])

    assert result.exit_code == 0
    assert len(calls) == 1
    for key, value in expected.items():
        assert calls[0][key] is value


def _invoke_standalone_command(
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: Callable[[], None],
    script: str,
    args: list[str],
) -> int:
    """通过真实入口解析命令行参数，并在调用后恢复进程参数。"""
    with monkeypatch.context() as context:
        context.setattr(sys, "argv", [script, *args])
        with pytest.raises(SystemExit) as exc_info:
            entrypoint()
    assert isinstance(exc_info.value.code, int)
    return exc_info.value.code


@pytest.mark.parametrize(
    ("script", "target"),
    [
        ("mineru-openai-server", "mineru.kit.commands.vlm_server:main"),
        ("mineru-models-download", "mineru.kit.commands.models:download_main"),
        ("mineru-api", "mineru.kit.commands.api_server:main"),
    ],
)
def test_standalone_console_scripts_target_kit_commands(script: str, target: str) -> None:
    """校验三个独立命令都映射到新版 kit 实现。"""
    project = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8"))

    assert project["project"]["scripts"][script] == target


@pytest.mark.parametrize(
    ("module", "entrypoint", "callback"),
    [(api_server, api_server.main, api_server.api_server_cmd), (models, models.download_main, models.download_cmd)],
)
def test_standalone_main_configures_streams_before_typer_run(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    entrypoint: Callable[[], None],
    callback: Callable[..., None],
) -> None:
    """校验 API 和下载入口先配置标准流，再直接复用现有回调。"""
    calls: list[object] = []
    monkeypatch.setattr(module, "configure_standard_streams", lambda: calls.append("configure"))
    monkeypatch.setattr(module, callback.__name__, lambda: calls.append("command"))

    code = _invoke_standalone_command(monkeypatch, entrypoint, "standalone-entry", [])

    assert code == 0
    assert calls == ["configure", "command"]


def test_standalone_vlm_main_configures_streams_and_forwards_extra_args(monkeypatch: pytest.MonkeyPatch) -> None:
    """校验 VLM 独立入口的标准流初始化顺序及共享参数透传配置。"""
    calls: list[object] = []

    def _record_command(ctx: typer.Context) -> None:
        """记录单命令应用收到的额外参数。"""
        calls.append(list(ctx.args))

    monkeypatch.setattr(vlm_server, "configure_standard_streams", lambda: calls.append("configure"))
    monkeypatch.setattr(vlm_server, "vlm_server_cmd", _record_command)
    code = _invoke_standalone_command(monkeypatch, vlm_server.main, "mineru-openai-server", ["--port", "30000"])
    root_command = get_command(app)
    _, kit_command, _ = root_command.resolve_command(typer.Context(root_command), ["vlm-server"])

    assert code == 0
    assert calls == ["configure", ["--port", "30000"]]
    assert kit_command.context_settings is vlm_server.FORWARD_CONTEXT_SETTINGS


@pytest.mark.parametrize(
    ("script", "entrypoint", "expected_options"),
    [
        ("mineru-webui", webui.main, ("--api-url", "--tier")),
        ("mineru-openai-server", vlm_server.main, ("--engine",)),
        (
            "mineru-models-download",
            models.download_main,
            ("--tier", "--small-backend", "--vlm-engine", "--source", "--verbose"),
        ),
        (
            "mineru-api",
            api_server.main,
            ("--host", "--port", "--tier", "--preload-models"),
        ),
    ],
)
def test_standalone_command_help(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    script: str,
    entrypoint: Callable[[], None],
    expected_options: tuple[str, ...],
) -> None:
    """校验独立命令直接展示新版参数，且不暴露补全或额外子命令。"""
    code = _invoke_standalone_command(monkeypatch, entrypoint, script, ["--help"])
    output = capsys.readouterr().out

    assert code == 0
    assert script in output
    for option in expected_options:
        assert option in output
    assert "--install-completion" not in output
    assert "--show-completion" not in output
    assert "COMMAND [ARGS]" not in output


@pytest.mark.parametrize("exit_code", [0, 7])
@pytest.mark.parametrize(
    "args",
    [
        [],
        [
            "--host",
            "0.0.0.0",
            "--port",
            "18000",
            "--tier",
            "basic",
            "--preload-models",
        ],
    ],
)
def test_standalone_api_matches_kit_arguments_and_exit_code(
    monkeypatch: pytest.MonkeyPatch, args: list[str], exit_code: int
) -> None:
    """校验独立 API 入口与 kit 的默认值、参数转发和退出码一致。"""
    calls: list[tuple[list[str], str, bool]] = []

    def _fake_main(*, args: list[str], prog_name: str, standalone_mode: bool) -> None:
        """记录启动参数并模拟底层服务退出，不启动真实服务器。"""
        calls.append((args, prog_name, standalone_mode))
        raise SystemExit(exit_code)

    monkeypatch.setattr(api_server.parser_api_server.main, "main", _fake_main)
    code = _invoke_standalone_command(monkeypatch, api_server.main, "mineru-api", args)
    kit_result = runner.invoke(app, ["api-server", *args])

    assert code == kit_result.exit_code == exit_code
    assert len(calls) == 2
    assert calls[0] == calls[1]


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize(
    "args",
    [
        ["MinerU-4.5_models_torch", "--source", "modelscope", "--verbose"],
        ["--tier", "standard", "--small-backend", "torch", "--vlm-engine", "vllm", "--source", "huggingface"],
    ],
)
def test_standalone_models_download_matches_kit(monkeypatch: pytest.MonkeyPatch, args: list[str], fails: bool) -> None:
    """校验下载入口无需子命令，并沿用模型选择、下载参数及失败退出码。"""
    calls: list[tuple[str, str | None, bool]] = []

    def _fake_download(repo: models.ModelRepo, *, source: str | None = None, local_as_auto: bool = False) -> Path:
        """记录下载请求或模拟失败，避免网络下载和配置写入。"""
        calls.append((repo.name, source, local_as_auto))
        if fails:
            raise RuntimeError("download unavailable")
        return Path("/tmp/models") / repo.local_name

    monkeypatch.setattr(models, "download_model_repo", _fake_download)
    code = _invoke_standalone_command(monkeypatch, models.download_main, "mineru-models-download", args)
    standalone_calls = calls[:]
    calls.clear()
    kit_result = runner.invoke(app, ["models", "download", *args])

    assert code == kit_result.exit_code == int(fails)
    assert standalone_calls == calls
    assert calls


@pytest.mark.parametrize("engine", ["vllm", "lmdeploy"])
@pytest.mark.parametrize("exit_code", [0, 7])
def test_standalone_vlm_matches_kit_arguments_and_exit_code(
    monkeypatch: pytest.MonkeyPatch, engine: str, exit_code: int
) -> None:
    """校验两种 argv 引擎的参数透传、退出码和进程参数恢复行为。"""
    calls: list[list[str]] = []

    def _fake_main() -> None:
        """记录引擎收到的原始参数并模拟退出，不加载真实推理引擎。"""
        calls.append(sys.argv[1:])
        raise SystemExit(exit_code)

    module_name = f"mineru.kit.vlm_server.{engine}_server"
    fake_server = ModuleType(module_name)
    fake_server.main = _fake_main
    monkeypatch.setitem(sys.modules, module_name, fake_server)
    monkeypatch.setattr(vlm_server, "_module_available", lambda module_name: module_name == engine)
    extra_args = ["--host", "127.0.0.1", "--port", "30000", "--model=test-model", "--trust-remote-code"]
    args = ["--engine", engine, *extra_args]
    original_argv = ["mineru-openai-server", *args]
    monkeypatch.setattr(sys, "argv", original_argv)

    with pytest.raises(SystemExit) as exc_info:
        vlm_server.main()
    assert sys.argv is original_argv
    kit_result = runner.invoke(app, ["vlm-server", *args])

    assert exc_info.value.code == kit_result.exit_code == exit_code
    assert calls == [extra_args, extra_args]
    assert sys.argv is original_argv


def test_standalone_vlm_mlx_matches_kit(monkeypatch: pytest.MonkeyPatch) -> None:
    """校验 MLX 的显式参数调用同样复用新版 kit 路径。"""
    calls: list[tuple[list[str], str, bool]] = []

    def _fake_main(*, args: list[str], prog_name: str, standalone_mode: bool) -> None:
        """记录 MLX 启动参数，不加载 MLX 模型或启动服务。"""
        calls.append((args, prog_name, standalone_mode))

    monkeypatch.setattr(vlm_server, "_mlx_server_available", lambda: True)
    monkeypatch.setattr(mlx_vlm_server, "main", _fake_main)
    args = ["--engine", "mlx", "--model", "test-model", "--port", "18080"]
    code = _invoke_standalone_command(monkeypatch, vlm_server.main, "mineru-openai-server", args)
    kit_result = runner.invoke(app, ["vlm-server", *args])

    assert code == kit_result.exit_code == 0
    assert calls == [(args[2:], "mineru-kit vlm-server", False)] * 2


@pytest.mark.parametrize(
    ("script", "entrypoint", "args", "prefix", "exit_code"),
    [
        ("mineru-api", api_server.main, ["--backend", "hybrid-engine"], ["api-server"], 2),
        ("mineru-api", api_server.main, ["--tiers", "advanced"], ["api-server"], 2),
        ("mineru-models-download", models.download_main, [], ["models", "download"], 1),
        ("mineru-models-download", models.download_main, ["--tier", "flash"], ["models", "download"], 1),
        ("mineru-openai-server", vlm_server.main, ["--engine", "sglang"], ["vlm-server"], 1),
    ],
)
def test_standalone_invalid_arguments_match_kit(
    monkeypatch: pytest.MonkeyPatch,
    script: str,
    entrypoint: Callable[[], None],
    args: list[str],
    prefix: list[str],
    exit_code: int,
) -> None:
    """校验独立入口沿用新版参数校验，不恢复旧参数或默认下载行为。"""
    code = _invoke_standalone_command(monkeypatch, entrypoint, script, args)
    kit_result = runner.invoke(app, [*prefix, *args])

    assert code == kit_result.exit_code == exit_code


def test_kit_root_and_models_help() -> None:
    result = runner.invoke(app, ["--help"])
    models_result = runner.invoke(app, ["models", "--help"])

    assert result.exit_code == 0
    assert models_result.exit_code == 0
    assert "models" in result.output
    assert "api-server" in result.output
    assert "vlm-server" in result.output
    assert "router" in result.output
    assert "version" in result.output


def test_selected_commands_use_original_implementation_callbacks() -> None:
    """惰性加载后仍直接使用原始函数签名和回调，不以通用参数透传替代。"""
    root_command = get_command(app)
    callbacks = {
        "parse": parse.parse_cmd,
        "webui": webui.webui_cmd,
        "api-server": api_server.api_server_cmd,
        "vlm-server": vlm_server.vlm_server_cmd,
        "router": router.router_cmd,
        "version": version_cmd,
    }
    for name, callback in callbacks.items():
        _, selected, remaining = root_command.resolve_command(typer.Context(root_command), [name])
        assert remaining == []
        assert inspect.unwrap(selected.callback) is callback


@pytest.mark.parametrize(
    ("command", "expected_options"),
    [
        ("parse", ("--output", "--format", "--tier")),
        ("webui", ("--api-url", "--server-name", "--tier")),
        ("api-server", ("--host", "--port", "--tier", "--preload-models")),
        ("vlm-server", ("--engine",)),
        ("router", ("--host", "--upstream-url", "--local-gpus")),
        ("version", ("--json",)),
    ],
)
def test_directly_registered_command_help(command: str, expected_options: tuple[str, ...]) -> None:
    result = runner.invoke(app, [command, "--help"])

    assert result.exit_code == 0
    for option in expected_options:
        assert option in result.output


def test_kit_root_help_hides_typer_completion_options() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "--version" in result.output
    assert "--install-completion" not in result.output
    assert "--show-completion" not in result.output


def test_kit_root_commands_keep_product_order() -> None:
    command = get_command(app)

    assert command.list_commands(None) == [
        "parse",
        "webui",
        "api-server",
        "file-parse-server",
        "vlm-server",
        "router",
        "models",
        "hardware",
        "version",
    ]


def test_kit_version_command_matches_mineru() -> None:
    kit_result = runner.invoke(app, ["version"])
    mineru_result = runner.invoke(mineru_app, ["version"])

    assert kit_result.exit_code == 0
    assert mineru_result.exit_code == 0
    assert kit_result.output == mineru_result.output
    assert f"MinerU version: {__version__}" in kit_result.output
    assert f"Python version: {sys.version.split()[0]}" in kit_result.output


def test_kit_root_version_option_matches_version_command() -> None:
    option_result = runner.invoke(app, ["--version"])
    command_result = runner.invoke(app, ["version"])

    assert option_result.exit_code == 0
    assert command_result.exit_code == 0
    assert option_result.output == command_result.output


def test_kit_version_json_matches_mineru() -> None:
    kit_result = runner.invoke(app, ["version", "--json"])
    mineru_result = runner.invoke(mineru_app, ["version", "--json"])

    assert kit_result.exit_code == 0
    assert mineru_result.exit_code == 0
    assert kit_result.output == mineru_result.output
    assert json.loads(kit_result.output) == {
        "mineru_version": __version__,
        "python_version": sys.version.split()[0],
    }


def test_kit_root_show_completion_is_not_a_supported_option() -> None:
    result = runner.invoke(app, ["--show-completion"])

    assert result.exit_code != 0
    assert "No such option" in result.output


def test_router_upstream_only_worker_pool_builds_remote_server() -> None:
    """校验新 WorkerPool 从 V1 upstream 发现能力且不创建本地 worker。"""
    import httpx

    from mineru.kit.router.workers import RouterSettings, WorkerPool

    def _handler(request: httpx.Request) -> httpx.Response:
        """返回 Router 能力发现所需的最小 V1 响应。"""
        if request.url.path == "/v1/health":
            return httpx.Response(200, json={"status": "ok", "features": {"sources": ["file_id"]}})
        if request.url.path == "/v1/tiers":
            return httpx.Response(200, json={"data": [{"id": "standard"}]})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "model-a"}]})
        return httpx.Response(404)

    settings = RouterSettings(upstream_urls=("http://mineru-api:8000",), local_gpus="none")
    pool = WorkerPool(settings, transport=httpx.MockTransport(_handler))

    async def _run() -> list[tuple[str, str, str, object, set[str]]]:
        """启动、读取并关闭测试 WorkerPool。"""
        await pool.start()
        try:
            return [
                (worker.worker_id, worker.source, worker.base_url, worker.local_worker, set(worker.tiers))
                for worker in pool.workers
            ]
        finally:
            await pool.close()

    assert asyncio.run(_run()) == [
        ("remote-1", "remote", "http://mineru-api:8000", None, {"standard"}),
    ]


def test_router_startup_with_no_servers_fails_health_check() -> None:
    """校验未配置 worker 时应用可启动，但 V1 health 返回 503。"""
    from mineru.kit.router import RouterSettings, create_app

    router_app = create_app(RouterSettings(upstream_urls=(), local_gpus="none"))

    with TestClient(router_app) as client:
        response = client.get("/v1/health")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "upstream_unavailable"


def test_models_download_tier_basic(monkeypatch: Any) -> None:
    monkeypatch.setattr(models.get_config().model, "small_backend", "torch")
    monkeypatch.setattr(models.get_config().model.vlm, "engine", "vllm")
    captured: list[str] = []

    def fake_download_model_repo(repo: Any, *, source: str | None = None, local_as_auto: bool = False) -> Path:
        captured.append(repo.name)
        return Path("/tmp/models") / repo.local_name

    monkeypatch.setattr(models, "download_model_repo", fake_download_model_repo)

    result = runner.invoke(app, ["models", "download", "--tier", "basic"])

    assert result.exit_code == 0
    assert captured == ["MinerU-4.5_models_torch"]
    assert "Downloaded models for tier basic" in result.output


def test_models_download_tier_standard(monkeypatch: Any) -> None:
    monkeypatch.setattr(models.get_config().model, "small_backend", "torch")
    monkeypatch.setattr(models.get_config().model.vlm, "engine", "vllm")
    captured: list[str] = []

    def fake_download_model_repo(repo: Any, *, source: str | None = None, local_as_auto: bool = False) -> Path:
        captured.append(repo.name)
        return Path("/tmp/models") / repo.local_name

    monkeypatch.setattr(models, "download_model_repo", fake_download_model_repo)

    result = runner.invoke(app, ["models", "download", "--tier", "standard"])

    assert result.exit_code == 0
    assert captured == ["MinerU-4.5_models_torch", "MinerU2.5-Pro-2605-1.2B"]
    assert "Downloaded models for tier standard" in result.output


@pytest.mark.parametrize("tier", ["flash", "advanced"])
def test_model_registry_rejects_non_model_tiers(tier: str) -> None:
    with pytest.raises(ValueError, match="Supported model tiers: basic, standard"):
        models.model_repos_for_tier(tier, small_backend="torch", vlm_engine="vllm")


@pytest.mark.parametrize("command", ["download", "verify"])
@pytest.mark.parametrize("tier", ["flash", "advanced"])
def test_models_commands_reject_non_model_tiers(command: str, tier: str) -> None:
    result = runner.invoke(app, ["models", command, "--tier", tier])

    assert result.exit_code == 1
    assert "Supported model tiers: basic, standard" in " ".join(result.output.split())


def test_models_download_repo_uses_explicit_source(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    def fake_download_model_repo(repo: Any, *, source: str | None = None, local_as_auto: bool = False) -> Path:
        captured["repo"] = repo.name
        captured["source"] = source
        captured["local_as_auto"] = local_as_auto
        return Path("/tmp/models") / repo.local_name

    monkeypatch.setattr(models, "download_model_repo", fake_download_model_repo)

    result = runner.invoke(app, ["models", "download", "MinerU-4.5_models_torch", "--source", "auto"])

    assert result.exit_code == 0
    assert captured == {
        "repo": "MinerU-4.5_models_torch",
        "source": "auto",
        "local_as_auto": True,
    }
    assert "Downloaded models for MinerU-4.5_models_torch" in result.output


@pytest.mark.usefixtures("tiny_model_release")
def test_models_show_and_verify(tmp_path: Path, monkeypatch: Any) -> None:
    base_dir = tmp_path / "models"
    monkeypatch.setattr(models.get_config().model, "base_dir", str(base_dir))
    monkeypatch.setattr(models.get_config().model, "small_backend", "torch")
    monkeypatch.setattr(models.get_config().model.vlm, "engine", "vllm")
    for repo in models.MODEL_REPOS:
        _prepare_model_repo(repo)

    show_result = runner.invoke(app, ["models", "show"])
    verify_result = runner.invoke(app, ["models", "verify"])

    assert show_result.exit_code == 0
    assert "Config exists:" in show_result.output
    assert "MinerU-4.5_models_torch: ready" in show_result.output
    assert "MinerU2.5-Pro-2605-1.2B: ready" in show_result.output
    assert "Model tiers:" in show_result.output
    assert "  basic:" in show_result.output
    assert "  standard:" in show_result.output
    assert "  flash:" not in show_result.output
    assert "  advanced:" not in show_result.output
    assert verify_result.exit_code == 0
    assert "MinerU-4.5_models_torch: ok" in verify_result.output
    assert "MinerU2.5-Pro-2605-1.2B: ok" in verify_result.output


@pytest.mark.usefixtures("tiny_model_release")
def test_models_commands_accept_complete_legacy_markers_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """原有模型的旧空标记可通过查看、校验和 Doclib 托管能力检查，且无需联网迁移。"""
    from mineru.doclib import server
    from mineru.model import download

    monkeypatch.setattr(models.get_config().model, "base_dir", str(tmp_path / "models"))
    monkeypatch.setattr(models.get_config().model, "small_backend", "torch")
    monkeypatch.setattr(models.get_config().model, "source", "local")
    monkeypatch.setattr(models.get_config().model.vlm, "engine", "vllm")
    monkeypatch.setattr(models.get_config().model.vlm, "server_url", "")
    for repo in models.MODEL_REPOS:
        _prepare_model_repo(repo, legacy=True)

    def fail_resolve(*args: object, **kwargs: object) -> str:
        """任何尝试联网解析来源的行为均说明旧标记兼容失败。"""
        raise AssertionError("legacy readiness checks must stay offline")

    monkeypatch.setattr(download, "resolve_model_source", fail_resolve)

    show = runner.invoke(app, ["models", "show"])
    verify = runner.invoke(app, ["models", "verify"])
    server._ensure_managed_parse_server_models_ready("standard", "parse_server.local.managed_tier")

    assert show.exit_code == 0
    assert "MinerU-4.5_models_torch: ready" in show.output
    assert "MinerU2.5-Pro-2605-1.2B: ready" in show.output
    assert verify.exit_code == 0
    assert "MinerU-4.5_models_torch: ok" in verify.output
    assert "MinerU2.5-Pro-2605-1.2B: ok" in verify.output
    for repo in models.MODEL_REPOS:
        assert all(marker.read_bytes() == b"" for marker in repo.local_dir().rglob(MODEL_COMPLETE_MARKER))


def test_api_server_rejects_backend_and_effort_options() -> None:
    backend_result = runner.invoke(app, ["api-server", "--backend", "hybrid-engine"])
    effort_result = runner.invoke(app, ["api-server", "--effort", "high"])

    assert backend_result.exit_code != 0
    assert "--backend" in backend_result.output
    assert effort_result.exit_code != 0
    assert "--effort" in effort_result.output


@pytest.mark.parametrize(
    ("command", "option"),
    [
        ("api-server", "--ocr-mode"),
        ("api-server", "--language"),
        ("webui", "--ocr-mode"),
        ("webui", "--api-server-ocr-mode"),
        ("webui", "--language"),
        ("webui", "--api-server-language"),
    ],
)
def test_server_commands_reject_startup_ocr_configuration(command: str, option: str) -> None:
    """服务启动命令不再接受或展示 OCR 与语言配置，单次解析命令继续提供 OCR 参数。"""
    result = runner.invoke(app, [command, option, "ocr"])
    assert result.exit_code != 0
    assert "No such option" in result.output
    help_result = runner.invoke(app, [command, "--help"])
    assert help_result.exit_code == 0
    assert option not in help_result.output
    assert "--ocr-mode" in runner.invoke(app, ["parse", "--help"]).output


def test_kit_commands_do_not_expose_formula_table_switches() -> None:
    """校验 mineru-kit 公开命令不再暴露公式/表格识别开关。"""
    parse_help = runner.invoke(app, ["parse", "--help"])
    api_server_help = runner.invoke(app, ["api-server", "--help"])

    assert parse_help.exit_code == 0
    assert api_server_help.exit_code == 0
    for output in (parse_help.output, api_server_help.output):
        assert _REMOVED_DISABLE_TABLE_OPTION not in output
        assert _REMOVED_DISABLE_FORMULA_OPTION not in output


def test_api_server_forwards_explicit_tier_list(monkeypatch: Any) -> None:
    """精确列表原样转发，不再构造旧的禁用开关。"""
    seen: dict[str, Any] = {}

    def _fake_main(*, args: list[str], prog_name: str, standalone_mode: bool) -> None:
        """记录 mineru-kit api-server 对启动能力参数的原样转发。"""
        seen["args"] = args
        seen["prog_name"] = prog_name
        seen["standalone_mode"] = standalone_mode

    monkeypatch.setattr(api_server.parser_api_server.main, "main", _fake_main)

    result = runner.invoke(
        app,
        ["api-server", "--tier", "standard", "--preload-models"],
    )

    assert result.exit_code == 0
    assert seen["prog_name"] == "mineru-kit api-server"
    assert seen["standalone_mode"] is False
    assert [seen["args"][index + 1] for index, item in enumerate(seen["args"]) if item == "--tier"] == ["standard"]
    assert "--no-flash" not in seen["args"]
    assert "--no-advanced" not in seen["args"]
    assert "--preload-models" in seen["args"]
    assert "--ocr-mode" not in seen["args"]


def test_api_server_without_tiers_forwards_auto(monkeypatch: Any) -> None:
    """省略启动集合时转发 auto，交由服务进行硬件推荐。"""
    seen: dict[str, Any] = {}

    def _fake_main(*, args: list[str], prog_name: str, standalone_mode: bool) -> None:
        """记录 mineru-kit api-server 默认参数，由底层应用硬件推荐集合。"""
        seen["args"] = args
        seen["prog_name"] = prog_name
        seen["standalone_mode"] = standalone_mode

    monkeypatch.setattr(api_server.parser_api_server.main, "main", _fake_main)

    result = runner.invoke(app, ["api-server", "--host", "0.0.0.0", "--port", "15985"])

    assert result.exit_code == 0
    assert seen["prog_name"] == "mineru-kit api-server"
    assert seen["standalone_mode"] is False
    assert seen["args"][seen["args"].index("--tier") + 1] == "auto"
    assert "--tiers" not in seen["args"]
    assert "--no-flash" not in seen["args"]
    assert "--no-advanced" not in seen["args"]
    assert "--preload-models" not in seen["args"]


def test_api_server_rejects_removed_tiers_option() -> None:
    """旧单值 API 启动参数明确报错。"""
    result = runner.invoke(app, ["api-server", "--tiers", "advanced"])

    assert result.exit_code == 2
    assert "No such option" in result.output


def test_api_server_rejects_removed_disable_options() -> None:
    """旧禁用参数不再构成可接受的 API 启动配置。"""
    result = runner.invoke(app, ["api-server", "--tier", "flash", "--no-flash"])

    assert result.exit_code == 2
    assert "No such option" in result.output


def test_api_server_rejects_removed_language_option() -> None:
    result = runner.invoke(app, ["api-server", "--language", "en"])

    assert result.exit_code == 2
    assert "No such option: --language" in " ".join(result.output.split())


def test_vlm_server_rejects_removed_sglang_engine() -> None:
    result = runner.invoke(app, ["vlm-server", "--engine", "sglang"])

    assert result.exit_code == 1
    assert "Unsupported engine 'sglang'" in result.output


def test_vlm_server_forwards_mlx_to_mlx_server(monkeypatch: Any) -> None:
    seen: dict[str, Any] = {}

    def _fake_main(*, args: list[str], prog_name: str, standalone_mode: bool) -> None:
        seen["args"] = args
        seen["prog_name"] = prog_name
        seen["standalone_mode"] = standalone_mode

    monkeypatch.setattr(vlm_server, "_mlx_server_available", lambda: True)
    monkeypatch.setattr(mlx_vlm_server, "main", _fake_main)

    result = runner.invoke(
        app,
        ["vlm-server", "--engine", "mlx", "--model", "test-model", "--host", "127.0.0.1", "--port", "18080"],
    )

    assert result.exit_code == 0
    assert seen == {
        "args": ["--model", "test-model", "--host", "127.0.0.1", "--port", "18080"],
        "prog_name": "mineru-kit vlm-server",
        "standalone_mode": False,
    }


def test_vlm_server_auto_does_not_select_installed_mlx(monkeypatch: Any) -> None:
    """即使 MLX 已安装，自动服务入口也要求用户显式选择 MLX。"""
    monkeypatch.setattr(vlm_server, "_mlx_server_available", lambda: True)
    monkeypatch.setattr(vlm_server, "_module_available", lambda name: False)
    result = runner.invoke(app, ["vlm-server"])
    assert result.exit_code == 1


def test_vlm_server_auto_treats_missing_mlx_as_unavailable(monkeypatch: Any) -> None:
    def _missing_spec(_module_name: str) -> None:
        raise ModuleNotFoundError("No module named 'mlx_vlm'")

    monkeypatch.setattr(vlm_server, "is_mac_os_version_supported", lambda min_version: min_version == "14.0")
    monkeypatch.setattr(vlm_server.importlib.util, "find_spec", _missing_spec)

    assert vlm_server._mlx_server_available() is False


def test_vlm_server_forwards_extra_args(monkeypatch: Any) -> None:
    seen: dict[str, Any] = {}

    def _fake_vllm_main() -> None:
        seen["args"] = sys.argv[1:]

    fake_vllm_server = ModuleType("mineru.kit.vlm_server.vllm_server")
    fake_vllm_server.main = _fake_vllm_main
    monkeypatch.setattr(vlm_server, "_mlx_server_available", lambda: False)
    monkeypatch.setattr(vlm_server, "_module_available", lambda module_name: module_name == "vllm")
    monkeypatch.setitem(sys.modules, "mineru.kit.vlm_server.vllm_server", fake_vllm_server)

    result = runner.invoke(app, ["vlm-server", "--host", "0.0.0.0", "--port", "30000"])

    assert result.exit_code == 0
    assert seen == {"args": ["--host", "0.0.0.0", "--port", "30000"]}


def test_router_uses_explicit_v1_worker_options_and_rejects_legacy_args(monkeypatch: Any) -> None:
    """校验 Router 直接创建新应用，并拒绝旧参数和未知参数透传。"""
    from mineru.kit.router import cli as router_cli

    seen: dict[str, Any] = {}

    def _fake_run(application: Any, *, host: str, port: int, reload: bool) -> None:
        """记录 Router 交给 uvicorn 的新应用与显式配置。"""
        seen["settings"] = application.state.settings
        seen["host"] = host
        seen["port"] = port
        seen["reload"] = reload

    monkeypatch.setattr(router_cli, "run_server", _fake_run)

    result = runner.invoke(
        app,
        [
            "router",
            "--host",
            "0.0.0.0",
            "--port",
            "8002",
            "--upstream-url",
            "http://mineru-api:8000",
            "--local-gpus",
            "none",
            "--worker-host",
            "127.0.0.1",
            "--worker-tier",
            "basic",
            "--worker-concurrency",
            "2",
            "--preload-models",
        ],
    )

    assert result.exit_code == 0
    assert seen["host"] == "0.0.0.0"
    assert seen["port"] == 8002
    assert seen["reload"] is False
    assert seen["settings"].upstream_urls == ("http://mineru-api:8000",)
    assert seen["settings"].local_gpus == "none"
    assert seen["settings"].worker_tier == "basic"
    assert seen["settings"].worker_concurrency == 2
    assert seen["settings"].preload_models is True

    legacy_result = runner.invoke(app, ["router", "--allow-public-http-client"])
    unknown_result = runner.invoke(app, ["router", "--gpu-memory-utilization", "0.5"])
    assert legacy_result.exit_code != 0
    assert unknown_result.exit_code != 0


def test_router_reload_uses_environment_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    """校验 reload 模式通过 factory 重建应用，不在 import 阶段创建连接。"""
    from mineru.kit.router import cli as router_cli

    seen: dict[str, Any] = {}

    def _fake_run(target: str, **kwargs: Any) -> None:
        """记录 Uvicorn reload 使用的 factory import string。"""
        seen["target"] = target
        seen.update(kwargs)

    monkeypatch.setattr(router_cli, "run_server", _fake_run)

    result = runner.invoke(app, ["router", "--reload", "--local-gpus", "none"])

    assert result.exit_code == 0
    assert seen["target"] == "mineru.kit.router.app:create_app_from_env"
    assert seen["reload"] is True
    assert seen["factory"] is True


def test_parse_rejects_file_output_for_directory_input(tmp_path: Path) -> None:
    """目录输入拒绝实际存在的普通文件，不能由路径名称判断类型。"""
    source_dir = tmp_path / "docs"
    source_dir.mkdir()
    (source_dir / "a.pdf").write_bytes(b"%PDF-1.7\n")
    (tmp_path / "out.md").write_text("keep", encoding="utf-8")

    result = runner.invoke(app, ["parse", str(source_dir), "-o", str(tmp_path / "out.md")])

    assert result.exit_code == 1
    assert "directory path" in " ".join(result.output.split())


def test_parse_single_file_markdown(monkeypatch: Any, tmp_path: Path) -> None:
    source = tmp_path / "demo.pdf"
    output = tmp_path / "out.md"
    source.write_bytes(b"%PDF-1.7\n")

    class _Result:
        def markdown(self) -> str:
            """返回用于单文件 markdown 输出的测试内容。"""
            return "# demo\n"

        def to_json(self) -> str:
            """保留旧 fake 接口，避免无关测试关注 JSON 输出细节。"""
            return '{"pages":[]}'

        def images(self) -> dict[str, bytes]:
            """当前 markdown 无图片 sidecar 时返回空图片集合。"""
            return {}

        def save(self, writer: Any) -> None:
            """模拟 zip 输出所需的完整保存接口。"""
            writer.write_string("markdown.md", self.markdown())
            writer.write_string("middle_json.json", self.to_json())

    monkeypatch.setattr(parse, "local_parse", lambda *args, **kwargs: _Result())

    result = runner.invoke(app, ["parse", str(source), "-o", str(output)])

    assert result.exit_code == 0
    assert output.read_text(encoding="utf-8") == "# demo\n"


def test_parse_single_file_overwrites_existing_output(monkeypatch: Any, tmp_path: Path) -> None:
    """单文件输入时,已存在的输出文件应被覆盖而非误报批量输出错误。"""
    source = tmp_path / "demo.pdf"
    output = tmp_path / "out.md"
    source.write_bytes(b"%PDF-1.7\n")
    output.write_text("stale", encoding="utf-8")

    class _Result:
        def markdown(self) -> str:
            return "# demo\n"

        def to_json(self) -> str:
            return '{"pages":[]}'

        def images(self) -> dict[str, bytes]:
            return {}

        def save(self, writer: Any) -> None:
            writer.write_string("markdown.md", self.markdown())
            writer.write_string("middle_json.json", self.to_json())

    monkeypatch.setattr(parse, "local_parse", lambda *args, **kwargs: _Result())

    result = runner.invoke(app, ["parse", str(source), "-o", str(output)])

    assert result.exit_code == 0
    assert "multiple files" not in " ".join(result.output.split())
    assert output.read_text(encoding="utf-8") == "# demo\n"


def test_parse_rejects_output_path_equal_to_input(tmp_path: Path) -> None:
    """-o 指向输入文件本身时应在解析前报错,不得覆盖输入。"""
    source = tmp_path / "demo.pdf"
    source.write_bytes(b"%PDF-1.7\n")

    result = runner.invoke(app, ["parse", str(source), "-o", str(source)])

    assert result.exit_code == 1
    assert "must not be the same as the input file" in " ".join(result.output.split())
    assert source.read_bytes() == b"%PDF-1.7\n"


def test_parse_multi_input_rejects_existing_suffixless_output_file(tmp_path: Path) -> None:
    """多文件输入指向已存在的无后缀输出文件时,仍要求 --output 为目录路径。"""
    first = tmp_path / "a.pdf"
    second = tmp_path / "b.pdf"
    output = tmp_path / "out"
    first.write_bytes(b"%PDF-1.7\n")
    second.write_bytes(b"%PDF-1.7\n")
    output.write_text("existing", encoding="utf-8")

    result = runner.invoke(app, ["parse", str(first), str(second), "-o", str(output)])

    assert result.exit_code == 1
    assert "directory path" in " ".join(result.output.split())
    assert output.read_text(encoding="utf-8") == "existing"


@pytest.mark.parametrize(
    "backend", ["pipeline", "hybrid-engine", "hybrid-auto-engine", "flash", "vlm-auto-engine", "hybrid-http-client"]
)
def test_parse_rejects_removed_backend_option(backend: str, tmp_path: Path) -> None:
    source = tmp_path / "demo.pdf"
    source.write_bytes(b"%PDF-1.7\n")

    result = runner.invoke(app, ["parse", str(source), "-o", str(tmp_path / "out.md"), "--backend", backend])

    assert result.exit_code == 2
    assert "No such option: --backend" in " ".join(result.output.split())


def _csv_input_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str) -> str:
    """构造相同 CSV 的多种真实路径，从工作子目录调用 CLI。"""
    work = tmp_path / "work"
    (tmp_path / "in").mkdir()
    (work / ".data").mkdir(parents=True)
    for path in (tmp_path / "in/t.csv", work / "t.csv", work / ".data/t.csv", work / ".t.csv"):
        path.write_text("name,age\nAlice,30\n", encoding="utf-8")
    monkeypatch.chdir(work)
    return {
        "relative": "t.csv",
        "parent": "../in/t.csv",
        "hidden-directory": ".data/t.csv",
        "hidden-file": ".t.csv",
        "absolute": str(work / "t.csv"),
    }[form]


@pytest.mark.parametrize("form", ["relative", "parent", "hidden-directory", "hidden-file", "absolute"])
@pytest.mark.parametrize("tier", ["basic", "standard", "advanced"])
def test_parse_rejects_single_csv_quality_tier_before_parsing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, form: str, tier: str
) -> None:
    """同一 CSV 不因路径写法而绕过单文件质量档位校验。"""
    source = _csv_input_path(tmp_path, monkeypatch, form)

    def unexpected_parse(*args: Any, **kwargs: Any) -> ParseResult:
        """任何到达解析器的调用都说明 CLI 漏掉了前置校验。"""
        pytest.fail("invalid single-file tier must be rejected before parsing")

    monkeypatch.setattr(parse, "local_parse", unexpected_parse)
    output = tmp_path / "result.json"
    result = runner.invoke(app, ["parse", source, "--tier", tier, "-f", "middle_json", "-o", str(output)])

    assert result.exit_code == 1
    assert f"Tier '{tier}' is only supported for PDF and image files" in " ".join(result.output.split())
    assert not output.exists()


@pytest.mark.parametrize("form", ["relative", "parent", "hidden-directory", "hidden-file", "absolute"])
@pytest.mark.parametrize("tier", [None, "flash"])
def test_parse_csv_paths_produce_real_flash_outputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, form: str, tier: str | None
) -> None:
    """省略 tier 或显式 Flash 时，各种路径都生成可读的真实 CSV 产物。"""
    source = _csv_input_path(tmp_path, monkeypatch, form)
    output = tmp_path / "result.json"
    arguments = ["parse", source, "-f", "middle_json", "-o", str(output)]
    if tier is not None:
        arguments.extend(["--tier", tier])
    result = runner.invoke(app, arguments)

    assert result.exit_code == 0, result.output
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["extensions"]["mineru"]["tier"] == "flash"
    assert "Alice" in json.dumps(payload["pages"])


@pytest.mark.parametrize("directory", [False, True])
def test_parse_csv_batch_paths_normalize_tier_before_parsing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, directory: bool
) -> None:
    """批量和目录输入仍在 CLI 边界将原生文件归一为 Flash。"""
    _csv_input_path(tmp_path, monkeypatch, "parent")
    original = parse.local_parse
    calls: list[Tier] = []

    def record_parse(
        path: Path, *, tier: Tier, ocr_mode: Literal["auto", "txt", "ocr"], image_analysis: bool, page_range: str
    ) -> ParseResult:
        """记录 CLI 实际传入的档位，并保留真实 CSV 解析。"""
        calls.append(tier)
        return original(path, tier=tier, ocr_mode=ocr_mode, image_analysis=image_analysis, page_range=page_range)

    monkeypatch.setattr(parse, "local_parse", record_parse)
    inputs = [".data"] if directory else ["../in/t.csv", ".t.csv"]
    result = runner.invoke(app, ["parse", *inputs, "--tier", "advanced", "-o", str(tmp_path / "out")])

    assert result.exit_code == 0, result.output
    assert calls == ["flash"] * len(inputs)


def test_parse_rejects_single_office_input_with_quality_tier(monkeypatch: Any, tmp_path: Path) -> None:
    source = tmp_path / "demo.docx"
    output = tmp_path / "out.md"
    source.write_bytes(b"docx")

    def _fake_local_parse(*args: Any, **kwargs: Any) -> ParseResult:
        pytest.fail("single lightweight input with quality tier should fail before parsing")

    monkeypatch.setattr(parse, "local_parse", _fake_local_parse)

    result = runner.invoke(app, ["parse", str(source), "-o", str(output), "--tier", "standard"])

    assert result.exit_code == 1
    assert "Tier 'standard' is only supported for PDF and image files" in " ".join(result.output.split())


def test_parse_batch_normalizes_office_quality_tier_to_flash(monkeypatch: Any, tmp_path: Path) -> None:
    pdf = tmp_path / "demo.pdf"
    html = tmp_path / "page.html"
    output = tmp_path / "out"
    pdf.write_bytes(b"%PDF-1.7\n")
    html.write_text("<p>content</p>", encoding="utf-8")
    calls: list[dict[str, Any]] = []

    class _Result:
        def markdown(self) -> str:
            return "# demo\n"

        def images(self) -> dict[str, bytes]:
            return {}

        def to_json(self) -> str:
            return '{"pages":[]}'

        def save(self, writer: Any) -> None:
            writer.write_string("markdown.md", self.markdown())
            writer.write_string("middle_json.json", self.to_json())

    def _fake_local_parse(path: Path, **kwargs: Any) -> _Result:
        calls.append({"path": path, **kwargs})
        return _Result()

    monkeypatch.setattr(parse, "local_parse", _fake_local_parse)

    result = runner.invoke(app, ["parse", str(pdf), str(html), "-o", str(output), "--tier", "standard"])

    assert result.exit_code == 0
    assert [(call["path"].name, call["tier"]) for call in calls] == [
        ("demo.pdf", "standard"),
        ("page.html", "flash"),
    ]
    assert all("backend" not in call for call in calls)


def test_parse_remote_requests_image_cache(monkeypatch: Any, tmp_path: Path) -> None:
    source = tmp_path / "demo.pdf"
    output = tmp_path / "out.md"
    source.write_bytes(b"%PDF-1.7\n")
    seen: dict[str, Any] = {}

    class _Result:
        def markdown(self) -> str:
            return "# demo\n"

        def images(self) -> dict[str, bytes]:
            return {}

    class _FakeApiParser:
        def __init__(
            self,
            *,
            api_url: str,
            api_key: str | None,
            tier: str | None,
            include_images: bool,
            ocr_mode: str,
        ) -> None:
            seen["api_url"] = api_url
            seen["api_key"] = api_key
            seen["tier"] = tier
            seen["include_images"] = include_images
            seen["ocr_mode"] = ocr_mode

        def parse(self, path: Path, *, page_range: str) -> _Result:
            seen["path"] = path
            seen["page_range"] = page_range
            return _Result()

    monkeypatch.setattr(parse, "MinerUApiParser", _FakeApiParser)

    result = runner.invoke(
        app,
        [
            "parse",
            str(source),
            "-o",
            str(output),
            "--remote-url",
            "http://localhost:8000/api",
            "--api-key",
            "test-key",
            "--tier",
            "standard",
            "--pages",
            "1",
        ],
    )

    assert result.exit_code == 0
    assert output.read_text(encoding="utf-8") == "# demo\n"
    assert seen == {
        "api_url": "http://localhost:8000/api",
        "api_key": "test-key",
        "tier": "standard",
        "include_images": True,
        "ocr_mode": "auto",
        "path": source,
        "page_range": "1",
    }


@pytest.mark.parametrize("language", ["japan", "ch_lite"])
def test_parse_rejects_removed_language_option(language: str, tmp_path: Path) -> None:
    source = tmp_path / "demo.pdf"
    source.write_bytes(b"%PDF-1.7\n")

    result = runner.invoke(app, ["parse", str(source), "-o", str(tmp_path / "out.md"), "--language", language])

    assert result.exit_code == 2
    assert "No such option: --language" in " ".join(result.output.split())


def test_parse_output_replaces_surrogate_chars(monkeypatch: Any, tmp_path: Path) -> None:
    source = tmp_path / "demo.pdf"
    output = tmp_path / "out.md"
    source.write_bytes(b"%PDF-1.7\n")

    class _Result:
        def markdown(self) -> str:
            """返回包含孤立 surrogate 的 markdown 内容。"""
            return "before \ud83d after\n"

        def to_json(self) -> str:
            """保留旧 fake 接口，避免无关测试关注 JSON 输出细节。"""
            return '{"pages":[]}'

        def images(self) -> dict[str, bytes]:
            """当前 markdown 无图片 sidecar 时返回空图片集合。"""
            return {}

        def save(self, writer: Any) -> None:
            """模拟 zip 输出所需的完整保存接口。"""
            writer.write_string("markdown.md", self.markdown())
            writer.write_string("middle_json.json", self.to_json())

    monkeypatch.setattr(parse, "local_parse", lambda *args, **kwargs: _Result())

    result = runner.invoke(app, ["parse", str(source), "-o", str(output)])

    assert result.exit_code == 0
    assert output.read_text(encoding="utf-8") == "before ? after\n"


def test_models_download_tier_basic_onnx(monkeypatch: Any) -> None:
    captured: list[str] = []

    def fake_download_model_repo(repo: Any, *, source: str | None = None, local_as_auto: bool = False) -> Path:
        captured.append(repo.name)
        return Path("/tmp/models") / repo.local_name

    monkeypatch.setattr(models, "download_model_repo", fake_download_model_repo)

    result = runner.invoke(
        app, ["models", "download", "--tier", "basic", "--small-backend", "onnx", "--vlm-engine", "llama-cpp"]
    )

    assert result.exit_code == 0
    assert captured == [
        "MinerU-4.5_models_onnx",
    ]
    assert "Downloaded models for tier basic" in result.output


def test_models_download_tier_standard_onnx(monkeypatch: Any) -> None:
    captured: list[str] = []

    def fake_download_model_repo(repo: Any, *, source: str | None = None, local_as_auto: bool = False) -> Path:
        captured.append(repo.name)
        return Path("/tmp/models") / repo.local_name

    monkeypatch.setattr(models, "download_model_repo", fake_download_model_repo)

    result = runner.invoke(
        app, ["models", "download", "--tier", "standard", "--small-backend", "onnx", "--vlm-engine", "llama-cpp"]
    )

    assert result.exit_code == 0
    assert captured == [
        "MinerU-4.5_models_onnx",
        "MinerU2.5-Pro-2605-1.2B-GGUF",
    ]


def test_models_download_rejects_invalid_small_backend() -> None:
    result = runner.invoke(app, ["models", "download", "--tier", "basic", "--small-backend", "invalid"])

    assert result.exit_code == 1
    assert "Unsupported small backend 'invalid'" in " ".join(result.output.split())


def test_models_download_repo_ignores_backend_options(monkeypatch: Any) -> None:
    """传具体 repo 名时忽略后端选项，始终下载所指定仓库。"""
    captured: dict[str, Any] = {}

    def fake_download_model_repo(repo: Any, *, source: str | None = None, local_as_auto: bool = False) -> Path:
        captured["repo"] = repo.name
        return Path("/tmp/models") / repo.local_name

    monkeypatch.setattr(models, "download_model_repo", fake_download_model_repo)

    result = runner.invoke(
        app, ["models", "download", "MinerU-4.5_models_onnx", "--small-backend", "torch", "--vlm-engine", "vllm"]
    )

    assert result.exit_code == 0
    assert captured["repo"] == "MinerU-4.5_models_onnx"
    assert "Downloaded models for MinerU-4.5_models_onnx" in result.output


def test_models_show_displays_backend_fields(tmp_path: Path, monkeypatch: Any) -> None:
    base_dir = tmp_path / "models"
    monkeypatch.setattr(models.get_config().model, "base_dir", str(base_dir))
    monkeypatch.setattr(models.get_config().model, "small_backend", "torch")
    monkeypatch.setattr(models.get_config().model.vlm, "engine", "vllm")

    result = runner.invoke(app, ["models", "show"])

    assert result.exit_code == 0
    assert "model.small_backend: torch" in result.output
    assert "Effective small backend: torch" in result.output
    assert "model.vlm.engine: vllm" in result.output
    assert "Effective VLM engine: vllm" in result.output


def test_models_show_with_onnx_backend_filter(tmp_path: Path, monkeypatch: Any) -> None:
    """显式 ONNX 覆盖当前命令的小模型选择，不修改全局配置。"""
    base_dir = tmp_path / "models"
    monkeypatch.setattr(models.get_config().model, "base_dir", str(base_dir))
    monkeypatch.setattr(models.get_config().model, "small_backend", "torch")
    monkeypatch.setattr(models.get_config().model.vlm, "engine", "vllm")

    result = runner.invoke(app, ["models", "show", "--small-backend", "onnx", "--vlm-engine", "llama-cpp"])

    assert result.exit_code == 0
    assert "Effective small backend: onnx" in result.output
    assert "MinerU-4.5_models_onnx: " in result.output
    assert "MinerU-4.5_models_torch: " in result.output


def test_models_show_rejects_invalid_small_backend() -> None:
    result = runner.invoke(app, ["models", "show", "--small-backend", "invalid"])

    assert result.exit_code == 1
    assert "Unsupported small backend 'invalid'" in " ".join(result.output.split())


@pytest.mark.usefixtures("tiny_model_release")
def test_models_verify_filters_by_effective_backends(tmp_path: Path, monkeypatch: Any) -> None:
    """默认校验只检查当前 Torch 与 VLM 引擎实际需要的仓库。"""
    base_dir = tmp_path / "models"
    monkeypatch.setattr(models.get_config().model, "base_dir", str(base_dir))
    monkeypatch.setattr(models.get_config().model, "small_backend", "torch")
    monkeypatch.setattr(models.get_config().model.vlm, "engine", "vllm")

    # 仅准备当前后端所需仓库，其余仓库保持缺失。
    for repo in models.MODEL_REPOS:
        if repo in models.model_repos_for_tier("standard"):
            _prepare_model_repo(repo)

    result = runner.invoke(app, ["models", "verify"])

    assert result.exit_code == 0
    assert "MinerU-4.5_models_torch: ok" in result.output
    assert "MinerU2.5-Pro-2605-1.2B: ok" in result.output
    assert "MinerU-4.5_models_onnx" not in result.output


def test_models_verify_with_onnx_backend(tmp_path: Path, monkeypatch: Any) -> None:
    """显式 ONNX 只校验 ONNX 与所选 VLM 权重。"""
    base_dir = tmp_path / "models"
    monkeypatch.setattr(models.get_config().model, "base_dir", str(base_dir))

    result = runner.invoke(app, ["models", "verify", "--small-backend", "onnx", "--vlm-engine", "llama-cpp"])

    assert result.exit_code == 1  # light repos 未准备，应失败
    assert "MinerU-4.5_models_onnx: missing key paths" in " ".join(result.output.split())
    assert "MinerU-4.5_models_torch" not in result.output


@pytest.mark.usefixtures("tiny_model_release")
def test_models_verify_repo_ignores_backend_options(tmp_path: Path, monkeypatch: Any) -> None:
    """传具体 repo 名时后端选项被忽略。"""
    base_dir = tmp_path / "models"
    monkeypatch.setattr(models.get_config().model, "base_dir", str(base_dir))

    # 聚合 ONNX 仓库必须具有每个必需文件，根目录标记不能替代文件检查。
    repo = next(r for r in models.MODEL_REPOS if r.name == "MinerU-4.5_models_onnx")
    _prepare_model_repo(repo)

    result = runner.invoke(
        app, ["models", "verify", "MinerU-4.5_models_onnx", "--small-backend", "torch", "--vlm-engine", "vllm"]
    )

    assert result.exit_code == 0
    assert "MinerU-4.5_models_onnx: ok" in result.output


def test_models_verify_rejects_invalid_small_backend() -> None:
    result = runner.invoke(app, ["models", "verify", "--small-backend", "invalid"])

    assert result.exit_code == 1
    assert "Unsupported small backend 'invalid'" in " ".join(result.output.split())


@pytest.mark.parametrize(
    "arguments, expected_calls",
    [
        (["--help"], 0),
        (["hardware", "--help"], 0),
        (["hardware", "info", "--help"], 0),
        (["hardware", "detect", "--help"], 0),
        (["models", "--help"], 0),
        (["version"], 1),
        (["hardware", "info"], 1),
    ],
)
def test_kit_logging_only_initializes_for_execution(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str], expected_calls: int
) -> None:
    """控制台上下文的日志初始化只发生在叶子执行阶段，帮助和嵌入调用没有副作用。"""
    from mineru.kit.commands import hardware
    from mineru.utils import logger

    calls: list[str] = []
    monkeypatch.setattr(logger, "configure_global_log_level", lambda: calls.append("logging"))
    monkeypatch.setattr(hardware, "_info_data", lambda **kwargs: None)
    result = runner.invoke(app, arguments, obj=kit_main.KitContext(configure_logging=True))
    assert result.exit_code == 0, result.output
    assert len(calls) == expected_calls
    calls.clear()
    embedded = runner.invoke(app, arguments)
    assert embedded.exit_code == 0
    assert calls == []
