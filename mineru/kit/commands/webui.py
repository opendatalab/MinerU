"""`mineru-kit webui` 的轻量命令门面。"""

from __future__ import annotations

import importlib.util
import os
from importlib.metadata import PackageNotFoundError, version

import typer
from packaging.specifiers import SpecifierSet

from ...parser.execution_limits import DEFAULT_TASK_TIMEOUT_SECONDS
from ...types import SERVER_STARTUP_TIERS, ServerStartupTier
from ...utils.i18n import t
from ...utils.logger import configure_global_log_level
from ...utils.stdio import configure_standard_streams
from ...utils.update_check import cli_update_check
from ...version import __version__
from ..errors import exit_with_message
from ._base import RuntimeCommand


def _require_webui() -> None:
    """只在实际启动时检查同版本的扩展，基础安装仍可查看命令帮助。"""
    try:
        installed = version("mineru-webui")
    except PackageNotFoundError:
        installed = None
    if installed is None or importlib.util.find_spec("mineru_webui") is None:
        exit_with_message(
            "dependency_missing",
            t("Install the WebUI with 'pip install \"mineru[webui]=={version}\"'.", version=__version__),
        )
    if installed != __version__:
        exit_with_message(
            "dependency_incompatible",
            t(
                "Found mineru-webui {installed}. Install the matching version with 'pip install \"mineru[webui]=={version}\"'.",
                installed=installed,
                version=__version__,
            ),
        )
    _require_gradio_dependencies()


def _require_gradio_dependencies() -> None:
    """检查用户是否手动跳过或覆盖了 WebUI 的 Gradio 版本约束。"""
    if importlib.util.find_spec("gradio") is None:
        exit_with_message("dependency_missing", t("Gradio is missing. Run 'pip install \"mineru[webui]\"'."))
    if version("gradio") not in SpecifierSet(">=6.21,<7"):
        exit_with_message(
            "dependency_incompatible",
            t("Gradio >=6.21,<7 is required. Run 'pip install --upgrade \"mineru[webui]\"'."),
        )


def _validate_server_tier(value: str) -> ServerStartupTier:
    """校验自动启动的本地 API server 能力档位。"""
    if value not in SERVER_STARTUP_TIERS:
        exit_with_message(
            "invalid_request",
            t(
                "Unsupported API server tier '{tier}'. Supported tiers: {tiers}",
                tier=value,
                tiers=", ".join(SERVER_STARTUP_TIERS),
            ),
            "tier",
        )
    return value  # type: ignore[return-value]


def _validate_positive_option(value: int, *, name: str) -> int:
    """校验本地托管服务使用的正整数参数。"""
    if value <= 0:
        exit_with_message("invalid_request", t("{name} must be greater than zero", name=name), name)
    return value


def _validate_server_port(value: int) -> int:
    """校验 Gradio 监听端口处于 TCP 有效范围。"""
    if value < 1 or value > 65535:
        exit_with_message("invalid_request", t("server_port must be between 1 and 65535"), "server_port")
    return value


def webui_cmd(
    api_url: str | None = typer.Option(None, "--api-url", help=t("External MinerU V1 API base URL")),
    api_key: str | None = typer.Option(None, "--api-key", help=t("Bearer API key; falls back to MINERU_API_KEY")),
    server_name: str = typer.Option("127.0.0.1", "--server-name", help=t("Web UI bind host")),
    server_port: int | None = typer.Option(
        None, "--server-port", help=t("Web UI bind port; omitted: auto-select from 7860 or GRADIO_SERVER_PORT")
    ),
    output_dir: str = typer.Option("./output", "--output-dir", help=t("Directory for Web UI artifacts")),
    max_pages: int | None = typer.Option(
        None, "--max-pages", help=t("Maximum pages per PDF or paginated image conversion; omitted: unlimited")
    ),
    task_timeout: int = typer.Option(
        DEFAULT_TASK_TIMEOUT_SECONDS, "--task-timeout", min=1,
        help=t("Maximum execution seconds per file (managed mode only; default: 3600)")
    ),
    enable_example: bool = typer.Option(True, "--enable-example/--no-enable-example", help=t("Show local examples")),
    enable_api: bool = typer.Option(True, "--enable-api/--no-enable-api", help=t("Expose the Gradio event API")),
    tier: str = typer.Option(
        "auto",
        "--tier",
        help=t("Managed API server tier ceiling: auto, flash, basic, standard, advanced; ignored with --api-url"),
    ),
    api_server_concurrency: int | None = typer.Option(
        None, "--concurrency", "--api-server-concurrency", min=1,
        help=t("WebUI conversion limit (MINERU_WEBUI_CONCURRENCY). Managed worker shares the limit (default: 1); "
               "with --api-url the default is no local limit."),
    ),
    api_server_disable_image_analysis: bool = typer.Option(
        False,
        "--api-server-disable-image-analysis",
        "--disable-image-analysis",
        help=t("Disable managed server image analysis"),
    ),
    api_server_preload_models: bool = typer.Option(
        False, "--api-server-preload-models", "--preload-models", help=t("Preload managed server models")
    ),
) -> None:
    """启动基于 MinerU V1 API 的 Gradio 文档解析界面。"""
    _require_webui()
    if server_port is not None:
        _validate_server_port(server_port)
    if max_pages is not None:
        _validate_positive_option(max_pages, name="max_pages")
    normalized_tier = _validate_server_tier(tier)

    from mineru_webui.app import launch_gradio

    try:
        resolved_api_key = api_key if api_key is not None else os.environ.get("MINERU_API_KEY")
        launch_gradio(
            api_url=api_url,
            api_key=resolved_api_key,
            server_name=server_name,
            server_port=server_port,
            output_dir=output_dir,
            max_pages=max_pages,
            task_timeout_seconds=task_timeout,
            enable_example=enable_example,
            enable_api=enable_api,
            tier=normalized_tier,
            api_server_concurrency=api_server_concurrency,
            api_server_disable_image_analysis=api_server_disable_image_analysis,
            api_server_preload_models=api_server_preload_models,
        )
    except Exception as exc:
        exit_with_message("gradio_start_failed", str(exc))


def main() -> None:
    """以独立 console script 运行Web UI 命令。"""
    configure_standard_streams()
    configure_global_log_level()
    app = typer.Typer(add_completion=False)
    app.command(cls=RuntimeCommand, help=t("Start the Gradio document parsing web UI backed by the MinerU V1 API."))(webui_cmd)
    with cli_update_check():
        app()


__all__ = ["webui_cmd", "main"]
