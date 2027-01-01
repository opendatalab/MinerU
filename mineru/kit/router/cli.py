# Copyright (c) Opendatalab. All rights reserved.
"""`mineru-kit router` 与过渡 `mineru-router` 的统一 Typer 入口。"""

from __future__ import annotations

from typing import cast

import typer

from ...types import SERVER_STARTUP_TIERS, ServerStartupTier
from ...utils.i18n import t
from ...utils.logger import configure_global_log_level
from ...utils.server import run_server
from ...utils.stdio import configure_standard_streams
from ...utils.update_check import cli_update_check
from ...parser.execution_limits import DEFAULT_TASK_TIMEOUT_SECONDS, MODEL_IDLE_TIMEOUT_ENV
from ..commands._base import RuntimeCommand
from ..errors import exit_with_message
from .app import create_app
from .workers import RouterSettings


def router_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help=t("Server host")),
    port: int = typer.Option(8002, "--port", help=t("Server port")),
    reload: bool = typer.Option(False, "--reload", help=t("Enable auto-reload")),
    upstream_url: list[str] | None = typer.Option(
        None,
        "--upstream-url",
        help=t("Existing MinerU V1 API base URL; repeat to add upstreams"),
    ),
    local_gpus: str = typer.Option("auto", "--local-gpus", help=t("Local workers: auto, inherit, none, or GPU CSV")),
    worker_host: str = typer.Option("127.0.0.1", "--worker-host", help=t("Host for managed api-server workers")),
    worker_tier: str = typer.Option(
        "auto", "--worker-tier", help=t("Managed worker tier ceiling: auto, flash, basic, standard, advanced")
    ),
    worker_concurrency: int = typer.Option(1, "--worker-concurrency", help=t("Concurrency per managed worker")),
    task_timeout: int = typer.Option(
        DEFAULT_TASK_TIMEOUT_SECONDS, "--task-timeout", min=1, help=t("Maximum execution seconds per file")
    ),
    retention_seconds: int | None = typer.Option(
        None,
        "--retention-seconds",
        min=0,
        envvar="MINERU_API_RETENTION_SECONDS",
        help=t("Terminal retention seconds (default 86400; 0 disables collection)"),
    ),
    model_idle_timeout: int | None = typer.Option(
        None,
        "--model-idle-timeout",
        min=0,
        envvar=MODEL_IDLE_TIMEOUT_ENV,
        help=t("Idle seconds before unloading cached models (default 0; 0 disables unloading)"),
    ),
    preload_models: bool = typer.Option(False, "--preload-models", help=t("Preload models in managed workers")),
    admin_api_key: str | None = typer.Option(
        None,
        "--admin-api-key",
        envvar="MINERU_ROUTER_ADMIN_API_KEY",
        help=t("Bearer key enabling Router upstream management APIs"),
    ),
) -> None:
    """启动只暴露 MinerU V1 API 的独立 Router 服务。"""
    if worker_tier not in SERVER_STARTUP_TIERS:
        exit_with_message(
            "invalid_request",
            t(
                "Unsupported worker tier '{tier}'. Supported tiers: {tiers}",
                tier=worker_tier,
                tiers=", ".join(SERVER_STARTUP_TIERS),
            ),
            "worker_tier",
        )
    try:
        settings = RouterSettings(
            upstream_urls=tuple(upstream_url or ()),
            local_gpus=local_gpus,
            worker_host=worker_host,
            worker_tier=cast(ServerStartupTier, worker_tier),
            worker_concurrency=worker_concurrency,
            preload_models=preload_models,
            retention_seconds=retention_seconds,
            model_idle_timeout_seconds=model_idle_timeout,
            admin_api_key=admin_api_key,
            task_timeout_seconds=task_timeout,
        )
    except ValueError as exc:
        exit_with_message("invalid_request", str(exc))
    settings.apply_to_env()
    if reload:
        run_server(
            "mineru.kit.router.app:create_app_from_env",
            host=host,
            port=port,
            reload=True,
            factory=True,
        )
        return
    run_server(create_app(settings), host=host, port=port, reload=False)


def main() -> None:
    """配置标准流后运行过渡 `mineru-router` 单命令入口。"""
    configure_standard_streams()
    configure_global_log_level()
    app = typer.Typer(add_completion=False)
    app.command(cls=RuntimeCommand, help=t("Start a standalone Router service exposing only the MinerU V1 API."))(router_cmd)
    with cli_update_check():
        app()


__all__ = ["main", "router_cmd"]
