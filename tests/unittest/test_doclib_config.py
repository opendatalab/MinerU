from __future__ import annotations

from pathlib import Path

import pytest

from mineru.config import (
    Config,
    LLMAidedConfig,
    LoadedConfig,
    LogConfig,
    PatchedConfig,
    _collect_env_overrides,
    _interpolate_env,
    _load_config,
    _load_effective_config,
    get_config,
    update_config_file,
)
from mineru.doclib.config_defaults import CONFIG_DEFAULTS


def test_interpolate_env_supports_required_and_default_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINERU_TEST_ROOT", "/tmp/mineru-test")

    data = _interpolate_env(
        {
            "doclib": {
                "data_dir": "${MINERU_TEST_ROOT}/data",
                "log": {"app_path": "${MISSING_LOG:-'/tmp/default.log'}"},
            },
            "paths": ["${MINERU_TEST_ROOT}/a", "${MISSING_PATH:-/tmp/b}"],
        }
    )

    assert data == {
        "doclib": {
            "data_dir": "/tmp/mineru-test/data",
            "log": {"app_path": "/tmp/default.log"},
        },
        "paths": ["/tmp/mineru-test/a", "/tmp/b"],
    }


def test_interpolate_env_rejects_missing_required_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINERU_TEST_MISSING", raising=False)

    with pytest.raises(ValueError, match="MINERU_TEST_MISSING"):
        _interpolate_env("${MINERU_TEST_MISSING}")


@pytest.mark.parametrize(
    ("template", "env_value", "expected"),
    [
        ("${MINERU_TEST_VAR}", "", ""),
        ("${MINERU_TEST_VAR}", "custom", "custom"),
        ("${MINERU_TEST_VAR:-fallback}", None, "fallback"),
        ("${MINERU_TEST_VAR:-fallback}", "", "fallback"),
        ("${MINERU_TEST_VAR:-fallback}", " ", " "),
        ("${MINERU_TEST_VAR:-fallback}", "custom", "custom"),
        ("${MINERU_TEST_VAR:-'quoted-fallback'}", "", "quoted-fallback"),
        ("${MINERU_TEST_VAR-fallback}", None, "fallback"),
        ("${MINERU_TEST_VAR-fallback}", "", ""),
        ("${MINERU_TEST_VAR-fallback}", " ", " "),
        ("${MINERU_TEST_VAR-fallback}", "custom", "custom"),
        ("${MINERU_TEST_VAR-'quoted-fallback'}", None, "quoted-fallback"),
        ("${MINERU_TEST_VAR-'quoted-fallback'}", "", ""),
        ("${MINERU_TEST_VAR:-}", None, ""),
        ("${MINERU_TEST_VAR:-}", "", ""),
        ("${MINERU_TEST_VAR-}", None, ""),
        ("${MINERU_TEST_VAR-}", "", ""),
        ("${MINERU_TEST_VAR:--20000}", None, "-20000"),
        ("${MINERU_TEST_VAR:--20000}", "", "-20000"),
        ("${MINERU_TEST_VAR--20000}", None, "-20000"),
        ("${MINERU_TEST_VAR--20000}", "", ""),
    ],
)
def test_interpolate_env_distinguishes_colon_dash_and_dash_defaults(
    monkeypatch: pytest.MonkeyPatch,
    template: str,
    env_value: str | None,
    expected: str,
) -> None:
    """验证 :- 在未设置或空串时回退默认值，而 - 仅在未设置时回退、空串保留覆盖。"""
    if env_value is None:
        monkeypatch.delenv("MINERU_TEST_VAR", raising=False)
    else:
        monkeypatch.setenv("MINERU_TEST_VAR", env_value)

    assert _interpolate_env(template) == expected


def test_interpolate_env_handles_nested_colon_dash_and_dash_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证嵌套插值同时组合 :- 与 - 时逐层保持各自语义。"""
    monkeypatch.setenv("MINERU_TEST_OUTER", "")
    monkeypatch.setenv("MINERU_TEST_INNER", "")
    assert _interpolate_env("${MINERU_TEST_OUTER:-${MINERU_TEST_INNER-fallback}}") == ""
    assert _interpolate_env("${MINERU_TEST_OUTER-${MINERU_TEST_INNER:-fallback}}") == ""

    monkeypatch.delenv("MINERU_TEST_INNER", raising=False)
    assert _interpolate_env("${MINERU_TEST_OUTER:-${MINERU_TEST_INNER-fallback}}") == "fallback"

    monkeypatch.delenv("MINERU_TEST_OUTER", raising=False)
    monkeypatch.setenv("MINERU_TEST_INNER", "")
    assert _interpolate_env("${MINERU_TEST_OUTER-${MINERU_TEST_INNER:-fallback}}") == "fallback"


def test_load_effective_config_interpolation_empty_env_defaults_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证 YAML 中 :- 在空环境变量下回退默认值，- 允许空环境变量清空默认值。"""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        """
doclib:
  endpoint_path: ${MINERU_TEST_ENDPOINT_PATH:-fallback.endpoint}
model:
  vlm:
    server_url: ${MINERU_TEST_VLM_URL-http://127.0.0.1:30000/v1}
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("MINERU_DOCLIB_ENDPOINT_PATH", raising=False)
    monkeypatch.delenv("MINERU_MODEL_VLM_SERVER_URL", raising=False)
    monkeypatch.setenv("MINERU_HOME", str(tmp_path))
    monkeypatch.setenv("MINERU_CONFIG", str(config_file))
    monkeypatch.setenv("MINERU_TEST_ENDPOINT_PATH", "")
    monkeypatch.setenv("MINERU_TEST_VLM_URL", "")

    loaded = _load_effective_config()
    assert loaded.config.doclib.endpoint_path == "fallback.endpoint"
    assert loaded.config.model.vlm.server_url == ""

    monkeypatch.delenv("MINERU_TEST_VLM_URL", raising=False)
    loaded_default = _load_effective_config()
    assert loaded_default.config.doclib.endpoint_path == "fallback.endpoint"
    assert loaded_default.config.model.vlm.server_url == "http://127.0.0.1:30000/"


def test_load_config_reads_yaml_and_interpolates_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINERU_TEST_DATA", str(tmp_path / "data"))
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        """
doclib:
  data_dir: ${MINERU_TEST_DATA}
  tcp:
    enabled: true
    port: 18080
  sqlite:
    path: ${MINERU_TEST_DATA}/doclib.db
""",
        encoding="utf-8",
    )

    data = _load_config(str(config_file))

    assert data["doclib"]["data_dir"] == str(tmp_path / "data")
    assert data["doclib"]["tcp"]["enabled"] is True
    assert data["doclib"]["tcp"]["port"] == 18080
    assert Path(data["doclib"]["sqlite"]["path"]) == tmp_path / "data" / "doclib.db"


def test_collect_env_overrides_uses_greedy_field_path_matching(monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = "TEST_MINERU_"
    monkeypatch.setenv("TEST_MINERU_DOCLIB_TCP_ENABLED", "true")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_TCP_PORT", "15990")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_COMPACTION_INTERVAL_SEC", "5")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_SCAN_INTERVAL_SEC", "7")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_DEVICE_CHECK_INTERVAL_SEC", "11")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_INGEST_LOCK_TIMEOUT_SEC", "13")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_PARSE_LOCK_TIMEOUT_SEC", "17")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_SCAN_LOCK_TIMEOUT_SEC", "19")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_PARSE_SERVER_HEALTH_CHECK_INTERVAL_SEC", "23")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_PARSE_SERVER_PROBE_TIMEOUT_SEC", "29")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_PARSE_SERVER_STARTUP_GRACE_SEC", "31")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_PARSE_SERVER_STARTUP_TIMEOUT_SEC", "601")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_PARSE_SERVER_STOP_TIMEOUT_SEC", "37")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_SQLITE_BUSY_TIMEOUT_MS", "1000")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_SQLITE_LOCK_RETRY_ATTEMPTS", "4")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_SQLITE_LOCK_RETRY_BASE_DELAY_MS", "25")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_SQLITE_MMAP_SIZE", "0")
    monkeypatch.setenv("TEST_MINERU_UNKNOWN_FIELD", "ignored")
    monkeypatch.setenv("TEST_MINERU_CONFIG", "/tmp/ignored.yaml")

    overrides, paths = _collect_env_overrides(prefix=prefix)
    cfg = Config(**overrides)

    assert ("config",) not in paths
    assert cfg.doclib.tcp.enabled is True
    assert cfg.doclib.tcp.port == 15990
    assert cfg.doclib.compaction_interval_sec == 5
    assert cfg.doclib.scan_interval_sec == 7
    assert cfg.doclib.device_check_interval_sec == 11
    assert cfg.doclib.ingest_lock_timeout_sec == 13
    assert cfg.doclib.parse_lock_timeout_sec == 17
    assert cfg.doclib.scan_lock_timeout_sec == 19
    assert cfg.doclib.parse_server_health_check_interval_sec == 23
    assert cfg.doclib.parse_server_probe_timeout_sec == 29
    assert cfg.doclib.parse_server_startup_grace_sec == 31
    assert cfg.doclib.parse_server_startup_timeout_sec == 601
    assert cfg.doclib.parse_server_stop_timeout_sec == 37
    assert cfg.doclib.sqlite.busy_timeout_ms == 1000
    assert cfg.doclib.sqlite.lock_retry_attempts == 4
    assert cfg.doclib.sqlite.lock_retry_base_delay_ms == 25
    assert cfg.doclib.sqlite.mmap_size == 0


def test_read_config_uses_default_config_under_mineru_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mineru_home = tmp_path / "mineru-home"
    mineru_home.mkdir()
    monkeypatch.setenv("MINERU_HOME", str(mineru_home))
    monkeypatch.delenv("MINERU_CONFIG", raising=False)
    (mineru_home / "config.yaml").write_text(
        """
doclib:
  data_dir: /tmp/ignored-data-dir
  tcp:
    port: 18080
""",
        encoding="utf-8",
    )

    loaded = _load_effective_config()

    assert loaded.config_file == str(mineru_home / "config.yaml")
    assert loaded.config_file_exists is True
    assert loaded.config.doclib.tcp.port == 18080
    assert loaded.config.doclib.data_dir == "/tmp/ignored-data-dir"


def test_default_config_path_exists_even_when_file_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mineru_home = tmp_path / "mineru-home"
    mineru_home.mkdir()
    monkeypatch.setenv("MINERU_HOME", str(mineru_home))
    monkeypatch.delenv("MINERU_CONFIG", raising=False)

    loaded = _load_effective_config()

    assert loaded.config_file == str(mineru_home / "config.yaml")
    assert loaded.config_file_exists is False
    assert loaded.config == Config()


def test_default_parse_server_health_check_interval_is_30_seconds() -> None:
    assert Config().doclib.parse_server_health_check_interval_sec == 30


def test_collect_env_overrides_can_override_doclib_data_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = "TEST_MINERU_"
    monkeypatch.setenv("MINERU_HOME", "/tmp/mineru-home")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_DATA_DIR", "/tmp/ignored-data-dir")

    overrides, _paths = _collect_env_overrides(prefix=prefix)
    cfg = Config(**overrides)

    assert cfg.doclib.data_dir == "/tmp/ignored-data-dir"


def test_llm_aided_config_defaults_to_disabled() -> None:
    """验证 LLM 辅助功能缺省关闭且不会要求 API 凭据。"""
    llm_config = Config().llm_aided

    assert llm_config.api_key == ""
    assert llm_config.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert llm_config.model == "qwen3.8-flash"
    assert llm_config.enable_thinking is None
    assert llm_config.send_temperature is True
    assert llm_config.max_concurrency == 16
    assert llm_config.allow_partial_title_leveling is False
    assert llm_config.features.title_leveling is False
    assert llm_config.features.cross_page_table_cell_merge is False


def test_llm_aided_config_reads_yaml_shape(tmp_path: Path) -> None:
    """验证 config.yaml 的共享连接参数和独立功能开关进入强类型配置。"""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        """
llm_aided:
  api_key: secret
  base_url: https://example.test/v1
  model: test-model
  enable_thinking: false
  send_temperature: false
  max_concurrency: 24
  allow_partial_title_leveling: true
  features:
    title_leveling: true
    cross_page_table_cell_merge: true
""".strip(),
        encoding="utf-8",
    )

    cfg = Config(**_load_config(str(config_file)))

    assert cfg.llm_aided.api_key == "secret"
    assert cfg.llm_aided.base_url == "https://example.test/v1"
    assert cfg.llm_aided.model == "test-model"
    assert cfg.llm_aided.enable_thinking is False
    assert cfg.llm_aided.send_temperature is False
    assert cfg.llm_aided.max_concurrency == 24
    assert cfg.llm_aided.allow_partial_title_leveling is True
    assert cfg.llm_aided.features.title_leveling is True
    assert cfg.llm_aided.features.cross_page_table_cell_merge is True


def test_llm_aided_config_supports_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 LLM 连接参数和深层功能开关均可由环境变量覆盖。"""
    prefix = "TEST_MINERU_"
    monkeypatch.setenv(f"{prefix}LLM_AIDED_API_KEY", "env-secret")
    monkeypatch.setenv(f"{prefix}LLM_AIDED_MODEL", "env-model")
    monkeypatch.setenv(f"{prefix}LLM_AIDED_ENABLE_THINKING", "false")
    monkeypatch.setenv(f"{prefix}LLM_AIDED_MAX_CONCURRENCY", "32")
    monkeypatch.setenv(f"{prefix}LLM_AIDED_ALLOW_PARTIAL_TITLE_LEVELING", "true")
    monkeypatch.setenv(f"{prefix}LLM_AIDED_FEATURES_TITLE_LEVELING", "true")
    monkeypatch.setenv(f"{prefix}LLM_AIDED_FEATURES_CROSS_PAGE_TABLE_CELL_MERGE", "true")

    overrides, _paths = _collect_env_overrides(prefix=prefix)
    cfg = Config(**overrides)

    assert cfg.llm_aided.api_key == "env-secret"
    assert cfg.llm_aided.model == "env-model"
    assert cfg.llm_aided.enable_thinking is False
    assert cfg.llm_aided.max_concurrency == 32
    assert cfg.llm_aided.allow_partial_title_leveling is True
    assert cfg.llm_aided.features.title_leveling is True
    assert cfg.llm_aided.features.cross_page_table_cell_merge is True


@pytest.mark.parametrize(("value", "expected"), [("0", False), ("false", False), ("1", True), ("true", True)])
def test_llm_aided_send_temperature_env_overrides_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str, expected: bool
) -> None:
    """验证环境变量的数字和布尔写法均能覆盖 YAML 中相反的温度开关。"""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(f"llm_aided:\n  send_temperature: {str(not expected).lower()}\n", encoding="utf-8")
    monkeypatch.setenv("MINERU_CONFIG", str(config_file))
    monkeypatch.setenv("MINERU_LLM_AIDED_SEND_TEMPERATURE", value)

    loaded = _load_effective_config()

    assert loaded.config.llm_aided.send_temperature is expected
    assert loaded.sources[("llm_aided", "send_temperature")] == "env"


@pytest.mark.parametrize("feature", ["title_leveling", "cross_page_table_cell_merge"])
def test_llm_aided_config_requires_credentials_for_enabled_feature(feature: str) -> None:
    """验证任一 LLM 功能启用时空 API key 会在配置边界报错。"""
    with pytest.raises(ValueError, match="llm_aided.api_key"):
        LLMAidedConfig(features={feature: True})


@pytest.mark.parametrize("value", [0, -1, 1.5, "invalid", True])
def test_llm_aided_config_rejects_invalid_max_concurrency(value: object) -> None:
    """验证并发数无论功能是否启用都必须是正整数。"""
    with pytest.raises(ValueError):
        LLMAidedConfig(max_concurrency=value)  # type: ignore[arg-type]


@pytest.mark.parametrize("field_name", ["api_key", "base_url", "model"])
def test_llm_aided_config_rejects_each_empty_connection_field(field_name: str) -> None:
    """验证启用功能时共享连接参数中的任一空值都会被拒绝。"""
    values = {
        "api_key": "secret",
        "base_url": "https://example.test/v1",
        "model": "test-model",
    }
    values[field_name] = " "

    with pytest.raises(ValueError, match=f"llm_aided.{field_name}"):
        LLMAidedConfig(
            **values,
            features={"title_leveling": True},
        )


def test_legacy_llm_aided_root_key_is_ignored() -> None:
    """验证旧 llm-aided-config 不会再启用新的 YAML LLM 功能。"""
    cfg = Config.model_validate(
        {
            "llm-aided-config": {
                "title_aided": {
                    "api_key": "legacy",
                    "enable": True,
                }
            }
        }
    )

    assert cfg.llm_aided.features.title_leveling is False


def test_default_global_and_doclib_log_levels() -> None:
    """验证全局日志默认 info，且 Doclib 默认不设置局部覆盖。"""
    cfg = Config()

    assert cfg.log.level == "info"
    assert cfg.doclib.log.level is None


def test_global_log_level_reads_yaml_and_tracks_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 YAML 可配置全局日志级别并正确记录配置来源。"""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        """
log:
  level: " DEBUG "
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("MINERU_CONFIG", str(config_file))

    loaded = _load_effective_config()

    assert loaded.config.log.level == "debug"
    assert loaded.sources[("log", "level")] == "file"


def test_global_log_level_env_overrides_yaml_and_normalizes_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证环境变量覆盖 YAML，并归一化大小写与空白。"""
    config_file = tmp_path / "config.yaml"
    config_file.write_text("log:\n  level: debug\n", encoding="utf-8")
    monkeypatch.setenv("MINERU_CONFIG", str(config_file))
    monkeypatch.setenv("MINERU_LOG_LEVEL", " WARNING ")

    loaded = _load_effective_config()

    assert loaded.config.log.level == "warning"
    assert loaded.sources[("log", "level")] == "env"


@pytest.mark.parametrize("level", ["", "silent", "success"])
def test_global_log_level_rejects_invalid_values(level: str) -> None:
    """验证非法全局日志级别在配置模型边界被拒绝。"""
    with pytest.raises(ValueError):
        Config(log={"level": level})


def test_default_doclib_data_dir_uses_doclib_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    """清除路径覆盖后验证用户主目录下的默认数据路径。"""
    monkeypatch.delenv("MINERU_HOME", raising=False)
    cfg = Config()

    assert Path(cfg.doclib.data_dir) == Path.home() / ".mineru" / "doclib"


def test_default_model_config_uses_mineru_model_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    """清除路径覆盖后验证用户主目录下的默认模型路径。"""
    monkeypatch.delenv("MINERU_HOME", raising=False)
    cfg = Config()

    assert Path(cfg.model.base_dir) == Path.home() / ".mineru" / "models"
    assert cfg.model.source == "auto"


def test_load_effective_config_tracks_file_and_env_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        """
model:
  base_dir: /tmp/file-models
  source: huggingface
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("MINERU_CONFIG", str(config_file))
    monkeypatch.setenv("MINERU_MODEL_SOURCE", "modelscope")

    loaded = _load_effective_config()

    assert loaded.config.model.base_dir == "/tmp/file-models"
    assert loaded.config.model.source == "modelscope"
    assert loaded.sources[("model", "base_dir")] == "file"
    assert loaded.sources[("model", "source")] == "env"


def test_update_config_file_deep_merges_with_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        """
doclib:
  tcp:
    port: 18080
model:
  base_dir: /tmp/models
  source: auto
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "mineru.config._loaded_config",
        LoadedConfig(config=Config(), sources={}, config_file=str(config_file), config_file_exists=True),
    )

    update_config_file({"model": {"source": "huggingface"}})

    data = _load_config(str(config_file))
    assert data["doclib"]["tcp"]["port"] == 18080
    assert data["model"] == {"base_dir": "/tmp/models", "source": "huggingface"}
    assert not list(tmp_path.glob(".config.*.tmp"))


def test_default_transport_prefers_uds_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mineru.config._uds_available", lambda: True)

    cfg = Config()

    assert cfg.doclib.uds.enabled == "auto"
    assert cfg.doclib.tcp.enabled == "auto"
    assert cfg.doclib.resolved_uds_enabled is True
    assert cfg.doclib.resolved_tcp_enabled is False


def test_default_transport_falls_back_to_tcp_when_uds_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mineru.config._uds_available", lambda: False)

    cfg = Config()

    assert cfg.doclib.uds.enabled == "auto"
    assert cfg.doclib.tcp.enabled == "auto"
    assert cfg.doclib.resolved_uds_enabled is False
    assert cfg.doclib.resolved_tcp_enabled is True


def test_transport_enabled_accepts_auto_and_explicit_bool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mineru.config._uds_available", lambda: True)

    auto_cfg = Config(doclib={"uds": {"enabled": "auto"}, "tcp": {"enabled": "auto"}})
    explicit_cfg = Config(doclib={"uds": {"enabled": False}, "tcp": {"enabled": True}})

    assert auto_cfg.doclib.uds.enabled == "auto"
    assert auto_cfg.doclib.tcp.enabled == "auto"
    assert auto_cfg.doclib.resolved_uds_enabled is True
    assert auto_cfg.doclib.resolved_tcp_enabled is False
    assert explicit_cfg.doclib.uds.enabled is False
    assert explicit_cfg.doclib.tcp.enabled is True
    assert explicit_cfg.doclib.resolved_uds_enabled is False
    assert explicit_cfg.doclib.resolved_tcp_enabled is True


def test_transport_enabled_accepts_auto_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = "TEST_MINERU_"
    monkeypatch.setattr("mineru.config._uds_available", lambda: True)
    monkeypatch.setenv("TEST_MINERU_DOCLIB_UDS_ENABLED", "auto")
    monkeypatch.setenv("TEST_MINERU_DOCLIB_TCP_ENABLED", "auto")

    overrides, _paths = _collect_env_overrides(prefix=prefix)
    cfg = Config(**overrides)

    assert cfg.doclib.uds.enabled == "auto"
    assert cfg.doclib.tcp.enabled == "auto"
    assert cfg.doclib.resolved_uds_enabled is True
    assert cfg.doclib.resolved_tcp_enabled is False


def test_patched_config_returns_validated_deep_patch() -> None:
    """验证局部覆盖经过类型校验，且不会修改默认配置中的嵌套对象。"""
    default = get_config()
    original = default.model_dump()
    cfg = PatchedConfig(doclib={"tcp": {"port": "16000"}, "sqlite": {"cache_size": "-1"}})

    assert cfg.doclib.tcp.port == 16000
    assert cfg.doclib.sqlite.cache_size == -1
    assert cfg.doclib is not default.doclib
    assert default.model_dump() == original


def test_tcp_config_exposes_port_probe_count() -> None:
    cfg = Config(doclib={"tcp": {"port_probe_count": "5"}})

    assert Config().doclib.tcp.port_probe_count == 100
    assert cfg.doclib.tcp.port_probe_count == 5


def test_managed_parse_server_config_is_startup_config() -> None:
    cfg = Config(
        doclib={
            "managed_parse_server": {
                "host": "127.0.0.2",
                "port": "16581",
                "strict_port": "true",
                "port_probe_count": "5",
            }
        }
    )

    assert Config().doclib.managed_parse_server.host == "127.0.0.1"
    assert Config().doclib.managed_parse_server.port == 16580
    assert Config().doclib.managed_parse_server.strict_port is False
    assert Config().doclib.managed_parse_server.port_probe_count == 100
    assert cfg.doclib.managed_parse_server.host == "127.0.0.2"
    assert cfg.doclib.managed_parse_server.port == 16581
    assert cfg.doclib.managed_parse_server.strict_port is True
    assert cfg.doclib.managed_parse_server.port_probe_count == 5


def test_log_config_exposes_separate_log_paths() -> None:
    defaults = LogConfig()

    assert defaults.dir.endswith("logs")
    assert defaults.app_path is None
    assert defaults.access_path is None
    assert defaults.stdout_path is None
    assert defaults.stderr_path is None
    assert defaults.parse_server_stdout_path is None
    assert defaults.parse_server_stderr_path is None
    assert Path(defaults.resolved_app_path).as_posix().endswith("logs/doclib.log")
    assert Path(defaults.resolved_access_path).as_posix().endswith("logs/doclib.access.log")
    assert Path(defaults.resolved_stdout_path).as_posix().endswith("logs/doclib.stdout.log")
    assert Path(defaults.resolved_stderr_path).as_posix().endswith("logs/doclib.stderr.log")
    assert Path(defaults.resolved_parse_server_stdout_path).as_posix().endswith("logs/doclib.parse-server.stdout.log")
    assert Path(defaults.resolved_parse_server_stderr_path).as_posix().endswith("logs/doclib.parse-server.stderr.log")

    cfg = Config(
        doclib={
            "log": {
                "dir": "/tmp/mineru-logs",
                "app_path": "/tmp/app.log",
                "access_path": "/tmp/access.log",
                "stdout_path": "/tmp/stdout.log",
                "stderr_path": "/tmp/stderr.log",
                "parse_server_stdout_path": "/tmp/parse-server.stdout.log",
                "parse_server_stderr_path": "/tmp/parse-server.stderr.log",
            }
        }
    )

    assert cfg.doclib.log.dir == "/tmp/mineru-logs"
    assert cfg.doclib.log.app_path == "/tmp/app.log"
    assert cfg.doclib.log.access_path == "/tmp/access.log"
    assert cfg.doclib.log.stdout_path == "/tmp/stdout.log"
    assert cfg.doclib.log.stderr_path == "/tmp/stderr.log"
    assert cfg.doclib.log.parse_server_stdout_path == "/tmp/parse-server.stdout.log"
    assert cfg.doclib.log.parse_server_stderr_path == "/tmp/parse-server.stderr.log"
    assert Path(cfg.doclib.log.resolved_app_path).as_posix() == "/tmp/app.log"
    assert Path(cfg.doclib.log.resolved_access_path).as_posix() == "/tmp/access.log"
    assert Path(cfg.doclib.log.resolved_stdout_path).as_posix() == "/tmp/stdout.log"
    assert Path(cfg.doclib.log.resolved_stderr_path).as_posix() == "/tmp/stderr.log"
    assert Path(cfg.doclib.log.resolved_parse_server_stdout_path).as_posix() == "/tmp/parse-server.stdout.log"
    assert Path(cfg.doclib.log.resolved_parse_server_stderr_path).as_posix() == "/tmp/parse-server.stderr.log"


def test_log_config_dir_derives_unspecified_log_paths() -> None:
    cfg = LogConfig(dir="/tmp/mineru-logs", stderr_path="/tmp/custom-stderr.log")

    assert cfg.app_path is None
    assert cfg.access_path is None
    assert cfg.stdout_path is None
    assert cfg.stderr_path == "/tmp/custom-stderr.log"
    assert Path(cfg.resolved_app_path).as_posix() == "/tmp/mineru-logs/doclib.log"
    assert Path(cfg.resolved_access_path).as_posix() == "/tmp/mineru-logs/doclib.access.log"
    assert Path(cfg.resolved_stdout_path).as_posix() == "/tmp/mineru-logs/doclib.stdout.log"
    assert Path(cfg.resolved_stderr_path).as_posix() == "/tmp/custom-stderr.log"
    assert Path(cfg.resolved_parse_server_stdout_path).as_posix() == "/tmp/mineru-logs/doclib.parse-server.stdout.log"
    assert Path(cfg.resolved_parse_server_stderr_path).as_posix() == "/tmp/mineru-logs/doclib.parse-server.stderr.log"


def test_log_config_dir_override_derives_paths_in_deep_patches(monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = "TEST_MINERU_"
    monkeypatch.setenv("TEST_MINERU_DOCLIB_LOG_DIR", "/tmp/env-logs")

    overrides, _paths = _collect_env_overrides(prefix=prefix)
    env_cfg = Config(**overrides)
    patched_cfg = PatchedConfig(doclib={"log": {"dir": "/tmp/patched-logs"}})

    assert env_cfg.doclib.log.app_path is None
    assert env_cfg.doclib.log.access_path is None
    assert env_cfg.doclib.log.stdout_path is None
    assert env_cfg.doclib.log.stderr_path is None
    assert env_cfg.doclib.log.parse_server_stdout_path is None
    assert env_cfg.doclib.log.parse_server_stderr_path is None
    assert Path(env_cfg.doclib.log.resolved_app_path).as_posix() == "/tmp/env-logs/doclib.log"
    assert Path(env_cfg.doclib.log.resolved_access_path).as_posix() == "/tmp/env-logs/doclib.access.log"
    assert Path(env_cfg.doclib.log.resolved_stdout_path).as_posix() == "/tmp/env-logs/doclib.stdout.log"
    assert Path(env_cfg.doclib.log.resolved_stderr_path).as_posix() == "/tmp/env-logs/doclib.stderr.log"
    assert (
        Path(env_cfg.doclib.log.resolved_parse_server_stdout_path).as_posix() == "/tmp/env-logs/doclib.parse-server.stdout.log"
    )
    assert (
        Path(env_cfg.doclib.log.resolved_parse_server_stderr_path).as_posix() == "/tmp/env-logs/doclib.parse-server.stderr.log"
    )
    assert patched_cfg.doclib.log.app_path is None
    assert patched_cfg.doclib.log.access_path is None
    assert patched_cfg.doclib.log.stdout_path is None
    assert patched_cfg.doclib.log.stderr_path is None
    assert patched_cfg.doclib.log.parse_server_stdout_path is None
    assert patched_cfg.doclib.log.parse_server_stderr_path is None
    assert Path(patched_cfg.doclib.log.resolved_app_path).as_posix() == "/tmp/patched-logs/doclib.log"
    assert Path(patched_cfg.doclib.log.resolved_access_path).as_posix() == "/tmp/patched-logs/doclib.access.log"
    assert Path(patched_cfg.doclib.log.resolved_stdout_path).as_posix() == "/tmp/patched-logs/doclib.stdout.log"
    assert Path(patched_cfg.doclib.log.resolved_stderr_path).as_posix() == "/tmp/patched-logs/doclib.stderr.log"
    assert (
        Path(patched_cfg.doclib.log.resolved_parse_server_stdout_path).as_posix()
        == "/tmp/patched-logs/doclib.parse-server.stdout.log"
    )
    assert (
        Path(patched_cfg.doclib.log.resolved_parse_server_stderr_path).as_posix()
        == "/tmp/patched-logs/doclib.parse-server.stderr.log"
    )


def test_interval_and_timeout_config_is_startup_config_not_runtime_kv() -> None:
    startup_only_keys = {
        "default_tier",
        "scan_interval_sec",
        "device_check_interval_sec",
        "ingest_lock_timeout_sec",
        "parse_lock_timeout_sec",
        "scan_lock_timeout_sec",
        "compaction_interval_sec",
        "parse_server_health_check_interval_sec",
        "parse_server_probe_timeout_sec",
        "parse_server_startup_grace_sec",
        "parse_server_startup_timeout_sec",
        "parse_server_stop_timeout_sec",
    }

    assert startup_only_keys.isdisjoint(CONFIG_DEFAULTS)
