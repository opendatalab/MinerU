# Copyright (c) Opendatalab. All rights reserved.
"""LLM 辅助后处理共享的 OpenAI-compatible 请求客户端。"""

from __future__ import annotations

import asyncio
import inspect
import re
import uuid
from collections.abc import Callable
from typing import Any, TypeVar

import json_repair
from loguru import logger
from openai import AsyncOpenAI

from ...config import LLMAidedConfig

ValidatedResult = TypeVar("ValidatedResult")

_MAX_LLM_RETRIES = 3
_SAFE_ERROR_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def _http_status_code(exc: Exception) -> int | None:
    """只接受整数 HTTP 状态码，排除布尔值和字符串。"""
    status_code = getattr(exc, "status_code", None)
    return status_code if type(status_code) is int else None


def _is_non_retryable_http_status(status_code: int | None) -> bool:
    """除超时、冲突和限流外，重复提交相同请求无法修复客户端错误。"""
    return status_code is not None and 400 <= status_code < 500 and status_code not in {408, 409, 429}


def _format_request_error(exc: Exception, *, send_temperature: bool, api_key: str = "") -> str:
    """只记录状态码和安全标识符，服务端消息仅用于判断是否提示关闭温度参数。"""
    name = type(exc).__name__
    status_code = _http_status_code(exc)
    if status_code is None:
        return name

    body = getattr(exc, "body", None)
    error = body if isinstance(body, dict) else {}
    if isinstance(error.get("error"), dict):
        error = error["error"]

    def field(key: str) -> str | None:
        """优先读取结构化错误中的字符串字段，否则回退到 SDK 同名属性。"""
        value = error.get(key)
        if not isinstance(value, str):
            value = getattr(exc, key, None)
        return value if isinstance(value, str) else None

    code = field("code")
    raw_param = field("param")
    details = [f"status={status_code}"]
    for key, value in (("code", code), ("type", field("type")), ("param", raw_param)):
        if value is None or value == api_key or not _SAFE_ERROR_TOKEN_RE.fullmatch(value):
            continue
        if key == "type" and value in {code, name}:
            continue
        details.append(f"{key}={value}")
    summary = f"{name} ({', '.join(details)})"
    if status_code == 400 and send_temperature:
        param = (raw_param or "").strip()
        if param:
            temperature_rejected = param.lower() == "temperature"
        else:
            raw_message = error.get("message")
            temperature_rejected = isinstance(raw_message, str) and "temperature" in raw_message.lower()
        if temperature_rejected:
            summary += "; hint: set llm_aided.send_temperature=false (or MINERU_LLM_AIDED_SEND_TEMPERATURE=false)"
    return summary


class LLMAidedClient:
    """复用单个异步 OpenAI-compatible 客户端并提供带校验的 JSON 请求。"""

    def __init__(
        self,
        config: LLMAidedConfig,
        client: Any | None = None,
        *,
        request_timeout: float | None = None,
        transport_retries: int | None = None,
    ) -> None:
        """保存强类型配置，并按需创建带共享并发限制的异步客户端。"""
        self._config = config
        client_options: dict[str, Any] = {}
        if request_timeout is not None:
            client_options["timeout"] = request_timeout
        if transport_retries is not None:
            client_options["max_retries"] = transport_retries
        self._client = client or AsyncOpenAI(api_key=config.api_key, base_url=config.base_url, **client_options)
        self._owns_client = client is None
        self._semaphore = asyncio.Semaphore(config.max_concurrency)

    async def request_validated_json(
        self,
        *,
        operation: str,
        prompt: str,
        validator: Callable[[Any], ValidatedResult | None],
        temperature: float,
    ) -> ValidatedResult | None:
        """异步请求 JSON，并在每次重试中执行调用方提供的结构校验。"""
        request_params: dict[str, Any] = {
            "model": self._config.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self._config.send_temperature:
            request_params["temperature"] = temperature
        if self._config.enable_thinking is not None:
            request_params["extra_body"] = {"enable_thinking": self._config.enable_thinking}

        # 同一候选的重试复用请求标识，便于关联并发执行的完整请求和原始返回。
        request_id = uuid.uuid4().hex
        for attempt in range(1, _MAX_LLM_RETRIES + 1):
            try:
                async with self._semaphore:
                    logger.debug(
                        "LLM {} request id={} attempt={}/{} params={}",
                        operation,
                        request_id,
                        attempt,
                        _MAX_LLM_RETRIES,
                        request_params,
                    )
                    completion = await self._client.chat.completions.create(**request_params)
                logger.debug(
                    "LLM {} response id={} attempt={}/{} completion={}",
                    operation,
                    request_id,
                    attempt,
                    _MAX_LLM_RETRIES,
                    completion,
                )
                content = self._extract_message_content(completion)
                parsed = json_repair.loads(content)
                validated = validator(parsed)
                if validated is not None:
                    return validated
                logger.warning(
                    "LLM {} response validation failed on attempt {}/{}",
                    operation,
                    attempt,
                    _MAX_LLM_RETRIES,
                )
            except Exception as exc:
                status_code = _http_status_code(exc)
                error_summary = _format_request_error(
                    exc, send_temperature=self._config.send_temperature, api_key=self._config.api_key
                )
                if _is_non_retryable_http_status(status_code):
                    logger.error(
                        "LLM {} request failed with non-retryable status on attempt {}/{}: {}; skipping retries",
                        operation,
                        attempt,
                        _MAX_LLM_RETRIES,
                        error_summary,
                    )
                    return None
                logger.warning(
                    "LLM {} request failed on attempt {}/{}: {}",
                    operation,
                    attempt,
                    _MAX_LLM_RETRIES,
                    error_summary,
                )

        logger.error("LLM {} failed after {} attempts", operation, _MAX_LLM_RETRIES)
        return None

    async def close(self) -> None:
        """仅关闭由当前包装器自行创建的底层异步客户端。"""
        if not self._owns_client:
            return
        close = getattr(self._client, "close", None)
        if not callable(close):
            return
        result = close()
        if inspect.isawaitable(result):
            await result

    @staticmethod
    def _extract_message_content(completion: Any) -> str:
        """从非流式 Chat Completions 响应中提取最终文本并移除思考前缀。"""
        choices = getattr(completion, "choices", None)
        if not choices:
            raise ValueError("LLM response does not contain choices")
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("LLM response content is empty")
        content = content.strip()
        if "</think>" in content:
            content = content.rsplit("</think>", 1)[1].strip()
        if not content:
            raise ValueError("LLM response content is empty after removing thinking output")
        return content


__all__ = ["LLMAidedClient"]
