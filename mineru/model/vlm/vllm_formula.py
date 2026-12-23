# Copyright (c) Opendatalab. All rights reserved.
"""只在本地 vLLM 引擎加载后导入，按公式请求提前结束持续复读。"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import aclosing
from copy import copy
from typing import TYPE_CHECKING, Any

from loguru import logger
from mineru_vl_utils.mineru_client import DEFAULT_PROMPTS
from vllm.v1.engine.async_llm import AsyncLLM

from .formula import recover_repeated_array

if TYPE_CHECKING:
    from vllm import SamplingParams
    from vllm.outputs import RequestOutput


class FormulaAwareAsyncLLM(AsyncLLM):
    """对外保持原来的单次最终输出，只在公式请求内部消费增量。"""

    def generate(
        self, prompt: Any, sampling_params: SamplingParams, request_id: str, **kwargs: Any
    ) -> AsyncGenerator[RequestOutput, None]:
        """按客户端的公式提示分流，保留布局、文字、表格及其他采样模式。"""
        from vllm.sampling_params import RequestOutputKind

        text = prompt.get("prompt") if isinstance(prompt, dict) else None
        if (
            not isinstance(text, str)
            or DEFAULT_PROMPTS["equation"] not in text
            or sampling_params.output_kind != RequestOutputKind.FINAL_ONLY
            or sampling_params.n != 1
            or sampling_params.logprobs is not None
            or sampling_params.prompt_logprobs is not None
        ):
            return super().generate(prompt, sampling_params, request_id, **kwargs)
        params = copy(sampling_params)
        params.output_kind = RequestOutputKind.DELTA
        return _final_formula(super().generate(prompt, params, request_id, **kwargs))


async def _final_formula(stream: AsyncGenerator[RequestOutput, None]) -> AsyncGenerator[RequestOutput, None]:
    """按请求合并增量，提前退出时先关闭生成器，让 AsyncLLM 中止对应请求再归还并发额度。"""
    result = None
    next_check = 512
    async with aclosing(stream):
        async for delta in stream:
            if result is None:
                result = delta
            else:
                result.add(delta, aggregate=True)
            if result.finished or not result.outputs:
                continue
            choice = result.outputs[0]
            if len(choice.token_ids) < next_check:
                continue
            next_check = len(choice.token_ids) + 128
            if recover_repeated_array(choice.text) is not None:
                # 保留生成的原始文本与 token 对应关系，统一在公式块回填前恢复结构。
                result.finished = True
                choice.finish_reason = "stop"
                choice.stop_reason = "formula_repetition"
                logger.debug("Stopped repeating VLM formula request={} tokens={}", result.request_id, len(choice.token_ids))
                break
    if result is not None:
        yield result
