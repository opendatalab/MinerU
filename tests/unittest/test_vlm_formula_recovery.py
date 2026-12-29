"""VLM 公式恢复与本地 vLLM 请求的生命周期回归。"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncGenerator
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mineru.backend.analysis.pdf.layout import _convert_vlm_results_to_model_list
from mineru.model.vlm.formula import move_text_scripts_to_math, recover_repeated_array

_PREFIX = r"\begin{array} { r l } a & = b \\ c & = d"
_LOOP = _PREFIX + r" \\ & x" + " . " * 70 + " [ " * 70 + " C _" * 60


@pytest.mark.parametrize(
    "source,expected",
    [
        (
            r"\text {Output (\% of 2^{14} counts)} = \frac{80\%}{P_{\text{max.}} - P_{\text{min.}}}",
            r"{\text{Output (\% of }2^{14}\text{ counts)}} = \frac{80\%}{P_{\text{max.}} - P_{\text{min.}}}",
        ),
        (r"\text{2^ {14}}", r"{2^ {14}}"),
        (r"\text {P_ {\text {max}}^ {2}}", r"{\text{P}_ {\text {max}}^ {2}}"),
        (r"\text{P_{x_ {1}}}", r"{\text{P}_{x_ {1}}}"),
        (r"\text{Output (\% of 2^{14} counts)}", r"{\text{Output (\% of }2^{14}\text{ counts)}}"),
        (r"\text{area in mm^{2}}", r"{\text{area in }\text{mm}^{2}}"),
        (r"\text{of ^{14}C}", r"{\text{of }{}^{14}\text{C}}"),
        (r"\text{P_{\text{max}}^{2} + 10^{-3}}", r"{\text{P}_{\text{max}}^{2}\text{ + }10^{-3}}"),
        (r"\text{P_{x_{1}}}", r"{\text{P}_{x_{1}}}"),
        (r"\text{\%_{1}}", r"{\text{\%}_{1}}"),
        (r"x_\text{10^{2}}^{3}", r"x_{10^{2}}^{3}"),
        (r"\frac\text{2^{14}}{b}", r"\frac{2^{14}}{b}"),
        (r"a \\\text{10^{2} counts}", r"a \\{10^{2}\text{ counts}}"),
    ],
)
def test_move_text_scripts_to_math(source: str, expected: str) -> None:
    """仅移动明确的上下标，保留正体、外层参数边界和幂等性。"""
    assert move_text_scripts_to_math(source) == expected
    assert move_text_scripts_to_math(expected) == expected


@pytest.mark.parametrize(
    "source",
    [
        r"a \\text{2^{14}}",
        r"\text{r\'e^{2}}",
        r"\text{r\^^{2}}",
        r"\text{r\^{o}le}",
        r'\text{r\"e^{2}}',
        r"\text{r\~e^{2}}",
        r"\text{r\`e^{2}}",
        r"\text{r\.e^{2}}",
        r"\text{r\=e^{2}}",
        r"\text{\alpha e^{2}}",
        r"\text{a_{\unknown{x}}}",
        r"\text{$a^{2}$ and b_{1}}",
        r"\text{\(a^{2}\) and b_{1}}",
        r"\text{a_b and m^{2}}",
        r"\text{m^2 and n_{1}}",
        r"\text{a_{b{c{d}}}}",
        r"\text{m^{2}",
        r"\text{" + "a" * 50000 + "^{2}",
    ],
)
def test_ambiguous_text_scripts_are_untouched(source: str) -> None:
    """转义反斜杠、重音、嵌入数学、复杂或不完整参数不拆分。"""
    assert move_text_scripts_to_math(source) == source


def test_text_scripts_only_repaired_in_vlm_equation_strings() -> None:
    """数组截断后再修复行间公式，不改预测原文、其他块或非字符串。"""
    text = r"\text{2^{14}}"
    blocks = [{"type": kind, "content": text} for kind in ("equation", "text", "table")]
    blocks.append({"type": "equation", "content": [text]})
    blocks.append({"type": "equation", "content": _LOOP.replace("a &", text + " &")})
    result = _convert_vlm_results_to_model_list([blocks])[0]
    assert result[0]["content"] == r"{2^{14}}"
    assert result[1:4] == blocks[1:4]
    assert result[4]["content"] == _PREFIX.replace("a &", r"{2^{14}} &") + r" \end{array}"
    assert blocks[0]["content"] == text


def test_vlm_equation_recovers_only_complete_rows() -> None:
    """变化周期的复读只修复行间公式，保留原始预测、其他块和公式编号之外的字段。"""
    blocks = [{"type": kind, "content": r"\[" + _LOOP + r"\]"} for kind in ("equation", "text", "table")]
    result = _convert_vlm_results_to_model_list([blocks])[0]
    assert result[0]["content"] == _PREFIX + r" \end{array}"
    assert result[1:] == blocks[1:]
    assert blocks[0]["content"].endswith(r"\]")


@pytest.mark.parametrize(
    "text",
    [
        _LOOP + r"\end{array}\tag{S.48}",
        _LOOP + r" \\ " + "".join(str(i) for i in range(350)),
        _LOOP + "".join(rf" \\ f_{{{i}}}(x)&=x^{i} + 1" for i in range(1, 12)),
        _PREFIX + r" \\ &" + r" \qquad" * 110,
        _PREFIX + r" \\ &" + "   d" * 50 + r" \\ & ( S . 4 8 )" * 40 + " [ n ] /" * 50,
        _PREFIX + r" \\ &" + "0 & " * 170,
        _PREFIX + r" \\ &" + " . " * 60 + "".join(str(i) for i in range(350)),
        _LOOP.replace("a & = b", r"\begin{matrix}a"),
        _LOOP.replace("a & = b", "{a"),
        _LOOP.replace("c & = d", r"\left(c"),
        r"\begin{array}{l} x " + " t " * 220,
        " x " * 220,
    ],
)
def test_ambiguous_formula_is_untouched(text: str) -> None:
    """闭合、重复排版、多行矩阵、无可信行和歧义前缀都不能截断。"""
    assert recover_repeated_array(text) is None


class _Delta:
    """模拟 vLLM 的增量拼接及最后一帧的结束标记。"""

    def __init__(self, text: str, reason: str | None = None) -> None:
        """每帧提供足够的 token 以经过检查点。"""
        self.request_id = "req"
        self.finished = reason is not None
        self.outputs = [SimpleNamespace(text=text, token_ids=[1] * 512, finish_reason=reason, stop_reason=None)]

    def add(self, delta: _Delta, aggregate: bool) -> None:
        """只接受 DELTA 协议，确保普通请求最终文本也完整。"""
        assert aggregate
        self.finished = delta.finished
        self.outputs[0].text += delta.outputs[0].text
        self.outputs[0].token_ids.extend(delta.outputs[0].token_ids)
        self.outputs[0].finish_reason = delta.outputs[0].finish_reason


def test_vllm_stops_only_looping_formula_and_drains(monkeypatch: pytest.MonkeyPatch) -> None:
    """在同一引擎交错执行异常公式、正常公式和正文，验证停止范围、清理和错误传播。"""
    from mineru_vl_utils.mineru_client import DEFAULT_PROMPTS

    kinds = SimpleNamespace(FINAL_ONLY=2, DELTA=1)
    events = []
    started = asyncio.Event()

    class Engine:
        """替代 GPU 请求，关闭生成器时记录异步资源清理。"""

        async def generate(self, prompt: dict, params: Any, request_id: str, *, priority: int) -> AsyncGenerator[_Delta, None]:
            """循环请求不得继续解码，普通与失败请求保持原有协议。"""
            assert priority == 1
            if request_id == "text":
                assert params.output_kind == kinds.FINAL_ONLY
                yield _Delta(_LOOP, "stop")
                return
            assert params.output_kind == kinds.DELTA
            try:
                yield _Delta(_LOOP[:300])
                if request_id == "error":
                    raise RuntimeError("engine failed")
                if request_id == "cancel":
                    started.set()
                    await asyncio.Event().wait()
                await asyncio.sleep(0)
                if request_id == "loop":
                    yield _Delta(_LOOP[300:])
                    pytest.fail("continued decoding")
                yield _Delta(r"\end{array}", "length")
            finally:
                await asyncio.sleep(0)
                events.append(request_id)

    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", SimpleNamespace(AsyncLLM=Engine))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(RequestOutputKind=kinds))
    # 隔离可选依赖的模拟基类，避免污染其他引擎工厂测试。
    spec = spec_from_file_location(
        "mineru.model.vlm.vllm_formula", Path(__file__).parents[2] / "mineru/model/vlm/vllm_formula.py"
    )
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    engine = module.FormulaAwareAsyncLLM()
    params = SimpleNamespace(output_kind=kinds.FINAL_ONLY, n=1, logprobs=None, prompt_logprobs=None)

    async def request(name: str) -> _Delta:
        """对外始终只消费一个最终结果，返回之前需要完成请求清理。"""
        key = "[default]" if name == "text" else "equation"
        stream = engine.generate({"prompt": DEFAULT_PROMPTS[key]}, params, name, priority=1)
        result = await anext(stream)
        if name != "text":
            assert name in events
        assert result.finished
        assert await anext(stream, None) is None
        return result

    async def run() -> None:
        """并行成功和失败的请求应保持相互独立。"""
        loop, normal, text = await asyncio.gather(request("loop"), request("normal"), request("text"))
        assert loop.outputs[0].stop_reason == "formula_repetition"
        assert loop.outputs[0].text == text.outputs[0].text == _LOOP
        assert normal.outputs[0].finish_reason == "length"
        assert normal.outputs[0].text == _LOOP[:300] + r"\end{array}"
        assert params.output_kind == kinds.FINAL_ONLY
        with pytest.raises(RuntimeError, match="engine failed"):
            await request("error")
        cancelled = asyncio.create_task(request("cancel"))
        await asyncio.wait_for(started.wait(), timeout=2)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert sorted(events) == ["cancel", "error", "loop", "normal"]

    asyncio.run(run())
