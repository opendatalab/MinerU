"""验证 Basic 行内 MFR 混合内容的语义边界及 Markdown 定界符。"""

from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace

import pytest
from docvortex.document.pdf import PDFDocument
from docvortex.options import LatexDelimiterConfig, LatexDelimitersConfig
from docvortex.render.fragments import render_inline_content
from docvortex.schema import parse_inline_spans
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

from mineru.backend.analysis.pdf.normalization import _normalize_pdf_model_list
from mineru.backend.analysis.pdf.text.content import _fill_window_block_content_and_lines, _normalize_basic_inline_formula


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        (r"$M K \lesssim M L \asymp J$ we have", r"\(M K \lesssim M L \asymp J\) we have"),
        (r"向量法证明:  $x_1$ 即 $ \frac{a}{c} = 1 $", r"向量法证明:  \(x_1\) 即 \(\frac{a}{c} = 1\)"),
        (r"$p, q > r$ as $\sqsupset_{m+1}$", r"\(p, q > r\) as \(\sqsupset_{m+1}\)"),
        (r"$x+1$", r"\(x+1\)"),
    ],
)
def test_basic_mfr_mixed_inline_content(latex: str, expected: str) -> None:
    """带正文或多段数学的单美元输出仅转换一次，不改变原始结果和框。"""
    formula = {"label": "inline_formula", "bbox": [10, 5, 90, 25], "latex": latex}
    original = deepcopy(formula)
    result = _normalize_basic_inline_formula(formula)
    assert result == {**original, "content": expected, "content_format": "text_with_inline_math"}
    assert formula == original
    assert _normalize_basic_inline_formula(result) == result


@pytest.mark.parametrize(
    "latex",
    [
        "x + y",
        "$19.99 and $29.99",
        "$5 + $10",
        "$5 $ 10",
        r"\$5 and $x^2$",
        "$x",
        "$x$ and $",
        "$$x$$",
        "$ $",
        r"\text{price $5 and $9}",
        r"$\text{see $x$}$",
        r"$\text{see $x$ and y_2}$",
        r"\(a\) and $b$",
        "before $x$ after",
        "$x$\n$y$",
    ],
)
def test_basic_mfr_keeps_ambiguous_content(latex: str) -> None:
    """金额、转义、残缺和嵌套输入不参与猜测，也不扩大到无边界冲突的内容。"""
    formula = {"latex": latex}
    assert _normalize_basic_inline_formula(formula) == {"latex": latex}


@pytest.mark.parametrize(("effort", "mode"), [("medium", "ocr"), ("medium", "txt"), ("high", "txt"), ("xhigh", "txt")])
def test_mixed_mfr_roundtrip_is_basic_only(effort: str, mode: str) -> None:
    """经过实际组行、结构化和渲染，Basic 只包数学部分，其他档位的原始片段不改写。"""
    latex = r"$\sum_{i=1}^n i$ converge?"
    formula = {"label": "inline_formula", "bbox": [10, 5, 90, 25], "latex": latex}
    blocks = [[{"type": "text", "bbox": [0, 0, 1, 1], "content": ""}]]
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(100, 30))
    canvas.showPage()
    canvas.save()
    with PDFDocument(stream.getvalue()) as pdf, Image.new("RGB", (100, 30)) as image:
        _fill_window_block_content_and_lines(
            [{"img_pil": image, "scale": 1.0}],
            [pdf[0]],
            blocks,
            [[formula]],
            [[]],
            mode,
            effort,
            {"text"},
            SimpleNamespace(),
        )
    _normalize_pdf_model_list(blocks)
    content = blocks[0][0]["content"]
    if effort != "medium":
        assert content == [{"type": "equation_inline", "content": latex}]
        return
    assert content == [
        {"type": "equation_inline", "content": r"\sum_{i=1}^n i"},
        {"type": "text", "content": " converge?"},
    ]
    spans = parse_inline_spans(content)
    assert render_inline_content(spans, LatexDelimitersConfig()) == latex
    custom = LatexDelimitersConfig(inline=LatexDelimiterConfig(left=r"\(", right=r"\)"))
    assert render_inline_content(spans, custom) == r"\(\sum_{i=1}^n i\) converge?"
