from __future__ import annotations

import re
from string import ascii_letters
from types import SimpleNamespace

import numpy as np
import pytest

from mineru.model.mfr import utils as mfr_utils
from mineru.model.mfr.pp_formulanet.processors import UniMERNetDecode


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\mathring \mathrm { A }", r"\mathring{\mathrm { A }}"),
        (r"\mathring\mathrm{A}", r"\mathring{\mathrm{A}}"),
        (r"\mathring{\mathrm{A}}", r"\mathring{\mathrm{A}}"),
        (r"\mathring {\mathrm{A}}", r"\mathring {\mathrm{A}}"),
        (r"\mathring A", r"\mathring A"),
        (r"\mathrm{A}", r"\mathrm{A}"),
    ],
)
def test_fix_mathring_font_arguments_is_narrow_and_idempotent(source: str, expected: str) -> None:
    """验证 mathring 只修复未分组 mathrm 参数，并保持合法输入幂等。"""
    fixed = mfr_utils.fix_mathring_font_arguments(source)

    assert fixed == expected
    assert mfr_utils.fix_mathring_font_arguments(fixed) == expected


def test_fix_mathring_font_arguments_repairs_multiple_occurrences() -> None:
    """验证同一公式中的多个未分组 mathring 参数均会修复。"""
    source = r"\mathring \mathrm{A} + \mathring\mathrm { B }"

    assert mfr_utils.fix_mathring_font_arguments(source) == (r"\mathring{\mathrm{A}} + \mathring{\mathrm { B }}")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\left x \right y", r"\left x \right y"),
        (r"\Dot{x}+\Bar{y}", r"\dot{x}+\bar{y}"),
        (r"{x", r"{x}"),
        (r"\upalpha + \emph{x}", r"\alpha + {x}"),
        (r"\textcircled{c}  O _ { 1 } , \textcircled{c} O _ { 2 }", "⊙  O _ { 1 } , ⊙ O _ { 2 }"),
        (r"\textcircled{1} + \textcircled{c}", "① + ⊙"),
        (r"\mathrm { ^ { \mathrm { { \textell } } } N F }", r"\mathrm { ^ { \mathrm { { \ell } } } N F }"),
        (r"{ \theequation \mathit { 1 , 5 2 } }\tag{16}", r"{ {} \mathit { 1 , 5 2 } }\tag{16}"),
        (r"\textellipsis + \textellX + \theequationX", r"… + \textellX + \theequationX"),
        (r"\\textell + \\theequation", r"\\textell + \\theequation"),
        (r"\dag + \ddag + \Tilde{p} + \hdots + \pounds", r"\dagger + \ddagger + \tilde{p} + \cdots + £"),
        (r"\textbf{\textsc{test}} + \textsc{p}_{i}", r"\textbf{{test}} + {p}_{i}"),
        (r"\\\textsc { \tiny { F C } } \dag", r"\\ { \tiny { F C } } \dagger"),
    ],
)
def test_pp_formulanet_latex_repairs_preserve_current_output(source: str, expected: str) -> None:
    """验证 PP-FormulaNet 保留分隔符、命令和大括号的既有修复行为。"""
    assert mfr_utils.fix_pp_formulanet_latex(source) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            r"\begin{array}{l} f = \begin{cases} 1 & x \\ 0",
            r"\begin{array}{l} f = \begin{cases} 1 & x \\ 0 \end{cases} \end{array}",
        ),
        (
            r"\begin{array}{c} \begin{pmatrix} a \end{pmatrix} \begin{aligned} b &= c",
            r"\begin{array}{c} \begin{pmatrix} a \end{pmatrix} \begin{aligned} b &= c \end{aligned} \end{array}",
        ),
        (
            r"\begin{aligned} a &= \begin{array}{c} b",
            r"\begin{aligned} a &= \begin{array}{c} b \end{array} \end{aligned}",
        ),
        (
            r"\begin{array}{l} \begin{cases} \begin{array}{c} x \end{array}",
            r"\begin{array}{l} \begin{cases} \begin{array}{c} x \end{array} \end{cases} \end{array}",
        ),
        (
            r"x & y \end{cases} \end{array}",
            r"\begin{array}{c} \begin{cases} x & y \end{cases} \end{array}",
        ),
        (r"\begin{align*} a &= b", r"\begin{align*} a &= b \end{align*}"),
        (r"a &= b \end{align*}", r"\begin{align*} a &= b \end{align*}"),
        (r"\begin{align} a &= b", r"\begin{align} a &= b \end{align}"),
    ],
)
def test_truncated_environments_are_closed_from_the_inside_out(source: str, expected: str) -> None:
    """验证公式中途截断时按嵌套顺序补齐环境，且 align* 与 align 分别计数。"""
    assert mfr_utils.fix_pp_formulanet_latex(source) == expected
    assert mfr_utils.fix_pp_formulanet_latex(expected) == expected


@pytest.mark.parametrize(
    "source",
    [
        r"\begin{array}{l} \begin{cases} x \end{array}",
        r"\begin{aligned} x &= \begin{split} y",
    ],
)
def test_ambiguous_environment_boundaries_are_preserved(source: str) -> None:
    """已有交叉闭合或未知环境未闭合时，不跨层补写标签。"""
    assert mfr_utils.fix_pp_formulanet_latex(source) == source


def test_pp_formulanet_fix_latex_uses_shared_mathring_repair() -> None:
    """验证 PP-FormulaNet 的真实 processor 入口应用共享修复。"""
    source = r"R , { \mathring \mathrm { A } }"

    tokenizer = SimpleNamespace(decode=lambda token_ids, skip_special_tokens: source)
    processor = SimpleNamespace(tokenizer=tokenizer)
    assert UniMERNetDecode.token2str(processor, [np.array([0, 7, 2, 1])]) == [r"R , { \mathring{\mathrm { A }} }"]


def test_latex_rm_whitespace_name_is_removed() -> None:
    """验证旧职责不符名称不再作为兼容入口保留。"""
    assert not hasattr(mfr_utils, "latex_rm_whitespace")


def test_token2str_preserves_limit_arrow_inside_fraction() -> None:
    """验证真实解码入口保留分式极限下标中的箭头和外层定界符。"""
    source = r"\frac { \left( \lim _ { n \rightarrow \infty } a _ { n } \right) } { 2 }"
    tokenizer = SimpleNamespace(decode=lambda token_ids, skip_special_tokens: source)
    processor = SimpleNamespace(tokenizer=tokenizer)
    assert UniMERNetDecode.token2str(processor, [np.array([0, 7, 2, 1])]) == [source]


@pytest.mark.parametrize("arrow", [r"\rightarrow", r"\leftarrow", r"\leftrightarrow", r"\rightleftharpoons"])
def test_arrow_inside_fraction(arrow: str) -> None:
    """验证极限下标中的箭头不会提前闭合外层定界符。"""
    source = rf"\frac{{\left( a_{{x {arrow} y}} \right)}}{{2}}"
    assert mfr_utils.fix_left_right_pairs(source) == source
    assert mfr_utils.fix_pp_formulanet_latex(source) == source
    assert mfr_utils.fix_latex_left_right(source) == source


def test_lefteqn_is_only_removed_by_pp() -> None:
    """验证配对修复跳过 lefteqn，PP 仍执行已有的不支持命令清理。"""
    source = r"\frac{\left(\lefteqn{x}\right)}{2}"
    assert mfr_utils.fix_left_right_pairs(source) == source
    assert mfr_utils.fix_latex_left_right(source) == source
    assert mfr_utils.fix_pp_formulanet_latex(source) == r"\frac{\left({x}\right)}{2}"


@pytest.mark.parametrize(("source", "expected"), [
    (r"\frac{\left( a {b \right) c} d}{2}", r"\frac{\left( a {b  c} d\right)}{2}"),
    (r"x^{\left( a {b \right)}} + y", r"x^{\left( a {b }\right)} + y"),
    (r"{\left( a} b \right)", r"{\left( a\right)} b "),
    (r"{\left( \left[ a {b \right] \right) c} d}", r"{\left( \left[ a {b   c} d\right]\right)}"),
    (r"{\left( a \left[ b {c \right] d} \right)}", r"{\left( a \left[ b {c  d} \right]\right)}"),
    (r"{\left(\left[\left|{x\right|\right]}\right)}", r"{\left(\left[\left|{x}\right|\right]\right)}"),
    (r"{\left( a {b \right) c}", r"{\left( a {b \right) c}"),
    (r"\left( a {b \right) c}", r"( a {b ) c}"),
    (r"\begin{matrix}\left({x\right)}&y\end{matrix}", r"\begin{matrix}({x)}&y\end{matrix}"),
    (r"\left\{\begin{array}{c}x\right.\end{array}", r"\{\begin{array}{c}x\end{array}"),
    (r"\frac{\left( a {b \right} c}{2}", r"\frac{\left( a {b } c\right}{2}"),
    (r"\frac{\left( \left( a {b \right \right)}}{2}", r"\frac{\left( \left( a {b  }\right\right)}{2}"),
    (r"\frac{\left( a {b \right \\ c}}{2}", r"\frac{\left( a {b  \\ c}\right}{2}"),
    (r"{\left(a} \alpha\right)y", r"{\left(a\right)} \alpha y"),
    (r"{\left(x\middle.a}y\middle|z\right)", r"{\left(x\middle.a\right)}y|z"),
    (r"{\left(\left[{x\right]}\middle|y\right)}", r"{\left(\left[{x}\right]\middle|y\right)}"),
    (r"{\left({a\right)}+\left[{b\right]}}", r"{\left({a}+\right)\left[{b}\right]}"),
])
def test_cross_group_relocation(source: str, expected: str) -> None:
    """验证跨组移动的位置、嵌套顺序和边界，保留缺少分隔符后的内容。"""
    assert mfr_utils.fix_left_right_pairs(source) == expected


def test_pp_degrades_only_delimiters_split_across_alignment_cells() -> None:
    """验证跨列的伸缩括号原地降级，保留第二行同一列内的合法配对。"""
    first = r"{ h \left( | a _ { n } \rangle } & { { } \Big | | s _ { N } \rangle \right) \leq }"
    fixed = r"{ h ( | a _ { n } \rangle } & { { } \Big | | s _ { N } \rangle ) \leq }"
    rest = r" \\ { h } & { { } \left( x \right) . } \\ \end{aligned}"
    expected = r"\begin{aligned} " + fixed + rest

    assert mfr_utils.fix_pp_formulanet_latex(r"\begin{aligned} " + first + rest) == expected
    assert mfr_utils.fix_pp_formulanet_latex(expected) == expected


def test_pp_preserves_delimiters_around_matrix() -> None:
    """验证矩阵内部的列分隔符不影响包裹整个矩阵的伸缩括号。"""
    source = r"\frac{\left(\begin{matrix}{a} & {b}\end{matrix}\right)}{2}"
    assert mfr_utils.fix_pp_formulanet_latex(source) == source


@pytest.mark.parametrize(("opening", "closing"), [
    (r"\{", r"\}"), (r"\langle", r"\rangle"), ("(", " )"), (".", " ."),
    ("⌊", "⌋"), ("⟮", "⟯"), ("⎰", "⎱"), (r"\uarr", r"\darr"),
])
def test_moves_whole_delimiter(opening: str, closing: str) -> None:
    """验证控制词、转义符号、Unicode 和空白随右定界符一起移动。"""
    source = rf"{{\left{opening} x}}y\right{closing}"
    assert mfr_utils.fix_latex_left_right(source) == rf"{{\left{opening} x\right{closing}}}y"


@pytest.mark.parametrize(("base", "script"), [
    ("y^2", "^3"), ("y", r"^\alpha{z}"), ("y", r"^\mathord\alpha"), ("y", r"^\~{n}"),
    ("y", r"^\sqrt[[a]]{z}"), ("y^2", " '"), ("y^2", r"^{\left[3\right]}"), ("y_i", "_j"),
])
def test_script_stays_on_visible_delimiter(base: str, script: str) -> None:
    """验证右分隔符原位承载上下标或撇号，内部命令及其参数整体保留。"""
    assert mfr_utils.fix_latex_left_right(r"{\left(x}" + base + r"\right)" + script) == "{(x}" + base + ")" + script


@pytest.mark.parametrize("delimiter", [".", ""])
def test_script_after_null_delimiter(delimiter: str) -> None:
    """验证空或缺失的右分隔符移走后，原位置提供独立的上下标底符。"""
    source = r"{\left(x}y^2\right" + delimiter + "^3"
    assert mfr_utils.fix_latex_left_right(source) == r"{\left(x\right.}y^2{}^3"
    assert mfr_utils.fix_pp_formulanet_latex(source) == r"{\left(x\right" + delimiter + "}y^2{}^3"


def test_degraded_pair_strips_only_its_own_middle() -> None:
    """验证移除当前配对的伸缩命令和空点时，保留嵌套配对的中间命令。"""
    inner = r"\left[a\middle|b\right]"
    source = r"{\alpha\left.x\middle|" + inner + r"\middle.w}y\right)^3"
    assert mfr_utils.fix_latex_left_right(source) == r"{\alpha x|" + inner + "w}y)^3"


@pytest.mark.parametrize("script", ["^3", " \t_i", "\n'"])
def test_stripped_null_delimiter_supplies_script_base(script: str) -> None:
    """验证失衡清理和跨组降级都为空点后的上下标或撇号保留独立底符。"""
    assert mfr_utils.fix_pp_formulanet_latex(r"x^2\right ." + script) == "x^2{}" + script
    source = r"{\left.x^2\middle." + script + r"}y\right)^4"
    assert mfr_utils.fix_pp_formulanet_latex(source) == "{x^2{}" + script + "}y)^4"


@pytest.mark.parametrize(("source", "expected"), [
    (r"\left( x \rightarrow y", r"( x \rightarrow y"),
    (r"\left[ a \leftarrow b \right] \right)", r"[ a \leftarrow b ] )"),
    (r"\left( x \leftrightarrow y", r"( x \leftrightarrow y"),
    (r"x\right.", "x"), (r"x\right .", "x"), (r"\sin\left x", r"\sin x"),
    (r"\alpha\right .x", r"\alpha x"), (r"\\alpha\right .x", r"\\alphax"), (r"\\\alpha\right .x", r"\\\alpha x"),
    (r"\left\{ x \middle| x > 0", r"\{ x | x > 0"), (r"\left( x \middle| y \right)", r"\left( x \middle| y \right)"),
    (r"\\left(", r"\\left("), (r"\\\left(", r"\\("),
    ("x% stray \\right\n.5 + y", "x% stray \n.5 + y"),
])
def test_unbalanced_removal_preserves_visible_tokens(source: str, expected: str) -> None:
    """验证数量失衡时保留可见符号，并按反斜线奇偶保护控制词边界。"""
    assert mfr_utils.fix_pp_formulanet_latex(source) == expected


def test_pp_preserves_verbatim_formulas_before_delimiter_cleanup() -> None:
    """底层定界符清理不理解逐字内容，PP 对整式保留原文，避免改写字面命令。"""
    source = r"\verb.\middle.+\left(y"
    assert mfr_utils.fix_latex_left_right(source, fix_delimiter=False) == r"\verb.\middle.+(y"
    assert mfr_utils.fix_pp_formulanet_latex(source) == source
    assert mfr_utils.fix_pp_formulanet_latex(r"\verb|\left(x|") == r"\verb|\left(x|"


@pytest.mark.parametrize(("source", "expected"), [
    (r"\left x \right y", r"\left. x \right. y"), (r"\left{x}\right", r"\left.{x}\right."),
    (r"\left\frac12\right\rightarrow", r"\left.\frac12\right.\rightarrow"),
    (r"\left↑x\right↓", r"\left.↑x\right.↓"), (r"\left\lparen x\right\rparen", r"\left\lparen x\right\rparen"),
    (r"\let\R\right \let\L\left \L(x\R)", r"\let\R\right. \let\L\left. \L(x\R)"),
    (r"\left\ulcorner x \right\urcorner", r"\left.\ulcorner x \right.\urcorner"),
    (r"\left\llcorner x \right\lrcorner", r"\left.\llcorner x \right.\lrcorner"),
    (r"\left\arrowvert x \right\Arrowvert", r"\left.\arrowvert x \right.\Arrowvert"),
    (r"\left\bracevert x \right|", r"\left.\bracevert x \right|"),
    ("\\left\u00a0(x \\right)", "\\left.\u00a0(x \\right)"),
])
def test_default_mode_fills_only_missing_delimiters(source: str, expected: str) -> None:
    """验证补点模式只在缺少合法分隔符处插入空点。"""
    assert mfr_utils.fix_latex_left_right(source) == expected


@pytest.mark.parametrize("source", [
    r"\def\L{\left(}\def\R{\right)}\L x\R", r"\def\R{\right)}\left(\frac12\R", r"\let\R\right \let\L\left \L(x\R)",
    r"\left(\verb|%|\right)", r"\left(\url{a%20b}\right)", "\\left(x%{\n\\right)+y",
    r"\left(\begin{matrix}x\\y\end{matrix}\right)",
])
def test_pp_preserves_baseline_formulas(source: str) -> None:
    """验证原先无需移动的宏、注释、原样文本和矩阵示例在 PP 中保持原文。"""
    assert mfr_utils.fix_left_right_pairs(source) == source
    assert mfr_utils.fix_pp_formulanet_latex(source) == source


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            r"\begin{aligned}\left(a &= b\right) \\ \left[c\right]\end{aligned}",
            r"\begin{aligned}(a &= b) \\ \left[c\right]\end{aligned}",
        ),
        (r"\begin{array}{ll} x\right. & y \\ \left. z & w \end{array}", r"\begin{array}{ll} x & y \\  z & w \end{array}"),
        (r"\begin{aligned}x &= y }\\ z &= {w\end{aligned}", r"\begin{aligned}x &= y \\ z &= {w}\end{aligned}"),
        (r"\begin{aligned}x &= y }\\ z &= w\end{aligned}", r"\begin{aligned}x &= y \\ z &= w\end{aligned}"),
        (r"\begin{array}{rl}{x & \{y\}\\ {z} & w\end{array}", r"\begin{array}{rl}{x }& \{y\}\\ {z} & w\end{array}"),
        (r"\bigg \bigg ] + x _ _ {j} + y ^ ^ {2}", r"\bigg ] + x _ {j} + y ^ {2}"),
    ],
)
def test_pp_repairs_broken_alignment_and_duplicate_markers(source: str, expected: str) -> None:
    """复现预览区跨列定界符、行末花括号和相邻重复命令的错误。"""
    assert mfr_utils.fix_pp_formulanet_latex(source) == expected
    assert mfr_utils.fix_pp_formulanet_latex(expected) == expected


@pytest.mark.parametrize(
    "source",
    [
        r"\left(\begin{matrix}a & b\\c & d\end{matrix}\right)",
        r"\begin{aligned}\left(x\&y\right)&=z\end{aligned}",
        r"\begin{aligned}x&={a\\b}\end{aligned}",
        r"\begin{aligned}x&=\text{a {b \\ c} \\ d}\end{aligned}",
        r"\begin{array}{c}{a\\b}\end{array}",
        r"\begin{aligned}\sum_{\substack{i\\j}} &={x\end{aligned}",
        r"\begin{array}{c}\begin{array}{c}{x\end{array}\end{array}",
        r"\begin{aligned} x &= {{y \end{aligned}",
        r"\big \bigcup A + \_ _ {i} + x ^ {2} _ {j}",
    ],
)
def test_pp_preserves_escaped_markers_and_ambiguous_groups(source: str) -> None:
    """保护嵌套环境、转义符号和无法通过单个括号修复的分组。"""
    assert mfr_utils.fix_pp_formulanet_latex(source) == source


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\begin{cases}[1;1]\\[1;0]\\[0;1]\end{cases}", r"\begin{cases}[1;1]\\{}[1;0]\\{}[0;1]\end{cases}"),
        (r"a\\[q^{m-1}]b\\[t(1-t)]c", r"a\\{}[q^{m-1}]b\\{}[t(1-t)]c"),
        (r"\begin{cases}x & a\\[-1,+1] & b\\[v], & c\end{cases}", r"\begin{cases}x & a\\{}[-1,+1] & b\\{}[v], & c\end{cases}"),
        (r"\left[ a \middle| b_{i\right.}", r"[ a | b_{i}"),
        (r"\left( x { \left| y \right) \right. }", r"( x { \left| y \right)  }"),
        (r"S ^ { - 1 } ^ { \dagger }", r"S ^ { - 1 } {}^ { \dagger }"),
        (r"x_{i}_{j}+y^{n}^{2}", r"x_{i}{}_{j}+y^{n}{}^{2}"),
        (r"\textcircled { 0 } \textcircled{9} \textcircled { > }", "⓪ ⑨ ⧁"),
        (r"\textcircled{<}\textcircled{=}\textcircled{+}\textcircled{-}", "⧀⊜⊕⊖"),
    ],
)
def test_pp_repairs_preview_markers(source: str, expected: str) -> None:
    """验证换行方括号、连续脚标和圈号修复，重复执行时保持结果不变。"""
    assert mfr_utils.fix_pp_formulanet_latex(source) == expected
    assert mfr_utils.fix_pp_formulanet_latex(expected) == expected


@pytest.mark.parametrize(
    "source",
    [
        r"a\\[3pt]b\\[-1.25em]c\\[0,5em]d\\[\jot]e\\[x,y]f",
        r"x^{a}_{b} + x^{a_{b_{c}}}^{d} + x^2y^3 + \_{x}_{j}",
        r"\verb|x^2^3| + \verb|N_P_t| + x_i^k",
        r"\verb|\copyright|+\verb|\quadQ|",
        r"\textcircledX{10} + \\textcircled{n} + \\textcircled{2}",
        r"a\\[1,5pt] & b\\[x,y] & c\\[v]d",
        r"\dagger + \ddagger + \Tildex + \hdotsfor{3} + \poundsign + \textscript{p}",
        r"\\dag + \\ddag + \\textsc{A} + \\pounds",
        r"\left[ a_{i} \right.",
    ],
)
def test_pp_preserves_spacing_and_ambiguous_arguments(source: str) -> None:
    """保留行距、嵌套参数、转义、同前缀命令和歧义配对。"""
    assert mfr_utils.fix_pp_formulanet_latex(source) == source


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\textcircled{20}", "⑳"),
        (r"\textcircled{A}", "Ⓐ"),
        (r"\circled{Z}+\circled{a}+\circled{z}", "Ⓩ+ⓐ+ⓩ"),
        (r"\textcircled{c}+\circled{c}", "⊙+⊙"),
        (r"\begin{aligned}x&=1\\\textcircled{c}y&=2\end{aligned}", r"\begin{aligned}x&=1\\⊙y&=2\end{aligned}"),
        (r"\circled{\Delta}", r"{\Delta}"),
        (r"\circled{21}", r"{21}"),
        (r"\\textcircled{c}", r"\\textcircled{c}"),
        (r"\textquotedblleft x\textquotedblright", "“ x”"),
        (r"\text{\textquotedblleft yes\textquotedblright}", r"\text{“ yes”}"),
        (r"\textcent", "¢"),
        (r"\text{H\textsubscript{2}O}", r"\text{H{2}O}"),
        (r"x\textsubscript{a_{i}}", r"x{a_{i}}"),
        (r"x\textsubscript 2", "x 2"),
    ],
)
def test_mfr_portable_text_commands(source: str, expected: str) -> None:
    """验证文本命令不引入 MathJax 专用宏，且经过完整后处理后保持幂等。"""
    from mineru.model.mfr.post_process import post_process_formula

    fixed = mfr_utils.fix_pp_formulanet_latex(source)
    assert fixed == expected
    assert not re.search(r"(?<!\\)\\(?:enclose|unicode|textcircled)\b", fixed)
    assert post_process_formula(source) == expected
    assert post_process_formula(expected) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\P \slash \textmu \textlangle x \textrangle \textless \textbar", "¶ / µ ⟨ x ⟩ < |"),
        (
            r"\textcircled{10}+\circled{n}+\textcircled{\Delta}",
            r"⑩+ⓝ+{\Delta}",
        ),
        (r"\int\displaylimits_0^1 x\eqno (1)", r"\int_0^1 x\quad (1)"),
        (r"\textbf{\em I} + \normalfont x", r"\textbf{ I} +  x"),
        (r"\eta\textsuperscript{4}_{k}", r"\eta{{}^{4}}_{k}"),
        (r"\xleftrightarrow{\mathcal{D}}", r"\mathop{\longleftrightarrow}\limits^{\mathcal{D}}"),
        (r"\begin{array}{cc}\hlineQ_1 & x\end{array}", r"\begin{array}{cc}\hline Q_1 & x\end{array}"),
        (r"\text{6.00 \times 10^{-04}}+\text{(\beta=0.01)}", r"{6.00 \times 10^{-04}}+{(\beta=0.01)}"),
        (r"x\kern - \nulldelimiterspace y+\hspace* \text{A}", r"x  y+ \text{A}"),
        (r"\big \wedge A + x^{\页}", r"\bigwedge A + x^{页}"),
        (r"x_{i}^{j}_{k}+y^{k}_{i}^{2}", r"x_{i}^{j}{}_{k}+y^{k}_{i}{}^{2}"),
        (r"\int_{0}^{t_{1}}^{R}+y_{i_{k}}^{j}_{l}", r"\int_{0}^{t_{1}}{}^{R}+y_{i_{k}}^{j}{}_{l}"),
        (r"u_|_{\Omega}+N_P_t+x^2^3", r"u_|{}_{\Omega}+N_P{}_t+x^2{}^3"),
        (r"\relax_{x}\quadQ\inSBV\toIJ+\supP+\partialB", r"{}_{x}\quad Q\in SBV\to IJ+\sup P+\partial B"),
        (r"\up0+\up p+\upmu", r" 0+  p+\mu"),
        (r"\upupsilon+\upvarphi+\upvarkappa", r"\upsilon+\varphi+\varkappa"),
        (r"\Updelta+\upDelta+\Upupsilon+\upOmega", r"\Delta+\Delta+\Upsilon+\Omega"),
        (r"\uppartial\upmathfrak{u}+\upint_0^1 f(x)\,dx", r"\partial\mathfrak{u}+⨛_0^1 f(x)\,dx"),
        (r"X \upmodels Y", "X ⫫ Y"),
        (r"\textrm{\upk}", r"\mathrm{\mathrm{k}}"),
        (r"a\\\upalpha\\\upk\\\Updelta", r"a\\\alpha\\\mathrm{k}\\\Delta"),
        (r"\Breve{\mathbf{u}}+\textup{\textoneoldstyle}+\copyright", r"\breve{\mathbf{u}}+\textup{1}+©"),
        (r"\frac { a = \frac{b}{2} }", r"{ a = \frac{b}{2} }"),
        (r"\sqrt{\frac{5+\sqrt{5}}}", r"\sqrt{{5+\sqrt{5}}}"),
        (r"\begin{array}{r}\sqrt{\frac{x}}\end{array}", r"\begin{array}{r}\sqrt{{x}}\end{array}"),
        (r"x+\stackrel{\alpha}", r"x+{\alpha}"),
        (r"r^2_\epsilon^{2/3}", r"r^2_\epsilon{}^{2/3}"),
        (r"\mathbb{N}_\nu_\kappa", r"\mathbb{N}_\nu{}_\kappa"),
        (r"\boldsymbol{\B}_{23}+\w(x)", r"\boldsymbol{B}_{23}+w(x)"),
        (r"a\sp{x}\sb{y}+z\^{j}_{k}", r"a^{x}_{y}+z^{j}_{k}"),
        (r"\boldsymbol{\upk}+\upy", r"\boldsymbol{\mathrm{k}}+\mathrm{y}"),
        (r"x\precneq y\succneq z", "x⪱ y⪲ z"),
        (r"\textrm{\tiny \cdot}", r"\mathrm{\tiny \cdot}"),
        (r"J^{1}\sf ^{0}\sf ^{1}", r"J^{1}\sf {}^{0}\sf {}^{1}"),
        (r"\langle 2\pijl,x\rangledt", r"\langle 2\pi jl,x\rangle dt"),
        (r"\quadee_{1}+\otimesee_{2}+\l\Rightarrowsm'", r"\quad ee_{1}+\otimes ee_{2}+ł\Rightarrow sm'"),
        (r"\textrm { A l f v \acute { e } n }", r"\textrm { A l f v \'{e} n }"),
        (r"\texttt{C a t_{(\infty,n)}}", r"\mathtt{C a t_{(\infty,n)}}"),
        (r"\textit { l } - \textit { \xi }_{l}", r"\textit { l } - \mathit { \xi }_{l}"),
        (r"\textbf{\cdot}\textbf{\textit{v}}", r"\mathbf{\cdot}\textbf{\textit{v}}"),
        (r"x^{\left\langle a} y^{b\right\rangle}", r"x^{\langle a} y^{b\rangle}"),
        (r"\left\llangle x\right\rrangle", r"\left\langle\!\langle x\right\rangle\!\rangle"),
        (r"h\quad &\phi(x)", r"h\quad \phi(x)"),
        (r"F\right\leftarrows G+\left\rightarrows", r"F\rightleftarrows G+\leftrightarrows"),
        (r"\mathclose\bgroup\left(A\aftergroup\egroup\right)", r" \left(A \right)"),
        (r"X\mathclose\bgroup-Y\aftergroup+Z", r"X -Y +Z"),
        (r"\bigl[0\atop 1\bigr]+\bigl(1\atop 0\bigr)", r"\bigl[{0\atop 1}\bigr]+\bigl({1\atop 0}\bigr)"),
        (r"a\\[-1,0]\alpha", r"a\\{}[-1,0]\alpha"),
        (r"u\\[a]_l + v\\[b]^2", r"u\\{}[a]_l + v\\{}[b]^2"),
        (
            r"\begin{aligned}x&=\begin{cases}a\\b\end{cases}\end{cases}.",
            r"\begin{aligned}x&=\begin{cases}a\\b\end{cases}\end{aligned}.",
        ),
        (r"\Lambda:=\{x\}}", r"\Lambda:=\{x\}"),
        (r"\left[ a { b \right.", r"[ a { b }"),
        (r"\sqrt{\varphi_t\{x\}", r"\sqrt{\varphi_t\{x\}}"),
    ],
)
def test_mfr_repairs_exported_formula_commands(source: str, expected: str) -> None:
    """回放训练图中的符号、排版与环境错误，保证相同输出再次处理不变。"""
    from mineru.model.mfr.post_process import post_process_formula

    assert post_process_formula(source) == expected
    assert post_process_formula(expected) == expected


def test_mfr_preserves_upright_latin_letters() -> None:
    """所有单个正体拉丁字母均使用数学正体，避免生成未定义命令。"""
    for letter in ascii_letters:
        assert mfr_utils.fix_pp_formulanet_latex(rf"\up{letter}") == rf"\mathrm{{{letter}}}"


@pytest.mark.parametrize(
    "source",
    [
        r"\upharpoonleft+\upharpoonright+\upuparrows+\uparrow+\upsilon+\sideset{}{'}\sum",
        r"\updownarrow+\uplus+\Uparrow+\Updownarrow+\Upsilon",
        r"\upshape+\upalphafoo+\upintlimits+\UpdeltaX+\upCustom",
        r"a\\upper\\update\\upalpha\\upk\\Updelta\\\\upmodels",
        r"\verb|\upalpha+\upmodels|",
        r"\\P+\Phi+\BarX+\emphasis+\eqnote+\textcircledX{y}",
        r"\begin{array}{c}\hline x & \multicolumn{2}{p{3em}}{x}\end{array}",
        r"\begin{array}{ccc}\multicolumn{2}{c}{x}&y\\a&b&c\end{array}",
        r"\left(\verb|\begin{a}|\right)",
        r"\kern-3pt + \hspace*{1em} + \text{score 1.0} + \text{gain $x=3$}",
        r"\xleftrightarrow[below]{above}+\left[\begin{matrix}a&b\end{matrix}\right]",
        r"x_{i}^{j} + y_{i_{k}}^{j} + a\\[2pt]_k + b\\[x,y]c",
        r"\infty+\supseteq+\infinitesimal+\toAbc+\\quadQ+\rightleftarrows",
        r"\pitchfork+\pi+\rangle+\begin{aligned}a\quad &b\end{aligned}",
        r"\matrix{a\quad & b}+\text{A \& B}",
        r"\cases{x\quad & y}",
        r"\frac{\{x\}}{y}+\frac{x} y+\dfrac{2}\beta+\\frac{z}",
        r"\stackrel{\alpha}{=}+\stackrel{n}=+r_\epsilon^2",
        r"\def\ratio{\frac{x}}\ratio{y}",
        r"\newcommand{\ratio}[1]{\frac{#1}}\ratio{x}{y}",
        r"\boldsymbol{\S}+\bar{x}+\widehat{w}+\sphericalangle+\text{\^{a}}",
        r"\newcommand{\B}{B}+\verb|\w(x)|",
        r"\texttt{a\_b}+\textrm{size $x_{k}$}+\textrm{A B}+\texttt{Seg}^{n}+\acute{e}",
        r"\verb|{a\quad &|+\{x\}+\% + y % {",
        r"x^{\left\langle a {b}\right\rangle} + {\left(x\verb|} {|\right)}",
        r"\begin{array}{c}\frac{x}}}{y}\end{array}",
        r"\bigl[{0\atop 1}\bigr]+\bigl({1\atop 0}\bigr)+\bgroup x\egroup",
        r"x}} + {y",
    ],
)
def test_mfr_preserves_valid_commands_and_ambiguous_syntax(source: str) -> None:
    """保护合法控制词、可选参数、普通文本和无法简单消歧的分组。"""
    assert mfr_utils.fix_pp_formulanet_latex(source) == source
