from __future__ import annotations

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
        (r"\Dot{x}", r"\Dot{x}"),
        (r"{x", r"{x"),
        (r"\upalpha + \emph{x}", r"\alpha + {x}"),
    ],
)
def test_pp_formulanet_latex_repairs_preserve_current_output(source: str, expected: str) -> None:
    """验证 PP-FormulaNet 保留分隔符、命令和大括号的既有修复行为。"""
    assert mfr_utils.fix_pp_formulanet_latex(source) == expected


def test_pp_formulanet_fix_latex_uses_shared_mathring_repair() -> None:
    """验证 PP-FormulaNet 的真实 processor 入口应用共享修复。"""
    source = r"R , { \mathring \mathrm { A } }"

    tokenizer = SimpleNamespace(decode=lambda token_ids, skip_special_tokens: source)
    processor = SimpleNamespace(tokenizer=tokenizer)
    assert UniMERNetDecode.token2str(processor, [np.array([0, 7, 2, 1])]) == [r"R , { \mathring{\mathrm { A }} }"]


def test_latex_rm_whitespace_name_is_removed() -> None:
    """验证旧职责不符名称不再作为兼容入口保留。"""
    assert not hasattr(mfr_utils, "latex_rm_whitespace")


@pytest.mark.parametrize("command", [r"\rightarrow", r"\leftarrow", r"\leftrightarrow", r"\rightleftharpoons"])
@pytest.mark.parametrize("template", [r"{x CMD{y}}", r"\frac{\left( x_{a CMD{b}} \right)}{2}"])
def test_left_right_preserves_longer_commands(command: str, template: str) -> None:
    """验证嵌套分组内的完整箭头控制词在配对和 PP 后处理中均保留。"""
    source = template.replace("CMD", command)
    assert mfr_utils.fix_left_right_pairs(source) == source
    assert mfr_utils.fix_pp_formulanet_latex(source) == source


@pytest.mark.parametrize("template", [r"{x \lefteqn{y}}", r"\frac{\left( x_{a \lefteqn{b}} \right)}{2}"])
def test_left_right_ignores_lefteqn_while_pp_removes_unsupported(template: str) -> None:
    """验证 left/right 修复不把 \\lefteqn 当作定界符，且 PP 后处理仍按既有规则移除 \\lefteqn。"""
    assert mfr_utils.fix_left_right_pairs(template) == template
    assert mfr_utils.fix_latex_left_right(template, fix_delimiter=False) == template
    assert mfr_utils.fix_pp_formulanet_latex(template) == template.replace(r"\lefteqn", "")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\frac{\left( a {b \right) c} d}{2}", r"\frac{\left( a {b  c} d\right)}{2}"),
        (r"x^{\left( a {b \right)}} + y", r"x^{\left( a {b }\right)} + y"),
        (r"{\left( a} b \right)", r"{\left( a\right)} b "),
        (r"\frac{\left( a}{b \right)}", r"\frac{\left( a\right)}{b }"),
        (r"\left( a {b \right) c}", r"\left( a {b  c}\right)"),
        (r"\left({x\right)}+\left[{y\right]}", r"\left({x}\right)+\left[{y}\right]"),
        (r"\left(\frac{x\right)}{y}+\left[z\right]", r"\left(\frac{x}{y}\right)+\left[z\right]"),
        (r"\left(\frac{x\right)} {y_{i}} + \left[z\right]", r"\left(\frac{x} {y_{i}}\right) + \left[z\right]"),
        (r"\left|{\left[a}\left({x\right)}\right]\right|", r"\left|{\left[a\right]}\left({x}\right)\right|"),
        (r"{\left( x}y\right\darr", r"{\left( x\right\darr}y"),
        (r"{\left( a {b \right)} + \left[ c {d \right]} }", r"{\left( a {b }\right) + \left[ c {d } \right]}"),
        (
            r"\left({x\right)\verb|}|%}" + "\n" + r"}+\left[y\right]",
            r"\left({x\verb|}|%}" + "\n" + r"}\right)+\left[y\right]",
        ),
        (r"\frac{\left(x}{\alpha\right)y}", r"\frac{\left(x\right)}{\alpha y}"),
        (r"\frac{\left(a {b \alpha\right)c}}{2}", r"\frac{\left(a {b \alpha c}\right)}{2}"),
        (r"\left(\left[{x\right]}\right)", r"\left(\left[{x}\right]\right)"),
        (r"{\left( a \left[ b {c \right] d} \right)}", r"{\left( a \left[ b {c  d} \right]\right)}"),
        (r"\left(\left[\left\{{x\right\}\right]}\right)", r"\left(\left[\left\{{x}\right\}\right]\right)"),
        (r"{\left( \left[ a {b \right] \right) c} d}", r"{\left( \left[ a {b   c} d\right]\right)}"),
        (r"\frac{\left( a {b \right} c}{2}", r"\frac{\left( a {b } c\right}{2}"),
        (r"\frac{\left( \left( a {b \right \right)}}{2}", r"\frac{\left( \left( a {b  }\right\right)}{2}"),
        (r"\frac{\left( a {b \right \\ c}}{2}", r"\frac{\left( a {b  \\ c}\right}{2}"),
        (r"{\left( a {b \right) c}", r"{\left( a {b \right) c}"),
    ],
)
def test_left_right_pairs_moves_to_enclosing_group_end(source: str, expected: str) -> None:
    """验证跨组右命令回到左命令所在组末，移动时保留原有括号和配对顺序。"""
    assert mfr_utils.fix_left_right_pairs(source) == expected


@pytest.mark.parametrize("delimiter", [r"\}", r"\rangle", " )", " .", "\t" + r"\rVert"])
def test_left_right_pairs_moves_complete_delimiter(delimiter: str) -> None:
    """验证移动右命令时携带完整分隔符及其前导空白。"""
    source = r"{\left( a {b \right" + delimiter + " c} d}"
    assert mfr_utils.fix_left_right_pairs(source) == r"{\left( a {b  c} d\right" + delimiter + "}"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\left( x \rightarrow y", r"( x \rightarrow y"),
        (r"\left[ a \leftarrow b \right] \right)", r"[ a \leftarrow b ] )"),
        (r"\left( x \leftrightarrow y", r"( x \leftrightarrow y"),
        (r"x\right.", "x"),
        (r"x\right .", "x"),
        (r"\sin\left x", r"\sin x"),
        (r"\alpha\right .x", r"\alpha x"),
        (r"\sin\left.x", r"\sin x"),
        (r"\alpha\right .\right .x", r"\alpha x"),
        (r"\\alpha\right .x", r"\\alphax"),
        (r"\\\alpha\right .x", r"\\\alpha x"),
        (r"\\left( x \rightarrow y", r"\\left( x \rightarrow y"),
        (r"\\left( x \right)", r"\\left( x )"),
        (r"\\\left( x \rightarrow y", r"\\( x \rightarrow y"),
        (r"\left \langle x \left\{", r" \langle x \{"),
        (r"\right) x \left(", ") x ("),
        (r"\right) x \left( % \right)", r") x ( % \right)"),
        (r"\right)\left(x\middle|y\right)\left(", ")(x|y)("),
        (r"\left\{ x \middle| x > 0", r"\{ x | x > 0"),
        (r"\left( x \middle| y \right)", r"\left( x \middle| y \right)"),
        (r"\left( x \middlearrow y", r"( x \middlearrow y"),
        (r"\left( x \\middle| y", r"( x \\middle| y"),
        (r"\left( x\middle .y", "( xy"),
        ("\\left( x\\middle %note\n .y", "( x %note\n y"),
        (r"\left(\url{\middle.}\verb|\middle.|", r"(\url{\middle.}\verb|\middle.|"),
    ],
)
def test_pp_unbalanced_left_right_removes_only_commands_and_null_delimiters(source: str, expected: str) -> None:
    """验证数量不等时只去掉定界命令和空分隔符，并按反斜线奇偶识别命令。"""
    assert mfr_utils.fix_pp_formulanet_latex(source) == expected
    assert mfr_utils.fix_latex_left_right(source, fix_delimiter=False) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            r"\frac{\left( \sum_{n \rightarrow \infty} a_n \right)}{2}",
            r"\frac{\left( \sum_{n \rightarrow \infty} a_n \right)}{2}",
        ),
        (r"\left\langle x \right\rangle", r"\left\langle x \right\rangle"),
        (r"{\left⌊x}y\right⌋", r"{\left⌊x\right⌋}y"),
        (r"\left\lparen x \right\rparen", r"\left\lparen x \right\rparen"),
        (r"\left x \right y", r"\left. x \right. y"),
        (r"\left{x}\right", r"\left.{x}\right."),
        (r"\left\frac{x}{y}\right\rightarrow", r"\left.\frac{x}{y}\right.\rightarrow"),
        (r"\left\langleextra x\right\%", r"\left.\langleextra x\right.\%"),
        (r"\left\\ x \right" + "\\", r"\left.\\ x \right." + "\\"),
        (r"\\left x \\\left x \right)", r"\\left x \\\left. x \right)"),
        (r"\left甲\right乙", r"\left.甲\right.乙"),
    ],
)
def test_default_left_right_inserts_only_missing_delimiters(source: str, expected: str) -> None:
    """验证默认模式保留合法公式，补写空分隔符时不吞掉后续内容。"""
    assert mfr_utils.fix_latex_left_right(source) == expected


@pytest.mark.parametrize(
    ("opening", "closing"),
    [
        ("(", ")"), ("[", "]"), ("<", ">"), ("|", "/"), (".", "."),
        ("⌊", "⌋"), ("⌈", "⌉"), ("⟨", "⟩"), ("⟮", "⟯"), ("⎰", "⎱"),
        (r"\lt", r"\gt"),
        (r"\{", r"\}"), (r"\|", r"\backslash"), (r"\lang", r"\rang"), (r"\langle", r"\rangle"),
        (r"\lfloor", r"\rfloor"), (r"\lceil", r"\rceil"), (r"\lvert", r"\rvert"), (r"\lVert", r"\rVert"),
        (r"\vert", r"\Vert"), (r"\lbrace", r"\rbrace"), (r"\lbrack", r"\rbrack"),
        (r"\uparrow", r"\downarrow"), (r"\Uparrow", r"\Downarrow"), (r"\updownarrow", r"\Updownarrow"),
        (r"\uarr", r"\darr"), (r"\uArr", r"\dArr"), (r"\Uarr", r"\Darr"),
        (r"\lgroup", r"\rgroup"), (r"\lmoustache", r"\rmoustache"), (r"\arrowvert", r"\Arrowvert"),
        (r"\bracevert", r"\bracevert"), (r"\ulcorner", r"\urcorner"), (r"\llcorner", r"\lrcorner"),
    ],
)
def test_default_left_right_accepts_supported_delimiters(opening: str, closing: str) -> None:
    """验证单字符、控制符号和控制词分隔符均可紧跟命令或用空白隔开。"""
    source = rf"\left{opening} x \right {closing}"
    assert mfr_utils.fix_latex_left_right(source) == source
    source = rf"{{\left{opening} x}}y\right {closing}"
    assert mfr_utils.fix_latex_left_right(source) == rf"{{\left{opening} x\right {closing}}}y"


@pytest.mark.parametrize("char", tuple("↑↓↕⇑⇓⇕‖"))
def test_default_left_right_inserts_null_before_invalid_unicode(char: str) -> None:
    """验证 KaTeX 拒绝的单字符出现在定界命令后时仍作为普通数学符号保留。"""
    assert mfr_utils.fix_latex_left_right(rf"\left{char}x\right{char}") == rf"\left.{char}x\right.{char}"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\begin{matrix}\left({x\right)}&y\end{matrix}", r"\begin{matrix}\left({x}\right)&y\end{matrix}"),
        (r"\begin{matrix}\left({x\right)}\\y\end{matrix}", r"\begin{matrix}\left({x}\right)\\y\end{matrix}"),
        (r"\begin{matrix}\left({x\right)}\cr y\end{matrix}", r"\begin{matrix}\left({x}\right)\cr y\end{matrix}"),
        (r"\left({x\right)}\cross y", r"\left({x}\cross y\right)"),
        (r"\left({x\right)}\begin{matrix}a\cr b\end{matrix}", r"\left({x}\begin{matrix}a\cr b\end{matrix}\right)"),
        (r"\begin{matrix}y&\left({x\right)}\end{matrix}", r"\begin{matrix}y&\left({x}\right)\end{matrix}"),
        (
            r"\left( \begin{matrix} a & b \\ c & d \end{matrix} {x \right)}",
            r"\left( \begin{matrix} a & b \\ c & d \end{matrix} {x }\right)",
        ),
        (r"\left({x\right)}\&\ending{x}", r"\left({x}\&\ending{x}\right)"),
        (r"\left( {x \right)", r"\left( {x \right)"),
        (r"\left({x\right)}\begin {matrix} a & b", r"\left({x\right)}\begin {matrix} a & b"),
        ("{\\left(\\begin%comment\n{matrix}a&b\\end {matrix}x}y\\right)",
         "{\\left(\\begin%comment\n{matrix}a&b\\end {matrix}x\\right)}y"),
        ("{\\left(\\begin{matrix}a&b\\end%comment\n{matrix}x}y\\right)",
         "{\\left(\\begin{matrix}a&b\\end%comment\n{matrix}x\\right)}y"),
        ("{\\left(\\begin{matrix}a&b\\end%comment\n{matrix}x&z}y\\right)",
         "{\\left(\\begin{matrix}a&b\\end%comment\n{matrix}x\\right)&z}y"),
    ],
)
def test_left_right_respects_alignment_and_environment_boundaries(source: str, expected: str) -> None:
    """验证跨组移动遵守所在单元、行及环境的边界，未闭合时保留原位。"""
    assert mfr_utils.fix_latex_left_right(source) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("\\left(x%{\n\\right)+y", "\\left(x%{\n\\right)+y"),
        (r"50\% + {\left( a {b \right) c}}", r"50\% + {\left( a {b  c}\right)}"),
        (r"x% \left x \right \right", r"x% \left x \right \right"),
        ("\\left.x%\\right y\nz", "x%\\right y\nz"),
        ("{\\left({x\\right)}%}&\\end{m}\ny}", "{\\left({x}%}&\\end{m}\ny\\right)}"),
        ("\\left%note\n(x\\right)", "\\left%note\n(x\\right)"),
        ("x\\right %first\n%second\n .y", "x %first\n%second\n y"),
        (r"\left({x\right)}%tail", r"\left({x}\right)%tail"),
        ("\\left(\\frac{x\\right)}%note\n{y}+\\left[z\\right]", "\\left(\\frac{x}%note\n{y}\\right)+\\left[z\\right]"),
        (r"{\left({x\right)}%tail", r"{\left({x\right)}%tail"),
    ],
)
def test_left_right_preserves_comments(source: str, expected: str) -> None:
    """验证计数、移除和定位组末均跳过注释，同时保留原始注释文本。"""
    assert mfr_utils.fix_latex_left_right(source) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\left(\verb|%|\right)", r"\left(\verb|%|\right)"),
        (r"\left(\verb*+\right){+x\right)", r"\left(\verb*+\right){+x\right)"),
        (r"\left({x\right)}\verb|&|y", r"\left({x}\verb|&|y\right)"),
        (r"\left(\url{a%20b}\right)", r"\left(\url{a%20b}\right)"),
        ("\\href%\n{\\frac{\\left(x}{y\\right)}}", "\\href%\n{\\frac{\\left(x\\right)}{y}}"),
        (r"\url{\right)}", r"\url{\right)}"),
        (r"\href{\left(}{x}", r"\href{\left(}{x}"),
        (r"\left(\href{https://example.com/a%20b}{x}\right)", r"\left(\href{https://example.com/a%20b}{x}\right)"),
        (r"\href {u{\}}%20\right)}{\left({x\right)}}", r"\href {u{\}}%20\right)}{\left({x}\right)}"),
        (r"\left({x\right)\url{a%20b}}+\left[y\right]", r"\left({x\url{a%20b}}\right)+\left[y\right]"),
        (r"\left({x\right)}\url{a&b}y", r"\left({x}\url{a&b}y\right)"),
    ],
)
def test_left_right_skips_opaque_spans(source: str, expected: str) -> None:
    """验证三个入口均跳过逐字文本及原始网址，并继续修复链接标签。"""
    assert mfr_utils.fix_left_right_pairs(source) == expected
    assert mfr_utils.fix_latex_left_right(source) == expected
    assert mfr_utils.fix_pp_formulanet_latex(source) == expected


@pytest.mark.parametrize(("prefix", "suffix"), [
    (r"\\verb|", "|"), (r"\verbatim|", "|"), ("\\verb|\n", "|"), ("\\verb*|\n", "|"),
    (r"\\url{", "}"), (r"\hreftext{", "}"), (r"\url{", ""),
])
def test_left_right_only_skips_complete_opaque_commands(prefix: str, suffix: str) -> None:
    """验证转义命令、较长控制词及未闭合的原始文本不会屏蔽定界命令。"""
    assert mfr_utils.fix_latex_left_right(prefix + r"\right)" + suffix) == prefix + ")" + suffix


@pytest.mark.parametrize(
    "scripts",
    [
        "^3", "_{i}^{3}", r" ^ \alpha _ \%", "^{{i} %}\n j}", r"^{\verb|}\right)|}",
        "'", " '", "''", "^2''_i", r"^\frac{1}{2}", r"^\mathrm{T}", r"^\sqrt[3]{2}", r"_\sqrt [a{]}] {2}",
    ],
)
def test_right_delimiter_moves_with_attached_scripts(scripts: str) -> None:
    """验证前移右定界符时，完整的数字、分组、控制词或控制符号上下标随之移动。"""
    source = r"\frac{\left(x}{y^2\right)" + scripts + "}"
    assert mfr_utils.fix_latex_left_right(source) == r"\frac{\left(x\right)" + scripts + "}{y^2}"


@pytest.mark.parametrize("suffix", [
    r"^{\left[a\right]}", r"^\begin{m}", r"^\end{m}", r"^\\", "^{x",
    r"^\frac{1}{\left(2\right)}", r"^\frac{1}{2", r"^\sqrt[\left(3\right)]{2}", r"^\sqrt[3{2}",
    r"^\frac{1}", r"^\mathrm", r"^\sqrt[3]", r"_\frac1\customsym", r"^\mathrm\sqrt{2}", r"^\frac1\\",
])
def test_right_delimiter_leaves_unsafe_script_arguments(suffix: str) -> None:
    """验证含独立配对、环境、换行命令或未闭合的上下标留在原组。"""
    source = r"{\left(x}y\right)" + suffix
    assert mfr_utils.fix_left_right_pairs(source) == r"{\left(x\right)}y" + suffix


def test_right_delimiter_moves_forward_with_script() -> None:
    """验证右定界符后移时上标仍附着在右定界符上。"""
    assert mfr_utils.fix_left_right_pairs(r"\left({x\right)^2}") == r"\left({x}\right)^2"


def test_right_delimiter_leaves_independent_square_brackets() -> None:
    """验证无花括号实参时，只移动作为上标的控制词。"""
    source = r"\frac{\left(x}{y\right)^\alpha [z]}"
    assert mfr_utils.fix_left_right_pairs(source) == r"\frac{\left(x\right)^\alpha}{y [z]}"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\frac{\left(x}{y\right)^\alpha{z}}", r"\frac{\left(x\right)^\alpha}{y{z}}"),
        (r"\frac{\left(x}{y\right)^\not\in A}", r"\frac{\left(x\right)^\not}{y\in A}"),
        (r"\frac{\left(x}{y^2\right)^\top{z}}", r"\frac{\left(x\right)^\top}{y^2{z}}"),
        (r"\frac{\left(x}{y\right)^\infty{z}}", r"\frac{\left(x\right)^\infty}{y{z}}"),
        (r"\frac{\left(x}{y\right)^\mathrm{T}{z}}", r"\frac{\left(x\right)^\mathrm{T}}{y{z}}"),
        (r"\frac{\left(x}{y\right)^\frac{1}{2}{z}}", r"\frac{\left(x\right)^\frac{1}{2}}{y{z}}"),
        (r"\frac{\left(x}{y\right)^\sqrt[3]{2}{z}}", r"\frac{\left(x\right)^\sqrt[3]{2}}{y{z}}"),
        (r"\frac{\left(x}{y^2\right)^\frac12}", r"\frac{\left(x\right)^\frac12}{y^2}"),
        (r"\frac{\left(x}{y^2\right)^\sqrt 2}", r"\frac{\left(x\right)^\sqrt 2}{y^2}"),
        (r"\frac{\left(x}{y\right)^\frac\alpha\beta{z}}", r"\frac{\left(x\right)^\frac\alpha\beta}{y{z}}"),
        (r"\frac{\left(x}{y\right)_\xrightarrow[a]\%{z}}", r"\frac{\left(x\right)_\xrightarrow[a]\%}{y{z}}"),
        (r"\frac{\left(x}{y\right)^\customcmd{z}}", r"\frac{\left(x\right)}{y^\customcmd{z}}"),
        (r"\frac{\left(x}{y\right)^\customcmd[a]{z}}", r"\frac{\left(x\right)}{y^\customcmd[a]{z}}"),
        (r"\frac{\left(x}{y\right)_\customcmd {z}}", r"\frac{\left(x\right)}{y_\customcmd {z}}"),
        (r"\frac{\left(x}{y\right)^\customsym + 1}", r"\frac{\left(x\right)}{y^\customsym + 1}"),
        (r"{\left(x}y\right)^\customop\alpha", r"{\left(x\right)}y^\customop\alpha"),
    ],
)
def test_right_delimiter_respects_script_command_arity(source: str, expected: str) -> None:
    """验证移动上下标时只取命令自身的参数，未知命令与其可能的参数一起保留在原组。"""
    assert mfr_utils.fix_latex_left_right(source) == expected


@pytest.mark.parametrize(("moved", "kept"), [
    (r"^\cfrac[l]{1}{2}", ""),
    (r"^\textcolor[RGB]{1,2,3}{a}", "{z}"),
    (r"^\cfrac12", "{z}"),
    (r"^\textcolor{red}{a}", "{z}"),
    ("^\\cfrac%opt\n[l]%num\n{1}%den\n{2}", "{z}"),
    (r"^\frac12", "_\\customcmd%\n{R}"),
    ("^\\frac12_\\Bbb%\n{R}", ""),
    ("%script\n^%arg\n\\bold{R}", "{z}"),
    (r"^\operatorname *{lim}", ""),
    (r"^\operatorname*{lim}", "{z}"),
    ("^\\operatorname%star\n*%arg\n{lim}", "{z}"),
    ("^\\frac1v\u0307", ""),
    (r"^\frac1\%", "{z}"),
    ("", r"^\cfrac[l]{1}"),
    ("", r"^\textcolor[RGB{red}{a}"),
    ("", r"^\cfrac[\left(l\right)]{1}{2}"),
])
def test_right_delimiter_keeps_script_arguments_intact(moved: str, kept: str) -> None:
    """验证可选参数、注释、星号和组合重音均随所属记号移动，后续独立内容留在原组。"""
    source = r"\frac{\left(x}{y\right)" + moved + kept + "}"
    assert mfr_utils.fix_latex_left_right(source) == r"\frac{\left(x\right)" + moved + "}{y" + kept + "}"


@pytest.mark.parametrize(("base", "suffix"), [
    ("y^2", r"^\customcmd{R}"),
    ("y^2", r"^\customsym + 1"),
    (r"y^\customsym", r"^\customcmd{R}"),
    (r"y^\clubsuit_i", r"^{\left[3\right]}"),
    ("y_i", r"^\clubsuit_j"),
    ("y^2", r"_\clubsuit'"),
    ("y_i", "^\\customcmd[a{]}]%note\n{b}_j"),
    ("y^2", r"^{\left[3\right]}"),
    ("y^{2}", r"^\customcmd{R}"),
    ("y^2_i ", r"^\customcmd{R}"),
    ("y'", r"^\customcmd{R}"),
    (r"y_\alpha", r"_\customcmd{R}"),
    (r"y^\%", r"^\customcmd{R}"),
    (r"y_i", r"^2_\customcmd{R}"),
    ("y^{2%}\n}%note\n", r"^\customcmd{R}"),
])
def test_rejected_script_keeps_visible_delimiter_as_base(base: str, suffix: str) -> None:
    """验证前一底符已有同类上下标时，仅移除伸缩命令，所有上下标仍有原来的底符。"""
    source = r"\frac{\left(x}{" + base + r"\right)" + suffix + "}"
    expected = r"\frac{(x}{" + base + ")" + suffix + "}"
    assert mfr_utils.fix_latex_left_right(source) == expected
    assert mfr_utils.fix_latex_left_right(expected) == expected


@pytest.mark.parametrize("base", ["y", "y_i", "y^{2}z", r"y\^2", "{y^2}", "y% ^2\n", r"\verb|y^2|"])
def test_rejected_script_moves_delimiter_when_base_allows_it(base: str) -> None:
    """验证仅当前底符的同类上下标阻止移动，组内、注释及逐字文本中的记号均忽略。"""
    suffix = r"^\customcmd{R}"
    assert mfr_utils.fix_latex_left_right(r"{\left(x}" + base + r"\right)" + suffix) == (
        r"{\left(x\right)}" + base + suffix
    )


@pytest.mark.parametrize("cmd", [
    r"\mathord", r"\mathop", r"\mathbin", r"\mathrel", r"\mathopen", r"\mathclose", r"\mathpunct", r"\mathinner",
    r"\pmb",
])
def test_unbraced_function_script_stays_in_original_group(cmd: str) -> None:
    """验证不能作为无括号上标的函数与后续符号一起留在原组。"""
    script = "^" + cmd + r"\alpha"
    assert mfr_utils.fix_latex_left_right(r"{\left(x}y\right)" + script) == r"{\left(x\right)}y" + script


@pytest.mark.parametrize("delimiter", [".", ""])
def test_rejected_script_gets_empty_base_after_null_right_delimiter(delimiter: str) -> None:
    """验证移动空分隔符时为冲突的上标保留独立底符。"""
    source = r"\frac{\left(x}{y^2\right" + delimiter + r"^\clubsuit}"
    assert mfr_utils.fix_latex_left_right(source) == r"\frac{\left(x\right.}{y^2{}^\clubsuit}"


@pytest.mark.parametrize("cmd", [r"\Bbb", r"\bold"])
def test_font_alias_script_moves_off_scripted_base(cmd: str) -> None:
    """验证已知字体别名只取一个参数，即使原组已有上标也能完整移动。"""
    source = r"\frac{\left(x}{y^2\right)^" + cmd + "{R}}"
    assert mfr_utils.fix_latex_left_right(source) == r"\frac{\left(x\right)^" + cmd + "{R}}{y^2}"


def test_rejected_script_strips_null_left_delimiter() -> None:
    """验证原地保留可见右分隔符时移除左侧空点，并保留注释及控制词边界。"""
    source = r"{\alpha\left." + r"x}y^2\right\rangle^\customcmd{R}"
    assert mfr_utils.fix_latex_left_right(source) == r"{\alpha x}y^2\rangle^\customcmd{R}"
    source = "{\\left%note\n.x}y^2\\right)^\\customcmd{R}"
    assert mfr_utils.fix_latex_left_right(source) == "{%note\nx}y^2)^\\customcmd{R}"


def test_rejected_script_strips_only_middle_commands_owned_by_pair() -> None:
    """验证去除伸缩定界符时只处理此配对的中间分隔符，嵌套配对仍可独立伸缩。"""
    nested = r"\left[a\middle|b\right]"
    source = r"\frac{\left(x\middle|" + nested + r"\middle.w}{y^2\right)^{\left[3\right]}}"
    assert mfr_utils.fix_latex_left_right(source) == r"\frac{(x|" + nested + r"w}{y^2)^{\left[3\right]}}"


@pytest.mark.parametrize(
    "source",
    [
        r"\def\L{\left(}\def\R{\right)}\L x\R",
        r"\def\R{\right)}\left(\frac12\R",
        r"\def\L{\left x}\right y",
        r"\let\R\right \let\L\left \L(x\R)",
        r"\left({x\right)}\gdef\F{f}",
        r"\left({x\right)}\edef\F{f}",
        r"\left({x\right)}\xdef\F{f}",
        r"\left({x\right)}\newcommand{\F}{f}",
        r"\left({x\right)}\renewcommand{\F}{f}",
        r"\left({x\right)}\providecommand{\F}{f}",
        r"\left({x\right)}\newenvironment{E}{\left(}{\right)}",
        r"\left({x\right)}\renewenvironment{E}{\left(}{\right)}",
        r"\left({x\right)}\DeclareMathOperator{\F}{f}",
    ],
)
def test_left_right_avoids_macro_definitions(source: str) -> None:
    """验证遇到宏定义时保留原文，即使此前已经读到可移动的定界符。"""
    assert mfr_utils.fix_left_right_pairs(source) == source
    assert mfr_utils.fix_latex_left_right(source) == source
    assert mfr_utils.fix_pp_formulanet_latex(source) == source


@pytest.mark.parametrize("prefix", [r"\verb|\def|", "%\\gdef\n", r"\\def", r"\define", r"\url{%20\def}"])
def test_left_right_ignores_inactive_macro_definitions(prefix: str) -> None:
    """验证逐字文本、注释、转义和较长控制词中的宏定义名称不会阻止移动。"""
    assert mfr_utils.fix_left_right_pairs(prefix + r"\left({x\right)}") == prefix + r"\left({x}\right)"
    assert mfr_utils.fix_latex_left_right(prefix + r"\right)") == prefix + ")"


def test_token2str_preserves_limit_arrow_inside_fraction() -> None:
    """验证真实解码入口保留分式极限下标中的箭头和外层定界符。"""
    source = r"\frac { \left( \lim _ { n \rightarrow \infty } a _ { n } \right) } { 2 }"
    tokenizer = SimpleNamespace(decode=lambda token_ids, skip_special_tokens: source)
    processor = SimpleNamespace(tokenizer=tokenizer)
    assert UniMERNetDecode.token2str(processor, [np.array([0, 7, 2, 1])]) == [source]
