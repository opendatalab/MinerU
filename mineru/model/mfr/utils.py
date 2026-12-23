# Copyright (c) Opendatalab. All rights reserved.
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

# 长周期检测最多需要四次拷贝和一个检查间隔，Torch 与 ONNX 共用回看长度。
REPEAT_HISTORY = 1024

_SINGLE_CHAR_DELIMITERS = frozenset("()[]|/.<>⌊⌋⌈⌉⟨⟩⟮⟯⎰⎱")
_CONTROL_SYMBOL_DELIMITERS = frozenset({r"\{", r"\}", r"\|"})
_CONTROL_WORD_DELIMITERS = frozenset({
    r"\langle", r"\rangle", r"\lang", r"\rang", r"\lfloor", r"\rfloor", r"\lceil", r"\rceil",
    r"\lvert", r"\rvert", r"\lVert", r"\rVert", r"\vert", r"\Vert", r"\backslash",
    r"\lbrace", r"\rbrace", r"\lbrack", r"\rbrack", r"\lparen", r"\rparen", r"\lt", r"\gt",
    r"\uparrow", r"\downarrow", r"\updownarrow", r"\Uparrow", r"\Downarrow", r"\Updownarrow",
    r"\uarr", r"\uArr", r"\Uarr", r"\darr", r"\dArr", r"\Darr",
    r"\lgroup", r"\rgroup", r"\lmoustache", r"\rmoustache",
})
_DELIMITERS = _SINGLE_CHAR_DELIMITERS | _CONTROL_SYMBOL_DELIMITERS | _CONTROL_WORD_DELIMITERS
_DELIMITER_TOKEN = re.compile(r"\\[A-Za-z]+|\\.|.", re.DOTALL)
_DELIMITER_COMMAND = re.compile(r"\\(?:left|right|middle)(?![A-Za-z])")
_CIRCLED_SYMBOLS = str.maketrans("0123456789<>=+-", "⓪①②③④⑤⑥⑦⑧⑨⧀⧁⊜⊕⊖")
_PP_COMMAND_REPLACEMENTS = {
    r"\textell": r"\ell",
    r"\dag": r"\dagger",
    r"\ddag": r"\ddagger",
    r"\Tilde": r"\tilde",
    r"\hdots": r"\cdots",
    r"\pounds": "£",
    # 离线 MathJax 不提供的符号与重音命令，优先保留原符号。
    r"\P": "¶",
    r"\Bar": r"\bar",
    r"\Dot": r"\dot",
    r"\Chi": "Χ",
    r"\textmu": "µ",
    r"\textlangle": "⟨",
    r"\textrangle": "⟩",
    r"\textbar": "|",
    r"\textless": "<",
    r"\textgreater": ">",
    r"\textellipsis": "…",
    r"\textquotedblleft": r"\unicode{x201C}",
    r"\textquotedblright": r"\unicode{x201D}",
    r"\slash": "/",
    # 公式编号保留原文，纯排版修饰可退化为空白或默认样式。
    r"\eqno": r"\quad",
    r"\operatornamewithlimits": r"\operatorname*",
    r"\bigtimes": r"\mathop{\times}",
    r"\/": " ",
    r"\em": "",
    r"\normalfont": "",
    r"\displaylimits": "",
    r"\textsc": "",  # 省略小型大写样式，保留原有参数分组。
    r"\theequation": "{}",  # 独立公式没有文档计数器，保留模型输出的显式编号。
}


def _is_latex_letter(char: str) -> bool:
    """判断字符是否属于 LaTeX 控制词使用的 ASCII 字母。"""
    return ("a" <= char <= "z") or ("A" <= char <= "Z")


def _ends_with_control_word(chunks: list[str]) -> bool:
    """逆向检查已输出的末尾字母和连续反斜线，判断是否需要隔开控制词。"""
    tail = (char for chunk in reversed(chunks) for char in reversed(chunk))
    char = next(tail, "")
    if not _is_latex_letter(char):
        return False
    while _is_latex_letter(char):
        char = next(tail, "")
    backslashes = 0
    while char == "\\":
        backslashes += 1
        char = next(tail, "")
    return backslashes % 2 == 1


def _skip_whitespace(text: str, pos: int) -> int:
    """跳过 KaTeX 忽略的 ASCII 空白。"""
    while pos < len(text) and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _has_following_script(text: str, end: int) -> bool:
    """检查分隔符后的首个非空白字符是否为上下标或撇号。"""
    pos = _skip_whitespace(text, end)
    return pos < len(text) and text[pos] in "^_'"


def _parse_delimiter_end(latex_formula: str, pos: int) -> int | None:
    """跳过命令后的空白，仅在识别到完整分隔符时返回其结束位置。"""
    token = _DELIMITER_TOKEN.match(latex_formula, _skip_whitespace(latex_formula, pos))
    return token.end() if token and token[0] in _DELIMITERS else None


def _match_left_right_command(latex_formula: str, pos: int, *, include_middle: bool = False) -> tuple[str, int, bool] | None:
    """识别未转义的独立定界命令，返回名称、结束位置及分隔符是否有效。"""
    match = _DELIMITER_COMMAND.match(latex_formula, pos)
    if not match or (match[0] == r"\middle" and not include_middle) or is_escaped(latex_formula, pos):
        return None
    end = _parse_delimiter_end(latex_formula, match.end())
    return match[0], end or match.end(), end is not None


def _iter_left_right_commands(s: str, *, include_middle: bool = False) -> Iterator[tuple[int, str, int, bool]]:
    """按原文顺序遍历定界命令及其分隔符，供补写、计数和移除共用。"""
    i = 0
    while (i := s.find("\\", i)) != -1:
        match = _match_left_right_command(s, i, include_middle=include_middle)
        if match is None:
            i += 1
        else:
            name, end, has_delimiter = match
            yield i, name, end, has_delimiter
            i = end


def _fix_left_right_delimiters(s: str) -> str:
    """在缺少分隔符的命令后插入点，保留相邻空白和其他标记。"""
    insertions = {end: ["."] for _, _, end, has_delimiter in _iter_left_right_commands(s) if not has_delimiter}
    return _apply_delimiter_edits(s, set(), insertions, set())


def _remove_left_right_commands(s: str) -> str:
    """去掉失衡的定界命令和空分隔符，保留所有可见分隔符。"""
    removed: set[int] = set()
    empty_base_positions: set[int] = set()
    open_lefts = 0
    for pos, name, end, has_delimiter in _iter_left_right_commands(s, include_middle=True):
        if name == r"\left":
            open_lefts += 1
        elif name == r"\right":
            open_lefts = max(0, open_lefts - 1)
        elif open_lefts == 0:
            continue
        is_same_line_null = has_delimiter and s[end - 1] == "." and "\n" not in s[pos:end]
        stop = end if is_same_line_null else pos + len(name)
        if is_same_line_null and _has_following_script(s, end):
            empty_base_positions.add(pos)
        removed.update(range(pos, stop))
    return _apply_delimiter_edits(s, removed, {}, empty_base_positions)


def fix_latex_left_right(s: str, fix_delimiter: bool = True) -> str:
    """按需补齐分隔符；数量失衡时移除定界命令，否则修复跨组配对。"""
    if fix_delimiter:
        s = _fix_left_right_delimiters(s)
    balance = 0
    for _, name, _, _ in _iter_left_right_commands(s):
        balance += 1 if name == r"\left" else -1
        # 对齐环境中，前一行多出的右命令不能由后续行的左命令抵消。
        if balance < 0 and s.lstrip().startswith(r"\begin{"):
            return _remove_left_right_commands(s)
    return _remove_left_right_commands(s) if balance else fix_left_right_pairs(s)


@dataclass
class _DelimiterPair:
    """保存左命令及父配对索引，遇到右命令时记录其位置和深度。"""

    left_pos: int
    left_end: int
    left_has_delim: bool
    left_depth: int
    parent_idx: int | None
    right: tuple[int, int, int, bool] | None = None
    crosses_alignment: bool = False


def fix_left_right_pairs(latex_formula: str) -> str:
    """按花括号深度修复跨组配对，保留可见分隔符所带的上下标。"""
    brace_stack: list[int] = []
    left_stack: list[int] = []
    pairs: list[_DelimiterPair] = []
    middle_spans: dict[int, list[tuple[int, int, bool]]] = {}
    i = 0
    while i < len(latex_formula):
        char = latex_formula[i]
        if char == "\\" and (match := _match_left_right_command(latex_formula, i, include_middle=True)):
            name, end, has_delim = match
            if name == r"\left":
                parent = left_stack[-1] if left_stack else None
                left_stack.append(len(pairs))
                pairs.append(_DelimiterPair(i, end, has_delim, len(brace_stack), parent))
            elif left_stack and name == r"\middle":
                middle_spans.setdefault(left_stack[-1], []).append((i, end, has_delim))
            elif left_stack:
                pairs[left_stack.pop()].right = (i, end, len(brace_stack), has_delim)
            i = end
            continue
        if char == "{" and not is_escaped(latex_formula, i):
            brace_stack.append(i)
        elif char == "}" and brace_stack and not is_escaped(latex_formula, i):
            brace_stack.pop()
        elif char == "&" and left_stack and not is_escaped(latex_formula, i):
            # 同一层的 & 也会切断配对。遇到内嵌环境时，保留包在整个矩阵外的定界符。
            last_begin = latex_formula.rfind(r"\begin{", 0, i)
            for idx in left_stack:
                pair = pairs[idx]
                if pair.left_depth > len(brace_stack) or (
                    pair.left_depth == len(brace_stack) and 0 <= last_begin < pair.left_pos
                ):
                    pair.crosses_alignment = True
        i += 1

    close_positions: list[int | None] = [None] * len(pairs)
    adjustments: list[tuple[int, int, int]] = []
    removed: set[int] = set()
    empty_base_positions: set[int] = set()

    def strip_command(pos: int, name: str, end: int, has_delim: bool) -> None:
        """移除伸缩命令和空点，留下原位的可见分隔符与空白。"""
        removed.update(range(pos, pos + len(name)))
        if has_delim and latex_formula[end - 1] == ".":
            removed.add(end - 1)
            if _has_following_script(latex_formula, end):
                empty_base_positions.add(pos)

    check_environments = r"\verb" not in latex_formula and "%" not in latex_formula
    for idx, pair in enumerate(pairs):
        if pair.right is None:
            continue
        right_pos, right_end, right_depth, right_has_delim = pair.right
        # 跨过单侧环境边界时，保留可见括号；完整包裹内嵌矩阵时保留伸缩。
        if check_environments and latex_formula.count(r"\begin{", pair.left_end, right_pos) != latex_formula.count(
            r"\end{", pair.left_end, right_pos
        ):
            pair.crosses_alignment = True
        if pair.left_depth == right_depth and not pair.crosses_alignment:
            close_positions[idx] = right_pos
            continue
        target = find_group_end(latex_formula, pair.left_pos, pair.left_depth)
        # 顶层左命令没有可迁移到的组尾，仅在右定界符落入已闭合的内层分组时原地降级。
        null_right = right_has_delim and latex_formula[right_end - 1] == "."
        nested_right = pair.left_depth == 0 and right_depth > 0 and right_has_delim and not brace_stack
        if target == -1 and not pair.crosses_alignment and not nested_right:
            continue
        has_script = _has_following_script(latex_formula, right_end)
        if nested_right or pair.crosses_alignment or (has_script and right_has_delim and not null_right):
            strip_command(pair.left_pos, r"\left", pair.left_end, pair.left_has_delim)
            strip_command(right_pos, r"\right", right_end, right_has_delim)
            for pos, end, has_delim in middle_spans.get(idx, ()):
                strip_command(pos, r"\middle", end, has_delim)
            continue
        if has_script:
            empty_base_positions.add(right_pos)

        ancestor = pair.parent_idx
        while ancestor is not None:
            anc_close = close_positions[ancestor]
            if anc_close is not None and pair.left_pos < anc_close < target:
                target = anc_close
            for mid_pos, _, _ in middle_spans.get(ancestor, ()):
                if pair.left_pos < mid_pos < target:
                    target = mid_pos
            ancestor = pairs[ancestor].parent_idx
        if target > right_pos:
            for later in pairs[idx + 1 :]:
                if later.left_pos >= target:
                    break
                if later.left_pos > right_pos and later.left_depth == pair.left_depth:
                    target = later.left_pos
                    break

        adjustments.append((right_pos, right_end, target))
        close_positions[idx] = target
        for pos, end, has_delim in middle_spans.get(idx, ()):
            if pos >= target:
                strip_command(pos, r"\middle", end, has_delim)

    insertions: dict[int, list[str]] = {}
    for start, end, target in sorted(adjustments):
        removed.update(range(start, end))
        insertions.setdefault(target, []).append(latex_formula[start:end])
    return _apply_delimiter_edits(latex_formula, removed, insertions, empty_base_positions)


def _apply_delimiter_edits(s: str, removed: set[int], insertions: dict[int, list[str]], empty_base_positions: set[int]) -> str:
    """按原文坐标应用修改，防止删除命令后相邻字母并入前一个控制词。"""
    if not removed and not insertions:
        return s
    result: list[str] = []
    needs_boundary_check = False
    for index, char in enumerate(s):
        if index in insertions:
            result.extend(insertions[index])
            needs_boundary_check = True
        if index in empty_base_positions:
            result.append("{}")
        if index in removed:
            needs_boundary_check = True
            continue
        if needs_boundary_check and _is_latex_letter(char) and _ends_with_control_word(result):
            result.append(" ")
        result.append(char)
        needs_boundary_check = False
    result.extend(insertions.get(len(s), ()))
    return "".join(result)


def find_group_end(text: str, pos: int, depth: int) -> int:
    """查找左命令所在组的右花括号，顶层和未闭合组返回 -1。"""
    if depth == 0:
        return -1
    current_depth = depth
    for i in range(pos, len(text)):
        if text[i] == "{" and not is_escaped(text, i):
            current_depth += 1
        elif text[i] == "}" and not is_escaped(text, i):
            current_depth -= 1
            if current_depth < depth:
                return i
    return -1

def is_escaped(text: str, pos: int) -> bool:
    """检查字符是否被转义"""
    backslash_count = 0
    j = pos - 1
    while j >= 0 and text[j] == '\\':
        backslash_count += 1
        j -= 1

    return backslash_count % 2 == 1


# 常见的在KaTeX/MathJax中可用的数学环境
ENV_TYPES = ['array', 'matrix', 'pmatrix', 'bmatrix', 'vmatrix',
             'Bmatrix', 'Vmatrix', 'cases', 'aligned', 'gathered', 'align', 'align*']
ENV_BEGIN_PATTERNS = {env: re.compile(r'\\begin\{' + env + r'\}') for env in ENV_TYPES}
ENV_END_PATTERNS = {env: re.compile(r'\\end\{' + env + r'\}') for env in ENV_TYPES}
ENV_FORMAT_PATTERNS = {env: re.compile(r'\\begin\{' + env + r'\}\{([^}]*)\}') for env in ENV_TYPES}
MATHRING_FONT_ARGUMENT_PATTERN = re.compile(
    r"\\mathring(?!\s*\{)\s*(?P<argument>\\mathrm\s*\{[^{}]*\})"
)

def fix_latex_environments(s: str) -> str:
    """
    检测LaTeX中环境（如array）的\\begin和\\end是否匹配
    1. 如果缺少\\begin标签则在开头添加
    2. 如果缺少\\end标签则在末尾添加
    """
    # 误用内层环境名称闭合外层 aligned 时，先校正末尾，避免首尾各补一个多余环境。
    if s.startswith(r"\begin{aligned}") and r"\end{aligned}" not in s:
        end = re.search(r"\\end\{([a-zA-Z*]+)\}(?=[.,;]?\s*$)", s)
        if end and end[1] in ENV_TYPES:
            inner = s[len(r"\begin{aligned}") : end.start()]
            if Counter(re.findall(r"\\begin\{([^{}]+)\}", inner)) == Counter(re.findall(r"\\end\{([^{}]+)\}", inner)):
                s = s[: end.start()] + r"\end{aligned}" + s[end.end() :]
    for env in ENV_TYPES:
        begin_count = len(ENV_BEGIN_PATTERNS[env].findall(s))
        end_count = len(ENV_END_PATTERNS[env].findall(s))

        if begin_count != end_count:
            if end_count > begin_count:
                format_match = ENV_FORMAT_PATTERNS[env].search(s)
                default_format = '{c}' if env == 'array' else ''
                format_str = '{' + format_match.group(1) + '}' if format_match else default_format

                missing_count = end_count - begin_count
                begin_command = '\\begin{' + env + '}' + format_str + ' '
                s = begin_command * missing_count + s
            else:
                missing_count = begin_count - end_count
                s = s + (' \\end{' + env + '}') * missing_count

    return s


def fix_mathring_font_arguments(s: str) -> str:
    """为 mathring 后未分组的 mathrm 参数补充显式花括号。"""

    def _replace(match: re.Match[str]) -> str:
        """把单个 mathrm 字体参数包装成 mathring 的完整参数。"""
        return "\\mathring{" + match.group("argument") + "}"

    return MATHRING_FONT_ARGUMENT_PATTERN.sub(_replace, s)


def remove_up_commands(s: str) -> str:
    """去掉希腊字母的正体前缀，保留箭头、鱼叉等完整控制词。"""
    keep = {"arrow", "downarrow", "uparrows", "lus", "silon", "harpoonleft", "harpoonright"}
    return re.sub(r"\\up([a-zA-Z]+)", lambda m: m[0] if m[1] in keep else f"\\{m[1]}", s)


def remove_unsupported_commands(s: str) -> str:
    """只清理完整命令，避免截断 sideset 等合法命令。"""
    return re.sub(
        r"\\(?:lefteqn|boldmath|ensuremath|centering|textsubscript|sides|textsl|textcent|emph|protect|null)(?![a-zA-Z])",
        "",
        s,
    )


def _apply_shared_latex_repairs(s: str, *, fix_delimiter: bool) -> str:
    """执行公式识别所需的通用 LaTeX 修复步骤。"""
    s = fix_latex_left_right(s, fix_delimiter=fix_delimiter)
    s = fix_latex_environments(s)
    s = fix_mathring_font_arguments(s)
    s = remove_up_commands(s)
    return remove_unsupported_commands(s)


def _repair_alignment_braces(s: str) -> str:
    """在单层对齐环境内逐格修复孤立花括号，普通公式只移除唯一多余的右括号。"""
    begins = s.count(r"\begin{")
    if begins > 1 or begins != s.count(r"\end{") or r"\substack" in s or r"\verb" in s:
        return s
    plain = re.sub(r"\\.", "", s)
    delta = plain.count("}") - plain.count("{")
    if delta == 0 or "%" in plain:
        return s
    match = re.search(r"\\begin\{(array|aligned|align\*?)\}(.*?)\\end\{\1\}", s, re.DOTALL)
    if match:
        parts = re.split(r"(\\\\|(?<!\\)&)", match[2])
    elif not begins and delta == 1:
        parts = [s]
    else:
        return s
    for i in range(0, len(parts), 2):
        cell = parts[i]
        depth = 0
        extra = []
        for token in re.finditer(r"\\.|[{}]", cell):
            if token[0] == "{":
                depth += 1
            elif token[0] == "}":
                if depth:
                    depth -= 1
                else:
                    extra.append(token.start())
        if depth + len(extra) == 1:
            parts[i] = cell + "}" if depth else cell[: extra[0]] + cell[extra[0] + 1 :]
    return s[: match.start(2)] + "".join(parts) + s[match.end(2) :] if match else parts[0]


def fix_pp_formulanet_latex(s: str) -> str:
    """执行 PP-FormulaNet 专用 LaTeX 后处理，不补写 left/right 分隔符。"""
    s = s.replace(r"\textcircled{c}", "⊙")
    # 优先使用有对应圈号的单字符，其他带圈参数交给 MathJax 的 enclose。
    s = re.sub(r"(?<!\\)\\textcircled\s*\{\s*([0-9<>=+-])\s*\}", lambda m: m[1].translate(_CIRCLED_SYMBOLS), s)
    s = re.sub(r"(?<!\\)\\(?:text)?circled(?=\s*\{)", r"\\enclose{circle}", s)
    # 先跳过成对的换行反斜线，再按完整控制词转换，预览和导出共用同一份 LaTeX。
    s = re.sub(r"\\\\|\\[A-Za-z]+|\\/", lambda m: _PP_COMMAND_REPLACEMENTS.get(m[0], m[0]), s)
    # 缺失空格的表格横线和误加在汉字前的控制符，均保留后面的原字符。
    if r"\begin{array}" in s:
        s = re.sub(r"\\hline(?=[a-zA-Z][(_^&\s])", r"\\hline ", s)
    s = re.sub(r"(?<!\\)\\(?=[\u4e00-\u9fff\ufffd])", "", s)
    # 长双箭头保留上方标记，文本上标独立成组，避免后续脚标挂到空底符上。
    s = re.sub(r"(?<!\\)\\xleftrightarrow(?=\s*\{)", r"\\mathop{\\longleftrightarrow}\\limits^", s)
    s = re.sub(r"(?<!\\)\\textsuperscript\s*(\{[^{}]*\})", r"{{}^\1}", s)
    # 略去无法解析的定界符负间距和缺少长度参数的 hspace，保留后续文本。
    s = re.sub(r"(?<!\\)\\(?:kern\s*[-+]?\s*\\nulldelimiterspace(?![A-Za-z])|hspace\*\s*(?=\\text\b))", " ", s)
    s = re.sub(r"(?<!\\)\\big\s+\\(wedge|vee|cup|cap)(?![a-zA-Z])", r"\\big\1", s)
    # 文本参数恰好是一个数值等式或科学计数法时，按数学模式渲染。
    s = re.sub(
        r"(?<!\\)\\text\s*(\{[\s()\d.+-]*\\(?:[A-Za-z]+\s*=|times\b)[\s()\d.+-]*(?:\^\s*\{\s*[+-]?\d+\s*\})?\s*\})",
        r"\1",
        s,
    )
    # 只合并被空白隔开的相同上下标标记或定界符尺寸命令。
    s = re.sub(r"(?<!\\)([_^]|\\[bB]igg?)\s+\1(?![A-Za-z])", r"\1", s)
    # 同类脚标之间允许另一个简单异类脚标，重复部分用空底符承载。
    s = re.sub(r"(?<!\\)([_^])(\s*\{[^{}]*\}\s*(?:(?!\1)[_^]\s*\{[^{}]*\}\s*)?)(?=\1\s*\{)", r"\1\2{}", s)
    # 换行后仅隔开带明显数学结构的方括号，保留 [3pt] 等可选行距。
    s = re.sub(r"(?<!\\)\\\\(?=\[[^\[\]\n()_^=;]*[()_^=;][^\[\]\n]*\])", r"\\\\{}", s)
    # [v] 或 [-1,+1] 紧跟分列符或脚标时也属于公式内容。
    s = re.sub(r"(?<!\\)\\\\(?=\[\s*(?:[a-zA-Z]|[+-]?\d+\s*,\s*[+-]?\d+)\s*\]\s*(?:,?\s*&|[_^]))", r"\\\\{}", s)
    return _apply_shared_latex_repairs(_repair_alignment_braces(s), fix_delimiter=False)


def has_repeating_tail(row: list[int]) -> bool:
    """检查 Plus-M 已确认的词元，识别中途出现的长周期和夹杂少量变化的密集复读。"""
    # 紧凑词表中 28 是 &。稀疏矩阵会连续输出相同的零元素，仍在分列时保留原有判断。
    if len(row) < 768 or 28 in row[-128:]:
        return False
    tail = row[-256:]
    previous, current = set(row[-768:-256]), set(tail)
    if not current <= previous:
        return False
    # 词元种类至少减半，且同一段 8 个词元在尾窗中出现至少 16 次。
    if len(current) * 2 <= len(previous):
        counts = Counter(zip(*(tail[i:] for i in range(8))))
        # 单个模板高频出现时，下标仍可能逐项递增，要求整个尾窗的片段也足够集中。
        if len(counts) <= 128 and max(counts.values()) >= 16:
            return True
    # 连续重复至少 512 步且覆盖四个完整周期。再回看一个检查间隔，避免刚错过检查点就丢失前缀。
    for period in range(33, 192):
        if row[-1] != row[-1 - period]:
            continue
        span = max(512, 4 * period)
        recent = row[-span:]
        if recent[period:] != recent[:-period]:
            continue
        history = row[-(span + 256) :]
        if history[period:] != history[:-period]:
            return True
    # 变量轮换可能打断固定周期。整段原样复现且后两段的所有 12 词元片段均出现过才停止。
    if len(row) < REPEAT_HISTORY or 28 in row[-512:]:
        return False
    for offset in range(256, REPEAT_HISTORY - 256):
        if row[-offset - 256] != tail[0] or row[-offset - 256 : -offset] != tail:
            continue
        if row[offset:] == row[:-offset]:
            return False
        phrases = list(zip(*(row[i:] for i in range(12))))
        return set(phrases[-512:]) <= set(phrases[:-512])
    return False


def largest_power_of_two_leq(value: int) -> int:
    if value < 1:
        return 0
    return 2 ** (value.bit_length() - 1)


def get_mfr_effective_batch_size(num_items: int, requested_batch_size: int) -> int:
    return min(
        requested_batch_size,
        largest_power_of_two_leq(max(1, num_items)),
    )


def get_mfr_min_dynamic_batch_size(requested_batch_size: int) -> int:
    return max(16, requested_batch_size // 4)


def finalize_mfr_batch_groups(
    batch_groups: list[list[int]],
    total_count: int,
    requested_batch_size: int,
) -> list[list[int]]:
    """整理 MFR batch 分组，避免尾部大面积公式被重新合并成超大 batch。"""
    if not batch_groups:
        return []

    if len(batch_groups) == 1:
        if total_count <= 1 or requested_batch_size <= total_count:
            return batch_groups

        first_group_size = largest_power_of_two_leq(total_count - 1)
        if first_group_size < 1:
            return batch_groups

        source_group = batch_groups[0]
        first_group = source_group[:first_group_size]
        second_group = source_group[first_group_size:]
        if not first_group or not second_group:
            return batch_groups
        return [first_group, second_group]

    min_dynamic_batch_size = get_mfr_min_dynamic_batch_size(requested_batch_size)
    while len(batch_groups) >= 3 and len(batch_groups[-1]) < len(batch_groups[-2]):
        tail_merge_limit = min(
            requested_batch_size,
            max(len(batch_groups[-2]), min_dynamic_batch_size),
        )
        # 尾部通常聚集最大面积公式，合并后超过安全上限会造成最后 batch 显存峰值过高。
        if len(batch_groups[-2]) + len(batch_groups[-1]) > tail_merge_limit:
            break
        tail_group = batch_groups.pop()
        batch_groups[-1].extend(tail_group)

    return batch_groups


def build_mfr_batch_groups(sorted_areas: list[int], requested_batch_size: int) -> list[list[int]]:
    if not sorted_areas:
        return []

    total_count = len(sorted_areas)
    effective_batch_size = get_mfr_effective_batch_size(
        total_count,
        requested_batch_size,
    )
    if effective_batch_size < 1:
        return []

    min_dynamic_batch_size = get_mfr_min_dynamic_batch_size(requested_batch_size)
    batch_groups = []
    if total_count < min_dynamic_batch_size:
        batch_groups.append(list(range(total_count)))
        return finalize_mfr_batch_groups(
            batch_groups,
            total_count,
            requested_batch_size,
        )

    base_mean_area = sum(sorted_areas[:effective_batch_size]) / effective_batch_size
    cursor = 0

    while cursor < total_count:
        remaining_count = total_count - cursor
        if remaining_count < min_dynamic_batch_size:
            batch_groups.append(list(range(cursor, total_count)))
            break

        probe_size = min(effective_batch_size, remaining_count)
        current_mean_area = sum(sorted_areas[cursor : cursor + probe_size]) / probe_size
        ratio = 1 if base_mean_area <= 0 else current_mean_area / base_mean_area

        candidate_batch_size = effective_batch_size
        threshold = 4
        while (
            ratio >= threshold
            and candidate_batch_size // 2 >= min_dynamic_batch_size
        ):
            candidate_batch_size //= 2
            threshold *= 2

        candidate_batch_size = min(
            candidate_batch_size,
            largest_power_of_two_leq(remaining_count),
        )
        batch_groups.append(list(range(cursor, cursor + candidate_batch_size)))
        cursor += candidate_batch_size

    return finalize_mfr_batch_groups(
        batch_groups,
        total_count,
        requested_batch_size,
    )
