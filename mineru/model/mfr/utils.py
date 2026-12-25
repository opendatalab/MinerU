# Copyright (c) Opendatalab. All rights reserved.
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from string import ascii_letters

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
# 遇到逐字文本、注释或宏定义时，源码中的花括号不一定对应最终的分组边界。
_TEX_GROUP_EXCEPTIONS = (r"\verb", "%", "def", "command")
_CIRCLED_SYMBOLS: dict[str, str] = {
    "0": "⓪",
    **{str(i + 1): chr(ord("①") + i) for i in range(20)},
    **{chr(ord("A") + i): chr(ord("Ⓐ") + i) for i in range(26)},
    **{chr(ord("a") + i): chr(ord("ⓐ") + i) for i in range(26)},
    "c": "⊙",  # 保留 PP-FormulaNet 对圆心符号的既有映射。
    "<": "⧀",
    ">": "⧁",
    "=": "⊜",
    "+": "⊕",
    "-": "⊖",
}
_PP_COMMAND_REPLACEMENTS = {
    r"\textell": r"\ell",
    r"\dag": r"\dagger",
    r"\ddag": r"\ddagger",
    r"\Tilde": r"\tilde",
    r"\hdots": r"\cdots",
    r"\pounds": "£",
    r"\textcent": "¢",
    r"\copyright": "©",
    # 离线 MathJax 不提供的符号与重音命令，优先保留原符号。
    r"\P": "¶",
    r"\l": "ł",
    r"\Bar": r"\bar",
    r"\Breve": r"\breve",
    r"\Dot": r"\dot",
    r"\Chi": "Χ",
    r"\textmu": "µ",
    r"\textoneoldstyle": "1",
    r"\sp": "^",
    r"\sb": "_",
    r"\precneq": "⪱",
    r"\succneq": "⪲",
    r"\textlangle": "⟨",
    r"\textrangle": "⟩",
    r"\textbar": "|",
    r"\textless": "<",
    r"\textgreater": ">",
    r"\llangle": r"\langle\!\langle",
    r"\rrangle": r"\rangle\!\rangle",
    r"\textellipsis": "…",
    r"\textquotedblleft": "“",
    r"\textquotedblright": "”",
    r"\slash": "/",
    # 公式编号保留原文，纯排版修饰可退化为空白或默认样式。
    r"\eqno": r"\quad",
    r"\relax": "{}",
    r"\up": " ",
    r"\operatornamewithlimits": r"\operatorname*",
    r"\bigtimes": r"\mathop{\times}",
    r"\/": " ",
    r"\em": "",
    r"\normalfont": "",
    r"\displaylimits": "",
    r"\textsc": "",  # 省略小型大写样式，保留原有参数分组。
    r"\theequation": "{}",  # 独立公式没有文档计数器，保留模型输出的显式编号。
}

# 先消耗成对的换行符，只转换完整的已知控制词，避免误改 \upuparrows 等符号。
_UP_WORD = re.compile(r"\\\\|\\[uU]p[A-Za-z]+")
_LOWER_GREEK = (
    "alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa varkappa lambda mu nu "
    "xi omicron pi varpi rho varrho sigma varsigma tau upsilon phi varphi chi psi omega"
).split()
_UPPER_GREEK = "Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega".split()
_UP_COMMAND_REPLACEMENTS = {
    # 模型输出的 \upDelta 和 upgreek 的 \Updelta 都表示大写字母。
    **{rf"\up{name}": rf"\{name}" for name in _LOWER_GREEK + _UPPER_GREEK},
    **{rf"\Up{name.lower()}": rf"\{name}" for name in _UPPER_GREEK},
    **{rf"\up{letter}": rf"\mathrm{{{letter}}}" for letter in ascii_letters},
    r"\uppartial": r"\partial",
    r"\upmathfrak": r"\mathfrak",
    # 保留积分号的上横线和双竖线的方向，直接去掉 up 会改变符号含义。
    r"\upint": "⨛",
    r"\upmodels": "⫫",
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
    crosses_boundary: bool = False


def fix_left_right_pairs(latex_formula: str) -> str:
    """按花括号深度修复跨组配对，保留可见分隔符所带的上下标。"""
    brace_stack: list[int] = []
    left_stack: list[int] = []
    pairs: list[_DelimiterPair] = []
    middle_spans: dict[int, list[tuple[int, int, bool]]] = {}
    check_boundaries = not any(marker in latex_formula for marker in _TEX_GROUP_EXCEPTIONS)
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
                pair = pairs[left_stack.pop()]
                pair.right = (i, end, len(brace_stack), has_delim)
                # 两个并列脚标的深度相同，但当前分组的左括号出现在 left 命令之后。
                if check_boundaries and brace_stack and pair.left_depth == len(brace_stack) and brace_stack[-1] > pair.left_pos:
                    pair.crosses_boundary = True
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
                    pair.crosses_boundary = True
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

    for idx, pair in enumerate(pairs):
        if pair.right is None:
            continue
        right_pos, right_end, right_depth, right_has_delim = pair.right
        # 跨过单侧环境边界时，保留可见括号；完整包裹内嵌矩阵时保留伸缩。
        if check_boundaries and latex_formula.count(r"\begin{", pair.left_end, right_pos) != latex_formula.count(
            r"\end{", pair.left_end, right_pos
        ):
            pair.crosses_boundary = True
        if pair.left_depth == right_depth and not pair.crosses_boundary:
            close_positions[idx] = right_pos
            continue
        target = find_group_end(latex_formula, pair.left_pos, pair.left_depth)
        # 顶层左命令没有可迁移到的组尾，仅在右定界符落入已闭合的内层分组时原地降级。
        null_right = right_has_delim and latex_formula[right_end - 1] == "."
        nested_right = pair.left_depth == 0 and right_depth > 0 and right_has_delim and not brace_stack
        if target == -1 and not pair.crosses_boundary and not nested_right:
            continue
        has_script = _has_following_script(latex_formula, right_end)
        if nested_right or pair.crosses_boundary or (has_script and right_has_delim and not null_right):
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
ENV_BEGIN_PATTERNS = {env: re.compile(r'\\begin\{' + re.escape(env) + r'\}') for env in ENV_TYPES}
ENV_END_PATTERNS = {env: re.compile(r'\\end\{' + re.escape(env) + r'\}') for env in ENV_TYPES}
ENV_FORMAT_PATTERNS = {env: re.compile(r'\\begin\{' + re.escape(env) + r'\}\{([^}]*)\}') for env in ENV_TYPES}
MATHRING_FONT_ARGUMENT_PATTERN = re.compile(
    r"\\mathring(?!\s*\{)\s*(?P<argument>\\mathrm\s*\{[^{}]*\})"
)

def fix_latex_environments(s: str) -> str:
    """
    检测LaTeX中环境（如array）的\\begin和\\end是否匹配
    1. 如果缺少\\begin标签则在开头添加
    2. 如果缺少\\end标签则在末尾由内到外添加，避免嵌套环境交叉闭合
    """
    # 误用内层环境名称闭合外层 aligned 时，先校正末尾，避免首尾各补一个多余环境。
    if s.startswith(r"\begin{aligned}") and r"\end{aligned}" not in s:
        end = re.search(r"\\end\{([a-zA-Z*]+)\}(?=[.,;]?\s*$)", s)
        if end and end[1] in ENV_TYPES:
            inner = s[len(r"\begin{aligned}") : end.start()]
            if Counter(re.findall(r"\\begin\{([^{}]+)\}", inner)) == Counter(re.findall(r"\\end\{([^{}]+)\}", inner)):
                s = s[: end.start()] + r"\end{aligned}" + s[end.end() :]
    missing_ends: Counter[str] = Counter()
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
                missing_ends[env] = begin_count - end_count

    if missing_ends:
        # 列表首位始终是最内层尚未闭合的环境。
        open_envs: list[str] = []
        for kind, env in re.findall(r"\\(begin|end)\{([a-zA-Z*]+)\}", s):
            if kind == "begin":
                open_envs.insert(0, env)
            elif env in open_envs:
                open_envs.remove(env)
        for env in open_envs:
            if missing_ends[env] > 0:
                missing_ends[env] -= 1
                s += r" \end{" + env + "}"

    return s


def fix_mathring_font_arguments(s: str) -> str:
    """为 mathring 后未分组的 mathrm 参数补充显式花括号。"""

    def _replace(match: re.Match[str]) -> str:
        """把单个 mathrm 字体参数包装成 mathring 的完整参数。"""
        return "\\mathring{" + match.group("argument") + "}"

    return MATHRING_FONT_ARGUMENT_PATTERN.sub(_replace, s)


def remove_up_commands(s: str) -> str:
    """在文本字体修复后转换已知正体字母和符号，保留其他命令与换行。"""
    if r"\up" not in s and r"\Up" not in s:
        return s
    return _UP_WORD.sub(lambda m: _UP_COMMAND_REPLACEMENTS.get(m[0], m[0]), s)


def remove_unsupported_commands(s: str) -> str:
    """只清理完整命令，避免截断 sideset 等合法命令。"""
    return re.sub(
        r"\\(?:lefteqn|boldmath|ensuremath|centering|textsubscript|sides|textsl|emph|protect|null)(?![a-zA-Z])",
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
    """在单层对齐环境内逐格修复孤立花括号，普通公式只修一处不匹配。"""
    begins = s.count(r"\begin{")
    if begins > 1 or begins != s.count(r"\end{") or r"\substack" in s:
        return s
    plain = re.sub(r"\\.", "", s)
    delta = plain.count("}") - plain.count("{")
    if "%" in plain:
        return s
    if not begins and delta == 0:
        # 只略去公式最外层间距命令后的孤立分列符，保留 \matrix{...} 等参数中的分列。
        if plain.count("&") == 1 and r"\begin" not in s:
            prefix = plain.partition("&")[0]
            if prefix.count("{") == prefix.count("}"):
                return re.sub(r"(?<!\\)\\(q?quad)\s*&", r"\\\1 ", s)
        return s
    match = re.search(r"\\begin\{(array|aligned|align\*?)\}(.*?)\\end\{\1\}", s, re.DOTALL)
    if match:
        # 总数相等时，只有整式出现过无配对的右括号才拆格，避免拆开合法的跨行文本。
        if not delta and (match.span() != (0, len(s)) or find_group_end(s, 0, 1) == -1):
            return s
        parts = re.split(r"(\\\\|(?<!\\)&)", match[2])
    elif not begins and abs(delta) == 1:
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


def _repair_missing_second_argument(match: re.Match[str]) -> str:
    """首参数后已到公式或所在分组末尾时只保留首参数，避免误删未分组的第二个参数。"""
    s = match.string
    end = find_group_end(s, match.end(), 1)
    if end == -1:
        return match[0]
    pos = _skip_whitespace(s, end + 1)
    return "{" if pos == len(s) or s[pos] == "}" else match[0]


def fix_pp_formulanet_latex(s: str) -> str:
    """执行 PP-FormulaNet 专用 LaTeX 后处理，不补写 left/right 分隔符。"""
    # 逐字内容中的反斜线和括号都是原文，整式保留以免改写字面命令。
    if r"\verb" in s:
        return s
    # 先跳过成对换行反斜线，优先转带圈 Unicode；其余移除宏名保留分组，避免 MathJax 报错或引入 \enclose。
    s = re.sub(
        r"\\\\|\\(?:text)?circled\s*\{\s*([0-9]{1,2}|[A-Za-z<>=+-])\s*\}",
        lambda m: m[0] if m[0] == r"\\" else _CIRCLED_SYMBOLS.get(m[1], m[0]),
        s,
    )
    s = re.sub(r"\\\\|\\(?:text)?circled(?=\s*\{)", lambda m: m[0] if m[0] == r"\\" else "", s)
    # 先跳过成对的换行反斜线，再按完整控制词转换，预览和导出共用同一份 LaTeX。
    s = re.sub(r"\\\\|\\[A-Za-z]+|\\/", lambda m: _PP_COMMAND_REPLACEMENTS.get(m[0], m[0]), s)
    # 拆开粘连的大写变量、双字母乘积或微分，保留 infty、supset 等完整命令。
    s = re.sub(r"(?<!\\)\\(q?quad|in|to|sup|inf|partial)(?=[A-Z]+(?![A-Za-z]))", r"\\\1 ", s)
    s = re.sub(r"(?<!\\)\\(pi|rangle|q?quad|otimes|Rightarrow)(?=[a-z]{2}(?![A-Za-z]))", r"\\\1 ", s)
    # 合并被拆成两段的双箭头，避免前半段被误作伸缩定界命令。
    s = re.sub(r"(?<!\\)\\(left|right)\\((?:left|right)arrows)(?![A-Za-z])", r"\\\1\2", s)
    # 模型偶尔输出调整括号间距的 TeX 分组指令，退回原有的伸缩括号。
    if r"\aftergroup" in s:
        s = re.sub(r"(?<!\\)\\(?:mathclose\s*\\bgroup|tgroup)(?=\s*(?:\\left\b|[+-]))", " ", s)
        s = re.sub(r"(?<!\\)\\aftergroup(?:\s*\\egroup(?=\s*\\right\b)|(?=\s*[+-]))", " ", s)
    # 缺失空格的表格横线和误加在汉字前的控制符，均保留后面的原字符。
    if r"\begin{array}" in s:
        s = re.sub(r"\\hline(?=[a-zA-Z][(_^&\s])", r"\\hline ", s)
    s = re.sub(r"(?<!\\)\\(?=[\u4e00-\u9fff\ufffd])", "", s)
    # 只在变量分组、函数调用或成对脚标处去掉多余的反斜线，保留其他控制词和文本重音。
    check_groups = not any(marker in s for marker in _TEX_GROUP_EXCEPTIONS)
    if check_groups:
        s = re.sub(r"(?<![\\A-Za-z])\\([Bw])(?=\s*[}(])", r"\1", s)
        s = re.sub(r"(?<!\\)\\\^(?=\s*\{[^{}]*\}\s*_\s*\{)", "^", s)
    # 长双箭头保留上方标记，文本上标独立成组，避免后续脚标挂到空底符上。
    s = re.sub(r"(?<!\\)\\xleftrightarrow(?=\s*\{)", r"\\mathop{\\longleftrightarrow}\\limits^", s)
    s = re.sub(r"(?<!\\)\\textsuperscript\s*(\{[^{}]*\})", r"{{}^\1}", s)
    # 略去无法解析的定界符负间距和缺少长度参数的 hspace，保留后续文本。
    s = re.sub(r"(?<!\\)\\(?:kern\s*[-+]?\s*\\nulldelimiterspace(?![A-Za-z])|hspace\*\s*(?=\\text\b))", " ", s)
    s = re.sub(r"(?<!\\)\\big\s+\\(wedge|vee|cup|cap)(?![a-zA-Z])", r"\\big\1", s)
    # 普通尺寸括号未建立分组，多个 atop 会争用同一个外层分数。
    if s.count(r"\atop") > 1:
        s = re.sub(r"(?<!\\)(\\bigl\s*[\[(])(\s*\w+\s*\\atop\s+\w+\s*)(\\bigr\s*[\])])", r"\1{\2}\3", s)
    # 文本内的重音改用文本命令，保留单词间距；数学模式的 acute 保持原样。
    s = re.sub(r"(?<!\\)(\\text(?:rm|tt|it)?\s*\{[^{}$\\]*)\\acute\s*\{\s*([A-Za-z])\s*\}", r"\1\\'{\2}", s)
    # 文本字体包裹单个命令或数学脚标时，切换到同类数学字体，跳过转义和内嵌公式。
    s = re.sub(
        r"(?<!\\)\\text(rm|tt|it|bf)(?=\s*\{(?:\s*(?:\\tiny\s*)?\\[A-Za-z]+\s*\}|[^{}$\\]*[_^]\s*\{))",
        r"\\math\1",
        s,
    )
    # 文本参数恰好是一个数值等式或科学计数法时，按数学模式渲染。
    s = re.sub(
        r"(?<!\\)\\text\s*(\{[\s()\d.+-]*\\(?:[A-Za-z]+\s*=|times\b)[\s()\d.+-]*(?:\^\s*\{\s*[+-]?\d+\s*\})?\s*\})",
        r"\1",
        s,
    )
    # 只合并被空白隔开的相同上下标标记或定界符尺寸命令。
    s = re.sub(r"(?<!\\)([_^]|\\[bB]igg?)\s+\1(?![A-Za-z])", r"\1", s)
    # 同类脚标之间允许另一个简单异类脚标，重复部分用空底符承载。
    script = r"\s*(?:[A-Za-z0-9|]|\\[A-Za-z]+|\{(?:[^{}]|\{[^{}]*\})*\})\s*"
    s = re.sub(rf"(?<!\\)([_^])({script}(?:(?!\1)[_^]{script})?(?:\\sf\s*)?)(?=\1{script})", r"\1\2{}", s)
    # 换行后仅隔开带明显数学结构的方括号，保留 [3pt] 等可选行距。
    s = re.sub(r"(?<!\\)\\\\(?=\[[^\[\]\n()_^=;]*[()_^=;][^\[\]\n]*\])", r"\\\\{}", s)
    # 整数区间可紧跟公式；单字母方括号仍需分列符或脚标确认。
    s = re.sub(r"(?<!\\)\\\\(?=\[\s*(?:[a-zA-Z]\s*\]\s*(?:,?\s*&|[_^])|[+-]?\d+\s*,\s*[+-]?\d+\s*\]))", r"\\\\{}", s)
    s = _repair_alignment_braces(s)
    # 分组仍失衡或宏定义可能从调用处取参时，不尝试判断是否缺参。
    if check_groups and ("frac" in s or r"\stackrel" in s):
        plain = re.sub(r"\\.", "", s)
        if plain.count("{") == plain.count("}"):
            s = re.sub(r"(?<!\\)\\(?:[dt]?frac|stackrel)\s*\{", _repair_missing_second_argument, s)
    return _apply_shared_latex_repairs(s, fix_delimiter=False)


def _environment_counts(row: list[int]) -> tuple[int, int]:
    r"""在 Plus-M 紧凑词表中按反斜线、控制词、左花括号统计完整的 \begin{ 和 \end{。"""
    words = [word for left, word, right in zip(row, row[1:], row[2:]) if left == 82 and right == 113]
    return words.count(2601), words.count(492)


def _has_replayed_block(row: list[int], tail: list[int]) -> bool:
    """核对尾部整段复现，排除整窗同周期或仍在产生新项的推导。"""
    if len(row) not in (768, REPEAT_HISTORY):
        return False
    # 768 步时仅看短周期交叠，长周期仍须凑齐四次连续复写。
    stop = 129 if len(row) == 768 else len(row) - 256
    for offset in range(33, stop):
        if row[-offset - 256] != tail[0] or row[-offset - 256 : -offset] != tail:
            continue
        if row[offset:] == row[:-offset]:
            return False
        width = 12
        phrases = list(zip(*(row[i:] for i in range(width))))
        added = set(phrases[-512:]) - set(phrases[:-512])
        # 首个检查点只收完全复用；满窗交叠复现时，允许前一段有少量新组合。
        if not added:
            return True
        return len(row) == REPEAT_HISTORY and offset < 256 and len(added) < width and set(phrases[-256:]) <= set(phrases[:-256])
    return False


def has_repeating_tail(row: list[int]) -> bool:
    """检查 Plus-M 已确认的词元，识别中途出现的长周期和夹杂少量变化的密集复读。"""
    if len(row) < 768:
        return False
    tail = row[-256:]
    previous, current = set(row[-768:-256]), set(tail)
    if not current <= previous:
        return False
    # 28 是 &，51 是等号。分列时仅对连续多次切换环境的等式核对完整块，保护矩阵内的重复单元。
    if 28 in row[-128:]:
        return tail.count(51) >= 2 and min(_environment_counts(tail)) >= 2 and _has_replayed_block(row, tail)
    # 模型反复开启数组却不闭合时，缺失的结束命令会持续累积。
    if row.count(2601) >= 16:
        begins, ends = _environment_counts(row)
        if begins - ends >= 16:
            return True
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
    # 变量轮换可能打断固定周期，另查尾段是否整体复现。
    return 28 not in row[-512:] and _has_replayed_block(row, tail)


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
