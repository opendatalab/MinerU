# Copyright (c) Opendatalab. All rights reserved.
import re
import unicodedata
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass

_SINGLE_CHAR_DELIMITERS = frozenset("()[]|/.<>⌊⌋⌈⌉⟨⟩⟮⟯⎰⎱")
_CONTROL_WORD = re.compile(r"\\[a-zA-Z]+")
_OPTIONAL_ONE_ARG_SCRIPT_COMMANDS = frozenset({
    r"\sqrt", r"\xrightarrow", r"\xleftarrow", r"\xleftrightarrow", r"\xRightarrow", r"\xLeftarrow", r"\xLeftrightarrow",
})
_ONE_ARG_SCRIPT_COMMANDS = frozenset({
    r"\mathrm", r"\mathbf", r"\mathit", r"\mathsf", r"\mathtt", r"\mathcal", r"\mathscr", r"\mathbb", r"\mathbbm",
    r"\Bbb", r"\bold",
    r"\mathfrak", r"\mathnormal", r"\boldsymbol", r"\bm", r"\text", r"\textrm", r"\textbf", r"\textit", r"\textsf",
    r"\texttt", r"\textnormal", r"\textup", r"\textsl", r"\textsc", r"\operatorname",
    r"\hat", r"\bar", r"\tilde", r"\vec", r"\dot", r"\ddot", r"\dddot", r"\check", r"\breve", r"\acute", r"\grave",
    r"\mathring", r"\widehat", r"\widetilde", r"\overline", r"\underline", r"\overbrace", r"\underbrace",
    r"\overrightarrow", r"\overleftarrow", r"\overleftrightarrow", r"\boxed", r"\cancel", r"\bcancel", r"\xcancel",
    r"\sout", r"\phantom", r"\hphantom", r"\vphantom", r"\substack", r"\pmod", r"\pod",
})
_TWO_ARG_SCRIPT_COMMANDS = frozenset({
    r"\frac", r"\dfrac", r"\tfrac", r"\binom", r"\dbinom", r"\tbinom", r"\overset", r"\underset", r"\stackrel",
})
_OPTIONAL_TWO_ARG_SCRIPT_COMMANDS = frozenset({r"\cfrac", r"\textcolor"})
_ZERO_ARG_SCRIPT_COMMANDS = frozenset({
    r"\alpha", r"\beta", r"\gamma", r"\delta", r"\epsilon", r"\varepsilon", r"\zeta", r"\eta", r"\theta", r"\vartheta",
    r"\iota", r"\kappa", r"\varkappa", r"\lambda", r"\mu", r"\nu", r"\xi", r"\pi", r"\varpi", r"\rho", r"\varrho",
    r"\sigma", r"\varsigma", r"\tau", r"\upsilon", r"\phi", r"\varphi", r"\chi", r"\psi", r"\omega", r"\Gamma",
    r"\Delta", r"\Theta", r"\Lambda", r"\Xi", r"\Pi", r"\Sigma", r"\Upsilon", r"\Phi", r"\Psi", r"\Omega",
    r"\top", r"\bot", r"\perp", r"\prime", r"\star", r"\ast", r"\dagger", r"\ddagger", r"\infty", r"\circ", r"\bullet",
    r"\pm", r"\mp", r"\times", r"\cdot", r"\partial", r"\nabla", r"\ell", r"\hbar", r"\Re", r"\Im", r"\aleph", r"\wp",
    r"\emptyset", r"\varnothing", r"\neg", r"\lnot", r"\flat", r"\natural", r"\sharp", r"\forall", r"\exists",
    r"\triangle", r"\square", r"\diamond", r"\oplus", r"\otimes", r"\ominus", r"\odot", r"\vee", r"\wedge", r"\cup",
    r"\cap", r"\in", r"\not", r"\notin", r"\subset", r"\supset", r"\equiv", r"\sim", r"\approx", r"\cong", r"\propto",
    r"\parallel", r"\angle", r"\degree", r"\dots", r"\ldots", r"\cdots",
})
_OPAQUE_COMMAND = re.compile(r"\\(verb|url|href)(?![a-zA-Z])")
_MACRO_DEF_COMMANDS = frozenset({
    r"\def", r"\gdef", r"\edef", r"\xdef", r"\let",
    r"\newcommand", r"\renewcommand", r"\providecommand", r"\newenvironment", r"\renewenvironment",
    r"\DeclareMathOperator",
})
_ENVIRONMENT_COMMAND = re.compile(r"\\(begin|end)(?![a-zA-Z])")
_CONTROL_SYMBOL_DELIMITERS = frozenset({r"\{", r"\}", r"\|"})
_CONTROL_WORD_DELIMITERS = frozenset({
    r"\langle", r"\rangle", r"\lang", r"\rang", r"\lfloor", r"\rfloor", r"\lceil", r"\rceil",
    r"\lvert", r"\rvert", r"\lVert", r"\rVert", r"\vert", r"\Vert", r"\backslash",
    r"\lbrace", r"\rbrace", r"\lbrack", r"\rbrack", r"\lparen", r"\rparen", r"\lt", r"\gt",
    r"\uparrow", r"\downarrow", r"\updownarrow", r"\Uparrow", r"\Downarrow", r"\Updownarrow",
    r"\uarr", r"\uArr", r"\Uarr", r"\darr", r"\dArr", r"\Darr",
    r"\lgroup", r"\rgroup", r"\lmoustache", r"\rmoustache", r"\arrowvert", r"\Arrowvert", r"\bracevert",
    r"\ulcorner", r"\urcorner", r"\llcorner", r"\lrcorner",
})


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


def _skip_comment(text: str, pos: int) -> int:
    """返回未转义百分号所引注释的下一行起点，无换行时返回文本末尾。"""
    newline = text.find("\n", pos + 1)
    return len(text) if newline == -1 else newline + 1


def _skip_opaque_command(text: str, pos: int) -> int | None:
    """跳过完整的逐字文本或原始网址参数，保留 href 的标签供后续扫描。"""
    word = _OPAQUE_COMMAND.match(text, pos)
    if word is None or is_escaped(text, pos):
        return None
    scan = word.end()
    if word[0] != r"\verb":
        scan = _skip_whitespace(text, scan)
        if not text.startswith("{", scan):
            return None
        depth = 1
        for i in range(scan + 1, len(text)):
            if text[i] == "{" and not is_escaped(text, i):
                depth += 1
            elif text[i] == "}" and not is_escaped(text, i):
                depth -= 1
                if depth == 0:
                    return i + 1
        return None
    if text.startswith("*", scan):
        scan += 1
    if scan == len(text) or text[scan] == "\n":
        return None
    end = text.find(text[scan], scan + 1)
    return end + 1 if end != -1 and text.find("\n", scan + 1, end) == -1 else None


def _skip_trivia(text: str, pos: int) -> int:
    """跳过空白和未转义的 TeX 行注释，返回下一个记号的位置。"""
    pos = _skip_whitespace(text, pos)
    while pos < len(text) and text[pos] == "%" and not is_escaped(text, pos):
        pos = _skip_whitespace(text, _skip_comment(text, pos))
    return pos


def _parse_delimiter_end(latex_formula: str, pos: int) -> int | None:
    """跳过命令后的空白和注释，仅在识别到完整分隔符时返回其结束位置。"""
    scan = _skip_trivia(latex_formula, pos)
    if scan == len(latex_formula):
        return None
    if latex_formula[scan] != "\\":
        return scan + 1 if latex_formula[scan] in _SINGLE_CHAR_DELIMITERS else None
    if scan + 1 == len(latex_formula):
        return None
    if _is_latex_letter(latex_formula[scan + 1]):
        word_end = scan + 2
        while word_end < len(latex_formula) and _is_latex_letter(latex_formula[word_end]):
            word_end += 1
        return word_end if latex_formula[scan:word_end] in _CONTROL_WORD_DELIMITERS else None
    return scan + 2 if latex_formula[scan : scan + 2] in _CONTROL_SYMBOL_DELIMITERS else None


def _match_left_right_command(latex_formula: str, pos: int, *, include_middle: bool = False) -> tuple[str, int, bool] | None:
    """识别未转义的独立定界命令，返回名称、结束位置及分隔符是否有效。"""
    commands = (r"\left", r"\right", r"\middle") if include_middle else (r"\left", r"\right")
    for command in commands:
        if not latex_formula.startswith(command, pos):
            continue
        command_end = pos + len(command)
        if is_escaped(latex_formula, pos) or (
            command_end < len(latex_formula) and _is_latex_letter(latex_formula[command_end])
        ):
            return None
        delimiter_end = _parse_delimiter_end(latex_formula, command_end)
        if delimiter_end is None:
            return command, command_end, False
        return command, delimiter_end, True
    return None


def _iter_left_right_commands(s: str, *, include_middle: bool = False) -> Iterator[tuple[int, str, int, bool]]:
    """按原文顺序遍历定界命令及其分隔符，供补写、计数和移除共用。"""
    simple = "%" not in s and r"\verb" not in s and r"\url" not in s and r"\href" not in s
    i = 0
    while i < len(s):
        if simple:
            i = s.find("\\", i)
            if i == -1:
                break
        elif s[i] == "%" and not is_escaped(s, i):
            i = _skip_comment(s, i)
            continue
        elif s[i] != "\\":
            i += 1
            continue
        elif (end := _skip_opaque_command(s, i)) is not None:
            i = end
            continue
        match = _match_left_right_command(s, i, include_middle=include_middle)
        if match is None:
            i += 1
        else:
            name, end, has_delimiter = match
            yield i, name, end, has_delimiter
            i = end


def _fix_left_right_delimiters(s: str) -> str:
    """在缺少分隔符的命令后插入点，保留相邻空白和其他标记。"""
    parts = []
    start = 0
    for _, _, end, has_delimiter in _iter_left_right_commands(s):
        if not has_delimiter:
            parts.extend((s[start:end], "."))
            start = end
    parts.append(s[start:])
    return "".join(parts)


def _remove_left_right_commands(s: str) -> str:
    """移除数量失衡的定界命令，仅在分隔符为空点时将它一并移除。"""
    parts: list[str] = []

    def append_kept(segment: str) -> None:
        """在删除位置拼接非空原文片段，并保留相邻控制词的边界。"""
        if segment:
            if _is_latex_letter(segment[0]) and _ends_with_control_word(parts):
                parts.append(" ")
            parts.append(segment)

    start = 0
    for pos, name, end, has_delimiter in _iter_left_right_commands(s, include_middle=True):
        append_kept(s[start:pos])
        start = pos + len(name)
        if has_delimiter and s[end - 1] == ".":
            if "%" in s[start:end]:
                append_kept(s[start : end - 1])
            start = end
    append_kept(s[start:])
    return "".join(parts)


def _has_macro_definition(text: str) -> bool:
    """仅在公式的有效控制词中查找宏定义，忽略注释、逐字文本和原始网址。"""
    if not any(command in text for command in _MACRO_DEF_COMMANDS):
        return False
    i = 0
    while i < len(text):
        if text[i] == "%" and not is_escaped(text, i):
            i = _skip_comment(text, i)
            continue
        if text[i] == "\\":
            if (end := _skip_opaque_command(text, i)) is not None:
                i = end
                continue
            word = _CONTROL_WORD.match(text, i)
            if word and word[0] in _MACRO_DEF_COMMANDS and not is_escaped(text, i):
                return True
        i += 1
    return False


def fix_latex_left_right(s: str, fix_delimiter: bool = True) -> str:
    """按需补齐分隔符，修复跨组配对；右命令多出或尚有左命令未闭合时移除定界命令。"""
    if _has_macro_definition(s):
        return s
    if fix_delimiter:
        s = _fix_left_right_delimiters(s)
    balance = 0
    for _, name, _, _ in _iter_left_right_commands(s):
        balance += 1 if name == r"\left" else -1
        if balance < 0:
            return _remove_left_right_commands(s)
    if balance:
        return _remove_left_right_commands(s)
    return fix_left_right_pairs(s)


@dataclass
class _DelimiterPair:
    """记录左命令及其父配对，并在扫描到右命令时补全位置。"""

    left_pos: int
    left_end: int
    left_has_delim: bool
    left_depth: int
    left_group: int
    parent_idx: int | None
    right: tuple[int, int, int, int, bool] | None = None


def _find_exit_to_depth(text: str, pos: int, start_depth: int, target_depth: int) -> int | None:
    """从给定深度向后查找首次退回目标深度的右花括号，返回其后的位置。"""
    depth = start_depth
    i = pos
    while i < len(text):
        char = text[i]
        if char == "%" and not is_escaped(text, i):
            i = _skip_comment(text, i)
            continue
        if char == "\\" and (end := _skip_opaque_command(text, i)) is not None:
            i = end
            continue
        if char == "{" and not is_escaped(text, i):
            depth += 1
        elif char == "}" and not is_escaped(text, i):
            depth -= 1
            if depth == target_depth:
                return i + 1
        i += 1
    return None


def _skip_whitespace(text: str, pos: int) -> int:
    """返回空白之后的首个字符位置，或字符串末尾。"""
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def _optional_script_argument_end(text: str, pos: int, limit: int) -> int | None:
    """查找可选参数的配对方括号，忽略花括号组、注释和原始文本中的方括号。"""
    depth = 1
    i = pos + 1
    while i < limit:
        char = text[i]
        if char == "%" and not is_escaped(text, i):
            i = _skip_comment(text, i)
            continue
        if char == "\\" and (end := _skip_opaque_command(text, i)) is not None:
            i = end
            continue
        if char in "{}[]" and not is_escaped(text, i):
            if char == "{":
                end = _find_exit_to_depth(text, i + 1, 1, 0)
                if end is None:
                    return None
                i = end
                continue
            if char == "}":
                return None
            depth += 1 if char == "[" else -1
            if depth == 0:
                return i + 1
        i += 1
    return None


def _read_required_script_arg(text: str, pos: int, limit: int) -> int | None:
    """读取一个可随上下标移动的必选参数，接受完整分组或含义明确的单个记号。"""
    scan = _skip_trivia(text, pos)
    if scan >= limit:
        return None
    char = text[scan]
    if char == "{":
        arg_end = _find_exit_to_depth(text, scan + 1, 1, 0)
        if arg_end is None or arg_end > limit or any(_iter_left_right_commands(text[scan:arg_end])):
            return None
        return arg_end
    if char == "\\":
        word = _CONTROL_WORD.match(text, scan)
        if word:
            return word.end() if word[0] in _ZERO_ARG_SCRIPT_COMMANDS and word.end() <= limit else None
        return scan + 2 if scan + 1 < limit and text[scan + 1] not in "\\\n" else None
    if char in "}%&^_":
        return None
    arg_end = scan + 1
    while arg_end < limit and unicodedata.combining(text[arg_end]):
        arg_end += 1
    return arg_end


def _control_word_script_end(text: str, word: re.Match[str], limit: int) -> int | None:
    """按上下标控制词的参数个数确定移动终点，参数个数不明时保留原位。"""
    cmd = word[0]
    cursor = word.end()
    if cursor > limit:
        return None
    if cmd in _OPTIONAL_ONE_ARG_SCRIPT_COMMANDS or cmd in _OPTIONAL_TWO_ARG_SCRIPT_COMMANDS:
        scan = _skip_trivia(text, cursor)
        if scan < limit and text[scan] == "[":
            optional_end = _optional_script_argument_end(text, scan, limit)
            if optional_end is None or any(_iter_left_right_commands(text[scan:optional_end])):
                return None
            cursor = optional_end
    if cmd in _TWO_ARG_SCRIPT_COMMANDS or cmd in _OPTIONAL_TWO_ARG_SCRIPT_COMMANDS:
        first_end = _read_required_script_arg(text, cursor, limit)
        return None if first_end is None else _read_required_script_arg(text, first_end, limit)
    if cmd in _ONE_ARG_SCRIPT_COMMANDS or cmd in _OPTIONAL_ONE_ARG_SCRIPT_COMMANDS:
        if cmd == r"\operatorname":
            star_pos = _skip_trivia(text, cursor)
            if star_pos < limit and text[star_pos] == "*":
                cursor = star_pos + 1
        return _read_required_script_arg(text, cursor, limit)
    if cmd in _ZERO_ARG_SCRIPT_COMMANDS:
        return cursor
    return None


def _rejected_script_kinds(text: str, kind: str, word: re.Match[str] | None, limit: int) -> frozenset[str]:
    """跳过原地保留的控制词及其成组参数，识别紧随其后的另一类上下标。"""
    rejected = {kind}
    if word and word[0] not in {r"\left", r"\right", r"\begin", r"\end"}:
        scan = _skip_trivia(text, word.end())
        while scan < limit and text[scan] in "{[":
            if text[scan] == "{":
                end = _find_exit_to_depth(text, scan + 1, 1, 0)
            else:
                end = _optional_script_argument_end(text, scan, limit)
            if end is None or end > limit:
                break
            scan = _skip_trivia(text, end)
        if scan < limit and text[scan] in "^_'":
            rejected.add("^" if text[scan] == "'" else text[scan])
    return frozenset(rejected)


def _extend_attached_scripts(text: str, pos: int, limit: int | None = None) -> tuple[int, frozenset[str]]:
    """返回可随分隔符移动的末尾，以及留在原处的上下标类型。"""
    end = pos
    limit = len(text) if limit is None else min(limit, len(text))
    while end < limit:
        scan = _skip_trivia(text, end)
        if scan >= limit:
            break
        if text[scan] == "'" and not is_escaped(text, scan):
            end = scan + 1
            continue
        if text[scan] not in "^_" or is_escaped(text, scan):
            break
        script_char = text[scan]
        scan = _skip_trivia(text, scan + 1)
        if scan >= limit:
            return end, frozenset({script_char})
        word = _CONTROL_WORD.match(text, scan)
        if word:
            arg_end = _control_word_script_end(text, word, limit)
        else:
            arg_end = _read_required_script_arg(text, scan, limit)
        if arg_end is None:
            return end, _rejected_script_kinds(text, script_char, word, limit)
        end = arg_end
    return end, frozenset()


def _has_preceding_script(text: str, pos: int, script_char: str, *, group_start: int = 0) -> bool:
    """记录有效上下标的范围，从右命令向前检查同一底符上连续附着的上下标。"""
    spans: list[tuple[int, int, str]] = []
    i = group_start
    while i < pos:
        char = text[i]
        if char == "%":
            i = _skip_comment(text, i)
        elif char == "\\":
            word = _CONTROL_WORD.match(text, i)
            i = _skip_opaque_command(text, i) or (word.end() if word else i + 2)
        elif char in "^_'":
            end = i + 1
            if char != "'":
                arg = _skip_trivia(text, end)
                if arg >= pos:
                    break
                if text[arg] == "{":
                    # 原处的分组即使含有独立定界符，仍是完整的上下标。
                    arg_end = _find_exit_to_depth(text, arg + 1, 1, 0)
                elif word := _CONTROL_WORD.match(text, arg):
                    arg_end = _control_word_script_end(text, word, pos)
                    if arg_end is None:
                        next_tok = _skip_trivia(text, word.end())
                        if next_tok == pos or (next_tok < pos and text[next_tok] in "^_'"):
                            # 控制词后紧跟右定界符或另一上下标时，把它计入同一底符的上下标。
                            arg_end = word.end()
                else:
                    arg_end = _read_required_script_arg(text, arg, pos)
                if arg_end is None or arg_end > pos:
                    i = end
                    continue
                end = arg_end
            spans.append((i, _skip_trivia(text, end), "^" if char == "'" else char))
            i = end
        else:
            i += 1
    for start, end, kind in reversed(spans):
        if end != pos:
            break
        if kind == script_char:
            return True
        pos = start
    return False


def fix_left_right_pairs(latex_formula: str) -> str:
    """将跨组配对的右命令及其分隔符移至左命令所在组的末尾。"""
    brace_stack: list[int] = []
    left_stack: list[int] = []
    pairs: list[_DelimiterPair] = []
    command_positions: list[int] = []
    middle_positions: dict[int, set[int]] = {}
    i = 0
    while i < len(latex_formula):
        char = latex_formula[i]
        if char == "%" and not is_escaped(latex_formula, i):
            i = _skip_comment(latex_formula, i)
            continue
        if char == "\\":
            opaque_end = _skip_opaque_command(latex_formula, i)
            if opaque_end is not None:
                i = opaque_end
                continue
            match = _match_left_right_command(latex_formula, i, include_middle=True)
            if match is not None:
                name, end, has_delimiter = match
                current_group = brace_stack[-1] if brace_stack else -1
                if name == r"\left":
                    parent_idx = left_stack[-1] if left_stack else None
                    left_stack.append(len(pairs))
                    pairs.append(_DelimiterPair(i, end, has_delimiter, len(brace_stack), current_group, parent_idx))
                    command_positions.append(i)
                elif name == r"\middle":
                    if left_stack:
                        positions = middle_positions.setdefault(left_stack[-1], set())
                        positions.update(range(i, i + len(name)))
                        if has_delimiter and latex_formula[end - 1] == ".":
                            positions.add(end - 1)
                elif left_stack:
                    pairs[left_stack.pop()].right = (i, end, current_group, len(brace_stack), has_delimiter)
                    command_positions.append(i)
                i = end
                continue
            word = _CONTROL_WORD.match(latex_formula, i)
            if word and not is_escaped(latex_formula, i):
                if word[0] in _MACRO_DEF_COMMANDS:
                    return latex_formula
                i = word.end()
                continue
        elif char == "{" and not is_escaped(latex_formula, i):
            brace_stack.append(i)
        elif char == "}" and brace_stack and not is_escaped(latex_formula, i):
            brace_stack.pop()
        i += 1

    close_positions: list[int | None] = [None] * len(pairs)
    adjustments: list[tuple[int, int, int]] = []
    removed: set[int] = set()
    empty_base_positions: set[int] = set()
    for idx, pair in enumerate(pairs):
        if pair.right is None:
            continue
        right_pos, right_end, right_group, right_depth, right_has_delim = pair.right
        if pair.left_group == right_group:
            close_positions[idx] = right_pos
            continue
        target = find_group_end(latex_formula, pair.left_pos, pair.left_depth)
        if target == -1:
            continue
        ancestor = pair.parent_idx
        while ancestor is not None:
            anc_close = close_positions[ancestor]
            if anc_close is not None and pair.left_pos < anc_close < target:
                target = anc_close
            ancestor = pairs[ancestor].parent_idx
        if target > right_pos:
            # 同组内若还有下一对，优先在退出右命令所在子组时闭合。
            for later_idx in range(idx + 1, len(pairs)):
                later = pairs[later_idx]
                if later.left_pos >= target:
                    break
                if later.left_pos > right_pos and later.left_group == pair.left_group:
                    target = later.left_pos
                    if right_depth > pair.left_depth:
                        exit_pos = _find_exit_to_depth(latex_formula, right_end, right_depth, pair.left_depth)
                        if exit_pos is not None:
                            # 连续花括号可能是同一命令的后续参数，闭合点应越过整个参数组。
                            while exit_pos < target:
                                brace_pos = _skip_trivia(latex_formula, exit_pos)
                                if brace_pos >= target or latex_formula[brace_pos] != "{":
                                    break
                                group_end = _find_exit_to_depth(latex_formula, brace_pos + 1, 1, 0)
                                if group_end is None or group_end > target:
                                    break
                                exit_pos = group_end
                            target = min(target, exit_pos)
                    break
        script_limit = target if target >= right_end else None
        next_idx = bisect_left(command_positions, right_end)
        if next_idx < len(command_positions):
            next_command = command_positions[next_idx]
            script_limit = next_command if script_limit is None else min(script_limit, next_command)
        move_end, rejected = _extend_attached_scripts(latex_formula, right_end, limit=script_limit)
        if any(_has_preceding_script(latex_formula, right_pos, kind, group_start=right_group + 1) for kind in rejected):
            if right_has_delim and latex_formula[right_end - 1] != ".":
                # 可见的右分隔符留作上下标的底符，避免与前一底符已有的上下标冲突。
                removed.update(range(pair.left_pos, pair.left_pos + len(r"\left")))
                if pair.left_has_delim and latex_formula[pair.left_end - 1] == ".":
                    removed.add(pair.left_end - 1)
                removed.update(range(right_pos, right_pos + len(r"\right")))
                removed.update(middle_positions.get(idx, ()))
                continue
            # 空分隔符仍需移动以闭合配对，给留在原处的上下标补上独立底符。
            empty_base_positions.add(right_pos)
        adjustments.append((right_pos, move_end, target))
        close_positions[idx] = target

    if not adjustments and not removed:
        return latex_formula

    # 所有位置均来自原文；移到同一处的右命令保持原有的闭合顺序。
    insertions: dict[int, list[str]] = {}
    for start, end, target in sorted(adjustments):
        removed.update(range(start, end))
        insertions.setdefault(target, []).append(latex_formula[start:end])

    result = []
    needs_boundary_check = False
    for index, char in enumerate(latex_formula):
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
    result.extend(insertions.get(len(latex_formula), ()))
    return "".join(result)


def find_group_end(text: str, pos: int, depth: int) -> int:
    """查找当前组、对齐单元、行或环境的结束位置，仅在最外层闭合时接受文本末尾。"""
    current_depth = depth
    env_depth = 0
    i = pos
    while i < len(text):
        char = text[i]
        if char == "%" and not is_escaped(text, i):
            next_i = _skip_comment(text, i)
            if next_i == len(text):
                return i if depth == 0 and current_depth == 0 and env_depth == 0 else -1
            i = next_i
            continue
        if char == "{" and not is_escaped(text, i):
            current_depth += 1
        elif char == "}" and not is_escaped(text, i):
            current_depth -= 1
            if current_depth < depth:
                return i
        elif char == "\\" and not is_escaped(text, i):
            opaque_end = _skip_opaque_command(text, i)
            if opaque_end is not None:
                i = opaque_end
                continue
            if current_depth == depth and env_depth == 0 and text.startswith(r"\cr", i):
                if i + 3 == len(text) or not _is_latex_letter(text[i + 3]):
                    return i
            if text.startswith(r"\\", i):
                if current_depth == depth and env_depth == 0:
                    return i
                i += 2
                continue
            if (
                current_depth == depth and (match := _ENVIRONMENT_COMMAND.match(text, i))
                and text.startswith("{", _skip_trivia(text, match.end()))
            ):
                if match[1] == "begin":
                    env_depth += 1
                elif env_depth == 0:
                    return i
                else:
                    env_depth -= 1
                i = match.end()
                continue
        elif char == "&" and current_depth == depth and env_depth == 0 and not is_escaped(text, i):
            return i
        i += 1
    return len(text) if depth == 0 and current_depth == 0 and env_depth == 0 else -1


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
    """Remove unnecessary up commands from LaTeX code."""
    UP_PATTERN = re.compile(r'\\up([a-zA-Z]+)')
    s = UP_PATTERN.sub(
        lambda m: m.group(0) if m.group(1) in ["arrow", "downarrow", "lus", "silon"] else f"\\{m.group(1)}", s
    )
    return s


def remove_unsupported_commands(s: str) -> str:
    """Remove unsupported LaTeX commands."""
    COMMANDS_TO_REMOVE_PATTERN = re.compile(
        r'\\(?:lefteqn|boldmath|ensuremath|centering|textsubscript|sides|textsl|textcent|emph|protect|null)')
    s = COMMANDS_TO_REMOVE_PATTERN.sub('', s)
    return s


def _apply_shared_latex_repairs(s: str, *, fix_delimiter: bool) -> str:
    """执行公式识别所需的通用 LaTeX 修复步骤。"""
    s = fix_latex_left_right(s, fix_delimiter=fix_delimiter)
    s = fix_latex_environments(s)
    s = fix_mathring_font_arguments(s)
    s = remove_up_commands(s)
    return remove_unsupported_commands(s)


def fix_pp_formulanet_latex(s: str) -> str:
    """执行 PP-FormulaNet 专用 LaTeX 后处理，不补写 left/right 分隔符。"""
    return _apply_shared_latex_repairs(s, fix_delimiter=False)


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
