"""Static structural and semantic validator for TradingView Pine Script v6."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field


class PineValidationResult(BaseModel):
    """Structured output of static Pine Script v6 validation."""

    model_config = ConfigDict(extra='forbid')

    valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


_VERSION_RE = re.compile(r'^\s*//@version=(\d+)\s*$')
_DECL_RE = re.compile(r'(?<![A-Za-z0-9_.])(strategy|indicator|library)\s*\(')
_STUDY_RE = re.compile(r'(?<![A-Za-z0-9_.])study\s*\(')
_BARE_SECURITY_RE = re.compile(r'(?<![A-Za-z0-9_.])security\s*\(')
_REQ_SECURITY_RE = re.compile(r'\brequest\.security\s*\(')
_INDEX_SUFFIX_RE = re.compile(r'\[\s*(\d+)\s*\]\s*$')
_DEPRECATED_V4_RE = re.compile(r'(?<![A-Za-z0-9_.])(tostring|iff)\s*\(')


def _strip_comments_and_strings(code: str) -> str:
    """Replace comments and string literal bodies with spaces while preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        if ch == '/' and i + 1 < n and code[i + 1] == '/':
            while i < n and code[i] != '\n':
                out.append(' ')
                i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(quote)
            i += 1
            while i < n:
                c = code[i]
                if c == '\\' and i + 1 < n:
                    out.append(' ')
                    out.append(' ')
                    i += 2
                    continue
                if c == quote:
                    out.append(quote)
                    i += 1
                    break
                out.append('\n' if c == '\n' else ' ')
                i += 1
            continue
        out.append(ch)
        i += 1
    return ''.join(out)


def _check_balanced_delimiters(code: str) -> list[str]:
    """Verify balanced (), [], {} outside comments and string literals."""
    errors: list[str] = []
    matching = {')': '(', ']': '[', '}': '{'}
    stack: list[tuple[str, int]] = []
    line_no = 1
    i = 0
    n = len(code)

    while i < n:
        ch = code[i]
        if ch == '\n':
            line_no += 1
            i += 1
            continue
        if ch == '/' and i + 1 < n and code[i + 1] == '/':
            while i < n and code[i] != '\n':
                i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            start_line = line_no
            i += 1
            closed = False
            while i < n:
                c = code[i]
                if c == '\\' and i + 1 < n:
                    i += 2
                    continue
                if c == quote:
                    closed = True
                    i += 1
                    break
                if c == '\n':
                    line_no += 1
                    break
                i += 1
            if not closed:
                errors.append(f'Unclosed string literal on line {start_line}')
            continue
        if ch in '([{':
            stack.append((ch, line_no))
        elif ch in ')]}':
            if not stack:
                errors.append(f"Unmatched closing delimiter '{ch}' on line {line_no}")
            else:
                opener, open_line = stack.pop()
                if opener != matching[ch]:
                    errors.append(
                        f"Mismatched delimiter '{ch}' on line {line_no} "
                        f"(expected closing for '{opener}' from line {open_line})"
                    )
        i += 1

    for opener, open_line in stack:
        errors.append(f"Unclosed delimiter '{opener}' opened on line {open_line}")
    return errors


def _extract_call_args(text: str, open_paren_idx: int) -> tuple[list[str], int] | None:
    """Extract top-level comma-separated argument strings starting at ``open_paren_idx``."""
    args: list[str] = []
    buf: list[str] = []
    depth = 0
    i = open_paren_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            quote = ch
            buf.append(ch)
            i += 1
            while i < n:
                c = text[i]
                buf.append(c)
                if c == '\\' and i + 1 < n:
                    i += 1
                    buf.append(text[i])
                elif c == quote:
                    break
                i += 1
            i += 1
            continue
        if ch in '([{':
            depth += 1
            if depth > 1:
                buf.append(ch)
        elif ch in ')]}':
            depth -= 1
            if depth == 0:
                arg = ''.join(buf).strip()
                if arg:
                    args.append(arg)
                return args, i
            buf.append(ch)
        elif ch == ',' and depth == 1:
            args.append(''.join(buf).strip())
            buf = []
        elif depth >= 1:
            buf.append(ch)
        i += 1
    return None


def _split_top_level(expr: str) -> list[str]:
    """Split a tuple body like ``a[1], b[1]`` on top-level commas."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in expr:
        if ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
        elif ch == ',' and depth == 0:
            parts.append(''.join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    tail = ''.join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _expression_has_positive_history_offset(expr: str) -> bool:
    """Return True if ``expr`` safely indexes prior bar(s) ``[k]`` with ``k >= 1``."""
    cleaned = expr.strip()
    if cleaned.startswith('[') and cleaned.endswith(']'):
        inner = cleaned[1:-1].strip()
        items = _split_top_level(inner)
        return bool(items) and all(_expression_has_positive_history_offset(item) for item in items)
    match = _INDEX_SUFFIX_RE.search(cleaned)
    if match:
        return int(match.group(1)) >= 1
    return False


class PineV6Validator:
    """Static structural and semantic linter for TradingView Pine Script v6."""

    @classmethod
    def validate(cls, code: str) -> PineValidationResult:
        """Validate Pine Script v6 source code and return structured errors and warnings."""
        errors: list[str] = []
        warnings: list[str] = []

        if not isinstance(code, str) or not code.strip():
            return PineValidationResult(valid=False, errors=['Pine Script source is empty'])

        # 1. Check //@version=6 directive
        version_found: int | None = None
        for line in code.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            m = _VERSION_RE.match(stripped)
            if m:
                version_found = int(m.group(1))
                break
            if not stripped.startswith('//'):
                break

        if version_found is None:
            errors.append('Missing `//@version=6` directive at top of script')
        elif version_found != 6:
            errors.append(f'Expected `//@version=6`, found `//@version={version_found}`')

        # 2. Check balanced delimiters before structural inspection
        errors.extend(_check_balanced_delimiters(code))

        # 3. Strip comments & string bodies for keyword/declaration scans
        masked = _strip_comments_and_strings(code)

        # 4. Declaration check: strategy(...) or indicator(...) (or library(...))
        decls = _DECL_RE.findall(masked)
        if not decls:
            errors.append('Missing valid `strategy(...)` or `indicator(...)` declaration')
        elif 'strategy' in decls and 'indicator' in decls:
            errors.append('Script cannot declare both `strategy(...)` and `indicator(...)`')

        # 5. Deprecated v4/v5 calls
        if _STUDY_RE.search(masked):
            errors.append('Deprecated v4 call `study(...)` found; use `indicator(...)` in Pine v6')
        if _BARE_SECURITY_RE.search(masked):
            errors.append(
                'Deprecated v4 call `security(...)` found; use `request.security(...)` in Pine v6'
            )
        for match in _DEPRECATED_V4_RE.finditer(masked):
            name = match.group(1)
            warnings.append(f'Deprecated v4 function `{name}(...)` detected')

        # 6. Non-repainting MTF guard on request.security(...)
        code_no_comments = '\n'.join(
            re.sub(r'//.*$', '', line) if not line.lstrip().startswith('//@') else ''
            for line in code.splitlines()
        )
        for match in _REQ_SECURITY_RE.finditer(code_no_comments):
            open_paren = match.end() - 1
            extracted = _extract_call_args(code_no_comments, open_paren)
            if extracted is None:
                continue
            args, _ = extracted
            call_text = ', '.join(args)

            # Extract expression arg (3rd positional or expression= kwarg)
            expr_arg: str | None = None
            positional: list[str] = []
            lookahead_arg: str | None = None
            for arg in args:
                if '=' in arg and not arg.lstrip().startswith(('(', '[')):
                    k, _, v = arg.partition('=')
                    key = k.strip()
                    val = v.strip()
                    if key == 'expression':
                        expr_arg = val
                    elif key == 'lookahead':
                        lookahead_arg = val
                else:
                    positional.append(arg)
            if expr_arg is None and len(positional) >= 3:
                expr_arg = positional[2]
            if lookahead_arg is None and len(positional) >= 5:
                lookahead_arg = positional[4]

            uses_lookahead_on = 'barmerge.lookahead_on' in (lookahead_arg or call_text)
            if uses_lookahead_on:
                if expr_arg is None or not _expression_has_positive_history_offset(expr_arg):
                    errors.append(
                        'Repainting MTF guard: `request.security(..., barmerge.lookahead_on)` '
                        'requires historical `[1]` (or `[n>=1]`) indexing on the expression'
                    )
            elif lookahead_arg is None and 'barmerge.lookahead_off' not in call_text:
                warnings.append(
                    '`request.security(...)` omits explicit `barmerge.lookahead_*` mode'
                )

        if 'calc_on_every_tick' in masked and re.search(r'calc_on_every_tick\s*=\s*true', masked):
            warnings.append('`calc_on_every_tick=true` can cause intrabar signal repainting')

        return PineValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)
