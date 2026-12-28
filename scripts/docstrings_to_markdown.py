"""Rewrite reST markup in docstrings as Markdown.

It edits only docstrings (the string-literal statements that
`rest_markers.count_markers` reads) and converts `.. math::` blocks, `:math:`
roles and cross-reference roles such as `:class:`. Every other reST marker it
finds is printed as `path:line: marker` and left for you to convert by hand.
Read the diff, then run the strict docs build.

    uv run python scripts/docstrings_to_markdown.py path/to/file.py ...
"""

import ast
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rest_markers import MARKER_RE

_MATH_DIRECTIVE = re.compile(r"^([ \t]*)\.\. math::[ \t]*$")
_MATH_ROLE = re.compile(r":math:`([^`]+)`")
_XREF_ROLE = re.compile(r":(?:class|func|meth|attr|obj|data|exc|mod):`([^`]+)`")
_TITLED = re.compile(r"(.+?)\s*<([^>]+)>")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _math_blocks(text: str) -> str:
    """Turn each `.. math::` block in `text` into a `$$` block at its indent."""
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        m = _MATH_DIRECTIVE.match(lines[i])
        if m is None:
            out.append(lines[i])
            i += 1
            continue
        base = len(m.group(1))
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        k = j
        while k < len(lines) and (not lines[k].strip() or _indent(lines[k]) > base):
            k += 1
        body = lines[j:k]
        while body and not body[-1].strip():
            body.pop()
        if (
            not body
            or (j == i + 1 and lines[j].strip().startswith(":"))  # options: by hand
            or any('"""' in b or "'''" in b for b in body)
        ):
            out.append(lines[i])
            i += 1
            continue
        sub = min(_indent(b) for b in body if b.strip())
        pad = " " * base
        out += [pad + "$$"]
        out += [pad + b[sub:] if b.strip() else "" for b in body]
        out += [pad + "$$"]
        i = j + len(body)
    return "\n".join(out)


def _xref(m: re.Match[str]) -> str:
    content = m.group(1)
    if titled := _TITLED.fullmatch(content):
        return f"[{titled.group(1)}][{titled.group(2)}]"
    if content.startswith("~"):
        target = content[1:]
        return f"[`{target.rsplit('.', 1)[-1]}`][{target}]"
    return f"[`{content}`][{content}]"


def convert(source: str, /) -> tuple[str, list[str]]:
    """Return `source` with its docstrings converted, and the markers left.

    Each marker left is `"line: marker"`, with the line in `source`.
    """
    lines = source.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))

    def offset(lineno: int, col: int) -> int:
        line = lines[lineno - 1]
        return starts[lineno - 1] + len(line.encode()[:col].decode())

    def docstrings(src: str) -> list[ast.Constant]:
        return [
            node.value
            for node in ast.walk(ast.parse(src))
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ]

    out = source
    for node in sorted(
        docstrings(source), key=lambda n: (n.lineno, n.col_offset), reverse=True
    ):
        a = offset(node.lineno, node.col_offset)
        b = offset(node.end_lineno, node.end_col_offset)  # type: ignore[arg-type]
        seg = _math_blocks(out[a:b])
        seg = _MATH_ROLE.sub(r"$\1$", seg)
        seg = _XREF_ROLE.sub(_xref, seg)
        out = out[:a] + seg + out[b:]
    left = [
        f"{node.lineno + node.value[: m.start()].count(chr(10))}: {m.group().strip()}"
        for node in sorted(docstrings(out), key=lambda n: (n.lineno, n.col_offset))
        for m in MARKER_RE.finditer(node.value)
    ]
    return out, left


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        path = Path(arg)
        text = path.read_text(encoding="utf-8")
        new, left = convert(text)
        if new != text:
            path.write_text(new, encoding="utf-8")
        for item in left:
            print(f"{path}:{item}")
