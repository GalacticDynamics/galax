"""Rewrite reST markup in docstrings as Markdown, in place.

It edits only docstrings (the string-literal statements that
`rest_markers.count_markers` reads). It converts `.. math::` blocks, `:math:`
roles, reST links, and cross-reference roles such as `:class:` whose target is a
full dotted name. Every other reST marker, a short target such as
`:class:`NFWPotential`` included, is printed as `path:line: marker` and left
for you to convert by hand. Read the diff, then run the strict docs build.

    uv run python scripts/docstrings_to_markdown.py path/to/file.py ...
"""

import ast
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rest_markers import MARKER_RE, docstring_nodes

_MATH_DIRECTIVE = re.compile(r"^([ \t]*)\.\. math::[ \t]*$")
# A role's `\ ` escape is dropped; a `[` right after it gets a space.
_MATH_ROLE = re.compile(r":math:`([^`]+)`(?:\\ )?")
# `:doc:` and `:ref:` have no Markdown equivalent here; they are reported.
_XREF_ROLE = re.compile(
    r":(?:class|func|meth|attr|obj|data|exc|mod):`(~?)(\w+(?:\.\w+)+)`(?:\\ )?"
)
_LINK = re.compile(r"`([^`\n]+?) <([^>\n]+)>`_")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _math_blocks(text: str) -> str:
    """Turn each `.. math::` block into one `$$` block per equation, at its indent."""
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
        if not body or any('"""' in b or "'''" in b for b in body):
            out.append(lines[i])
            i += 1
            continue
        sub = min(_indent(b) for b in body if b.strip())
        pad = " " * base
        out.append(pad + "$$")
        for b in body:
            # A blank line ends an equation: arithmatex needs one per block.
            out += [pad + b[sub:]] if b.strip() else [pad + "$$", "", pad + "$$"]
        out.append(pad + "$$")
        i = j + len(body)
    return "\n".join(out)


def _space_before_bracket(m: re.Match[str], text: str) -> str:
    return text + (" " if m.string[m.end() : m.end() + 1] == "[" else "")


def _xref(m: re.Match[str]) -> str:
    target = m.group(2)
    name = target.rsplit(".", 1)[-1] if m.group(1) else target
    return _space_before_bracket(m, f"[`{name}`][{target}]")


def _convert_docstring(seg: str) -> str:
    seg = _math_blocks(seg)
    seg = _MATH_ROLE.sub(lambda m: _space_before_bracket(m, f"${m.group(1)}$"), seg)
    seg = _XREF_ROLE.sub(_xref, seg)
    return _LINK.sub(r"[\1](\2)", seg)


def _spans(src: str) -> list[tuple[int, int, int]]:
    """Return `(start, end, lineno)` of each docstring in `src`, last first."""
    lines = src.split("\n")
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line) + 1)

    def offset(lineno: int, col: int) -> int:  # `col` counts UTF-8 bytes
        return starts[lineno - 1] + len(lines[lineno - 1].encode()[:col].decode())

    return sorted(
        (
            (
                offset(n.lineno, n.col_offset),
                offset(n.end_lineno, n.end_col_offset),  # type: ignore[arg-type]
                n.lineno,
            )
            for n in docstring_nodes(ast.parse(src))
        ),
        reverse=True,
    )


def convert(source: str, /) -> tuple[str, list[str]]:
    """Return `source` with its docstrings converted, and the markers left.

    Each marker left is `"line: marker"`, with the line in the returned source.
    """
    out = source
    for a, b, _ in _spans(source):
        out = out[:a] + _convert_docstring(out[a:b]) + out[b:]
    left = [
        f"{lineno + out[a : a + m.start()].count(chr(10))}: {m.group().strip()}"
        for a, b, lineno in reversed(_spans(out))
        for m in MARKER_RE.finditer(out[a:b])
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
