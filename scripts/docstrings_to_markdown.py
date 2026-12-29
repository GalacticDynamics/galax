"""Rewrite reST markup in docstrings as Markdown, in place.

It edits only docstrings (the string-literal statements that
`rest_markers.count_markers` reads). It converts math (`.. math::` blocks and
`:math:` roles), reST links, and cross-reference roles such as `:class:` whose
target is a full dotted name in a package the docs can link to: an autoref in
prose, the bare name in a numpydoc type field. Every other marker `rest_markers`
recognises, a short target such as `:class:`NFWPotential`` included, is printed
as `path:line: marker` and left for you to convert by hand. Read the diff,
rewrap the lines ruff finds too long, then run the strict docs build.

    uv run python scripts/docstrings_to_markdown.py path/to/file.py ...
"""

import ast
import re
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rest_markers import MARKER_RE, docstring_nodes

_MATH_DIRECTIVE = re.compile(r"^([ \t]*)\.\. math::[ \t]*$")
_MATH_ROLE = re.compile(r":math:`([^`]+)`")
# The roles galax uses with dotted targets. A role's `\ ` escape is dropped.
_XREF_ROLE = re.compile(r":(?:class|func|meth|obj|mod):`(~?)(\w+(?:\.\w+)+)`(?:\\ )?")
# numpydoc sections whose entry lines (at the header's indent) hold types.
_FIELDS = {"Parameters", "Returns"}
_LINK = re.compile(r"`([^`]+?)\s+<([^>\n]+)>`__?")
# `galax` and the packages in `zensical.toml`'s mkdocstrings inventories.
_DOCUMENTED = {
    "galax",
    "numpy",
    "jax",
    "equinox",
    "diffrax",
    "unxt",
    "astropy",
    "scipy",
}


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _equations(body: list[str], pad: str) -> list[str]:
    """One `$$` block per equation; a blank line ends an equation."""
    eqs: list[list[str]] = [[]]
    for b in body:
        if b.strip():
            eqs[-1].append(b)
        elif eqs[-1]:
            eqs.append([])
    out: list[str] = []
    for eq in eqs:
        if any("\\\\" in e for e in eq):  # Sphinx wrapped these in split
            lines = [r"\begin{aligned}", *eq, r"\end{aligned}"]
        else:
            lines = eq
        out += [""] * bool(out) + [pad + x for x in ["$$", *lines, "$$"]]
    return out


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
        out += _equations([b[sub:] for b in body], " " * base)
        i = j + len(body)
    return "\n".join(out)


def _xref(m: re.Match[str], *, is_type: bool) -> str:
    target = m.group(2)
    if target.split(".", 1)[0] not in _DOCUMENTED:
        return m.group(0)  # left, so it is reported
    if is_type:  # griffe parses a type field as an annotation: a bare name
        return target
    name = target.rsplit(".", 1)[-1] if m.group(1) else target
    # A `[` right after the autoref would read as its label: add a space.
    return f"[`{name}`][{target}]" + " " * m.string.startswith("[", m.end())


def _xrefs(seg: str) -> str:
    lines = seg.split("\n")
    fields = None  # the indent of the current field section's entry lines
    for i, line in enumerate(lines):
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if nxt and set(nxt) == {"-"}:  # `line` is a section header
            fields = _indent(line) if line.strip() in _FIELDS else None
        is_type = bool(line.strip()) and _indent(line) == fields
        lines[i] = _XREF_ROLE.sub(partial(_xref, is_type=is_type), line)
    return "\n".join(lines)


def _convert_docstring(seg: str) -> str:
    seg = _math_blocks(seg)
    seg = _MATH_ROLE.sub(r"$\1$", seg)
    seg = _xrefs(seg)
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
    # Read the markers from the converted text: a shrunk docstring moves the
    # lines of every docstring after it.
    left = [
        f"{lineno + out[a : a + m.start()].count('\n')}: {m.group().strip()}"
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
