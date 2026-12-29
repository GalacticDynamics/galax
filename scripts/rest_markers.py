"""Find reST markup in docstrings.

Docstrings in galax are Markdown. This module is the one definition of what
counts as leftover reST: roles (`:class:`, `:math:`, ...), directives
(`.. math::`, `.. note::`, ...), citations (`[label]_` and `.. [label]`), reST
links (`` `text <url>`_ ``), anonymous references (`` `text`__ `` with its
`__ url` line), an escaped space after a code span and simple-table borders. A
double-backtick span is valid Markdown, so it is not counted.

Run as a script, it prints the repository-relative paths of the source files
whose docstrings hold reST markup, one per line.
"""

import ast
import re
import sys
import textwrap
from pathlib import Path

_ROLE = r":[a-z]+:`"
# Directives, and the `__ url` line an anonymous reference points to.
_DIRECTIVE = r"^[ \t]*(?:__ |\.\. (?:[a-z-]+::?|\[[\w-]+\]))"
_CITATION = r"\[[\w-]+\]_"
_LINK = r"`[^`]+?\s+<[^>\n]+>`__?"
_REFERENCE = r"(?<!`)`[^`<>\n]+`__(?![\w`])"
_ESCAPE = r"`\\ "  # reST's escaped space after a code span; Markdown has none
_TABLE = r"^[ \t]*=+(?:[ \t]+=+)+[ \t]*$"  # a simple table's border

MARKER_RE = re.compile(
    f"{_ROLE}|{_DIRECTIVE}|{_CITATION}|{_LINK}|{_REFERENCE}|{_ESCAPE}|{_TABLE}",
    re.MULTILINE,
)


def count_markers(source: str, /) -> int:
    """Count reST markers in the string-literal statements of `source`.

    Those are the docstrings of the module, its classes and functions, and the
    attribute docstrings that follow an assignment. Comments and other strings
    are not read.
    """
    tree = ast.parse(textwrap.dedent(source))
    return sum(len(MARKER_RE.findall(node.value)) for node in docstring_nodes(tree))


def docstring_nodes(tree: ast.AST, /) -> list[ast.Constant]:
    """Return the string constants of the string-literal statements in `tree`."""
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ]


def files_with_markers(root: Path, /) -> list[str]:
    """Return the sorted paths, relative to `root`, of sources with reST markup."""
    return sorted(
        path.relative_to(root).as_posix()
        for path in root.glob("packages/*/src/**/*.py")
        if count_markers(path.read_text(encoding="utf-8"))
    )


if __name__ == "__main__":
    sys.stdout.write("".join(f"{p}\n" for p in files_with_markers(Path.cwd())))
