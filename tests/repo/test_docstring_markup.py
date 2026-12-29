"""Docstrings are Markdown; reST markup may not spread.

`rest_docstring_files.txt` lists the source files whose docstrings still hold
reST markup (roles such as `:class:`, directives such as `.. math::`, citations
and reST links). The list only shrinks: a file not on it must be Markdown, and a
file on it that no longer has any reST must come off. When you convert a file,
delete its line; regenerate the whole list with

    uv run python scripts/rest_markers.py > tests/repo/rest_docstring_files.txt

only to drop lines, never to add them; a moved or renamed file keeps its line
under its new path.
"""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).parents[2]
ALLOWLIST = Path(__file__).with_name("rest_docstring_files.txt")

_spec = importlib.util.spec_from_file_location(
    "rest_markers", ROOT / "scripts" / "rest_markers.py"
)
assert _spec is not None
assert _spec.loader is not None
rest_markers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rest_markers)


def test_counts_roles_directives_links_and_citations() -> None:
    src = (
        'def f():\n    """See :class:`A`, [X1]_ and `u <http://e.org>`_.\n\n'
        '    .. math::\n\n        x\n    """\n'
    )
    assert rest_markers.count_markers(src) == 4


def test_counts_any_role_directive_reference_escape_and_table() -> None:
    src = (
        'def f():\n    r"""x :sup:`2` and `a\n    link <http://e.org>`__.\n\n'
        "    .. versionchanged:: 1\n\n    .. invisible-code-block: python\n\n"
        "    See `this`__ and ``x``\\ s.\n\n    __ http://e.org\n\n"
        '    ===== =====\n    a     b\n    ===== =====\n    """\n'
    )
    # :sup:, the wrapped link, two directives, `this`__ with its __ line, the
    # escaped space and two table borders
    assert rest_markers.count_markers(src) == 9


def test_ignores_markdown_comments_and_code_spans() -> None:
    src = (
        "# :class:`A` in a comment\nx = 1\n"
        '"""Uses ``a`` and [`B`][galax.B] and $x$."""\n'
    )
    assert rest_markers.count_markers(src) == 0


def test_counts_attribute_docstrings() -> None:
    src = 'class C:\n    a: int\n    """The :math:`a`."""\n'
    assert rest_markers.count_markers(src) == 1


def test_no_rest_outside_allowlist() -> None:
    allowed = set(ALLOWLIST.read_text().split())
    new = [f for f in rest_markers.files_with_markers(ROOT) if f not in allowed]
    assert (
        not new
    ), f"reST markup in files not on {ALLOWLIST.name}; write Markdown: {new}"


def test_allowlist_has_no_clean_files() -> None:
    listed = ALLOWLIST.read_text().split()
    clean = sorted(set(listed) - set(rest_markers.files_with_markers(ROOT)))
    assert (
        not clean
    ), f"remove from {ALLOWLIST.name} (no reST left, or file gone): {clean}"
