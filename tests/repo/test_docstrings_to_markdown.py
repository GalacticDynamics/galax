"""`scripts/docstrings_to_markdown.py` rewrites reST markup in docstrings."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).parents[2]

_spec = importlib.util.spec_from_file_location(
    "docstrings_to_markdown", ROOT / "scripts" / "docstrings_to_markdown.py"
)
assert _spec is not None
assert _spec.loader is not None
d2m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d2m)


def test_inline_math() -> None:
    src = 'def f():\n    r"""Give :math:`x^2` and :math:`\\dots`."""\n'
    out, unconverted = d2m.convert(src)
    assert out == 'def f():\n    r"""Give $x^2$ and $\\dots$."""\n'
    assert unconverted == []


def test_math_block_keeps_indent_one_block_per_equation() -> None:
    src = (
        'class A:\n    r"""Head.\n\n    .. math::\n\n'
        "        a = b\n            + c,\n\n        d = e\n\n    Tail.\n"
        '    """\n'
    )
    out, unconverted = d2m.convert(src)
    assert out == (
        'class A:\n    r"""Head.\n\n    $$\n'
        "    a = b\n        + c,\n    $$\n\n    $$\n    d = e\n    $$\n\n    Tail.\n"
        '    """\n'
    )
    assert unconverted == []


def test_math_block_at_docstring_end() -> None:
    src = 'def f():\n    """Head.\n\n    .. math::\n\n        a\n    """\n'
    out, _ = d2m.convert(src)
    assert out == 'def f():\n    """Head.\n\n    $$\n    a\n    $$\n    """\n'


def test_dotted_roles_become_autorefs_short_ones_are_reported() -> None:
    src = (
        'def f():\n    """See :class:`~galax.potential.NFWPotential`,\n'
        "    :func:`galax.potential.gradient` and\n"
        '    :meth:`potential`."""\n'
    )
    out, unconverted = d2m.convert(src)
    assert out == (
        'def f():\n    """See [`NFWPotential`][galax.potential.NFWPotential],\n'
        "    [`galax.potential.gradient`][galax.potential.gradient] and\n"
        '    :meth:`potential`."""\n'
    )
    assert unconverted == ["4: :meth:`"]


def test_comments_and_other_strings_untouched() -> None:
    src = 'x = ":math:`a`"  # :class:`B`\nf(":func:`c`")\n'
    assert d2m.convert(src) == (src, [])


def test_unconvertible_marker_reported_and_left() -> None:
    src = (
        'def f():\n    """Head.\n\n    .. note::\n\n        Careful, see [X1]_.\n'
        '    """\n'
    )
    out, unconverted = d2m.convert(src)
    assert out == src
    assert unconverted == ["4: .. note::", "6: [X1]_"]


def test_role_escapes_and_brackets() -> None:
    src = (
        'def f():\n    r"""m : :class:`~unxt.Quantity`\\ [mass]\n'
        '    or :class:`~unxt.Quantity`[mass], :math:`k`\\ -th."""\n'
    )
    out, _ = d2m.convert(src)
    assert out == (
        'def f():\n    r"""m : [`Quantity`][unxt.Quantity] [mass]\n'
        '    or [`Quantity`][unxt.Quantity] [mass], $k$-th."""\n'
    )


def test_rest_links_become_markdown_links() -> None:
    src = 'def f():\n    """See `the paper <https://e.org/a>`_."""\n'
    assert d2m.convert(src) == (
        'def f():\n    """See [the paper](https://e.org/a)."""\n',
        [],
    )


def test_reported_lines_count_source_lines() -> None:
    src = 'def f():\n    """A\\nB\n\n    .. note:: x"""\n'
    assert d2m.convert(src)[1] == ["4: .. note::"]
