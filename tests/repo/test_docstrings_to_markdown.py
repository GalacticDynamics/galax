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


def test_type_fields_get_bare_targets_prose_gets_autorefs() -> None:
    # griffe parses a type field as an annotation: it needs a bare dotted name.
    src = (
        'def f():\n    r"""Head, :class:`~unxt.Quantity`[mass].\n\n'
        "    Parameters\n    ----------\n"
        "    m : :class:`~unxt.Quantity`\\ [mass]\n        The mass.\n\n"
        "    Returns\n    -------\n    :class:`~galax.potential.NFW`\n"
        '        See :class:`~galax.potential.NFW`.\n    """\n'
    )
    out, _ = d2m.convert(src)
    assert out == (
        'def f():\n    r"""Head, [`Quantity`][unxt.Quantity] [mass].\n\n'
        "    Parameters\n    ----------\n"
        "    m : unxt.Quantity[mass]\n        The mass.\n\n"
        "    Returns\n    -------\n    galax.potential.NFW\n"
        '        See [`NFW`][galax.potential.NFW].\n    """\n'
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


def test_anonymous_and_wrapped_links() -> None:
    src = 'def f():\n    """See `ADS <https://a.b>`__ and `a long\n    title <https://c.d>`_."""\n'
    assert d2m.convert(src) == (
        'def f():\n    """See [ADS](https://a.b) and [a long\n    title](https://c.d)."""\n',
        [],
    )


def test_targets_without_docs_are_reported() -> None:
    src = (
        'def f():\n    """:class:`~gala.potential.NFWPotential` and\n'
        '    :attr:`AbstractPotential.units`."""\n'
    )
    out, unconverted = d2m.convert(src)
    assert out == src
    assert unconverted == ["2: :class:`", "3: :attr:`"]


def test_non_ascii_before_a_docstring_on_its_line() -> None:
    src = 'x = "é"; """See :math:`a`."""\n'
    assert d2m.convert(src) == ('x = "é"; """See $a$."""\n', [])


def test_reported_lines_follow_earlier_shrunk_docstrings() -> None:
    src = (
        'def f():\n    """A.\n\n    .. math::\n\n\n        a\n    """\n\n\n'
        'def g():\n    """See [X1]_."""\n'
    )
    out, unconverted = d2m.convert(src)
    assert out.split("\n")[10] == '    """See [X1]_."""'
    assert unconverted == ["11: [X1]_"]


def test_equations_with_line_breaks_are_aligned() -> None:
    # Sphinx wrapped these in split; bare `&` in `$$` is a MathJax error.
    src = r'''def f():
    r"""Head.

    .. math::

        a &= b, \\
        c &= d


        e = f
    """
'''
    out, _ = d2m.convert(src)
    assert (
        out
        == r'''def f():
    r"""Head.

    $$
    \begin{aligned}
    a &= b, \\
    c &= d
    \end{aligned}
    $$

    $$
    e = f
    $$
    """
'''
    )


def test_any_role_or_directive_is_reported() -> None:
    src = (
        'def f():\n    r"""Length\\ :sup:`2`.\n\n'
        '    .. versionchanged:: 0.1\n        Text.\n    """\n'
    )
    out, unconverted = d2m.convert(src)
    assert out == src
    assert unconverted == ["2: :sup:`", "4: .. versionchanged::"]


def test_sybil_comments_are_reported() -> None:
    src = (
        'def f():\n    """A.\n\n    .. invisible-code-block: python\n\n'
        '        x = 1\n    """\n'
    )
    assert d2m.convert(src)[1] == ["4: .. invisible-code-block:"]


def test_anonymous_references_are_reported() -> None:
    src = 'def f():\n    """The `contract`__ page.\n\n    __ https://c.d/\n    """\n'
    out, unconverted = d2m.convert(src)
    assert out == src
    assert unconverted == ["2: `contract`__", "4: __"]


def test_escaped_space_after_code_span_is_reported() -> None:
    src = 'def f():\n    r"""Two `Field`\\ s."""\n'
    assert d2m.convert(src) == (src, ["2: `\\"])


def test_simple_tables_are_reported() -> None:
    src = (
        'def f():\n    """A.\n\n    ===== =====\n    a     b\n'
        '    ===== =====\n    """\n'
    )
    assert d2m.convert(src) == (src, ["4: ===== =====", "6: ===== ====="])
