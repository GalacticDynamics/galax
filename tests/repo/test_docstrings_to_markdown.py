"""`scripts/docstrings_to_markdown.py` rewrites reST markup in docstrings."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

_spec = importlib.util.spec_from_file_location(
    "docstrings_to_markdown", ROOT / "scripts" / "docstrings_to_markdown.py"
)
assert _spec is not None
assert _spec.loader is not None
d2m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d2m)

from rest_markers import count_markers  # noqa: E402


def test_inline_math() -> None:
    src = 'def f():\n    r"""Give :math:`x^2` and :math:`\\dots`."""\n'
    out, unconverted = d2m.convert(src)
    assert out == 'def f():\n    r"""Give $x^2$ and $\\dots$."""\n'
    assert unconverted == []


def test_math_block_keeps_indent_and_blank_lines() -> None:
    src = (
        'class A:\n    r"""Head.\n\n    .. math::\n\n'
        "        a = b\n            + c,\n\n        d = e\n\n    Tail.\n"
        '    """\n'
    )
    out, unconverted = d2m.convert(src)
    assert out == (
        'class A:\n    r"""Head.\n\n    $$\n'
        "    a = b\n        + c,\n\n    d = e\n    $$\n\n    Tail.\n"
        '    """\n'
    )
    assert unconverted == []
    assert count_markers(out) == 0


def test_math_block_at_docstring_end() -> None:
    src = 'def f():\n    """Head.\n\n    .. math::\n\n        a\n    """\n'
    out, _ = d2m.convert(src)
    assert out == 'def f():\n    """Head.\n\n    $$\n    a\n    $$\n    """\n'


def test_roles_become_autorefs() -> None:
    src = (
        'def f():\n    """See :class:`~galax.potential.NFWPotential`,\n'
        "    :func:`galax.potential.gradient` and\n"
        '    :meth:`the map <galax.potential.AbstractPotential.potential>`."""\n'
    )
    out, unconverted = d2m.convert(src)
    assert out == (
        'def f():\n    """See [`NFWPotential`][galax.potential.NFWPotential],\n'
        "    [`galax.potential.gradient`][galax.potential.gradient] and\n"
        '    [the map][galax.potential.AbstractPotential.potential]."""\n'
    )
    assert unconverted == []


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


def test_math_block_with_options_reported() -> None:
    src = 'def f():\n    """.. math::\n       :label: eq\n\n       a\n    """\n'
    out, unconverted = d2m.convert(src)
    assert out == src
    assert unconverted == ["2: .. math::"]
