"""Smoke tests for `galax.fields.custom_types`."""

import subprocess
import sys

import pytest

import galax.fields.custom_types

NAMES = ("LikeSz0", "RealScalarLike", "Sz0", "SzAny", "SzTime", "Terms")


@pytest.mark.parametrize("name", NAMES)
def test_alias_exists(name):
    assert hasattr(galax.fields.custom_types, name)


@pytest.mark.parametrize(
    "module",
    [
        "galax.fields.custom_types",
        "galax.fields._src.scalar_field",
        "galax.fields._src.symmetry",
    ],
)
def test_imports_no_other_galax_portion(module):
    out = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            (
                f"import sys, {module}; "
                "print(sorted(m for m in sys.modules if m.startswith("
                "('galax.coordinates', 'galax.potential', 'galax.dynamics'))))"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert out.stdout.strip() == "[]"
