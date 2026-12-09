"""Tests for `galax.fields.Symmetry` and the invariance helpers."""

import pytest

import galax.fields as gf
from galax.fields._src.symmetry import common_symmetry, from_invariances


@pytest.mark.parametrize("member", list(gf.Symmetry))
def test_roundtrip_through_value(member: gf.Symmetry) -> None:
    """Every member round-trips through its string value."""
    assert gf.Symmetry(member.value) is member
    assert member == member.value


def test_none_is_an_alias() -> None:
    assert gf.Symmetry(None) is gf.Symmetry.NONE


@pytest.mark.parametrize("value", ["axisymmetric", "triaxial", "NONE", ""])
def test_unknown_value_raises(value: str) -> None:
    # The message names the valid values: "axisymmetric" and "triaxial" are
    # the natural guesses, and neither is this vocabulary's word for anything.
    with pytest.raises(ValueError, match="Unknown symmetry") as excinfo:
        gf.Symmetry(value)
    assert "spherical" in str(excinfo.value)


@pytest.mark.parametrize(
    ("invs", "expected"),
    [
        ({"z_reflection"}, "zreflection"),
        # x and y reflections alone are no member, so they are dropped.
        ({"x_reflection", "z_reflection"}, "zreflection"),
        ({"x_reflection", "y_reflection", "z_reflection"}, "plane_reflection"),
    ],
)
def test_from_invariances(invs: set[str], expected: str) -> None:
    assert from_invariances(invs) is gf.Symmetry(expected)


@pytest.mark.parametrize(
    ("symmetries", "expected"),
    [
        (["plane_reflection", "zreflection"], "zreflection"),
        (["plane_reflection", "zrotation_zreflection"], "plane_reflection"),
        (["zrotation", "zreflection"], "none"),
        (["zreflection", "none"], "none"),
        ([], "spherical"),
    ],
)
def test_common_symmetry(symmetries: list[str], expected: str) -> None:
    assert common_symmetry(symmetries) is gf.Symmetry(expected)
