"""The old parameter class names still work, with a warning."""

import pytest

import galax.potential.params as gpp


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("ConstantParameter", "Constant"),
        ("LinearParameter", "Linear"),
        ("CustomParameter", "Custom"),
    ],
)
def test_old_name_is_deprecated_alias(old: str, new: str) -> None:
    with pytest.warns(DeprecationWarning, match=f"use `{new}`"):
        cls = getattr(gpp, old)
    assert cls is getattr(gpp, new)


def test_from_import_of_old_name_warns() -> None:
    with pytest.warns(DeprecationWarning, match="use `Constant`"):
        from galax.potential.params import ConstantParameter  # noqa: F401


def test_unknown_name_still_raises() -> None:
    with pytest.raises(AttributeError):
        gpp.NotAParameter  # noqa: B018
