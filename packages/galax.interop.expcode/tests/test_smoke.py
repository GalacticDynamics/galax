"""The EXP interop distribution imports and exports its readers."""

import galax.interop.expcode as gxe


def test_public_api() -> None:
    """The readers are the whole public API."""
    assert set(gxe.__all__) == {"exp_units", "load_spherical"}
    assert all(callable(getattr(gxe, name)) for name in gxe.__all__)
