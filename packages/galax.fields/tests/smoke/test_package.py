"""Testing :mod:`galax.fields` module."""

import galax.fields as gf
import galax.fields.utils as gfu


def test_all() -> None:
    """Test the `galax.fields` API."""
    assert set(gf.__all__) == {
        "AbstractField",
        "AbstractScalarField",
        "AbstractSolver",
        "CustomField",
        "Leapfrog",
        "SolveState",
        "Symmetry",
        "common_symmetry",
        "from_invariances",
        "integrate_field",
        "invariances",
        "parse_time_specification",
    }
    for name in gf.__all__:
        assert hasattr(gf, name)


def test_utils_all() -> None:
    """Test the `galax.fields.utils` API."""
    assert set(gfu.__all__) == {"parse_saveat"}
    for name in gfu.__all__:
        assert hasattr(gfu, name)
