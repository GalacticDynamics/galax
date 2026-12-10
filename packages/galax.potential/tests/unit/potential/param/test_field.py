"""Test :mod:`galax.potential._src.param.core`."""


class ParameterFieldMixin:
    """Test the `galax.potential.ParameterField` class."""


def test_converter_parameter_wraps_a_callable_as_custom():
    """A callable becomes a `params.Custom`, a quantity a `params.Constant`."""
    import unxt as u

    from galax.potential import params
    from galax.potential._src.params.field import converter_parameter

    def mass(t):
        return u.Q(2.0, "Msun") * u.ustrip("Myr", t)

    assert isinstance(converter_parameter(mass), params.Custom)
    assert isinstance(converter_parameter(u.Q(1.0, "Msun")), params.Constant)
