"""Tests for `galax.fields.AbstractScalarField`."""

import equinox as eqx
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.fields as gf


class Toy(gf.AbstractScalarField):
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)

    def __call__(self, xyz, t):
        return jnp.sum(xyz**2, axis=-1)


def test_is_not_an_ode_field() -> None:
    assert not issubclass(gf.AbstractScalarField, gf.AbstractField)
    assert not issubclass(gf.AbstractField, gf.AbstractScalarField)


def test_cannot_instantiate_without_call() -> None:
    class NoCall(gf.AbstractScalarField):
        units: u.AbstractUnitSystem = eqx.field(static=True)

    with pytest.raises(TypeError, match="abstract"):
        NoCall(units=u.unitsystems.galactic)


def test_default_symmetry_is_none() -> None:
    assert Toy(units="galactic").symmetry is gf.Symmetry.NONE


@pytest.mark.parametrize(
    ("declared", "expected"),
    [("spherical", gf.Symmetry.SPHERICAL), (None, gf.Symmetry.NONE)],
)
def test_class_level_symmetry_is_converted(declared, expected) -> None:
    class Declared(Toy):
        symmetry = declared

    assert Declared.symmetry is expected
    assert Declared(units="galactic").symmetry is expected


def test_misspelled_symmetry_fails_when_the_class_is_defined() -> None:
    with pytest.raises(ValueError, match="Unknown symmetry 'sphericl'"):

        class Misspelled(Toy):
            symmetry = "sphericl"


def test_property_symmetry_is_left_alone() -> None:
    class Prop(Toy):
        @property
        def symmetry(self) -> gf.Symmetry:
            return gf.Symmetry.ZREFLECTION

    assert Prop(units="galactic").symmetry is gf.Symmetry.ZREFLECTION
