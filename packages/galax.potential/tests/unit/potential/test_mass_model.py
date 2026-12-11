"""Tests for `galax.potential.AbstractMassModel`.

Declaring a symmetry as a string, and a misspelling of one, are tested through
the potentials in ``test_symmetry.py``.
"""

import equinox as eqx

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp


class Toy(gp.AbstractMassModel):
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)

    def __call__(self, xyz, t):
        return jnp.sum(xyz**2, axis=-1)


def test_potentials_and_densities_are_mass_models() -> None:
    assert issubclass(gp.AbstractPotential, gp.AbstractMassModel)
    assert issubclass(gp.AbstractDensity, gp.AbstractMassModel)


def test_default_symmetry_is_none() -> None:
    assert Toy(units="galactic").symmetry is gp.Symmetry.NONE


def test_class_level_symmetry_is_converted() -> None:
    class Declared(Toy):
        symmetry = "spherical"

    assert Declared(units="galactic").symmetry is gp.Symmetry.SPHERICAL


def test_property_symmetry_is_left_alone() -> None:
    class Prop(Toy):
        @property
        def symmetry(self) -> gp.Symmetry:
            return gp.Symmetry.ZREFLECTION

    assert Prop(units="galactic").symmetry is gp.Symmetry.ZREFLECTION
