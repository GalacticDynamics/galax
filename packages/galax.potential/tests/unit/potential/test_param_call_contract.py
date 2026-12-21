"""A user `AbstractParameter` written to the documented call contract works everywhere.

The contract is the one `pot.params(t)` uses: a time `u.Q` plus, optionally, a
`ustrip` unit. A parameter that insists on a quantity time (``u.ustrip("Myr",
t)`` fails on a bare number) must therefore work wherever a potential uses one,
including as the translation of a `TranslatedPotential` and as the centre of a
`TidalExpansion`.
"""

import functools as ft

import equinox as eqx
import jax
import pytest

import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

import galax.potential as gp

UNITS = u.unitsystem("galactic")
XYZ = u.Q([1.0, 2.0, 3.0], "kpc")
T = u.Q(2.0, "Myr")
E = "kpc2 / Myr2"


class Drift(gp.params.AbstractParameter):
    """A point moving at constant velocity, written to the call contract."""

    v: u.AbstractQuantity = eqx.field(converter=u.Q.from_)

    @ft.partial(jax.jit, static_argnames=("ustrip",))
    def __call__(self, t, *, ustrip=None, **_):
        out = self.v * u.Q(u.ustrip("Myr", t), "Myr")  # needs a Quantity time
        return out if ustrip is None else u.ustrip(AllowValue, ustrip, out)


def _drift() -> Drift:
    return Drift(v=u.Q([0.01, 0.0, -0.02], "kpc / Myr"))


def _kepler() -> gp.KeplerPotential:
    return gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units=UNITS)


def test_user_parameter_as_a_translation() -> None:
    """The potential is the base's at the point shifted by the parameter."""
    base = _kepler()
    pot = gp.TranslatedPotential(base, translation=_drift())

    got = pot.potential(XYZ, T)
    want = base.potential(XYZ - _drift()(T), T)

    assert jnp.allclose(got.ustrip(E), want.ustrip(E), rtol=1e-12)


def test_user_parameter_as_a_tidal_centre() -> None:
    """The expansion is evaluated about the parameter's value at the time."""
    source = gp.TranslatedPotential(_kepler(), translation=u.Q([0.0, 0.0, 50.0], "kpc"))
    kw = {"l_max": 2, "l_min": 2}
    got = gp.ops.TidalExpansion(source, center=_drift(), **kw).potential(XYZ, T)
    want = gp.ops.TidalExpansion(source, center=_drift()(T), **kw).potential(XYZ, T)

    assert jnp.allclose(got.ustrip(E), want.ustrip(E), rtol=1e-12)


@pytest.mark.parametrize("t", [T, 2.0])
def test_params_hands_the_parameter_a_quantity_time(t) -> None:
    """`pot.params` converts a bare time, so even it reaches the user parameter."""
    pot = gp.TranslatedPotential(_kepler(), translation=_drift())
    got = pot.params(t)["translation"]

    assert jnp.allclose(got, jnp.asarray([0.02, 0.0, -0.04]), rtol=1e-12)
