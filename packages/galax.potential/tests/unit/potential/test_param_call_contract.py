"""A user parameter written to the `pot.params(t)` contract works in two wrappers."""

import functools as ft

import equinox as eqx
import jax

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
    got = gp.ops.TidalExpansion(source, center=_drift(), l_max=2, l_min=2).potential(
        XYZ, T
    )
    want = gp.ops.TidalExpansion(
        source, center=_drift()(T), l_max=2, l_min=2
    ).potential(XYZ, T)

    assert jnp.allclose(got.ustrip(E), want.ustrip(E), rtol=1e-12)
