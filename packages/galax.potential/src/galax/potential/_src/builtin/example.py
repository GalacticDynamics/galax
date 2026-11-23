"""galax: Galactic Dynamix in Jax."""

__all__ = [
    "HarmonicOscillatorPotential",
    "HenonHeilesPotential",
]

import functools as ft
from dataclasses import KW_ONLY

from typing import final

import equinox as eqx
import jax

import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from galax.potential._src.base import default_constants
from galax.potential._src.base_single import AbstractSinglePotential
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.symmetry import Symmetry


@final
class HarmonicOscillatorPotential(AbstractSinglePotential):
    r"""Harmonic Oscillator Potential.

    Represents an N-dimensional harmonic oscillator.

    .. math::

        \Phi(\mathbf{q}, t) = \frac{1}{2} \sum_i (\omega_i(t) q_i)^2

    ``omega`` is a scalar, shared by all axes, or a vector with one frequency per
    axis.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.HarmonicOscillatorPotential(omega=u.Q(1, "1 / Myr"),
    ...                                      units="galactic")
    >>> pot
    HarmonicOscillatorPotential(
      units=LTMAUnitSystem( ... ),
      constants=ImmutableMap({'G': ...}),
      omega=ConstantParameter(value=Quantity(weak_i64[], unit='1 / Myr'))
    )

    >>> q = u.Q([1.0, 0, 0], "kpc")
    >>> t = u.Q(0, "Gyr")

    >>> pot.potential(q, t)
    Q(0.5, 'kpc2 / Myr2')

    >>> pot.density(q, t)
    Q(5.30693121e+10, 'solMass / kpc3')

    A vector ``omega`` gives one frequency per axis.

    >>> pot = gp.HarmonicOscillatorPotential(omega=u.Q([1.0, 2.0, 3.0], "1 / Myr"),
    ...                                      units="galactic")
    >>> pot.potential(u.Q([1.0, 1.0, 1.0], "kpc"), t)
    Q(7., 'kpc2 / Myr2')

    """

    omega: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="frequency", doc="The frequency."
    )

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )

    symmetry = Symmetry.PLANE_REFLECTION
    """`Symmetry.PLANE_REFLECTION`: the potential is even in $x$, $y$ and $z$."""

    @ft.partial(jax.jit)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        # Parse inputs
        xyz = u.ustrip(AllowValue, self.units["length"], xyz)

        # Compute parameters
        # \Phi(\mathbf{q}, t) = \frac{1}{2} \sum_i (\omega_i(t) q_i)^2
        p = self.params(t)

        _result = 0.5 * jnp.sum(jnp.square(jnp.atleast_1d(p["omega"]) * xyz), axis=-1)
        return _result  # type: ignore[no-any-return]

    @ft.partial(jax.jit)
    def _density(
        self, xyz: gt.BBtQorVSz3, t: gt.BtQuSz0 | gt.BtSz0, /
    ) -> gt.BBtFloatSz0:
        # Parse inputs
        xyz = u.ustrip(AllowValue, self.units["length"], xyz)

        # Compute parameters
        # \rho(\mathbf{q}, t) = \frac{1}{4 \pi G} \sum_i^N \omega_i^2
        # A scalar omega is broadcast over all N axes, as in the potential.
        p = self.params(t)
        # `xyz` enters only through its shape and dtype.
        omega = p["omega"] * jnp.ones_like(xyz)
        denom = 4 * jnp.pi * p["G"]
        return jnp.sum(omega**2, axis=-1) / denom  # type: ignore[no-any-return]


# -------------------------------------------------------------------


@final
class HenonHeilesPotential(AbstractSinglePotential):
    r"""Henon-Heiles Potential.

    This is a modified version of the [classical Henon-Heiles
    potential](https://en.wikipedia.org/wiki/Hénon-Heiles_system).

    .. math::

        \Phi * t_s^2 = \frac{1}{2} (x^2 + y^2) + \lambda (x^2 y - y^3 / 3)

    Note the timescale :math:`t_s` is introduced to convert the potential to
    specific energy, from the classical area units.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.HenonHeilesPotential(coeff=u.Q(1, "1 / kpc"),
    ...                               timescale=u.Q(1, "Myr"),
    ...                               units="galactic")
    >>> pot
    HenonHeilesPotential(
      units=LTMAUnitSystem( ... ),
      constants=ImmutableMap({'G': ...}),
      coeff=ConstantParameter(...),
      timescale=ConstantParameter(...)
    )

    >>> q = u.Q([1.0, 0, 0], "kpc")
    >>> t = u.Q(0, "Gyr")
    >>> pot.potential(q, t)
    Q(0.5, 'kpc2 / Myr2')

    """

    coeff: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="wavenumber", doc="Coefficient for the cubic terms."
    )

    timescale: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="time",
        doc="""Timescale of the potential.

    The [classical Henon-Heiles
    potential](https://en.wikipedia.org/wiki/Hénon-Heiles_system) has a
    potential with units of area. `galax` requires the potential to have units
    of specific energy, so we introduce a timescale parameter to convert the
    potential to specific energy.

    """,
    )

    symmetry = Symmetry.ZREFLECTION
    """`Symmetry.ZREFLECTION`: the potential does not depend on $z$."""

    @ft.partial(jax.jit)
    def _potential(
        self,
        xyz: gt.BBtQorVSz3,
        t: gt.BBtQorVSz0,
        /,
    ) -> gt.BBtSz0:
        # Parse inputs
        xyz = u.ustrip(AllowValue, self.units["length"], xyz)

        # Compute parameters
        p = self.params(t)

        x2, y = xyz[..., 0] ** 2, xyz[..., 1]
        R2 = x2 + y**2
        _result = (R2 / 2 + p["coeff"] * (x2 * y - y**3 / 3.0)) / p["timescale"] ** 2
        return _result  # type: ignore[no-any-return]
