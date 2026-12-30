"""A translation that follows a path in time."""

__all__ = ["TimeDependentTranslationParameter"]

from dataclasses import KW_ONLY

from collections.abc import Callable
from jaxtyping import Array, Real
from typing import Any, final

import equinox as eqx
import interpax
from plum import dispatch

import unxt as u
from unxt.quantity import AllowValue

import galax.potential.custom_types as gt
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.utils import cond_reverse


@final
class TimeDependentTranslationParameter(AbstractParameter):
    """A translation given by its values at some times, interpolated by a cubic spline.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.potential as gp

    The base potential is a Kepler potential:

    >>> pot = gp.KeplerPotential(m_tot=1e12, units="galactic")

    We will compare the potential at a specific position before and after
    translation.

    >>> xyz = u.Q([10.0, 0.0, 0.0], "kpc")
    >>> t = 0.0

    For reference, the potential at the specific position is:

    >>> pot.potential(xyz, t)
    Q(-0.44985022, 'kpc2 / Myr2')

    We can make a time-dependent translation. This one is very simple, but of
    course it could be more complicated, like the trajectory of an orbit.

    >>> path_t = u.Q(jnp.linspace(0, 1, 200), "Gyr")
    >>> trajectory = u.Q(
    ...     jnp.stack([path_t.ustrip("Myr"),
    ...                jnp.zeros(path_t.shape),
    ...                jnp.zeros(path_t.shape)], axis=-1),
    ...     "kpc")

    >>> delta = gp.params.TimeDependentTranslationParameter.from_(
    ...     path_t, trajectory, units=pot.units)
    >>> pot_tdelta = gp.translate(pot, translation=delta)

    >>> pot_tdelta.potential(xyz, t)
    Q(-0.44985022, 'kpc2 / Myr2')

    >>> pot_tdelta.potential(xyz, u.Q(100, "Myr"))
    Q(-0.04998336, 'kpc2 / Myr2')

    """

    translation: Callable[[gt.BBtSz0], gt.BBtSz3]
    """The translation function (t) -> (x, y, z)."""

    _: KW_ONLY

    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)

    def __call__(
        self,
        t: gt.BBtQorVSz0,
        *,
        ustrip: u.AbstractUnit | None = None,
        **_: Any,
    ) -> gt.BBtQorVSz3:
        t = u.ustrip(u.quantity.AllowValue, self.units["time"], t)
        out = u.Q.from_(self.translation(t), self.units["length"])
        return out if ustrip is None else u.ustrip(AllowValue, ustrip, out)

    # ---------------------------------
    # Constructors
    # `AbstractParameter`, not the string self-hint: on 3.14 under jaxtyping's
    # import hook plum resolves only the wrapper's annotations (a plum bug).
    # Restore the exact hints once plum resolves `__wrapped__`'s too.

    @classmethod
    @dispatch
    def from_(
        cls: type[AbstractParameter],
        t: Real[Array, "time"],
        xyz: Real[Array, "time 3"],
        /,
        *,
        units: u.AbstractUnitSystem,
    ) -> AbstractParameter:
        # Parse inputs
        pred = t[1] < t[0]
        t, xyz = cond_reverse(pred, t), cond_reverse(pred, xyz)
        # Interpolate the translation
        spl = interpax.CubicSpline(t, xyz, extrapolate=False)
        # Return the translation parameter
        return cls(translation=spl, units=units)

    @classmethod
    @dispatch
    def from_(
        cls: type[AbstractParameter],
        t: Real[u.AbstractQuantity, "time"],
        xyz: Real[u.AbstractQuantity, "time 3"],
        /,
        *,
        units: u.AbstractUnitSystem | None = None,
    ) -> AbstractParameter:
        usys = units if units is not None else u.unitsystem(t.unit, xyz.unit)
        # `usys`, not `units`: when `units` is None the stripping above has
        # already committed to `usys`, so forwarding None would store a
        # dimensionless system alongside values measured in `usys`.
        return cls.from_(t.ustrip(usys["time"]), xyz.ustrip(usys["length"]), units=usys)
