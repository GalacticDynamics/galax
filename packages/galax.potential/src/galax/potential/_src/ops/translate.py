"""Translation of space."""

__all__ = ["Translate", "translate"]

import functools as ft

from typing import Any, final

import equinox as eqx
from plum import dispatch

import coordinax.ops as cxo
import unxt as u

from .rotation import _as_parameter, _negative
from galax.potential._src.base import AbstractDensity, AbstractPotential
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.constant import Constant
from galax.potential._src.symmetry import TimeSymmetry
from galax.potential._src.xfm.xop import (
    TransformedDensity,
    TransformedPotential,
    time_symmetry_kept,
)


@final
class Translate(cxo.AbstractOperator):  # type: ignore[misc]
    r"""Translate space by a vector that may depend on time.

    The operator is active: it moves the point $x$ to $x + d(t)$, with $d$ =
    `translation`. A `galax.potential.TransformedPotential` or
    `galax.potential.TransformedDensity` with this operator evaluates its base
    at $x - d(t)$, so a base centred on the origin is centred on $d(t)$.

    `galax.potential.translate` builds that potential or density, and reads
    bare numbers in the base's units.

    Parameters
    ----------
    translation : `galax.potential.params.AbstractParameter` | Quantity | Callable
        The Cartesian vector $d$, of shape ``(3,)`` at one time. A Quantity is
        read as a `galax.potential.params.Constant`, and a callable of time as
        a `galax.potential.params.Custom`. For a path given by its points, use
        `galax.potential.params.TimeDependentTranslationParameter`. Bare numbers
        are refused, since the operator has no unit system to read them in.

    Notes
    -----
    It keeps none of the base's spatial symmetries, which are about the origin.
    A static base stays static under a `Constant` translation. A rotating base
    is not kept, because the translation moves the axis it turns about.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> op = gp.ops.Translate(u.Q([1.0, 0.0, 0.0], "kpc"))
    >>> _, q = op(u.Q(0, "Gyr"), u.Q([2.0, 2.0, 2.0], "kpc"))
    >>> q
    Q([3., 2., 2.], 'kpc')

    >>> _, q = op.inverse(u.Q(0, "Gyr"), q)
    >>> q
    Q([2., 2., 2.], 'kpc')

    """

    translation: AbstractParameter = eqx.field(
        converter=ft.partial(
            _as_parameter,
            dimension="length",
            needs="Translate needs a length such as u.Q([1, 0, 0], 'kpc')",
        )
    )
    """The Cartesian vector that space is moved by, as a parameter."""

    @property
    def is_inertial(self) -> bool:
        """Whether the type of the translation says that it is fixed."""
        return isinstance(self.translation, Constant)

    @property
    def inverse(self) -> "Translate":
        """The translation by minus the vector."""
        return Translate(_negative(self.translation))

    @cxo.AbstractOperator.__call__.dispatch(precedence=1)  # type: ignore[misc]
    def __call__(
        self: "Translate", t: u.AbstractQuantity, q: u.AbstractQuantity, /
    ) -> tuple[u.AbstractQuantity, u.AbstractQuantity]:
        """Translate Cartesian positions of shape ``(*batch, 3)`` at time ``t``."""
        return t, q + self.translation(t)


@time_symmetry_kept.dispatch  # type: ignore[misc]
def time_symmetry_kept(xop: Translate, base: Any, /) -> TimeSymmetry:
    """Return `STATIC` for a static base and a fixed translation, else `NONE`."""
    static = xop.is_inertial and base.time_symmetry is TimeSymmetry.STATIC
    return TimeSymmetry.STATIC if static else TimeSymmetry.NONE


# ---------------------------------------------------------------------------


@dispatch
def translate(base: AbstractPotential | AbstractDensity, translation: Any) -> Any:
    r"""Translate a potential or a density by a vector that may depend on time.

    $\Phi(x, t) = \Phi_\mathrm{base}(x - d(t), t)$, with $d$ = `translation`.

    Parameters
    ----------
    base : `galax.potential.AbstractPotential` | `galax.potential.AbstractDensity`
        The potential or density that is moved.
    translation : `galax.potential.params.AbstractParameter` | Callable | Any
        The Cartesian vector $d$: a quantity, bare numbers in the base's
        length unit, a callable of time that returns a quantity, or a parameter
        such as a `galax.potential.params.TimeDependentTranslationParameter`.

    Returns
    -------
    `galax.potential.TransformedPotential` | `galax.potential.TransformedDensity`
        The base with the operator `galax.potential.ops.Translate`.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.KeplerPotential(m_tot=1e12, units="galactic")
    >>> delta = u.Q([0.0, 1.0, 0.0], "kpc")
    >>> moved = gp.translate(pot, translation=delta)

    The moved potential at a point is the base's at the point moved back:

    >>> xyz, t = u.Q([10.0, 0.0, 0.0], "kpc"), u.Q(0, "Myr")
    >>> moved.potential(xyz, t)
    Q(-0.44761769, 'kpc2 / Myr2')
    >>> pot.potential(xyz - delta, t)
    Q(-0.44761769, 'kpc2 / Myr2')

    A translation can follow a path, such as an orbit:

    >>> ts = u.Q(jnp.linspace(0, 1000, 200), "Myr")
    >>> path = u.Q(jnp.linspace(0, 1000, 200)[:, None] * jnp.array([1.0, 0, 0]), "kpc")
    >>> delta = gp.params.TimeDependentTranslationParameter.from_(
    ...     ts, path, units=pot.units)
    >>> moving = gp.translate(pot, translation=delta)
    >>> moving.potential(xyz, u.Q(100, "Myr"))
    Q(-0.04998336, 'kpc2 / Myr2')

    """
    if not callable(translation):  # parameters are callable
        translation = u.Q.from_(translation, base.units["length"])
    cls = (
        TransformedDensity
        if isinstance(base, AbstractDensity)
        else TransformedPotential
    )
    return cls(base, Translate(translation))


# `translation` given by name is a method of its own.
@translate.dispatch  # type: ignore[attr-defined,misc]
def _translate_by_name(
    base: AbstractPotential | AbstractDensity, /, *, translation: Any
) -> Any:
    return translate(base, translation)
