"""Custom field.

This is private API.

"""

__all__ = ["CustomField"]

from collections.abc import Callable
from jaxtyping import PyTree
from typing import Any, final

import equinox as eqx

import unxt as u

from .fields import AbstractField


@final
class CustomField(AbstractField):
    r"""A field built from a function, without subclassing.

    The field is $dy/dt = f(t, y, args)$ for any PyTree state `y`.

    Parameters
    ----------
    func : Callable[[t, y, args], dy_dt]
        The function. It is called as `func(t, y, args)` and returns `dy/dt`
        with the same PyTree structure as `y`. It receives and returns plain
        arrays (no Quantities) in the field's `units`, because `integrate_field`
        strips units before calling it.
    units : `unxt.AbstractUnitSystem`, keyword-only
        The unit system the integration runs in. `Quantity` leaves of the
        initial conditions are converted to it, according to their dimension,
        and then stripped. Default "galactic".

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import galax.integrate as gi

    Exponential decay, $dy/dt = -k y$:

    >>> field = gi.CustomField(lambda t, y, args: -0.3 * y)
    >>> ts = jnp.linspace(0, 10, 3)
    >>> soln = gi.integrate_field(field, jnp.array([1.0]), 0, 10, saveat=ts)
    >>> soln.ys.round(4)
    Array([[1.    ],
           [0.2231],
           [0.0498]], dtype=float64)

    The state can be any PyTree, here a harmonic oscillator with state
    `(x, v)`:

    >>> field = gi.CustomField(lambda t, y, args: (y[1], -y[0]))
    >>> y0 = (jnp.array(1.0), jnp.array(0.0))
    >>> ts = jnp.linspace(0, jnp.pi, 3)
    >>> soln = gi.integrate_field(field, y0, 0, jnp.pi, saveat=ts)
    >>> soln.ys[0].round(4)
    Array([ 1.,  0., -1.], dtype=float64)

    """

    #: The function ``func(t, y, args) -> dy/dt``.
    func: Callable[[Any, PyTree, PyTree], PyTree]

    #: Unit system of the field.
    units: u.AbstractUnitSystem = eqx.field(
        default="galactic", converter=u.unitsystem, kw_only=True, static=True
    )

    def __call__(self, t: Any, y: PyTree, args: PyTree = None, /) -> PyTree:
        """Evaluate ``func(t, y, args)``."""
        return self.func(t, y, args)
