"""Utilities for field solvers."""

__all__ = ("parse_time_specification",)


from numbers import Number

from collections.abc import Sequence
from jaxtyping import Array, ArrayLike, Shaped
from typing import Any

from plum import dispatch

import quaxed.numpy as jnp
import unxt as u

from .utils import keep_units


@keep_units
def parse_time_specification(
    units: u.AbstractUnitSystem | None = None,
    *,
    t: u.AbstractQuantity | None = None,
    t0: u.AbstractQuantity | None = None,
    dt: u.AbstractQuantity | None = None,
    n_steps: int | None = None,
    t1: u.AbstractQuantity | None = None,
) -> u.AbstractQuantity:
    """Construct and return an array of times.

    This is useful for constructing the `ts` argument of `diffrax.SaveAt`.

    Options:

    - t
        An array of times.
    - t0, t1, n_steps
        A starting time, final time (inclusive), and a number of steps between.
        Equivalent to using :func:`jax.numpy.linspace`.
    - t0, dt, n_steps
        A starting time, fixed timestep dt, and a number of steps to run for,
        giving ``n_steps + 1`` times.
    - t0, dt, t1
        A starting time, fixed timestep dt, and final time.
        Equivalent to using :func:`jax.numpy.arange`.
    - t0, dt (array or sequence)
        A starting time and an array / sequence of timesteps.

    Parameters
    ----------
    units : UnitSystem-like
        The unit system in which to express times. See :func:`unxt.unitsystem`.

    t : Quantity, optional
        An array of times.
    t0 : Quantity, optional
        The starting time.
    dt : Quantity, optional
        The time steps.
    n_steps : int, optional
        The number of time steps.
    t1 : Quantity, optional
        The final time (inclusive).

    Returns
    -------
    Quantity
        An array of times.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.fields as gf

    From a Quantity:

    >>> gf.parse_time_specification(t=u.Q([1, 2, 3], "Myr"))
    Q([1, 2, 3], 'Myr')

    In the units of a specific unit system:

    >>> gf.parse_time_specification(units="galactic", t=u.Q([1, 2, 3], "Myr"))
    Q([1, 2, 3], 'Myr')

    >>> gf.parse_time_specification(units="solarsystem", t=u.Q([1, 2, 3], "Myr"))
    Q([1000000., 2000000., 3000000.], 'yr')

    From a non-Quantity array, interpreted as having the time units of the given
    unit system:

    >>> gf.parse_time_specification(units="solarsystem", t=[1, 2, 3])
    Q([1, 2, 3], 'yr')

    >>> gf.parse_time_specification(units="galactic", t=[1, 2, 3])
    Q([1, 2, 3], 'Myr')

    From the starting time, ending time, and number of steps:

    >>> gf.parse_time_specification(t0=u.Q(0, "Myr"), t1=u.Q(1, "Myr"), n_steps=3)
    Q([0. , 0.5, 1. ], 'Myr')

    In the units of a specific unit system:

    >>> gf.parse_time_specification(units="solarsystem", t0=u.Q(0, "Myr"), t1=u.Q(1, "Myr"), n_steps=3)
    Q([      0.,  500000., 1000000.], 'yr')

    From non-Quantity numbers, interpreted as having the time units of the given
    unit system:

    >>> gf.parse_time_specification(units="solarsystem", t0=0, t1=1, n_steps=3)
    Q([0. , 0.5, 1. ], 'yr')

    From the starting time, timestep, and number of steps:

    >>> gf.parse_time_specification(t0=u.Q(0, "Myr"), dt=u.Q(1, "Myr"), n_steps=3)
    Q([0., 1., 2., 3.], 'Myr')

    In the units of a specific unit system:

    >>> gf.parse_time_specification(units="galactic", t0=u.Q(0, "Myr"), dt=u.Q(1, "Myr"), n_steps=3)
    Q([0., 1., 2., 3.], 'Myr')

    From non-Quantity numbers, interpreted as having the time units of the given
    unit system:

    >>> gf.parse_time_specification(units="solarsystem", t0=0, dt=1, n_steps=3)
    Q([0., 1., 2., 3.], 'yr')

    From the starting time, time step, and ending time:

    >>> gf.parse_time_specification(t0=u.Q(0, "Myr"), dt=u.Q(1, "Myr"), t1=u.Q(3, "Myr"))
    Q([0, 1, 2], 'Myr')

    From non-Quantity numbers, interpreted as having the time units of the given
    unit system:

    >>> gf.parse_time_specification(units="galactic", t0=0, dt=1, t1=3)
    Q([0, 1, 2], 'Myr')

    >>> gf.parse_time_specification(units="solarsystem", t0=0, dt=1, t1=3)
    Q([0, 1, 2], 'yr')

    From the starting time and an array of time steps:

    >>> gf.parse_time_specification(t0=u.Q(0, "Myr"), dt=u.Q([1, 2], "Myr"))
    Q([0, 1, 3], 'Myr')

    The steps accumulate from ``t0``, which only shows when it is nonzero:

    >>> gf.parse_time_specification(t0=u.Q(10, "Myr"), dt=u.Q([1, 2, 3], "Myr"))
    Q([10, 11, 13, 16], 'Myr')

    From non-Quantity numbers, interpreted as having the time units of the given
    unit system:

    >>> import jax.numpy as jnp
    >>> gf.parse_time_specification(units="galactic", t0=0, dt=jnp.asarray([1, 2]))
    Q([0, 1, 3], 'Myr')

    From non-Quantity numbers, interpreted as having the time units of the given
    unit system:

    >>> import jax.numpy as jnp
    >>> gf.parse_time_specification(units="galactic", t0=0, dt=[1, 2])
    Q([0, 1, 3], 'Myr')

    """  # noqa: E501
    return parse_time_spec(units, t, t0, dt, n_steps, t1)


# -----------------------------------------------


def _parse_to_time_unit(obj: Any, /) -> u.AbstractUnit | None:
    return u.unitsystem(obj)["time"] if obj is not None else None


@dispatch
def parse_time_spec(
    units: Any,
    t: u.AbstractQuantity | ArrayLike | list[int] | tuple[int, ...],
    t0: None,  # noqa: ARG001
    dt: None,  # noqa: ARG001
    n_steps: None,  # noqa: ARG001
    t1: None,  # noqa: ARG001
    /,
) -> u.AbstractQuantity:
    """Return the given array of times as a :class:`unxt.Quantity`."""
    unit = _parse_to_time_unit(units)
    return u.Q.from_(t, unit)


@dispatch
def parse_time_spec(
    units: Any,
    t: None,  # noqa: ARG001
    t0: Any,
    dt: None,  # noqa: ARG001
    n_steps: int,
    t1: Any,
    /,
) -> u.AbstractQuantity:  #  (n_steps,)
    """Return a time array from the initial and final times and number of steps."""
    unit = _parse_to_time_unit(units)
    return u.Q.from_(jnp.linspace(t0, t1, n_steps), unit)


@dispatch
def parse_time_spec(
    units: Any,
    t: None,
    t0: Any,
    dt: Any,
    n_steps: int,
    t1: None,  # noqa: ARG001
    /,
) -> u.AbstractQuantity:  #  (n_steps + 1,)
    """Return a time array from the initial time, timestep, and number of steps."""
    return parse_time_spec(units, t, t0, None, n_steps + 1, t0 + dt * n_steps)


@dispatch
def parse_time_spec(
    units: Any,
    t: None,  # noqa: ARG001
    t0: Any,
    dt: u.AbstractQuantity | ArrayLike,
    n_steps: None,  # noqa: ARG001
    t1: u.AbstractQuantity | ArrayLike,
    /,
) -> u.AbstractQuantity:
    """Return a time array from the initial and final times and the time step."""
    unit = _parse_to_time_unit(units)
    return u.Q.from_(jnp.arange(t0, t1, dt), unit)


@dispatch
def parse_time_spec(
    units: Any,
    t: None,  # noqa: ARG001
    t0: Shaped[u.AbstractQuantity, ""] | Shaped[Array, ""] | Number | float | int,
    dt: Shaped[u.AbstractQuantity, "N"] | Shaped[Array, "N"],
    n_steps: None,  # noqa: ARG001
    t1: None,  # noqa: ARG001
    /,
) -> u.AbstractQuantity:  # (N+1,)
    """Return a time array from the initial time and an array of time steps."""
    unit = _parse_to_time_unit(units)
    t0 = u.Q.from_(t0, unit)
    dt = u.Q.from_(dt, unit)
    # `t0 + cumsum(dt)`, not `cumsum(t0 + dt)`: the latter adds `t0` to every
    # step before accumulating, so it lands in the running total once per step.
    # Invisible at `t0 == 0`, which is what every example used.
    return jnp.concat((t0[None], t0 + jnp.cumsum(dt)))


@dispatch
def parse_time_spec(
    units: Any, t: None, t0: Any, dt: Sequence[Any], n_steps: None, t1: None, /
) -> u.AbstractQuantity:
    """Return a time array from the initial time and a Sequence of time steps."""
    return parse_time_spec(units, t, t0, jnp.asarray(dt), n_steps, t1)
