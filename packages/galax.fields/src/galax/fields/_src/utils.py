"""Utils for field solvers.

Semi-public API: import these from `galax.fields.utils`.

"""

__all__ = [
    "keep_units",
    "parse_saveat",
]

import functools as ft
from dataclasses import replace

from collections.abc import Callable
from jaxtyping import ArrayLike
from typing import Any

import diffrax as dfx
import jax
import numpy as np
from plum import dispatch

import quaxed.numpy as jnp
import unxt as u

#####################################################################
# Astropy quantities


def keep_units[**P, R](func: Callable[P, R], /) -> Callable[P, R]:
    """Convert astropy quantities in the arguments to `unxt` ones.

    An astropy quantity is a NumPy array, so `jax.jit` traces its values and
    drops its unit. Put this decorator above the one that jits.

    Examples
    --------
    >>> import astropy.units as apyu
    >>> import jax
    >>> import unxt as u
    >>> from galax.fields.utils import keep_units

    >>> def in_myr(t):
    ...     return u.ustrip(u.quantity.AllowValue, "Myr", t)

    >>> t = 1.0 * apyu.Gyr
    >>> jax.jit(in_myr)(t)
    Array(1., dtype=float64)

    >>> keep_units(jax.jit(in_myr))(t)
    Array(1000., dtype=float64)

    """

    def convert(x: Any) -> Any:
        # `to_value` tells a quantity from a table column, which has a unit too.
        is_astropy = isinstance(x, np.ndarray) and hasattr(x, "to_value")
        return u.Q.from_(x) if is_astropy else x

    @ft.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        args, kwargs = jax.tree.map(convert, (args, kwargs))
        return func(*args, **kwargs)

    return wrapper


#####################################################################
# Parse SaveAt


@dispatch
def parse_saveat(obj: dfx.SaveAt, /, *, dense: bool | None) -> dfx.SaveAt:
    """Return the input object.

    Examples
    --------
    >>> import diffrax as dfx
    >>> parse_saveat(dfx.SaveAt(ts=[0, 1, 2, 3]), dense=True)
    SaveAt(...ts=i64[4]...dense=True...)

    """
    return obj if dense is None else replace(obj, dense=dense)


@dispatch
def parse_saveat(
    _: u.AbstractUnitSystem | None, obj: dfx.SaveAt, /, *, dense: bool | None
) -> dfx.SaveAt:
    """Return the input object.

    Examples
    --------
    >>> import diffrax as dfx
    >>> import unxt as u

    >>> units = u.unitsystem("galactic")
    >>> parse_saveat(units, dfx.SaveAt(ts=[0, 1, 2, 3]), dense=True)
    SaveAt(...ts=i64[4]...dense=True...)

    """
    return obj if dense is None else replace(obj, dense=dense)


@dispatch
def parse_saveat(
    units: u.AbstractUnitSystem | None,
    ts: ArrayLike | list[ArrayLike],
    /,
    *,
    dense: bool | None,
) -> dfx.SaveAt:
    """Convert to a `SaveAt`.

    Examples
    --------
    >>> import jax.numpy as jnp

    >>> parse_saveat(None, 0.5, dense=True)
    SaveAt(...ts=weak_f64[1]...dense=True...)

    >>> parse_saveat(units, [0, 1, 2, 3], dense=True)
    SaveAt(...ts=i64[4]...dense=True...)

    """
    if hasattr(ts, "to_value"):  # an astropy quantity is `ArrayLike`
        return parse_saveat(units, u.Q.from_(ts), dense=dense)
    ts = jnp.atleast_1d(jnp.asarray(ts))
    return dfx.SaveAt(ts=ts, dense=False if dense is None else dense)


@dispatch
def parse_saveat(
    units: u.AbstractUnitSystem, ts: u.AbstractQuantity, /, *, dense: bool | None
) -> dfx.SaveAt:
    """Convert to a `SaveAt`.

    Examples
    --------
    >>> import unxt as u

    >>> units = u.unitsystem("galactic")

    >>> parse_saveat(units, u.Q(0.5, "Myr"), dense=True)
    SaveAt(...ts=weak_f64[1]...dense=True...)

    >>> parse_saveat(units, u.Q([0, 1, 2, 3], "Myr"), dense=True)
    SaveAt(...ts=i64[4]...dense=True...)

    """
    return parse_saveat(units, ts.ustrip(units["time"]), dense=dense)
