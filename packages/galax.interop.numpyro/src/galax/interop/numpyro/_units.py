"""Unit systems along a path, and the unit a bare prior is read in."""

__all__: tuple[str, ...] = ()

import sys

from typing import Any

import jax.numpy as jnp

import unxt as u
from unxt.quantity import AllowValue

from ._paths import _is_parameter, chain

_T0 = u.Q(0.0, "Myr")


class UnitSystemNotFoundError(ValueError):
    """A bare prior on a leaf with a dimension, and no unit system to read it in."""


def path_unitsystem(
    tree: Any, path: str, units: u.AbstractUnitSystem | str | None
) -> u.AbstractUnitSystem | None:
    """Return the innermost unit system on `path`, else `units`, else `None`."""
    for obj in reversed(chain(tree, path)):
        usys = u.unitsystem_of(obj)
        if not isinstance(usys, u.unitsystems.DimensionlessUnitSystem):
            return usys
    return None if units is None else u.unitsystem(units)


def _quantity(leaf: Any) -> Any:
    """Return the quantity a leaf holds: a parameter's value, or the leaf."""
    return leaf(_T0) if _is_parameter(leaf) else leaf


def leaf_dimension(leaf: Any) -> u.AbstractDimension | None:
    """Return the dimension of the leaf's quantity, `None` for a bare array."""
    q = _quantity(leaf)
    return u.dimension_of(q) if isinstance(q, u.AbstractQuantity) else None


def bare_unit(
    tree: Any, path: str, units: u.AbstractUnitSystem | str | None
) -> u.AbstractUnit | None:
    """Return the unit a bare prior on `path` is read in, `None` for a bare leaf."""
    dim = leaf_dimension(chain(tree, path)[-1])
    if dim is None:
        return None
    usys = path_unitsystem(tree, path, units)
    if usys is not None:
        return usys[dim]
    if dim == u.dimension("dimensionless"):
        return u.unit("")
    msg = (
        f"no unit system for the bare prior on {path!r}, whose value has "
        f"dimension {dim}. Pass units=, or give the prior in quantities."
    )
    raise UnitSystemNotFoundError(msg)


def to_leaf(value: Any, leaf: Any, unit: u.AbstractUnit | None) -> Any:
    """Rebuild `leaf` from a bare `value` in `unit`, keeping the leaf's dtype.

    A parameter becomes a `Constant`, a quantity a quantity, a bare leaf bare.
    """
    q = _quantity(leaf)
    old = u.ustrip(AllowValue, q.unit, q) if isinstance(q, u.AbstractQuantity) else q
    value = jnp.asarray(value, dtype=jnp.asarray(old).dtype)
    if unit is None:
        return value
    new = u.Q(value, unit)
    if _is_parameter(leaf):
        return sys.modules["galax.potential"].params.Constant(new)
    return new
