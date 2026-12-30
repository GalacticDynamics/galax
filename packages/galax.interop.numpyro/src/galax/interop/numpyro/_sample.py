"""`sample`: priors on leaves of a galax tree inside a numpyro model."""

__all__ = ("sample",)

from collections.abc import Callable, Mapping
from typing import Any, TypeVar

import jax
from unxts.interop.numpyro import unitful

import numpyro
import numpyro.distributions as dist
import unxt as u
from numpyro import handlers
from unxt.quantity import AllowValue

from ._paths import check_paths, get_leaf, set_leaf
from ._units import _quantity, bare_unit, leaf_dimension, path_unitsystem, to_leaf

T = TypeVar("T")


def _is_q(x: object) -> bool:
    return isinstance(x, u.AbstractQuantity)


def _has_quantity(d: dist.Distribution) -> bool:
    return any(_is_q(x) for x in jax.tree.leaves(d, is_leaf=_is_q))


def _draw(tree: Any, path: str, d: dist.Distribution, units: Any) -> tuple[Any, Any]:
    """Sample one site; return the bare draw and the unit it is in."""
    if not _has_quantity(d):
        return numpyro.sample(path, d), bare_unit(tree, path, units)
    leaf = get_leaf(tree, path)
    dim = leaf_dimension(leaf)
    if dim is None:
        msg = f"the prior on {path!r} has quantities, but the leaf is a bare number"
        raise ValueError(msg)
    # With no unit system on the path, the leaf's own unit is unambiguous.
    usys = path_unitsystem(tree, path, units) or u.unitsystem(_quantity(leaf).unit)
    draw = unitful(lambda: numpyro.sample(path, d), usys, rewrap=False)()
    return draw, usys[dim]


def sample(
    name: str,
    tree: T,
    prior: Mapping[str, dist.Distribution] | Callable[[], Mapping[str, Any]],
    /,
    *,
    units: u.AbstractUnitSystem | str | None = None,
) -> T:
    """Return `tree` with the leaves named in `prior` drawn from it.

    Call this inside a numpyro model. `prior` maps dot paths (`"halo.m"`) to
    distributions, one sample site each, or is a function that makes its own
    sample sites and returns a mapping of paths to values. Sites are named
    `"<name>/<path>"`.

    A bare prior is read in the unit system of the innermost object on the path
    that has one (see `unxt.unitsystem_of`), else in `units`. A prior with
    quantity parameters is converted to that unit system, so every draw is a bare
    number in the tree's own units.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import numpyro.distributions as dist
    >>> from numpyro import handlers
    >>> import galax.potential as gp
    >>> import galax.interop.numpyro as gnp

    >>> def model():
    ...     mw = gp.MilkyWayPotential2022()
    ...     return gnp.sample("mw", mw, {"halo.m": dist.LogNormal(jnp.log(5e11), 0.3)})

    >>> trace = handlers.trace(handlers.seed(model, rng_seed=0)).get_trace()
    >>> list(trace)
    ['mw/halo.m']

    """
    with handlers.scope(prefix=name, divider="/"):
        if callable(prior) and not isinstance(prior, Mapping):
            values = dict(prior())
            check_paths(values)
            draws = {}
            for path, value in values.items():
                draws[path] = (value, bare_unit(tree, path, units))
        else:
            check_paths(prior)
            draws = {path: _draw(tree, path, d, units) for path, d in prior.items()}
    for path, (value, unit) in draws.items():
        bare = value if unit is None else u.ustrip(AllowValue, unit, value)
        tree = set_leaf(tree, path, to_leaf(bare, get_leaf(tree, path), unit))
    return tree
