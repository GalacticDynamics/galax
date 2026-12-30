"""`from_draws`: posterior draws as one batched galax tree."""

__all__ = ("from_draws",)

from collections.abc import Mapping
from typing import TypeVar

import equinox as eqx
import jax

import unxt as u

from ._paths import chain, get_leaf, set_leaf
from ._units import bare_unit, to_leaf

T = TypeVar("T")


def from_draws(
    tree: T,
    draws: Mapping[str, jax.Array],
    /,
    *,
    name: str | None = None,
    units: u.AbstractUnitSystem | str | None = None,
) -> T:
    """Return `tree` with one leading draw axis on every array leaf.

    `draws` maps paths to arrays whose first axis is the draw axis, such as
    `mcmc.get_samples()` or the output of `numpyro.infer.Predictive`. With
    `name`, the keys are the site names `gnp.sample` gave (`"mw/halo.m"`) and
    keys outside `"<name>/"` are ignored; without it, every key is a path.
    Paths missing from `draws` keep the tree's value, broadcast along the draw
    axis. Bare draws are read in the units `gnp.sample` uses.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import galax.potential as gp
    >>> import galax.interop.numpyro as gnp

    >>> mw = gp.MilkyWayPotential2022()
    >>> pots = gnp.from_draws(mw, {"halo.m": jnp.asarray([5e11, 6e11, 7e11])})
    >>> pots["halo"].m.value.shape
    (3,)

    """
    if name is not None:
        prefix = f"{name}/"
        draws = {k[len(prefix) :]: v for k, v in draws.items() if k.startswith(prefix)}
    unknown = []
    for path in draws:
        try:
            chain(tree, path)
        except KeyError:
            unknown.append(path)
    if unknown:
        msg = f"draws name no path in the tree: {unknown}"
        raise KeyError(msg)
    unit = {path: bare_unit(tree, path, units) for path in draws}

    def build(values: Mapping[str, jax.Array]) -> T:
        out = tree
        for path, value in values.items():
            new = to_leaf(value, get_leaf(out, path), unit[path])
            out = set_leaf(out, path, new)
        return out

    out: T = eqx.filter_vmap(build)(dict(draws))
    return out
