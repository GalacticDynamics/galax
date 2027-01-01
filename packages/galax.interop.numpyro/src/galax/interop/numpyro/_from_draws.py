"""`from_draws`: posterior draws as one batched galax tree."""

__all__ = ("from_draws",)

from collections.abc import Mapping
from typing import TypeVar

import equinox as eqx
import jax

import unxt as u

from ._paths import check_paths, get_leaf, resolves, set_leaf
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
    `mcmc.get_samples()` or the output of `numpyro.infer.Predictive`. Draws
    grouped by chain need their chain axis flattened first. For SVI with a
    mapping of priors, draw from the guide,
    `Predictive(guide, params=params, num_samples=n)`, because a predictive of
    the model leaves out latent sites. With a prior function the path sites are
    deterministic, so draw from the model,
    `Predictive(model, guide=guide, params=params, num_samples=n)`. With
    `name`, the keys are the site names `gnp.sample` gave (`"mw/halo.m"`), and
    keys outside `"<name>/"` or that are not paths, such as the sites of a prior
    function, are ignored; without it, every key is a path.
    Paths missing from `draws` keep the tree's value, broadcast along the draw
    axis. Bare draws are read in the units `gnp.sample` uses.

    Parameters
    ----------
    tree
        The object the draws were sampled on.
    draws
        A mapping of paths, or of site names with `name`, to arrays of draws.
    name
        The prefix of the site names: the `name` given to `gnp.sample`, with
        any outer scope prefixes in front, as in `"outer/mw"`.
    units
        As for `gnp.sample`.

    Returns
    -------
    object
        `tree` with a leading draw axis on every array leaf. Map a function
        over it with `equinox.filter_vmap`.

    Raises
    ------
    KeyError
        Without `name`, if a key names no path in `tree`; with it, if no key
        under `"<name>/"` does. The message lists the unknown keys.
    ValueError
        If `draws` is empty, if two paths overlap, or if a leaf has a
        dimension and no unit system is found on its path or given as `units`.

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
    if not draws:
        msg = "no draws given"
        raise ValueError(msg)
    if name is not None:
        prefix = f"{name}/"
        given = list(draws)
        draws = {k[len(prefix) :]: v for k, v in draws.items() if k.startswith(prefix)}
        if not draws:
            msg = (
                f"no draws start with {prefix!r}; some keys given are {given[:5]}. "
                "Under an outer numpyro scope, `name` is the whole prefix, as in "
                "'outer/mw'."
            )
            raise KeyError(msg)
    unknown = [path for path in draws if not resolves(tree, path)]
    if name is not None:
        # The sites a prior function makes are not paths; its values are also
        # recorded by path.
        draws = {k: v for k, v in draws.items() if k not in unknown}
        if not draws:
            msg = f"draws under {prefix!r} name no path in the tree: {unknown}"
            raise KeyError(msg)
    elif unknown:
        msg = f"draws name no path in the tree: {unknown}"
        raise KeyError(msg)
    check_paths(tree, draws)
    unit = {path: bare_unit(tree, path, units) for path in draws}

    def build(values: Mapping[str, jax.Array]) -> T:
        out = tree
        for path, value in values.items():
            new = to_leaf(value, get_leaf(out, path), unit[path])
            out = set_leaf(out, path, new)
        return out

    out: T = eqx.filter_vmap(build)(dict(draws))
    return out
