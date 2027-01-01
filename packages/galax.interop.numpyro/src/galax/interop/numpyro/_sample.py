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
from numpyro.primitives import Messenger
from unxt.quantity import AllowValue

from ._paths import check_paths, get_leaf, resolves, set_leaf
from ._units import bare_unit, path_unitsystem, to_leaf

T = TypeVar("T")


def _is_q(x: object) -> bool:
    return isinstance(x, u.AbstractQuantity)


def _has_quantity(d: dist.Distribution) -> bool:
    return any(_is_q(x) for x in jax.tree.leaves(d, is_leaf=_is_q))


def _draw(tree: Any, path: str, d: dist.Distribution, units: Any) -> tuple[Any, Any]:
    """Sample one site; return the bare draw and the unit it is in."""
    if not _has_quantity(d):
        return numpyro.sample(path, d), bare_unit(tree, path, units)
    unit = bare_unit(tree, path, units)  # raises with no unit system for a dimension
    if unit is None:
        msg = f"the prior on {path!r} has quantities, but the leaf is a bare number"
        raise TypeError(msg)
    # Only a dimensionless leaf gets here with no unit system.
    usys = path_unitsystem(tree, path, units) or u.unitsystems.dimensionless
    # rewrap=True gives a quantity, so stripping it in the leaf's unit checks the
    # prior's dimension.
    draw = unitful(lambda: numpyro.sample(path, d), usys, rewrap=True)()
    return draw, unit


class _SiteNames(Messenger):  # type: ignore[misc]  # numpyro is untyped
    """Record the names of sample and deterministic sites before any scope."""

    def __init__(self) -> None:
        super().__init__()
        self.names: list[str] = []

    def process_message(self, msg: dict[str, Any]) -> None:
        if msg["type"] in ("sample", "deterministic"):
            self.names.append(msg["name"])


def _check_own_sites(tree: Any, names: list[str]) -> None:
    """Raise if a prior function made a site named like a path of `tree`."""
    for site in names:
        if not resolves(tree, site):
            continue
        msg = (
            f"the prior function's site {site!r} is also a path of the tree, so "
            "its draws would be read back as that path. Rename the site."
        )
        raise ValueError(msg)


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
    `"<name>/<path>"`. The values a function returns are also recorded as
    `numpyro.deterministic` sites under their paths, so the function's own
    sites must not be named like a path of `tree`. They must also be bare:
    wrap a function whose own sites use quantities in
    `unxts.interop.numpyro.unitful`, as in `unitful(prior, "galactic")`. To fix
    a value the function returns, condition its own site; conditioning the
    path site does nothing, but substituting it does.

    A bare prior is read in the unit system of the innermost object on the path
    that has one (see `unxt.unitsystem_of`), else in `units`. A prior with
    quantity parameters is converted to that unit system, so every draw is a bare
    number in the tree's own units. A prior on a leaf with a dimension needs a
    unit system either way. Give a prior on a dimension with no name, such as
    mass per time, bare.

    Parameters
    ----------
    name
        The prefix of the sample sites, as in `"mw"` for `"mw/halo.m"`.
    tree
        Any galax object, or a mapping or module that holds some.
    prior
        A mapping of paths to distributions, or a function that returns a
        mapping of paths to values.
    units
        The unit system to read bare priors in when no object on the path has
        one.

    Returns
    -------
    object
        `tree` with each named leaf replaced by its draw: a `Constant`
        parameter for a parameter, a quantity for a quantity, a bare value for
        a bare leaf.

    Raises
    ------
    ValueError
        If two paths overlap (`"halo"` and `"halo.m"`), if a prior is on a
        leaf with a dimension and no unit system is found on its path or given
        as `units`, or if a prior function's own site is named like a path.
    KeyError
        If a path names no leaf; the message lists the valid paths.
    TypeError
        If a prior with quantities, or a quantity a prior function returns, is
        on a bare leaf, or if a prior function returns something other than a
        mapping.
    unxts.interop.numpyro.UnitfulError
        If a prior with quantities is on a dimension with no name, such as
        mass per time; give such a prior bare.
    astropy.units.UnitConversionError
        If a prior with quantities has the wrong dimension for its leaf.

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
            own = _SiteNames()  # numpyro's __enter__ returns None
            with own:
                values: object = prior()  # checked below, whatever the hint says
            if not isinstance(values, Mapping):
                msg = f"a prior function must return a mapping, not {type(values)}"
                raise TypeError(msg)
            _check_own_sites(tree, own.names)
            check_paths(tree, values)
            draws = {}
            for path, value in values.items():
                unit = bare_unit(tree, path, units)
                if unit is None and _is_q(value):
                    msg = f"the prior on {path!r} gives a quantity for a bare number"
                    raise TypeError(msg)
                bare = value if unit is None else u.ustrip(AllowValue, unit, value)
                # Record the value by its path, for `from_draws`.
                bare = numpyro.deterministic(path, bare)
                draws[path] = (bare, unit)
        else:
            check_paths(tree, prior)
            draws = {}
            for path, d in prior.items():
                value, unit = _draw(tree, path, d, units)
                bare = value if unit is None else u.ustrip(AllowValue, unit, value)
                draws[path] = (bare, unit)
    for path, (bare, unit) in draws.items():
        tree = set_leaf(tree, path, to_leaf(bare, get_leaf(tree, path), unit))
    return tree
