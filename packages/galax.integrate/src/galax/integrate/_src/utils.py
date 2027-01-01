"""Utils for field solvers.

Semi-public API: import these from `galax.integrate.utils`.

"""

__all__ = ["nan_where_failed", "numbers_to_arrays", "parse_saveat", "resolve_solver"]

from dataclasses import fields, replace

from jaxtyping import ArrayLike, PyTree
from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
from plum import dispatch

import diffraxtra as dfxtra
import quaxed.numpy as jnp
import unxt as u

from .solver import AbstractSolver

#####################################################################
# Parse the solver


def resolve_solver(
    solver: dfxtra.AbstractDiffEqSolver | dfx.AbstractSolver | None,
    default: dfxtra.DiffEqSolver,
    /,
    *,
    n_steps: int | None = None,
) -> dfxtra.AbstractDiffEqSolver:
    """Return the solver to use: the one given, or ``default`` where it is open.

    With ``n_steps`` the default's own step-size control is left out.

    Examples
    --------
    >>> import diffrax as dfx
    >>> import galax.integrate as gi
    >>> from galax.integrate.utils import resolve_solver

    >>> resolve_solver(None, gi.default_solver) is gi.default_solver
    True

    A bare diffrax scheme takes the default's other settings:

    >>> resolve_solver(dfx.Tsit5(), gi.default_solver).stepsize_controller.rtol
    1e-08

    """
    if n_steps is not None:
        default = replace(default, stepsize_controller=dfx.ConstantStepSize())
    if solver is None:
        return default
    if isinstance(solver, dfx.AbstractSolver):
        return replace(default, solver=solver)
    if isinstance(solver, AbstractSolver):
        # A plain solver with the same settings, which `replace` keeps plain.
        kw = {f.name: getattr(solver, f.name) for f in fields(dfxtra.DiffEqSolver)}
        return dfxtra.DiffEqSolver(**kw)
    return solver


#####################################################################
# Parse numbers


def numbers_to_arrays(tree: PyTree, /) -> PyTree:
    """Make plain numbers arrays, so that new values don't compile again."""
    return jax.tree.map(jnp.asarray, tree)


#####################################################################
# Failed solves


def nan_where_failed(soln: dfx.Solution, /, *earlier: dfx.RESULTS) -> dfx.Solution:
    """Set the states of failed solves to NaN, also in the interpolation.

    ``earlier`` has the results of solves that ``soln`` started from. A solve
    that an event stopped has not failed. The interpolation of a batch on shared
    times is one, so it is NaN when any of the solves failed.
    """
    ok = dfx.is_okay(soln.result)
    for result in earlier:
        ok = ok & dfx.is_okay(result)

    def mark(tree: Any, ok: Any, /) -> Any:
        def one(x: Any, /) -> Any:
            if not eqx.is_inexact_array(x):
                return x
            shape = ok.shape + (1,) * (x.ndim - ok.ndim)
            return jnp.where(ok.reshape(shape), x, jnp.nan)

        return jax.tree.map(one, tree)

    dense, dense_ok = soln.interpolation, ok
    if isinstance(dense, dfxtra.VectorizedDenseInterpolation):
        # Its arrays have one axis for the batch, of length 1 for a single system.
        dense_ok = ok.reshape(-1) if dense.batch_shape else jnp.all(ok)[None]
    return replace(soln, ys=mark(soln.ys, ok), interpolation=mark(dense, dense_ok))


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
    _: u.AbstractUnitSystem | None,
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
