"""Utils for field solvers.

Semi-public API: import these from `galax.fields.utils`.

"""

__all__ = [
    "drop_unread_estimate",
    "parse_saveat",
]

from dataclasses import replace

from jaxtyping import ArrayLike
from typing import Any

import diffrax as dfx
from plum import dispatch

import diffraxtra as dfxtra
import quaxed.numpy as jnp
import unxt as u

from .leapfrog import Leapfrog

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


@dispatch
def drop_unread_estimate(solver: Any, stepsize_controller: Any, /) -> Any:
    """Return ``solver``, with `Leapfrog`'s error estimate off for fixed steps.

    With `diffrax.ConstantStepSize` or `diffrax.StepTo` nothing reads the error
    estimate. Without it `Leapfrog`'s state is the force alone, so a gradient
    through a checkpointed adjoint stores no extra force. Other solvers and
    other controllers, wrapped ones included, are returned unchanged. So is a
    subclass whose ``__init__`` doesn't take the argument to change.

    Examples
    --------
    >>> import diffrax as dfx
    >>> import galax.fields as gf
    >>> from galax.fields.utils import drop_unread_estimate

    >>> drop_unread_estimate(gf.Leapfrog(), dfx.ConstantStepSize())
    Leapfrog(error_estimate=False)
    >>> drop_unread_estimate(gf.Leapfrog(), dfx.PIDController(rtol=1e-6, atol=1e-6))
    Leapfrog()

    A `diffraxtra.DiffEqSolver` is checked against its own controller:

    >>> import diffraxtra as dfxtra
    >>> s = dfxtra.DiffEqSolver(
    ...     gf.Leapfrog(), stepsize_controller=dfx.ConstantStepSize()
    ... )
    >>> drop_unread_estimate(s).solver
    Leapfrog(error_estimate=False)

    """
    fixed = (dfx.ConstantStepSize, dfx.StepTo)
    if not (
        # Not `isinstance`: diffrax's metaclass also matches a wrapped Leapfrog
        # (`HalfSolver(Leapfrog())`), which has no `error_estimate`.
        issubclass(type(solver), Leapfrog)
        and solver.error_estimate
        and isinstance(stepsize_controller, fixed)
    ):
        return solver
    return _replace_or_keep(solver, error_estimate=False)


@dispatch
def drop_unread_estimate(
    solver: dfxtra.AbstractDiffEqSolver, /
) -> dfxtra.AbstractDiffEqSolver:
    """Return ``solver`` with its inner solver checked against its controller."""
    inner = drop_unread_estimate(solver.solver, solver.stepsize_controller)
    return solver if inner is solver.solver else _replace_or_keep(solver, solver=inner)


def _replace_or_keep(obj: Any, /, **changes: Any) -> Any:
    try:
        return replace(obj, **changes)
    except (TypeError, ValueError):  # a subclass `__init__` without the argument,
        return obj  # or an `init=False` field: keeping it costs memory only
