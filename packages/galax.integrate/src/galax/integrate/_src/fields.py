"""Fields."""

__all__ = ["AbstractField"]

import functools as ft
from dataclasses import KW_ONLY

from collections.abc import Callable
from jaxtyping import ArrayLike, PyTree
from typing import Any

import diffrax as dfx
import equinox as eqx
import equinox.internal as eqxi
import jax
import jaxmore
import jaxmore.loop_strategies as lstrat
from plum import dispatch

import diffraxtra as dfxtra
import quaxed.numpy as jnp
import unxt as u

from .steps import solve_in_equal_steps


class AbstractField(eqx.Module):
    """Abstract base class for fields.

    Calling a field evaluates it. Its `terms` method takes the
    `diffrax.AbstractSolver` object (or something that wraps it, like a
    `diffraxtra.DiffEqSolver`) and returns the terms that this solver needs.

    Examples
    --------
    >>> import diffrax as dfx
    >>> import quaxed.numpy as jnp
    >>> import galax.integrate as gi

    Define a field from a function, here exponential decay (``dy/dt = -k y``)
    with ``k = 0.003`` per Myr:

    >>> field = gi.CustomField(lambda t, y, args: -0.003 * y)

    Evaluate the field at a given time and state:

    >>> field(0.0, jnp.array([1.0]))
    Array([-0.003], dtype=float64)

    The state can be any PyTree, for example a harmonic oscillator with state
    ``(x, v)``:

    >>> osc = gi.CustomField(lambda t, y, args: (y[1], -0.001 * y[0]))
    >>> osc(0.0, (jnp.array(1.0), jnp.array(0.0)))
    (Array(0., dtype=float64, weak_type=True),
     Array(-0.001, dtype=float64, weak_type=True))

    For integration with `diffrax.diffeqsolve` the ``terms`` method returns the
    correctly-structured `diffrax.AbstractTerm` `jaxtyping.PyTree`. The term is
    a wrapper around the ``__call__`` method, which is `jax.jit`-ed for
    performance.

    >>> field.terms(dfx.Dopri8())
    ODETerm(...)

    For fields on orbits see `galax.dynamics.HamiltonianField`.

    """

    __call__: eqx.AbstractClassVar[Callable[..., Any]]

    _: KW_ONLY
    #: unit system of the field.
    units: eqx.AbstractVar[u.AbstractUnitSystem]

    @dispatch.abstract
    def terms(self, solver: Any, /) -> PyTree[dfx.AbstractTerm]:
        """Return the `diffrax.AbstractTerm` `jaxtyping.PyTree` for integration."""
        raise NotImplementedError  # pragma: no cover

    # TODO: consider the frame information, like in `galax.dynamics`'s `parse_to_t_y`
    @dispatch.abstract
    def parse_inputs(self, *args: Any, **kwargs: Any) -> Any:
        """Parse inputs for the field.

        Dispatches to this method should at least support the following:

        - `parse_inputs(self, t: Array, y0: PyTree[Array], /, *, ustrip: bool) -> tuple[Array, PyTree[Array]]`
        - `parse_inputs(self, t: Quantity, y0: PyTree[Quantity], /, *, ustrip: bool) -> tuple[Array, PyTree[Array]]`

        Where the output types are suitable for use with `diffrax`.

        """  # noqa: E501
        raise NotImplementedError


# ==================================================================
# Terms


@AbstractField.terms.dispatch
def terms(self: AbstractField, _: dfx.AbstractSolver, /) -> dfx.ODETerm:
    """Return diffeq terms, redispatching to the solver.

    This is the default implementation, which wraps the field's ``__call__``
    method in a `equinox.filter_jit`-ed function and returns an
    `diffrax.ODETerm`.

    Examples
    --------
    >>> import diffrax as dfx
    >>> import galax.integrate as gi

    >>> field = gi.CustomField(lambda t, y, args: -0.003 * y)

    >>> field.terms(dfx.Dopri8())
    ODETerm(...)

    """
    return dfx.ODETerm(eqx.filter_jit(self.__call__))


@AbstractField.terms.dispatch
def terms(
    self: AbstractField, wrapper: dfxtra.AbstractDiffEqSolver, /
) -> PyTree[dfx.AbstractTerm]:
    """Return diffeq terms, redispatching to the solver.

    Examples
    --------
    >>> import diffrax as dfx
    >>> import diffraxtra as dfxtra
    >>> import galax.integrate as gi

    >>> solver = dfxtra.DiffEqSolver(dfx.Dopri8())

    >>> field = gi.CustomField(lambda t, y, args: -0.003 * y)

    >>> field.terms(solver)
    ODETerm(...)

    """
    return self.terms(wrapper.solver)


# ==================================================================
# Inputs


# The default: any method a field has of its own comes first.
@AbstractField.parse_inputs.dispatch(precedence=-1)  # type: ignore[attr-defined,misc]
def parse_inputs(
    self: AbstractField, t: Any, y0: PyTree, /, *, ustrip: bool
) -> tuple[Any, PyTree]:
    """Convert each Quantity leaf to the units of its own dimension.

    Array and float leaves pass through. If ``ustrip`` is true the units are
    stripped.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.integrate as gi

    >>> field = gi.CustomField(lambda t, y, args: y, units="galactic")
    >>> field.parse_inputs(u.Q(1.0, "Gyr"), (u.Q(1.0, "kpc"), u.Q(1.0, "km/s")),
    ...                    ustrip=True)
    (Array(1000., dtype=float64, weak_type=True),
     (Array(1., dtype=float64, weak_type=True),
      Array(0.00102271, dtype=float64, weak_type=True)))

    """

    def convert(x: Any) -> Any:
        if not isinstance(x, u.AbstractQuantity):
            return x
        unit = self.units[u.dimension_of(x)]
        return u.ustrip(unit, x) if ustrip else u.uconvert(unit, x)

    return (
        jax.tree.map(convert, t, is_leaf=u.quantity.is_any_quantity),
        jax.tree.map(convert, y0, is_leaf=u.quantity.is_any_quantity),
    )


# ==================================================================
# Solves over zero time


# What diffrax saves by default: the state itself.
_save_y = dfx.SubSaveAt(t1=True).fn


@eqx.filter_custom_jvp
def _shift_in_time(ys: Any, dt: Any, still: Any, rate: Any, t0: Any, y0: Any) -> Any:
    """Return ``ys``, with the tangent of ``rate(t0, y0) * dt`` added if ``still``.

    ``dt`` and ``still`` have shape ``(*batch, time)``. ``rate`` is evaluated
    only when ``dt`` has a tangent and a solve is ``still``, and then for the whole
    batch. Elsewhere it may fail a check of the field's, or not be finite.
    """
    del dt, still, rate, t0, y0
    return ys


@_shift_in_time.def_jvp  # type: ignore[misc]
def _shift_in_time_jvp(primals: Any, tangents: Any) -> Any:
    ys, _, still, rate, t0, y0 = primals
    dys, dt, *_ = tangents
    if dt is None:
        return ys, dys
    n = dt.ndim - 1  # the axis of the save times in `ys`
    f0 = jax.lax.cond(
        eqxi.unvmap_any(still),  # `jax.vmap` keeps this a choice of one branch
        lambda: rate(t0, y0),
        lambda: jax.tree.map(
            lambda f: jnp.zeros(f.shape, f.dtype), jax.eval_shape(rate, t0, y0)
        ),
    )

    def add(y: Any, dy: Any, f: Any) -> Any:
        shape = dt.shape + (1,) * (y.ndim - dt.ndim)
        f = jnp.broadcast_to(f, y.shape[:n] + y.shape[n + 1 :])
        # Another element of the batch may start where the rate is not finite.
        f = jnp.where(still.reshape(shape), jnp.expand_dims(f, n), 0)
        shift = f * dt.reshape(shape).astype(y.dtype)
        return shift if dy is None else dy + shift

    return ys, jax.tree.map(add, ys, dys, f0)


def _with_time_derivatives(
    soln: dfx.Solution,
    saveat: dfx.SaveAt,
    solver: dfx.AbstractSolver,
    terms: PyTree[dfx.AbstractTerm],
    t0: Any,
    t1: Any,
    y0: PyTree[ArrayLike],
    args: PyTree[Any],
    /,
    *,
    strategy: type[lstrat.AbstractLoopStrategy],
) -> dfx.Solution:
    """Give a solve with ``t0 == t1`` the derivatives of its times.

    Such a solve takes no steps, and diffrax returns ``t0`` and ``y0`` for every
    save: the derivatives in ``t1`` and the save times are lost, and ``y0`` has
    none in ``t0``. To first order the state moves by ``f(t0, y0) (t - t0)``.
    This adds that and restores the save times ``t``. A second derivative that
    involves a time is right only for the time first and then the state or a
    parameter.

    ``strategy`` is how the solve ran over the batch, and the rate runs the same
    way, without copying what the batch shares: a field may work only so.

    Left as they are: elements that an event or an error stopped, dense output,
    a saved ``solver_state``, states saved by ``steps``, a custom ``fn`` or a
    list of ``subs``, and fields with a term other than `diffrax.ODETerm`.
    """
    sub = saveat.subs
    if not isinstance(sub, dfx.SubSaveAt) or sub.steps or sub.fn is not _save_y:
        return soln
    leaves = jax.tree.leaves(terms, is_leaf=lambda x: isinstance(x, dfx.AbstractTerm))
    if not all(isinstance(x, dfx.ODETerm) for x in leaves):
        return soln
    # The field gets floats, also for integer times and states, as in the solve.
    t0, t1 = (jnp.asarray(t, dtype=soln.ts.dtype) for t in (t0, t1))
    batch = soln.ts.shape[:-1]
    if 0 in batch:
        return soln
    start, end = (jnp.broadcast_to(t, batch)[..., None] for t in (t0, t1))
    # The times asked for, in the order diffrax saves them.
    ts = [start] if sub.t0 else []
    if sub.ts is not None:
        save = jnp.asarray(sub.ts, dtype=soln.ts.dtype)
        ts.append(jnp.broadcast_to(save, (*batch, len(save))))
    ts = jnp.concat([*ts, end] if sub.t1 else ts, axis=-1)

    # An event that stops a solve at `t0` does so for any end time.
    ran = (soln.result == dfx.RESULTS.successful)[..., None]
    still = ran & (start == end) & (soln.ts == ts)
    dt = jnp.where(still, ts - start, 0)

    n = len(batch)
    y0 = jax.tree.map(lambda y, y0: jnp.asarray(y0, dtype=y.dtype), soln.ys, y0)
    # As `diffraxtra` does: one system has the full batch in every leaf.
    if strategy is lstrat.NoLoop:
        y0 = jax.tree.map(
            lambda y, y0: jnp.broadcast_to(y0, y.shape[:n] + y.shape[n + 1 :]),
            soln.ys,
            y0,
        )
    treedef = jax.tree.structure(y0)
    cores = (",".join(map(str, y.shape[n + 1 :])) for y in jax.tree.leaves(soln.ys))
    one = jaxmore.loop(
        strategy,
        lambda t, *y: solver.func(terms, t, jax.tree.unflatten(treedef, y), args),
        signature=",".join(["()", *(f"({core})" for core in cores)]),
    )
    rate = lambda t, y: one(t, *jax.tree.leaves(y))
    # The field may close over traced values, which a `custom_jvp` can't see.
    rate = eqx.filter_closure_convert(rate, t0, y0)
    return eqx.tree_at(
        lambda s: (s.ts, s.ys),
        soln,
        (
            jnp.where(still, ts, soln.ts),
            _shift_in_time(soln.ys, dt, still, rate, t0, y0),
        ),
    )


# ==================================================================
# Compatibility with `diffraxtra.AbstractDiffEqSolver`


@dfxtra.AbstractDiffEqSolver.__call__.dispatch(precedence=1)  # type: ignore[misc]
@ft.partial(eqx.filter_jit)
def call(
    self: dfxtra.AbstractDiffEqSolver,
    field: AbstractField,
    /,
    t0: Any,
    t1: Any,
    dt0: Any | None,
    y0: PyTree[ArrayLike],
    args: PyTree[Any] = None,
    *,
    saveat: dfx.SaveAt = dfx.SaveAt(t1=True),  # noqa: B008
    n_steps: int | None = None,
    **kwargs: Any,
) -> dfx.Solution:
    """`diffraxtra.AbstractDiffEqSolver` supports `galax.integrate.AbstractField`.

    Re-dispatches to `diffraxtra.AbstractDiffEqSolver` after determining the
    terms structure.

    A given ``dt0`` sets the size of the first step, and ``t0 -> t1`` sets its
    direction. `diffrax.diffeqsolve` needs the sign of ``dt0`` to match
    ``t1 - t0``, so without this, one fixed-step solver could not integrate both
    backward and forward, as `galax.dynamics.evaluate_orbit` does when the
    orbit's start time lies inside the requested times.

    ``n_steps`` takes that many equal steps, in place of ``dt0``. It needs scalar
    ``t0`` and ``t1``, and a solver with `diffrax.ConstantStepSize`.

    Quantities in ``t0``, ``t1`` and ``dt0`` are converted to the field's time
    unit; plain numbers are taken to be in that unit already.

    When ``t0 == t1`` the first derivatives in ``t0``, ``t1`` and the save times
    are those of the field. diffrax alone gives zeros, since it takes no steps.
    They stay as diffrax gives them for dense output (where the one in ``t0`` is
    NaN in reverse mode), a saved ``solver_state``, ``SaveAt`` with ``steps``,
    ``fn`` or a list of ``subs``, a field with a term other than
    `diffrax.ODETerm`, and where an event stops the solve at ``t0``. In reverse
    mode with constant steps, diffrax gives NaN for a solve of zero length that
    is vmapped together with one that takes steps.

    A solve of zero length doesn't see an event whose value is exactly zero at
    ``t0``: the derivatives are the field's, also where that event would stop
    every longer solve at ``t0``, which makes the true derivatives zero.

    A derivative in the times evaluates the field at ``t0`` if a solve of the
    batch has zero length. It must then be finite there for the whole batch.

    """
    terms = field.terms(self.solver)
    # Only quantities: a field without a time unit still takes plain numbers.
    t0, t1, dt0 = (
        u.ustrip(field.units["time"], t) if isinstance(t, u.AbstractQuantity) else t
        for t in (t0, t1, dt0)
    )
    if dt0 is not None:
        dt0 = jnp.where(t1 < t0, -1, 1) * jnp.abs(dt0)
    if n_steps is None:
        soln = self(terms, t0, t1, dt0, y0, args, saveat=saveat, **kwargs)
    elif dt0 is None:
        soln = solve_in_equal_steps(
            self, terms, t0, t1, y0, args, n_steps=n_steps, saveat=saveat, **kwargs
        )
    else:
        msg = "n_steps and dt0 both set the size of the steps: pass one of them."
        raise ValueError(msg)

    # `diffraxtra` solves a batch that shares its times as one system.
    strategy = self.loop_strategy
    batched_times = any(jnp.ndim(t) > 0 for t in (t0, t1, dt0) if t is not None)
    if strategy is lstrat.Determine and not batched_times:
        strategy = lstrat.NoLoop
    return _with_time_derivatives(
        soln,
        saveat,
        self.solver,
        terms,
        t0,
        t1,
        y0,
        args,
        strategy=strategy,
    )
