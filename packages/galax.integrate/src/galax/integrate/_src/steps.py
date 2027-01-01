"""Solves in equal steps.

This is private API.

"""

__all__ = ["save_y", "solve_in_equal_steps"]

from dataclasses import replace

from jaxtyping import Array, PyTree
from typing import Any, final

import diffrax as dfx
import equinox as eqx
import jax

import diffraxtra as dfxtra
import quaxed.numpy as jnp

# What diffrax saves by default: the state itself.
save_y = dfx.SubSaveAt(t1=True).fn


@final
class _HeldFunction(eqx.Module):
    """``fn``, with every time replaced by ``t0`` where ``still``."""

    fn: Any
    t0: Array
    still: Array

    def __call__(self, t: Array, *args: Any, **kw: Any) -> Any:
        def hold(t: Any) -> Any:
            return jnp.where(self.still, self.t0, t)

        # diffrax gives an event the ends of the solve too.
        ends = {k: hold(kw[k]) for k in ("t0", "t1") if k in kw}
        return self.fn(hold(t), *args, **{**kw, **ends})


@final
class _HeldTime(dfx.AbstractTerm):  # type: ignore[misc]
    """``term``, with every time replaced by ``t0`` where ``still``."""

    term: dfx.AbstractTerm
    t0: Array
    still: Array

    def _time(self, t: Array) -> Array:
        return jnp.where(self.still, self.t0, t)  # type: ignore[no-any-return]

    def vf(self, t: Array, y: Any, args: Any) -> Any:
        return self.term.vf(self._time(t), y, args)

    def contr(self, t0: Array, t1: Array, **kw: Any) -> Any:
        return self.term.contr(self._time(t0), self._time(t1), **kw)

    def prod(self, vf: Any, control: Any) -> Any:
        return self.term.prod(vf, control)


def _check(solver: dfxtra.AbstractDiffEqSolver, n: Any, t0: Any, t1: Any) -> None:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        msg = f"n_steps must be a positive int, got {n!r}"
        raise ValueError(msg)
    controller = solver.stepsize_controller
    if not isinstance(controller, dfx.ConstantStepSize):
        msg = (
            f"n_steps sets the steps, and so does this solver's "
            f"{type(controller).__name__}. Pass one or the other; a scheme such "
            "as diffrax.Dopri8() has no controller of its own."
        )
        raise ValueError(msg)  # noqa: TRY004
    if jnp.ndim(t0) or jnp.ndim(t1):
        msg = (
            f"n_steps needs scalar t0 and t1, got shapes {jnp.shape(t0)} and "
            f"{jnp.shape(t1)}. Use jax.vmap for more than one stretch of time."
        )
        raise ValueError(msg)


def solve_in_equal_steps(
    solver: dfxtra.AbstractDiffEqSolver,
    terms: PyTree[dfx.AbstractTerm],
    t0: Any,
    t1: Any,
    y0: PyTree,
    args: PyTree,
    /,
    *,
    n_steps: int,
    saveat: dfx.SaveAt,
    **kwargs: Any,
) -> dfx.Solution:
    """Call ``solver`` with ``n_steps`` equal steps from ``t0`` to ``t1``.

    The steps are a `diffrax.StepTo` grid, since reverse-mode gradients can be
    wrong with `diffrax.ConstantStepSize` (diffrax#788).

    `diffrax.StepTo` refuses equal times. So a solve with ``t0 == t1`` takes its
    steps on a made-up grid, and the state stays. Only diffrax sees that grid: the
    terms, the events and a custom ``fn`` get ``t0``.
    """
    _check(solver, n_steps, t0, t1)
    if kwargs.get("controller_state") is not None:
        msg = (
            "n_steps makes its own steps, so it can't go on from a saved "
            "controller_state. Pass the solver_state alone."
        )
        raise ValueError(msg)
    dtype = jnp.result_type(t0, t1, float)
    t0, t1 = jnp.asarray(t0, dtype=dtype), jnp.asarray(t1, dtype=dtype)
    still = t0 == t1
    index = jnp.arange(n_steps + 1, dtype=dtype)
    grid = jnp.concat([t0 + (t1 - t0) * (index[:-1] / n_steps), t1[None]])
    # The barrier makes XLA compute the grid once. Rounded differently in the
    # backward pass, a save on a step's end would get a wrong gradient.
    grid = jax.lax.optimization_barrier(jnp.where(still, index, grid))  # type: ignore[no-untyped-call]

    def hold_sub(sub: dfx.SubSaveAt) -> dfx.SubSaveAt:
        if sub.fn is not save_y:
            sub = replace(sub, fn=_HeldFunction(sub.fn, t0, still))
        if sub.ts is None:
            return sub
        # diffrax's own check, which would see the made-up times.
        ts = jnp.asarray(sub.ts, dtype=dtype)
        msg = "saveat.ts must lie between t0 and t1."
        ts = eqx.error_if(ts, still & jnp.any(ts != t0), msg)
        return replace(sub, ts=jnp.where(still, 0, ts))

    is_sub = lambda x: isinstance(x, dfx.SubSaveAt)
    saveat = replace(saveat, subs=jax.tree.map(hold_sub, saveat.subs, is_leaf=is_sub))
    event = kwargs.pop("event", solver.event)
    if event is not None:
        hold = lambda fn: _HeldFunction(fn, t0, still)
        cond_fn = jax.tree.map(hold, event.cond_fn, is_leaf=callable)
        event = replace(event, cond_fn=cond_fn)
    solve = replace(solver, stepsize_controller=dfx.StepTo(grid))
    soln = solve(
        jax.tree.map(
            lambda term: _HeldTime(term, t0, still),
            terms,
            is_leaf=lambda x: (
                isinstance(x, dfx.AbstractTerm) and not isinstance(x, dfx.MultiTerm)
            ),
        ),
        grid[0],
        grid[-1],
        None,
        y0,
        args,
        saveat=saveat,
        event=event,
        max_steps=n_steps,
        **kwargs,
    )

    def real(t: Any) -> Any:
        return jnp.where(still & jnp.isfinite(t), t0, t)

    soln = eqx.tree_at(
        lambda s: (s.t0, s.t1, s.ts),
        soln,
        (real(soln.t0), real(soln.t1), jax.tree.map(real, soln.ts)),
        is_leaf=lambda x: x is None,
    )
    if not saveat.dense:
        return soln
    # As diffrax marks an interpolation without steps, which has only `y0` at `t0`.

    def marks(s: dfx.Solution) -> tuple[Any, Any]:
        # `diffraxtra` wraps the interpolation of a declared batch.
        dense = getattr(s.interpolation, "scalar_interpolation", s.interpolation)
        return dense.ts_size, dense.t0_if_trivial

    ts_size, t0_if_trivial = marks(soln)
    return eqx.tree_at(marks, soln, (jnp.where(still, 1, ts_size), real(t0_if_trivial)))
