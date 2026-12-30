"""Integration settings and the progenitor's orbit on the release lattice."""

__all__ = [
    "default_solver",
    "host_terms",
    "is_lattice",
    "progenitor_states",
    "solve_on",
    "step_grid",
]

from collections.abc import Callable
from jaxtyping import Array
from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp

import diffraxtra as dfxtra

import galax.integrate as gi
import galax.potential as gp
from .fields import _grad, _identity, _terms
from .schedule import Times, Uniform

sg = jax.lax.stop_gradient


def default_solver() -> dfxtra.DiffEqSolver:
    """Return the default solver: `Leapfrog` on the schedule's lattice.

    ``max_steps=None`` means "take it from the lattice".
    """
    return dfxtra.DiffEqSolver(
        solver=gi.Leapfrog(),
        stepsize_controller=dfx.ConstantStepSize(),
        adjoint=dfx.RecursiveCheckpointAdjoint(),
        max_steps=None,
    )


def is_lattice(solver: dfxtra.DiffEqSolver) -> bool:
    """Whether the solver steps on the schedule's lattice (fixed step)."""
    return isinstance(solver.stepsize_controller, dfx.ConstantStepSize)


def host_terms(pot: gp.AbstractPotential, solver: dfxtra.DiffEqSolver) -> Any:
    """Return the terms of a test particle in ``pot``, in the potential's units.

    `Leapfrog` takes two terms on ``y = (q, p)``; any other solver takes one
    term on ``y = w`` of shape ``(..., 6)``.
    """
    return _terms(lambda t, q, args: -_grad(pot, q, t), _identity, solver)  # noqa: ARG005


def step_grid(schedule: Uniform | Times) -> Array | Uniform:
    """Return what a fixed-step solve steps over: a `Uniform` itself, else the grid."""
    return schedule if isinstance(schedule, Uniform) else schedule.grid()


def _size(grid: Array | Uniform) -> int:
    """Return the number of points of ``grid``, an array or a `Uniform` lattice."""
    return grid.n_steps() + 1 if isinstance(grid, Uniform) else grid.shape[0]


class _IndexTime(dfx.AbstractTerm):  # type: ignore[misc]
    """``term`` in index time: the step ``s -> s + 1`` is ``grid[s] -> grid[s + 1]``.

    A step between equal grid points has zero control, so it leaves the state as
    it is; diffrax's `StepTo` rejects such a step in physical time. A `Uniform`
    ``grid`` computes its points from its scalars, so there is no lattice-sized
    table of physical times and no lattice-sized cotangent in a gradient; the
    step controller keeps its index grid.
    ``reverse`` (a `Uniform` ``grid``) reads the points last to first, so a
    solve from the last point to the first runs forward in index time, as on
    the reversed table.
    """

    term: dfx.AbstractTerm
    grid: Array | Uniform
    reverse: bool = eqx.field(default=False, static=True)

    def _point(self, k: Array) -> Array:
        if isinstance(self.grid, Uniform):
            n = self.grid.n_steps()
            return self.grid._time_at(n - k if self.reverse else k)  # noqa: SLF001
        return self.grid[k]

    def _time(self, s: Array) -> Array:
        """Physical time at index time ``s``.

        Linear in ``grid``, and exact at integers on a finite grid.
        """
        last = _size(self.grid) - 1
        i = jnp.clip(jnp.floor(s), 0, last).astype(int)
        j = jnp.minimum(i + 1, last)
        a = self._point(i)
        return a + (s - i) * (self._point(j) - a)

    def vf(self, t: Array, y: Any, args: Any) -> Any:
        return self.term.vf(self._time(t), y, args)

    def contr(self, t0: Array, t1: Array, **kwargs: Any) -> Any:  # noqa: ARG002
        return self.term.contr(self._time(t0), self._time(t1))

    def prod(self, vf: Any, control: Any) -> Any:
        return self.term.prod(vf, control)


def _solve(
    solver: dfxtra.DiffEqSolver,
    terms: Any,
    w0: Array,
    step_ts: Array | Uniform,
    saveat: dfx.SaveAt,
    args: Any = None,
    gate: Callable[[dfx.AbstractTerm], Any] | None = None,
    *,
    reverse: bool = False,
    start: int = 0,
) -> Any:
    """Solve from the states ``w0`` (..., 6) and return the saved ones ``ys``.

    ``ys`` is ``(T, ..., 6)``; for `Leapfrog`, which integrates ``(q, p)``, it is
    the pair of ``(T, ..., 3)`` arrays, so that a long trajectory is never
    copied into one array. A failed solve gives NaN instead of raising.

    ``step_ts`` is the grid: for a fixed-step solve an array or a `Uniform`
    lattice, for an adaptive one an array. A fixed-step solve steps from
    ``step_ts[k]`` to ``step_ts[k + 1]`` in index time
    (`_IndexTime`), so equal or NaN times never make diffrax raise. The terms
    still see physical times. ``gate`` (fixed steps only) wraps each
    index-time term, so it sees the step index ``k``. ``reverse`` solves from
    the grid's last point to its first, reading the grid from that end, so ``k``
    counts from there. ``start`` (static, fixed steps) drops
    the first ``start`` points along the solve's direction, with no sliced array.

    An adaptive solve over zero time takes no steps, so diffrax drops the
    tangents of its times. Each saved state (at ``saveat.ts``, else at the end)
    gets the first-order one, ``f(y0) (dt_save - dt0)``, which is exact at zero
    span for finite times, ``y0`` and ``f(y0)``. ``f`` is the solver's vector
    field, so a solver with two terms works too.
    """
    split = isinstance(solver.solver, gi.Leapfrog)
    y0 = (w0[..., :3], w0[..., 3:]) if split else w0
    t0: Any
    t1: Any
    max_steps: Any
    controller: Any
    if is_lattice(solver):
        if reverse and not isinstance(step_ts, Uniform):
            step_ts, reverse = step_ts[::-1], False
        m = _size(step_ts)
        gate = (lambda x: x) if gate is None else gate
        terms = jax.tree.map(
            lambda x: gate(_IndexTime(x, step_ts, reverse)),
            terms,
            is_leaf=lambda x: isinstance(x, dfx.AbstractTerm),
        )
        # Integer index times are exact, so these are the grid's steps. Index
        # time always runs forward; `_IndexTime` reads a reversed grid back to
        # front. The steps are a `StepTo` over the index grid: a
        # `ConstantStepSize` has step times an ulp off an integer in the
        # checkpointed backward pass (diffrax#788), which the release gates read.
        t0, t1 = float(start), float(m - 1)
        controller = dfx.StepTo(ts=jnp.arange(start, m, dtype=float))
        max_steps = m - 1 - start
    else:
        ts: Array = step_ts  # type: ignore[assignment]  # adaptive: an array
        t0, t1 = (ts[-1], ts[0]) if reverse else (ts[0], ts[-1])
        max_steps = solver.max_steps
        if max_steps == "auto":  # as `DiffEqSolver.__call__` resolves it
            ctrl = solver.stepsize_controller
            # 4096 is `diffrax.diffeqsolve`'s default.
            max_steps = len(ctrl.ts) - 1 if isinstance(ctrl, dfx.StepTo) else 4096
        if max_steps is None:
            # Unbounded, a NaN state would loop forever instead of giving NaN.
            msg = "an adaptive solve needs an integer `max_steps`, got None"
            raise ValueError(msg)
        controller = solver.stepsize_controller

    sol = dfx.diffeqsolve(
        terms,
        solver.solver,
        t0,
        t1,
        dt0=None,
        y0=y0,
        args=args,
        saveat=saveat,
        stepsize_controller=controller,
        adjoint=solver.adjoint,
        max_steps=max_steps,
        throw=False,
    )
    ok = sol.result == dfx.RESULTS.successful
    ys = jax.tree.map(lambda y: jnp.where(ok, y, jnp.nan), sol.ys)
    if not is_lattice(solver):
        save = t1[None] if saveat.subs.ts is None else saveat.subs.ts
        dt = (save - sg(save)) - (t0 - sg(t0))  # zeros, with the tangents
        vf = solver.solver.func(terms, t0, y0, args)
        dy = jax.vmap(lambda d: jax.tree.map(lambda v: v * d, vf))(dt)
        ys = jax.tree.map(lambda a, b: jnp.where(t0 == t1, a + b, a), ys, dy)
    return ys


def solve_on(
    solver: dfxtra.DiffEqSolver,
    terms: Any,
    w0: Array,
    step_ts: Array | Uniform,
    *,
    args: Any = None,
    gate: Callable[[dfx.AbstractTerm], Any] | None = None,
    reverse: bool = False,
    start: int = 0,
) -> Array:
    """Return the final state (..., 6) after solving ``w0`` along ``step_ts``.

    A fixed-step solver takes exactly the steps of ``step_ts``; an adaptive one
    needs an array and runs from ``step_ts[0]`` to ``step_ts[-1]``. The
    arguments are those of `_solve`; ``args`` go to the terms. A failed solve
    gives NaN, it never raises.
    """
    saveat = dfx.SaveAt(t1=True)
    ys = _solve(
        solver, terms, w0, step_ts, saveat, args, gate, reverse=reverse, start=start
    )
    w = jax.tree.map(lambda y: y[0], ys)
    return jnp.concat(w, axis=-1) if isinstance(w, tuple) else w


def progenitor_states(
    pot: gp.AbstractPotential,
    w_today: Array,
    schedule: Uniform | Times,
    solver: dfxtra.DiffEqSolver,
) -> tuple[Array, Array, Array]:
    """Return the progenitor's ``(q, p, ok)`` on ``schedule.grid()``.

    ``q`` and ``p`` are ``(M, 3)``; read states with `_states_at`. It
    integrates ``w_today`` back from ``t1`` to the first grid point, then
    forward saving every grid point. A fixed-step solver steps back and forth
    on the grid, so the states at the release times are the integrator's own;
    a grid over zero time gives ``w_today`` at every point. An adaptive one
    saves at the grid points. A non-finite time or `w_today`, a release after
    `t1` or a non-finite host force at `w_today` makes ``ok`` false.
    """
    grid = schedule.grid()
    terms = host_terms(pot, solver)
    ok = (
        jnp.all(jnp.isfinite(grid))
        & jnp.all(schedule.release_times() <= schedule.t1)
        & jnp.all(jnp.isfinite(w_today))
        # Only the force is checked: the potential is `-inf` for some valid
        # hosts (Zhao).
        & jnp.all(jnp.isfinite(gp.gradient(pot, w_today[:3], schedule.t1)))
    )
    steps: Array | Uniform
    if is_lattice(solver):
        # Back and forth on the same grid: Leapfrog retraces its steps, so the
        # orbit passes through `w_today` at t1.
        steps = step_grid(schedule)
        saveat = dfx.SaveAt(t0=True, steps=True)
    else:
        # Over zero time an adaptive solve takes no steps: stepped, a bad point
        # would raise (`SaveAt(ts=...)`) or grind to `max_steps`.
        steps = jnp.where(ok, grid, 0.0)
        saveat = dfx.SaveAt(ts=steps)
    w_start = solve_on(solver, terms, w_today, steps, reverse=True)
    ys = _solve(solver, terms, w_start, steps, saveat)
    q, p = ys if isinstance(ys, tuple) else (ys[:, :3], ys[:, 3:])
    return q, p, ok


def _states_at(q: Array, p: Array, ok: Array, idx: Any) -> Array:
    """Return the progenitor's states ``(..., 6)`` at grid indices ``idx``.

    ``(q, p, ok)`` is from `progenitor_states`; the states are NaN unless
    ``ok``.
    """
    return jnp.where(ok, jnp.concat([q[idx], p[idx]], axis=-1), jnp.nan)
