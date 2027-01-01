"""Orbit fields and `OrbitProblem` in `galax.integrate.solve`.

This is private API.

"""

__all__ = ["OrbitProblem", "for_field", "solve", "solve_field", "squeeze_time"]

from dataclasses import replace

from typing import Any, final

import diffrax as dfx
import equinox as eqx
import jax
import jaxmore.loop_strategies as lstrat
from plum import dispatch  # the shared one, so `solve` is `galax.integrate.solve`

import diffraxtra as dfxtra
import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

import galax.coordinates as gc
import galax.integrate as gi
import galax.potential as gp
from .field_base import AbstractOrbitField
from .field_hamiltonian import HamiltonianField
from .orbit import Orbit
from galax.integrate.utils import nan_where_failed, numbers_to_arrays, resolve_solver

# ===================================================================
# Orbit fields


def for_field(
    solver: dfxtra.AbstractDiffEqSolver, field: AbstractOrbitField, /, *times: Any
) -> dfxtra.AbstractDiffEqSolver:
    """Check that ``solver`` and ``times`` suit a field that couples its batch."""
    if not field.couples_batch:
        return solver
    if any(jnp.ndim(t) > 0 for t in times if t is not None):
        msg = (
            f"{type(field).__name__} couples the elements of a batch, so it is "
            "solved as one system, which needs scalar t0, t1 and dt0."
        )
        raise ValueError(msg)
    # With scalar times, diffraxtra's `Determine` already solves one system.
    if solver.loop_strategy not in (lstrat.NoLoop, lstrat.Determine):
        msg = (
            f"{type(field).__name__} couples the elements of a batch, so they "
            "can't be solved one at a time with "
            f"loop_strategy={solver.loop_strategy.__name__}. Use NoLoop or Determine."
        )
        raise ValueError(msg)
    return solver


@dispatch
def solve_field(
    field: AbstractOrbitField, problem: gi.IVP, solver: Any, /, **options: Any
) -> dfx.Solution:
    """Solve for one orbit or a batch of them."""
    t0, t1 = problem.t0, problem.t1
    n_steps = options.get("n_steps")
    solver = resolve_solver(solver, gi.default_solver, n_steps=n_steps)
    solver = for_field(solver, field, t0, t1, options.get("dt0"))
    return gi.integrate_field(
        field, problem.y0, t0, t1, solver=solver, y0_core_ndim=1, **options
    )


def squeeze_time(soln: dfx.Solution, /) -> dfx.Solution:
    """Drop a save-time axis of length 1."""
    if soln.ts.shape[-1] != 1:
        return soln
    ys = jax.tree.map(lambda y: y[..., 0, :], soln.ys)
    return eqx.tree_at(lambda s: (s.ts, s.ys), soln, (soln.ts[..., 0], ys))


# ===================================================================
# Orbits in a potential


@final
class OrbitProblem(eqx.Module):
    r"""The orbit through a phase-space point, over a stretch of time.

    The equations are $\dot{q} = p$ and $\dot{p} = -\nabla \Phi(q, t)$ in the
    potential $\Phi$. The unknown is $(q, p)(t)$ from `t0` to `t1`, and the
    condition is that the orbit goes through `w0` at the time `w0` holds.

    Parameters
    ----------
    pot
        The potential, or a `galax.orbits.HamiltonianField` of one.
    w0
        A point on the orbit. A `galax.coordinates.PhaseSpaceCoordinate` holds
        at its own time, which may be before, inside or after the stretch from
        `t0` to `t1`. A `galax.coordinates.PhaseSpacePosition`, a tuple
        `(q, p)` of Quantities or arrays, and an array of all six numbers hold
        at `t0`. Arrays are in the potential's units.
    t0, t1
        Start and end time. `t1` may be before `t0`. Plain numbers are in the
        potential's time unit.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.orbits as go
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=1e12, r_s=5, units="galactic")
    >>> w0 = gc.PhaseSpaceCoordinate(
    ...     q=u.Q([10, 0, 0], "kpc"), p=u.Q([0, 200, 0], "km/s"), t=u.Q(-100, "Myr")
    ... )
    >>> problem = go.OrbitProblem(pot, w0, u.Q(0, "Gyr"), u.Q(1, "Gyr"))

    `solve` takes the options `saveat`, `dense`, `dt0`, `n_steps`, `adjoint` and
    `throw`. An event of the solver counts from `t0` on. In a solve backward in
    time, diffrax gives the event minus the time. Without `saveat` the orbit has
    only its end:

    >>> go.solve(problem).t
    Q(1000., 'Myr')

    >>> orbit = go.solve(problem, saveat=u.Q([0, 0.5, 1], "Gyr"))
    >>> orbit.t
    Q([   0.,  500., 1000.], 'Myr')

    Arrays are in the potential's units, here kpc, kpc/Myr and Myr:

    >>> import jax.numpy as jnp
    >>> w0 = (jnp.array([10.0, 0, 0]), jnp.array([0, 0.2, 0]))
    >>> go.solve(go.OrbitProblem(pot, w0, 0.0, 1_000.0)).q.x.round(4)
    Q(6.7222, 'kpc')

    """

    pot: gp.AbstractPotential | HamiltonianField
    w0: Any = eqx.field(converter=numbers_to_arrays)
    t0: Any = eqx.field(converter=numbers_to_arrays)
    t1: Any = eqx.field(converter=numbers_to_arrays)

    def __check_init__(self) -> None:
        if not isinstance(self.pot, gp.AbstractPotential | HamiltonianField):
            msg = (  # type: ignore[unreachable]
                "OrbitProblem needs a potential or a HamiltonianField, got "
                f"{type(self.pot).__name__}. For another field use "
                "galax.integrate.IVP."
            )
            raise TypeError(msg)
        if isinstance(self.w0, gc.AbstractCompositePhaseSpaceCoordinate):
            msg = (
                "each part of a composite coordinate holds at its own time, so "
                "make one OrbitProblem for each."
            )
            raise TypeError(msg)


@u.unitsystem_of.dispatch  # type: ignore[misc]
def unitsystem_of(problem: OrbitProblem, /) -> u.AbstractUnitSystem:
    """Return the potential's units."""
    return u.unitsystem_of(problem.pot.units)


def _as_coordinate(w0: Any, units: u.AbstractUnitSystem, /) -> Any:
    if isinstance(w0, gc.AbstractPhaseSpaceCoordinate | gc.PhaseSpacePosition):
        return w0
    q, p = w0 if isinstance(w0, tuple) else jnp.split(w0, [3], axis=-1)
    q, p = u.Q.from_(q, units["length"]), u.Q.from_(p, units["speed"])
    return gc.PhaseSpacePosition(q=q, p=p)


@dispatch
@eqx.filter_jit
def solve(
    problem: OrbitProblem,
    solver: Any = None,
    /,
    *,
    saveat: Any = dfx.SaveAt(t1=True),  # noqa: B008
    dense: bool | None = None,
    dt0: Any = None,
    n_steps: int | None = None,
    adjoint: dfx.AbstractAdjoint | None = None,
    throw: bool = True,
) -> Orbit:
    """Solve for an orbit in a potential; gives a `galax.orbits.Orbit`."""
    options = {"dt0": dt0, "adjoint": adjoint, "throw": throw}
    pot, t0 = problem.pot, problem.t0
    field = pot if isinstance(pot, HamiltonianField) else HamiltonianField(pot)  # type: ignore[call-arg]
    solver = resolve_solver(solver, gi.default_solver, n_steps=n_steps)
    w0 = _as_coordinate(problem.w0, field.units)
    y0 = (w0.q, w0.p)

    # `w0` with its own time: go from there to `t0` first.
    earlier: tuple[Any, ...] = ()
    if isinstance(w0, gc.AbstractPhaseSpaceCoordinate):
        if n_steps is not None:
            msg = (
                "n_steps counts the steps from t0 to t1, but this w0 has its own "
                "time, from which the orbit goes to t0 first. Solve for that part "
                "on its own, and pass its end as (q, p)."
            )
            raise ValueError(msg)
        # An event is for the orbit asked for, not for the way there.
        to_t0 = replace(solver, event=None)
        leg = solve_field(field, gi.IVP(field, y0, w0.t, t0), to_t0, **options)
        y0, earlier = squeeze_time(leg).ys, (leg.result,)

    soln = solve_field(
        field,
        gi.IVP(field, y0, t0, problem.t1),
        solver,
        saveat=saveat,
        dense=dense,
        n_steps=n_steps,
        **options,
    )
    if not throw:
        soln = nan_where_failed(soln, *earlier)
    # The times asked for match diffrax's, but don't depend on the start, so
    # under `jax.vmap` the orbit's `t` can stay unbatched (see
    # `galax.orbits.shared_time_out_axes`). After an event diffrax's times differ.
    only_end = eqx.tree_equal(saveat, dfx.SaveAt(t1=True)) is True
    if (only_end or not isinstance(saveat, dfx.SaveAt)) and solver.event is None:
        ts = problem.t1[..., None] if only_end else saveat
        ts = jnp.atleast_1d(u.ustrip(AllowValue, field.units["time"], ts))
        ts = jnp.broadcast_to(ts, soln.ts.shape).astype(soln.ts.dtype)
        soln = replace(soln, ts=ts)
    return Orbit.from_(squeeze_time(soln), frame=w0.frame, units=field.units)
