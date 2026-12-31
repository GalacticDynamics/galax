"""Initial-value problems and how to solve them.

This is private API.

"""

__all__ = ["IVP", "default_solver", "integrate_field", "solve", "solve_field"]

from dataclasses import replace

from jaxtyping import PyTree
from typing import Any, final

import diffrax as dfx
import equinox as eqx
import jaxmore.loop_strategies as lstrat
from plum import dispatch  # the shared one, so every galax `solve` is this one

import diffraxtra as dfxtra
import unxt as u

from .adjoint import ForwardOrDirect
from .fields import AbstractField
from .utils import (
    nan_where_failed,
    numbers_to_arrays,
    parse_saveat,
    resolve_solver,
)

default_solver = dfxtra.DiffEqSolver(
    dfx.Dopri8(),
    stepsize_controller=dfx.PIDController(rtol=1e-8, atol=1e-8),
    adjoint=ForwardOrDirect(),
    max_steps=2**16,
    loop_strategy=lstrat.Determine,
)


# ===================================================================


@final
class IVP(eqx.Module):
    r"""An initial-value problem: a field, a start and a stretch of time.

    The equation is $dy/dt = f(t, y, \mathrm{args})$ with the field $f$, the
    unknown is $y(t)$ from `t0` to `t1`, and the condition is $y(t_0) = y_0$.

    Parameters
    ----------
    field
        The right-hand side, a `galax.integrate.AbstractField`. For an orbit in
        a potential use `galax.orbits.OrbitProblem`.
    y0
        The state at `t0`: a PyTree of arrays, numbers or Quantities.
    t0, t1
        Start and end time. `t1` may be before `t0`. Plain numbers are in the
        field's time unit.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.integrate as gi

    Exponential decay, with a rate of 0.003 per Myr:

    >>> field = gi.CustomField(lambda t, y, args: -0.003 * y)
    >>> problem = gi.IVP(field, u.Q(1.0, "kpc"), u.Q(0.0, "Gyr"), u.Q(1.0, "Gyr"))
    >>> gi.solve(problem).ys.round(4)
    Array([0.0498], dtype=float64)

    """

    field: AbstractField
    y0: PyTree = eqx.field(converter=numbers_to_arrays)
    t0: Any = eqx.field(converter=numbers_to_arrays)
    t1: Any = eqx.field(converter=numbers_to_arrays)

    def __check_init__(self) -> None:
        if not isinstance(self.field, AbstractField):
            msg = (  # type: ignore[unreachable]
                "IVP needs a galax.integrate.AbstractField, got "
                f"{type(self.field).__name__}. For an orbit in a potential use "
                "galax.orbits.OrbitProblem, and for a function wrap it in "
                "galax.integrate.CustomField."
            )
            raise TypeError(msg)


@u.unitsystem_of.dispatch  # type: ignore[misc]
def unitsystem_of(problem: IVP, /) -> u.AbstractUnitSystem:
    """Return the field's units, dimensionless if it has none."""
    return u.unitsystem_of(problem.field.units)


# ===================================================================


def integrate_field(
    field: AbstractField,
    y0: PyTree,
    t0: Any,
    t1: Any,
    /,
    *,
    solver: dfxtra.AbstractDiffEqSolver | dfx.AbstractSolver | None = None,
    saveat: Any = dfx.SaveAt(t1=True),  # noqa: B008
    dense: bool | None = None,
    dt0: Any = None,
    n_steps: int | None = None,
    args: PyTree = None,
    adjoint: dfx.AbstractAdjoint | None = None,
    **diffeqsolve_kw: Any,
) -> dfx.Solution:
    """Integrate a field from ``t0`` to ``t1``: the low-level call.

    It converts units and calls `diffrax.diffeqsolve` once. Most code wants
    `galax.integrate.solve`, which also knows what each kind of field needs,
    such as batches of orbits, or a stop where a cluster has lost all its mass.
    Use this function inside your own compiled code, or to go on from a saved
    solver state.

    Parameters
    ----------
    field : `galax.integrate.AbstractField`
        The field to integrate.
    y0
        The state at ``t0``, a PyTree of arrays or Quantities.
    t0, t1
        Start and end time. ``t1`` may be before ``t0``.
    solver
        A `diffraxtra.DiffEqSolver`, used as given; a diffrax scheme such as
        `diffrax.Tsit5`, which runs with the other settings of
        `galax.integrate.default_solver`; or `None`, for that default itself.
    saveat
        The times to save at, or a `diffrax.SaveAt`. By default only the end.
    dense : bool, optional
        Whether to return an interpolation too.
    dt0
        The size of the first step, or of every step with constant steps.
    n_steps : int, optional
        Take this many equal steps from ``t0`` to ``t1``. See
        `galax.integrate.solve`.
    args : PyTree[Any]
        Passed on to the field.
    adjoint
        How to differentiate the solve, in place of the solver's own `adjoint`.
        See `galax.integrate.solve`.
    diffeqsolve_kw : Any
        Passed on to `diffrax.diffeqsolve`, for example ``solver_state``,
        ``controller_state``, ``event`` or ``throw``.

    Examples
    --------
    >>> import diffrax as dfx
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.integrate as gi

    Exponential decay, ``dy/dt = -k y`` with ``k = 0.003`` per Myr:

    >>> field = gi.CustomField(lambda t, y, args: -0.003 * y)

    - From `jax.Array`:

    >>> ts = jnp.linspace(0, 1_000, 5)  # [Myr]
    >>> soln = gi.integrate_field(field, jnp.array([1.0]), 0, 1_000, saveat=ts)
    >>> soln.ys.round(4)
    Array([[1.    ],
           [0.4724],
           [0.2231],
           [0.1054],
           [0.0498]], dtype=float64)

    - From `unxt.Quantity`:

    >>> t0, t1 = u.Q(0, "Gyr"), u.Q(1, "Gyr")
    >>> gi.integrate_field(field, u.Q([1.0], "kpc"), t0, t1).ys.round(4)
    Array([[0.0498]], dtype=float64)

    The state can be any PyTree. Here is a harmonic oscillator with state
    ``(x, v)``, where each `unxt.Quantity` leaf is converted to the field's
    units according to its dimension:

    >>> osc = gi.CustomField(lambda t, y, args: (y[1], -0.001 * y[0]))
    >>> y0 = (u.Q(1.0, "kpc"), u.Q(0.0, "km/s"))
    >>> x, v = gi.integrate_field(osc, y0, t0, t1, saveat=u.Q([0.5, 1], "Gyr")).ys
    >>> x.round(4)
    Array([-0.9947,  0.9787], dtype=float64)

    Go on from where a solve stopped, with its steps:

    >>> end = dfx.SaveAt(t1=True, solver_state=True, controller_state=True)
    >>> a = gi.integrate_field(field, 1.0, 0, 400, saveat=end)
    >>> b = gi.integrate_field(field, a.ys[-1], 400, 1_000,
    ...     solver_state=a.solver_state, controller_state=a.controller_state)
    >>> b.ys.round(4)
    Array([0.0498], dtype=float64)

    """
    y0, t0, t1, dt0 = numbers_to_arrays((y0, t0, t1, dt0))
    _, y0 = field.parse_inputs(t0, y0, ustrip=True)
    solver = resolve_solver(solver, default_solver, n_steps=n_steps)
    if adjoint is not None:
        solver = replace(solver, adjoint=adjoint)
    # The solver converts the times to the field's time unit.
    return solver(
        field,
        t0=t0,
        t1=t1,
        dt0=dt0,
        n_steps=n_steps,
        y0=y0,
        args=args,
        saveat=parse_saveat(field.units, saveat, dense=dense),
        **diffeqsolve_kw,
    )


# ===================================================================


@dispatch.abstract
def solve_field(field: Any, problem: Any, solver: Any, /, **options: Any) -> Any:
    """Solve an `IVP` by the kind of its field; for galax's own packages.

    Users call `galax.integrate.solve`, which passes the problem's field as the
    first argument. A package registers a method here for its own fields.
    """


@dispatch  # type: ignore[no-redef]
def solve_field(
    field: AbstractField, problem: IVP, solver: Any, /, **options: Any
) -> dfx.Solution:
    """Solve any field with `integrate_field`."""
    return integrate_field(
        field, problem.y0, problem.t0, problem.t1, solver=solver, **options
    )


@dispatch
@eqx.filter_jit
def solve(problem: IVP, solver: Any = None, /, **options: Any) -> Any:
    """Solve a problem.

    Parameters
    ----------
    problem
        The question. An `IVP` gives a `diffrax.Solution`. Other galax packages
        add their own problems, such as `galax.orbits.OrbitProblem`.
    solver
        How to answer it: a `diffraxtra.DiffEqSolver`, used as given; a diffrax
        scheme such as `diffrax.Tsit5`, which runs with the default's other
        settings; or `None`, for the default of that kind of field.
    options
        ``saveat``, ``dense``, ``dt0``, ``n_steps``, ``args``, ``adjoint`` and the
        other keywords of `galax.integrate.integrate_field`. A solve that fails, for
        example because it needs too many steps, raises an error. With
        ``throw=False`` its states are NaN instead, but its derivatives are 0, so
        check the states. In a batch the other solves keep theirs, unless the
        batch shares its times: that is one solve.
        In a loop pass options as arrays: each new plain number compiles again.

    Notes
    -----
    `jax.jacfwd` and `jax.grad` both work through a solve with the default
    solver, or with a scheme. (Only an N-body field takes `jax.grad` alone, unless
    you pass an ``adjoint``.) That costs speed, but only for derivatives. If you
    need one kind only, pass its own ``adjoint``:

    - ``adjoint=diffrax.ForwardMode()`` for `jax.jacfwd` and `jax.jvp`. The
      default takes up to 3 times as long for one orbit, and up to 1.5 times for
      a batch of 1000.
    - ``adjoint=diffrax.RecursiveCheckpointAdjoint()`` for `jax.grad` and
      `jax.vjp`. The default takes up to 1.8 times as long.

    An ``adjoint`` that you pass, or that your own solver has, is used as it is.

    By default the step size follows the error. ``n_steps=2000`` takes 2000 equal
    steps instead, whose size `jax.grad` and `jax.jacfwd` differentiate too. It is
    a plain int, for one ``t0`` and one ``t1`` (which can be traced), and goes with
    a scheme or no solver, not with ``dt0`` or a solver that controls its own
    steps. An implicit scheme then needs a root finder with its own tolerances.

    Examples
    --------
    >>> import diffrax as dfx
    >>> import jax
    >>> import unxt as u
    >>> import galax.integrate as gi

    >>> field = gi.CustomField(lambda t, y, args: -0.003 * y)
    >>> problem = gi.IVP(field, 1.0, 0.0, 1_000.0)
    >>> gi.solve(problem, dfx.Tsit5(), saveat=u.Q([0.5, 1.0], "Gyr")).ys.round(4)
    Array([0.2231, 0.0498], dtype=float64)

    A hundred equal steps:

    >>> gi.solve(problem, dfx.Heun(), n_steps=100).stats["num_steps"]
    Array(100, dtype=...)

    The derivative of the end in the start:

    >>> end = lambda y0: gi.solve(gi.IVP(field, y0, 0.0, 1_000.0)).ys[0]
    >>> [round(float(d(end)(1.0)), 4) for d in (jax.grad, jax.jacfwd)]
    [0.0498, 0.0498]

    """
    soln = solve_field(problem.field, problem, solver, **options)
    return soln if options.get("throw", True) else nan_where_failed(soln)
