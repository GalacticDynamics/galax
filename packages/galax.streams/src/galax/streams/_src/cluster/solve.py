"""The mass of a cluster in `galax.integrate.solve`.

This is private API.

"""

__all__ = ["default_solver"]

import dataclasses

from collections.abc import Mapping
from jaxtyping import PyTree
from typing import Any

import diffrax as dfx
import equinox as eqx
import optimistix as optx
from plum import dispatch  # the shared one, so this adds to `galax.integrate`'s

import diffraxtra as dfxtra
import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

import galax.integrate as gi
from .dmdt import AbstractMassRateField
from .events import MassBelowThreshold
from galax.integrate.utils import resolve_solver

default_solver = dataclasses.replace(
    gi.default_solver,
    stepsize_controller=dfx.PIDController(rtol=1e-6, atol=1e-6),
    max_steps=2**12,
)

default_event = dfx.Event(
    cond_fn=MassBelowThreshold(u.Q(0.0, "Msun")),
    root_finder=optx.Newton(1e-5, 1e-5, optx.rms_norm),
)


def event_args(args: PyTree, units: u.AbstractUnitSystem, y0: Any) -> PyTree:
    """Give the default event the field's units and a mass scale in ``args``.

    The mass is solved in the field's units, so those win over any the caller
    passed. ``mass_scale`` is the starting mass in those units; the event
    divides by the larger of it and the threshold, so the root finder's
    absolute tolerance acts as a relative one. The caller's dict is not
    changed. ``None`` and an empty tuple or list count as no args. Other
    ``args`` (for a custom event) are passed through as they are.
    """
    if args is None or (isinstance(args, tuple | list) and len(args) == 0):
        args = {}
    if isinstance(args, Mapping):
        return {**args, "units": units, "mass_scale": jnp.max(jnp.abs(y0))}
    return args


def for_mass(
    solver: dfxtra.AbstractDiffEqSolver, y0: Any
) -> dfxtra.AbstractDiffEqSolver:
    """Scale the default controller's ``atol`` down for a starting mass below 1.

    ``atol`` is in the field's mass unit, so 1e-6 lets a cluster of ~1e-6
    overshoot below 0. From a mass of 1 up nothing changes. A custom
    controller is used as given.
    """
    ctrl = solver.stepsize_controller
    if not eqx.tree_equal(ctrl, default_solver.stepsize_controller):
        return solver
    m = jnp.max(jnp.abs(y0))
    scale = jnp.where(m > 0, jnp.minimum(m, 1), 1)
    return eqx.tree_at(lambda s: s.stepsize_controller.atol, solver, ctrl.atol * scale)


@dispatch
def solve_field(
    field: AbstractMassRateField,
    problem: gi.IVP,
    solver: Any,
    /,
    *,
    event: Any = dataclasses.MISSING,
    args: PyTree = None,
    **options: Any,
) -> dfx.Solution:
    """Solve for the mass, up to when it runs out.

    ``event`` wins over the solver's own, and that over the default, which stops
    at zero mass. ``event=None`` lets the solve go on to the end.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.integrate as gi
    >>> import galax.streams.cluster as gsc

    A cluster that loses 100 solar masses per Myr:

    >>> field = gsc.CustomMassRateField(lambda t, M, args: -100.0, units="galactic")
    >>> problem = gi.IVP(field, 1e4, 0.0, 50.0)  # Msun, Myr
    >>> gi.solve(problem, saveat=[0, 25, 50]).ys.round(2)
    Array([10000.,  7500.,  5000.], dtype=float64)

    It has no mass left after 100 Myr, so a solve over 1 Gyr stops there:

    >>> t0, t1 = u.Q(0.0, "Gyr"), u.Q(1.0, "Gyr")
    >>> gi.solve(gi.IVP(field, u.Q(1e4, "Msun"), t0, t1)).ts.round(4)
    Array([100.], dtype=float64)

    """
    n_steps = options.get("n_steps")
    solver = resolve_solver(solver, default_solver, n_steps=n_steps)
    if event is dataclasses.MISSING:
        event = default_event if solver.event is None else solver.event
    y0 = u.ustrip(AllowValue, field.units["mass"], problem.y0)
    return gi.integrate_field(
        field,
        y0,
        problem.t0,
        problem.t1,
        solver=for_mass(solver, y0),
        event=event,
        args=event_args(args, field.units, y0),
        **options,
    )
