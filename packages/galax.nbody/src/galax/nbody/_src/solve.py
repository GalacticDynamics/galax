"""N-body fields in `galax.integrate.solve`.

This is private API.

"""

__all__: list[str] = []

from dataclasses import replace

from typing import Any

import diffrax as dfx
from plum import dispatch  # the shared one, so this adds to `galax.integrate`'s

import galax.integrate as gi
from .evolve import check_float64
from .field import NBodyField
from galax.integrate.utils import resolve_solver, solve_field as _solve_field
from galax.orbits import AbstractOrbitField

default_solver = replace(
    gi.default_solver, solver=gi.Leapfrog(), adjoint=dfx.RecursiveCheckpointAdjoint()
)


@dispatch
def solve_field(
    field: NBodyField, problem: gi.IVP, solver: Any, /, **options: Any
) -> dfx.Solution:
    """Solve for all particles at once, by default with equal leapfrog steps."""
    check_float64()
    n_steps = options.get("n_steps")
    if solver is None and n_steps is None:
        msg = (
            "an N-body solve needs n_steps, the number of equal steps, or a "
            "solver that picks its own, such as galax.integrate.default_solver."
        )
        raise ValueError(msg)
    solver = resolve_solver(solver, default_solver, n_steps=n_steps)
    solve_orbits = _solve_field.invoke(AbstractOrbitField, gi.IVP, Any)
    return solve_orbits(field, problem, solver, **options)
