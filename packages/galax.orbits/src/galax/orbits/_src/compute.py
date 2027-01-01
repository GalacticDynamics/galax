"""Orbit interfacing with `diffrax`.

This is private API.

"""

__all__ = ["compute_orbit"]


from typing import Any

import diffrax as dfx
import equinox as eqx
from plum import dispatch

import diffraxtra as dfxtra
import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

import galax.coordinates as gc
import galax.orbits.custom_types as gt
import galax.potential as gp
from .field_hamiltonian import HamiltonianField
from .orbit import Orbit
from .solve import OrbitProblem, solve


@dispatch
@eqx.filter_jit
def compute_orbit(
    field: HamiltonianField | gp.AbstractPotential,
    w0: gc.AbstractPhaseSpaceCoordinate
    | gc.PhaseSpacePosition
    | gt.BtQP
    | gt.BtQParr
    | gt.BtSz6,
    ts: Any,
    /,
    *,
    solver: dfxtra.AbstractDiffEqSolver | dfx.AbstractSolver | None = None,
    dense: bool = False,
    dt0: Any = None,
    saveat: dfx.SaveAt | None = None,
) -> Orbit:
    ts = jnp.atleast_1d(u.ustrip(AllowValue, field.units["time"], ts))
    if saveat is not None and ts.shape != (2,):
        msg = f"with `saveat`, `ts` must be the span [t0, t1], got shape {ts.shape}"
        raise ValueError(msg)

    t0, t1, save = ts[0], ts[-1], ts if saveat is None else saveat
    if isinstance(w0, gc.AbstractPhaseSpaceCoordinate):
        if ts.shape == (1,):  # one solve, from the orbit's own time
            t0, save, dense = w0.t, dfx.SaveAt(t1=True), False
            w0 = gc.PhaseSpacePosition(q=w0.q, p=w0.p, frame=w0.frame)
        else:  # also the parts of a composite coordinate, as one batch
            w0 = gc.PhaseSpaceCoordinate(q=w0.q, p=w0.p, t=w0.t, frame=w0.frame)

    problem = OrbitProblem(field, w0, t0, t1)
    return solve(problem, solver, saveat=save, dense=dense, dt0=dt0)
