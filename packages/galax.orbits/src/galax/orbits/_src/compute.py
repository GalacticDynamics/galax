"""Orbit interfacing with `diffrax`.

This is private API.

"""

__all__ = ["compute_orbit"]


from typing import Any

import equinox as eqx
from plum import dispatch

import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

import galax.coordinates as gc
import galax.orbits.custom_types as gt
import galax.potential as gp
from .field_hamiltonian import HamiltonianField
from .orbit import Orbit
from .solver import OrbitSolver

default_solver = OrbitSolver()


@dispatch
@eqx.filter_jit
def compute_orbit(
    field: HamiltonianField | gp.AbstractPotential,
    w0: gc.AbstractPhaseSpaceCoordinate,
    ts: Any,
    /,
    *,
    solver: OrbitSolver | None = None,
    dense: bool = False,
    dt0: Any = None,
) -> Orbit:
    # Parse inputs
    thefield = field if isinstance(field, HamiltonianField) else HamiltonianField(field)
    solver = default_solver if solver is None else solver
    units = thefield.units
    ts = jnp.atleast_1d(u.ustrip(AllowValue, units["time"], ts))  # ensure t units
    # Only the size of `dt0` is used; the solver sets its sign per leg.
    dt0 = None if dt0 is None else u.ustrip(AllowValue, units["time"], dt0)

    # Initial integration from `w0.t` to `ts[0]`
    # TODO: use `.init()`, `.run()` instead then can directly pass the state
    soln0 = solver.solve(thefield, w0, ts[0], dense=False, unbatch_time=True, dt0=dt0)

    # Integrate from `ts[0]` to `ts[-1]`
    if ts.shape == (1,):
        soln = soln0
    else:
        soln = solver.solve(
            thefield,
            soln0.ys,
            ts[0],
            ts[-1],
            saveat=ts,
            dense=dense,
            unbatch_time=True,
            vectorize_interpolation=True,
            dt0=dt0,
        )

    # Return the orbit
    return Orbit.from_(soln, frame=w0.frame, units=units)


@dispatch
@eqx.filter_jit
def compute_orbit(
    field: gp.AbstractPotential | HamiltonianField,
    w0: gc.PhaseSpacePosition,
    ts: Any,
    /,
    *,
    solver: OrbitSolver | None = None,
    dense: bool = False,
    dt0: Any = None,
) -> Orbit:
    # Parse inputs
    thefield = field if isinstance(field, HamiltonianField) else HamiltonianField(field)
    solver = OrbitSolver() if solver is None else solver
    units = thefield.units
    ts = jnp.atleast_1d(u.ustrip(AllowValue, units["time"], ts))  # ensure t units
    # Only the size of `dt0` is used; the solver sets its sign per leg.
    dt0 = None if dt0 is None else u.ustrip(AllowValue, units["time"], dt0)

    # Integrate from `ts[0]` to `ts[-1]`
    soln = solver.solve(
        thefield,
        w0,
        ts[0],
        ts[-1],
        saveat=ts,
        dense=dense,
        unbatch_time=True,
        vectorize_interpolation=True,
        dt0=dt0,
    )

    # Return the orbit
    return Orbit.from_(soln, frame=w0.frame, units=thefield.units)


@dispatch
def compute_orbit(
    field: HamiltonianField | gp.AbstractPotential,
    w0: gt.BtQP,
    ts: Any,
    /,
    **kwargs: Any,
) -> Orbit:
    # A `(q, p)` tuple of quantities is a `PhaseSpacePosition` (`t` is `ts[0]`).
    q, p = w0
    return compute_orbit(field, gc.PhaseSpacePosition(q=q, p=p), ts, **kwargs)


@dispatch
def compute_orbit(
    field: HamiltonianField | gp.AbstractPotential,
    w0: gt.BtQParr | gt.BtSz6,
    ts: Any,
    /,
    **kwargs: Any,
) -> Orbit:
    # Arrays are read in the field's unit system.
    units = field.units
    q, p = w0 if isinstance(w0, tuple) else (w0[..., 0:3], w0[..., 3:6])
    qp = (u.Q.from_(q, units["length"]), u.Q.from_(p, units["speed"]))
    return compute_orbit(field, qp, ts, **kwargs)
