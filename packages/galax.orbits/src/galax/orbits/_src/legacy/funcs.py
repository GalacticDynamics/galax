"""galax: Galactic Dynamix in Jax."""

__all__ = ["evaluate_orbit"]

import os
import warnings
from pathlib import Path

from typing import Any, Literal

import diffrax as dfx
import plum
from plum import dispatch

import diffraxtra as dfxtra
import quaxed.numpy as jnp
from unxt.quantity import Quantity as FastQ

import galax.coordinates as gc
import galax.orbits.custom_types as gt
import galax.potential as gp
from .integrator import Integrator
from galax.orbits import HamiltonianField, Orbit, compute_orbit
from galax.orbits._src.solver import DEFAULT_SOLVER

# Frames to skip so the warning points at the caller. plum's `__call__` is a Python
# frame only where plum is not compiled (e.g. its pure-Python wheel on 3.14), so a
# fixed `stacklevel` lands on it there. Directories, not this file: before 3.14
# `skip_file_prefixes` never matches a prefix that is a whole filename.
_SKIP_FRAMES = tuple(f"{Path(f).parent}{os.sep}" for f in (__file__, plum.__file__))


@dispatch
def evaluate_orbit(
    pot: gp.AbstractPotential,
    w0: gc.PhaseSpaceCoordinate
    | gc.PhaseSpacePosition
    | gt.BtQP
    | gt.BtQParr
    | gt.BtSz6,
    t: Any,
    /,
    *,
    integrator: Integrator | None = None,
    solver: dfxtra.AbstractDiffEqSolver | dfx.AbstractSolver | None = None,
    dt0: Any = None,
    dense: Literal[True, False] = False,
) -> Orbit:
    """Compute an orbit in a potential.

    :class:`~galax.coordinates.PhaseSpaceCoordinate` includes a time in addition
    to the position (and velocity) information, enabling the orbit to be
    evaluated over a time range that is different from the initial time of the
    position.

    Parameters
    ----------
    pot : :class:`~galax.potential.AbstractPotential`
        The potential in which to integrate the orbit.
    w0 : PhaseSpacePosition | Array[number, (*batch, 6)]
        The phase-space position (includes velocity and time) from which to
        integrate. Integration includes the time of the initial position, so be
        sure to set the initial time to the desired value. See the `t` argument
        for more details.

        - :class:`~galax.coordinates.PhaseSpaceCoordinate`[number, (*batch,)]:
            The full phase-space position, including position, velocity, and
            time. `w0` will be integrated from ``w0.t`` to ``t[0]``, then
            integrated from ``t[0]`` to ``t[1]``, returning the orbit calculated
            at `t`.
        - :class:`~galax.coordinates.PhaseSpacePosition`[number, (*batch,)]:
            The partial phase-space position, including position and velocity.
            `w0` will be integrated from ``t[0]`` to ``t[1]``, returning the
            orbit calculated at `t`.
        - tuple[Array[number, (*batch, 3)], Array[number, (*batch, 3)]]:
            A :class:`~galax.coordinates.PhaseSpacePosition` will be
            constructed, interpreting the array as the  'q', 'p', with 't' set
            to ``t[0]``.
        - tuple[Quantity[number, (*batch, 3)], Quantity[number, (*batch, 3)]]:
            As for the tuple of arrays, but with units.
        - Array[number, (*batch, 6)]:
            A :class:`~galax.coordinates.PhaseSpacePosition` will be
            constructed, interpreting the array as the  'q', 'p' (each
            Array[number, (*batch, 3)]) arguments, with 't' set to ``t[0]``.
    t: Quantity[number, (time,), 'time']
        Array of times at which to compute the orbit. The first element should
        be the initial time and the last element should be the final time and
        the array should be monotonically moving from the first to final time.
        See the Examples section for options when constructing this argument.

        .. note::

            This is NOT the timesteps to use for integration, which are
            controlled by the `solver`; the default solver is adaptive.

    solver : keyword-only
        Solver to use: a `diffraxtra.DiffEqSolver` or a diffrax scheme, as for
        `galax.integrate.solve`. The default (`None`) is a Dopri8 solver with
        adaptive steps,
        ``rtol=atol=1e-7`` and ``max_steps=2**16`` (lift the limit with
        ``OrbitSolver(max_steps=...)``). It is used twice when `w0`
        has a time: once to integrate from ``w0.t`` to ``t[0]`` and then from
        ``t[0]`` to ``t[-1]``. Its ``loop_strategy`` sets how a batch is
        solved.
        See also :func:`~galax.orbits.compute_orbit`, which this calls.

    dt0 : Quantity[number, (), 'time'] | float | None, keyword-only
        Initial step size. Required by fixed-step solvers (those with
        ``stepsize_controller=diffrax.ConstantStepSize()``), where it is the step
        size. A bare number is read in the potential's time unit. Only its size
        is used, the solver sets its sign per leg.

    integrator : :class:`~galax.orbits.integrate.Integrator`, keyword-only
        Deprecated. Use `solver` and `dt0`; `Integrator` is deprecated. If given,
        it is used in place of the default solver. Passing it together with
        `solver` or `dt0` raises a `TypeError`.

    dense: bool, optional keyword-only
        If `True`, return a dense (interpolated) orbit.  If `False`, return the
        orbit at the requested times.  Default is `False`.

    Examples
    --------
    First some imports:

    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.potential as gp
    >>> import galax.orbits as go

    We can then create the point-mass' potential, with galactic units:

    >>> potential = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")

    We can then integrate an initial phase-space position in this potential to
    get an orbit:

    >>> w0 = gc.PhaseSpaceCoordinate(q=u.Q([10, 0, 0], "kpc"),
    ...                              p=u.Q([0, 200, 0], "km/s"),
    ...                              t=u.Q(-100, "Myr"))
    >>> ts = u.Q(jnp.linspace(0, 1, 4), "Gyr")
    >>> orbit = go.integrate.evaluate_orbit(potential, w0, ts)
    >>> orbit.shape
    (4,)

    There are 4 points in the orbit, corresponding to the 4 requested return
    times. These are the times at which the orbit is evaluated, not the times at
    which the orbit is integrated. The phase-space position `w0` is defined at
    ``t=-100``, but the orbit is integrated from ``t=0`` to ``t=1000``.

    A single time gives an orbit without a time axis:

    >>> orbit = go.integrate.evaluate_orbit(potential, w0, u.Q(0.5, "Gyr"))
    >>> orbit.shape
    ()

    We can also integrate a batch of orbits at once:

    >>> w0 = gc.PhaseSpaceCoordinate(q=u.Q([[10, 0, 0], [10., 0, 0]], "kpc"),
    ...                              p=u.Q([[0, 200, 0], [0, 220, 0]], "km/s"),
    ...                              t=u.Q([-100, -150], "Myr"))
    >>> orbit = go.integrate.evaluate_orbit(potential, w0, ts)
    >>> orbit.shape
    (2, 4)

    A :class:`~galax.coordinates.PhaseSpaceCoordinate` is integrated from its own
    time to ``t[0]`` and then over `t`, so the orbit differs from one started at
    ``t[0]``:

    >>> w0 = gc.PhaseSpaceCoordinate(q=u.Q([10, 0, 0], "kpc"),
    ...                              p=u.Q([0, 200, 0], "km/s"),
    ...                              t=u.Q(0, "Myr"))
    >>> ts = u.Q(jnp.linspace(0.3, 1, 8), "Gyr")
    >>> orbit = go.integrate.evaluate_orbit(potential, w0, ts)

    Here ``w0`` is integrated from ``t=0`` to ``t=300`` and then from ``t=300`` to
    ``t=1000``.

    .. note::

        If you want to reproduce :mod:`gala`'s behavior, you can use
        :class:`~galax.coordinates.PhaseSpacePosition`. `evaluate_orbit` will then
        assume ``w0`` is defined at `t`[0].

    .. versionchanged:: 0.1

        `evaluate_orbit` runs on :class:`~galax.orbits.OrbitSolver` through
        :func:`~galax.orbits.compute_orbit`, which changes these results:

        - A single time, scalar or of length 1, gives an orbit with the time axis
          dropped (shape ``()`` for one `w0`) where it used to give ``(1,)``. With
          ``dense=True`` and a :class:`~galax.coordinates.PhaseSpaceCoordinate`
          `w0`, that orbit has no interpolant.
        - The orbit's ``frame`` is the frame of `w0`, where it used to be the
          simulation frame whatever the frame of `w0`.
        - The solver's ``max_steps`` bounds every integration; a sparse
          `Integrator` call had no step limit.

    """
    _warn_if_integrator(integrator, solver, dt0)
    return _evaluate_orbit(
        pot, w0, t, integrator=integrator, solver=solver, dt0=dt0, dense=dense
    )


def _warn_if_integrator(integrator: Any, solver: Any, dt0: Any, /) -> None:
    """Reject `integrator` with `solver` or `dt0`, and warn about `integrator`.

    The warning is attributed to the first frame outside `legacy/` and plum.
    """
    if integrator is None:
        return
    if solver is not None or dt0 is not None:
        msg = "`integrator` can't be combined with `solver` or `dt0`"
        raise TypeError(msg)
    warnings.warn(
        "`evaluate_orbit(..., integrator=...)` is deprecated; use `solver=` "
        "(an `OrbitSolver`) and `dt0=` instead.",
        DeprecationWarning,
        stacklevel=2,
        skip_file_prefixes=_SKIP_FRAMES,
    )


def _evaluate_orbit(
    pot: gp.AbstractPotential,
    w0: Any,
    t: Any,
    /,
    *,
    integrator: Integrator | None,
    solver: dfxtra.AbstractDiffEqSolver | dfx.AbstractSolver | None,
    dt0: Any,
    dense: bool,
) -> Orbit:
    """Compute an orbit in a potential."""
    if integrator is not None:
        return _evaluate_orbit_with_integrator(pot, w0, t, integrator, dense=dense)

    solver = DEFAULT_SOLVER if solver is None else solver
    return compute_orbit(pot, w0, t, solver=solver, dense=dense, dt0=dt0)


def _evaluate_orbit_with_integrator(
    pot: gp.AbstractPotential,
    w0: Any,
    t: Any,
    integrator: Integrator,
    /,
    *,
    dense: bool,
) -> Orbit:
    """Compute an orbit with an `Integrator`, the way `evaluate_orbit` once did."""
    units = pot.units
    t = jnp.atleast_1d(FastQ.from_(t, units["time"]))  # ensure t units

    field = HamiltonianField(pot)  # type: ignore[call-arg]

    # Parse t0 for the initial integration
    tw0 = w0.t if hasattr(w0, "t") else t[0]

    # Initial integration `w0.t` to `t[0]`.
    qp0 = integrator(
        field,
        w0,
        tw0,
        jnp.full_like(tw0, fill_value=t[0]),
        dense=False,
    )

    # Orbit integration `t[0]` to `t[-1]`
    ws = integrator(field, qp0, t[0], t[-1], saveat=t, dense=dense)

    return Orbit(
        q=ws.q,
        p=ws.p,
        t=t,
        frame=ws.frame,
        interpolant=getattr(ws, "interpolant", None),
    )


@dispatch
def evaluate_orbit(
    pot: gp.AbstractPotential,
    w0: gc.PhaseSpaceCoordinate
    | gc.PhaseSpacePosition
    | gt.BtQP
    | gt.BtQParr
    | gt.BtSz6,
    /,
    *,
    t: Any,
    **kwargs: Any,
) -> Orbit:
    """Compute an orbit in a potential, supporting `t` as a keyword argument.

    Examples
    --------
    First some imports:

    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.potential as gp
    >>> import galax.orbits as go

    We can then create the point-mass' potential, with galactic units:

    >>> potential = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")

    We can then integrate an initial phase-space position in this potential to
    get an orbit:

    >>> w0 = gc.PhaseSpaceCoordinate(q=u.Q([10, 0, 0], "kpc"),
    ...                              p=u.Q([0, 200, 0], "km/s"),
    ...                              t=u.Q(-100, "Myr"))
    >>> ts = jnp.linspace(0, 1000, 4)  # (1 Gyr, 4 steps)
    >>> orbit = go.integrate.evaluate_orbit(potential, w0, t=ts)
    >>> orbit
    Orbit( q=CartesianPos3D(...), p=CartesianVel3D(...), t=Q([...], 'Myr'),
           frame=SimulationFrame(), interpolant=None )

    """
    kw = {"integrator": None, "solver": None, "dt0": None, "dense": False} | kwargs
    _warn_if_integrator(kw["integrator"], kw["solver"], kw["dt0"])
    return _evaluate_orbit(pot, w0, t, **kw)
