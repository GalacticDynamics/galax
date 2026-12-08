"""Core integrator module."""

__all__ = ["Integrator"]

import warnings
from dataclasses import KW_ONLY

from collections.abc import Mapping
from jaxtyping import ArrayLike, Shaped
from typing import Any, Literal, TypeAlias, final

import diffrax as dfx
import equinox as eqx
import jax
from plum import dispatch

import diffraxtra as dfxtra
import quaxed.numpy as jnp
from unxt.quantity import AbstractQuantity, Quantity as FastQ
from xmmutablemap import ImmutableMap

import galax.coordinates as gc
import galax.orbits.custom_types as gt
from .interp_psp import InterpolatedPhaseSpaceCoordinate
from galax.orbits import AbstractOrbitField, OrbitSolver, PhaseSpaceInterpolation

IntLike: TypeAlias = gt.IntSz0 | int
FloatLike: TypeAlias = gt.FloatSz0 | float | int
RealSz0Like: TypeAlias = FloatLike | IntLike
Time: TypeAlias = gt.QuSz0 | RealSz0Like
Times: TypeAlias = gt.QuSzTime | gt.SzTime


save_t1_only = dfx.SaveAt(t1=True)

# The solver `Integrator` and `evaluate_orbit` use unless told otherwise.
DEFAULT_SOLVER = OrbitSolver(
    solver=dfx.Dopri8(scan_kind="bounded"),
    stepsize_controller=dfx.PIDController(rtol=1e-7, atol=1e-7),
    max_steps=2**16,
)

INTEGRATOR_DEPRECATION = (
    "`Integrator` is deprecated and will be removed in a future release. Use "
    "`galax.orbits.OrbitSolver` (``solver.solve(field, w0, t0, t1, saveat=..., "
    "dense=...)``) or `galax.orbits.compute_orbit` instead. The default "
    "`Integrator` solver is Dopri8 with ``PIDController(rtol=1e-7, atol=1e-7)`` "
    "and ``max_steps=2**16``; a bare `OrbitSolver()` uses ``rtol=atol=1e-8``. To "
    "reproduce the old numbers, pass ``OrbitSolver(stepsize_controller="
    "diffrax.PIDController(rtol=1e-7, atol=1e-7))``. Sparse `Integrator` calls "
    "had no step limit; an `OrbitSolver` stops at its ``max_steps`` (2**16 by "
    "default). A fixed step size goes in the ``dt0`` keyword of "
    "`OrbitSolver.solve`, in place of ``diffeq_kw``."
)


@final
class Integrator(eqx.Module):
    """Integrator using :func:`diffrax.diffeqsolve`.

    .. deprecated:: 0.1

        Use :class:`~galax.orbits.OrbitSolver` or
        :func:`~galax.orbits.compute_orbit`. Constructing an `Integrator` emits a
        `DeprecationWarning`.

    This integrator uses the :func:`diffrax.diffeqsolve` function to integrate
    the equations of motion. :func:`diffrax.diffeqsolve` supports a wide range
    of solvers and options. See the documentation of :func:`diffrax.diffeqsolve`
    for more information.

    Parameters
    ----------
    solver : diffrax.AbstractSolver, optional
        The solver to use. Default is
        :class:`diffrax.Dopri8`(``scan_kind="bounded"``).
    stepsize_controller : diffrax.AbstractStepSizeController, optional
        The stepsize controller to use. Default is a PID controller with
        relative and absolute tolerances of 1e-7.
    diffeq_kw : Mapping[str, Any], optional
        Keyword arguments to pass to :func:`diffrax.diffeqsolve`. Default is
        ``{"max_steps": None}``. With ``dense=True`` a ``"max_steps"`` of `None`
        (or none given) is dropped, so the solver's own ``max_steps`` applies.

    Examples
    --------
    First some imports:

    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.orbits as go
    >>> import galax.potential as gp

    Then we define initial conditions:

    >>> w0 = gc.PhaseSpacePosition(q=u.Q([10, 0, 0], "kpc"),
    ...                            p=u.Q([0, 200, 0], "km/s"))

    Now we can integrate the phase-space position for 1 Gyr, getting the final
    position.  The integrator accepts any function for the equations of motion.
    Here we will reproduce what happens with orbit integrations.

    >>> pot = gp.HernquistPotential(m_tot=1e12, r_s=5, units="galactic")
    >>> field = go.HamiltonianField(pot)

    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", DeprecationWarning)
    ...     integrator = go.integrate.Integrator()
    >>> t0, t1 = u.Q(0, "Gyr"), u.Q(1, "Gyr")
    >>> w = integrator(field, w0, t0, t1)
    >>> print(w)
    PhaseSpaceCoordinate(
        q=<CartesianPos3D: (x, y, z) [kpc]
            [ 6.247 -5.121  0.   ]>,
        p=<CartesianVel3D: (x, y, z) [kpc / Myr]
            [0.359 0.033 0.   ]>,
        t=Q(1000., 'Myr'), frame=SimulationFrame() )
    >>> w.shape
    ()

    Instead of just returning the final position, we can get the state of the
    system at any times ``saveat``:

    >>> ts = u.Q(jnp.linspace(0, 1, 10), "Gyr")  # 10 steps
    >>> ws = integrator(field, w0, t0, t1, saveat=ts)
    >>> ws
    PhaseSpaceCoordinate( q=CartesianPos3D(...), p=CartesianVel3D(...),
                          t=Q( [...], 'Myr' ), frame=SimulationFrame() )
    >>> ws.shape
    (10,)

    In all these examples the integrator was used to integrate a single
    position. The integrator can also be used to integrate a batch of initial
    conditions at once, returning a batch of final conditions (or a batch of
    conditions at the requested times ``saveat``):

    >>> w0 = gc.PhaseSpacePosition(q=u.Q([[10, 0, 0], [11, 0, 0]], "kpc"),
    ...                            p=u.Q([[0, 200, 0], [0, 210, 0]], "km/s"))
    >>> w = integrator(field, w0, t0, t1)
    >>> w.shape
    (2,)

    A cool feature of the integrator is that it can return an interpolated
    solution.

    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", DeprecationWarning)
    ...     w = integrator(field, w0, t0, t1, saveat=ts, dense=True)
    >>> type(w)
    <class 'galax.orbits...InterpolatedPhaseSpaceCoordinate'>

    The interpolated solution can be evaluated at any time in the domain to get
    the phase-space position at that time:

    >>> print(w(u.Q(100 * jnp.e, "Myr")))
    PhaseSpaceCoordinate(
        q=<CartesianPos3D: (x, y, z) [kpc]
            [[ 2.666 -6.846  0.   ]
             [-0.873 -9.098  0.   ]]>,
        p=<CartesianVel3D: (x, y, z) [kpc / Myr]
            [[ 0.149  0.386  0.   ]
             [ 0.235 -0.255  0.   ]]>,
        t=Q(271.82818285, 'Myr'), frame=SimulationFrame() )

    The interpolant is vectorized:

    >>> t = u.Q(jnp.linspace(0, 1, 100), "Gyr")
    >>> w(t)
    PhaseSpaceCoordinate( q=CartesianPos3D(...), p=CartesianVel3D(...),
                          t=Q( [...], 'Myr' ), frame=SimulationFrame() )

    And it works on batches:

    >>> w0 = gc.PhaseSpacePosition(q=u.Q([[10, 0, 0], [11, 0, 0]], "kpc"),
    ...                            p=u.Q([[0, 200, 0], [0, 210, 0]], "km/s"))
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", DeprecationWarning)
    ...     ws = integrator(field, w0, t0, t1, dense=True)
    >>> ws.shape
    (2,)
    >>> ws(t)
    PhaseSpaceCoordinate( q=CartesianPos3D(...), p=CartesianVel3D(...),
        t=Q( [ 0. , ... , 1000. ], 'Myr' ), frame=SimulationFrame() )

    """

    dynamics_solver: OrbitSolver = eqx.field(
        default=DEFAULT_SOLVER, converter=OrbitSolver.from_
    )
    _: KW_ONLY
    diffeq_kw: Mapping[str, Any] = eqx.field(
        default=(("max_steps", None),),
        static=True,
        converter=ImmutableMap,
    )

    def __post_init__(self) -> None:
        warnings.warn(INTEGRATOR_DEPRECATION, DeprecationWarning, stacklevel=5)

    # =====================================================
    # Call

    @eqx.filter_jit
    def _call_(
        self: "Integrator",
        field: AbstractOrbitField,
        q0: gt.BtQ,
        p0: gt.BtP,
        t0: gt.QuSz0,
        t1: gt.QuSz0,
        /,
        *,
        saveat: gt.QuSzTime | None = None,  # not jitted here
        dense: Literal[False, True] = False,
    ) -> gc.PhaseSpaceCoordinate | InterpolatedPhaseSpaceCoordinate:
        """Run the integrator.

        This handles the shape cases that `diffrax.diffeqsolve` can handle
        without application of `jax.vmap` or `jax.numpy.vectorize`.

        I/O shapes:

        - q0=(3,), p0=(3,), t0=(), t1=(), saveat=() -> ()
        - q0=(3,), p0=(3,), t0=(), t1=(), saveat=(T,) -> (T,)
        - q0=(*B,3), p0=(*B,3), t0=(), t1=(), saveat=() -> (*B,)
        - q0=(*B,3), p0=(*B,3), t0=(), t1=(), saveat=(T) -> (*B,T)

        Parameters
        ----------
        field : `galax.orbits.AbstractOrbitField`
            The field to integrate. Excluded from JIT.
        q0, p0 : Quantity[number, (*batch, 3), 'position' | 'speed']
            Initial conditions. Can have any (or no) batch dimensions. Included
            in JIT.
        t0, t1 : Quantity[number, (), 'time']
            Initial and final times. Included in JIT.

        saveat : Quantity[float, (T,), 'time'] | None, optional
            Times to return the computation.  If `None`, the computation is
            returned only at the final time. Excluded from JIT.
        dense : bool, optional
            Whether to return an interpolated solution. Excluded from JIT.

        """
        # Ensure `dense=True` won't raise an error.
        diffeq_kw = dict(self.diffeq_kw)
        if dense and diffeq_kw.get("max_steps") is None:
            diffeq_kw.pop("max_steps", None)

        # Perform the integration
        save_at = save_t1_only if saveat is None else saveat
        soln: dfx.Solution = self.dynamics_solver.solve(
            field, (q0, p0), t0, t1, saveat=save_at, dense=dense, **diffeq_kw
        )

        out_kw = {
            "frame": gc.frames.simulation_frame,  # TODO: determine the frame
            "units": field.units,
            "unbatch_time": saveat is None,
        }
        if not dense:
            return gc.PhaseSpaceCoordinate.from_(soln, **out_kw)
        interpolant = PhaseSpaceInterpolation(soln.interpolation, units=field.units)
        return InterpolatedPhaseSpaceCoordinate.from_(
            soln, **out_kw, interpolant=interpolant
        )

    # -----------------------------------------------------
    # Call method

    @dispatch.abstract
    def __call__(
        self, field: AbstractOrbitField, /, y0: Any, t0: Any, t1: Any, **kwargs: Any
    ) -> Any:
        """Integrate the equations of motion.

        Broadly, the integrator takes the field ``F`` and integrates the initial
        conditions ``y0`` from time ``t0`` to time ``t1``.

        This is the abstract method for the integrator. Actual methods are
        registered for dispatching below.

        """


# -------------------------------------------
# Scalar call


@Integrator.__call__.dispatch(precedence=2)
@eqx.filter_jit
def call(
    self: Integrator,
    field: AbstractOrbitField,
    qp0: gt.BtQP | gt.BtQParr | gt.BtSz6,
    t0: Time,
    t1: Time,
    /,
    *,
    saveat: Times | None = None,
    **kwargs: Any,
) -> gc.PhaseSpaceCoordinate | InterpolatedPhaseSpaceCoordinate:
    """Run the integrator.

    This is the base dispatch for the integrator and handles the shape cases
    that `diffrax.diffeqsolve` can handle without application of `jax.vmap`
    or `jax.numpy.vectorize`.

    I/O shapes:

    - y0=((3,),(3,)), t0=(), t1=(), saveat=() -> ()
    - y0=((3,),(3,)), t0=(), t1=(), saveat=(T,) -> (T,)
    - y0=((*batch,3),(*batch,3)), t0=(), t1=(), saveat=() -> (*batch,)
    - y0=((*batch,3),(*batch,3)), t0=(), t1=(), saveat=(T) -> (*batch,T)

    - y0=(6,), t0=(), t1=(), saveat=() -> ()
    - y0=(6,), t0=(), t1=(), saveat=(T,) -> (T,)
    - y0=(*batch,6), t0=(), t1=(), saveat=() -> (*batch,)
    - y0=(*batch,6), t0=(), t1=(), saveat=(T) -> (*batch,T)

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.orbits as go
    >>> import galax.potential as gp

    We define initial conditions:

    >>> w0 = gc.PhaseSpacePosition(q=u.Q([10, 0, 0], "kpc"),
    ...                            p=u.Q([0, 200, 0], "km/s")
    ...                            ).w(units="galactic")
    >>> w0.shape
    (6,)

    (Note that the ``t`` attribute is not used.)

    Now we can integrate the phase-space position for 1 Gyr, getting the
    final position.  The integrator accepts any function for the equations
    of motion.  Here we will reproduce what happens with orbit integrations.

    >>> pot = gp.HernquistPotential(m_tot=1e12, r_s=5, units="galactic")
    >>> field = go.HamiltonianField(pot)

    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", DeprecationWarning)
    ...     integrator = go.integrate.Integrator()
    >>> t0, t1 = u.Q(0, "Gyr"), u.Q(1, "Gyr")
    >>> w = integrator(field, w0, t0, t1)
    >>> w
    PhaseSpaceCoordinate( q=CartesianPos3D(...), p=CartesianVel3D(...),
                          t=Q(1000., 'Myr'), frame=SimulationFrame() )
    >>> w.shape
    ()

    We can also request the orbit at specific times:

    >>> ts = u.Q(jnp.linspace(0, 1, 10), "Myr")  # 10 steps
    >>> ws = integrator(field, w0, t0, t1, saveat=ts)
    >>> ws
    PhaseSpaceCoordinate( q=CartesianPos3D(...), p=CartesianVel3D(...),
                          t=Q([...], 'Myr'), frame=SimulationFrame() )
    >>> ws.shape
    (10,)

    """
    y0 = qp0 if isinstance(qp0, tuple) else (qp0[..., 0:3], qp0[..., 3:6])
    units = field.units
    return self._call_(
        field,
        FastQ.from_(y0[0], units["length"]),
        FastQ.from_(y0[1], units["speed"]),
        FastQ.from_(t0, units["time"]),
        FastQ.from_(t1, units["time"]),
        saveat=FastQ.from_(saveat, units["time"]) if saveat is not None else None,
        **kwargs,
    )


# -------------------------------------------
# Kwarg options


@Integrator.__call__.dispatch_multi(
    (Integrator, AbstractOrbitField),  # (F,)
    (Integrator, AbstractOrbitField, Any),  # (F, y0)
    (Integrator, AbstractOrbitField, Any, Any),  # (F, y0, t0)
)
def call(
    self: Integrator, field: AbstractOrbitField, *args: Any, **kwargs: Any
) -> gc.PhaseSpaceCoordinate | InterpolatedPhaseSpaceCoordinate:
    """Support keyword arguments by re-dispatching.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.orbits as go
    >>> import galax.potential as gp

    We define initial conditions:

    >>> w0 = gc.PhaseSpacePosition(q=u.Q([10, 0, 0], "kpc"),
    ...                            p=u.Q([0, 200, 0], "km/s"))

    (Note that the ``t`` attribute is not used.)

    Now we can integrate the phase-space position for 1 Gyr, getting the
    final position.  The integrator accepts any function for the equations
    of motion.  Here we will reproduce what happens with orbit integrations.

    >>> pot = gp.HernquistPotential(m_tot=1e12, r_s=5, units="galactic")
    >>> field = go.HamiltonianField(pot)

    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", DeprecationWarning)
    ...     integrator = go.integrate.Integrator()
    >>> t0, t1 = u.Q(0, "Gyr"), u.Q(1, "Gyr")

    Different kwargs:

    >>> w = integrator(field, w0, t0, t1=t1)
    >>> print(w)
    PhaseSpaceCoordinate(
        q=<CartesianPos3D: (x, y, z) [kpc]
            [ 6.247 -5.121  0.   ]>,
        p=<CartesianVel3D: (x, y, z) [kpc / Myr]
            [0.359 0.033 0.   ]>,
        t=Q(1000., 'Myr'), frame=SimulationFrame() )

    >>> w = integrator(field, w0, t0=t0, t1=t1)
    >>> print(w)
    PhaseSpaceCoordinate(
        q=<CartesianPos3D: (x, y, z) [kpc]
            [ 6.247 -5.121  0.   ]>,
        p=<CartesianVel3D: (x, y, z) [kpc / Myr]
            [0.359 0.033 0.   ]>,
        t=Q(1000., 'Myr'), frame=SimulationFrame() )

    >>> w = integrator(field, y0=w0, t0=t0, t1=t1)
    >>> print(w)
    PhaseSpaceCoordinate(
        q=<CartesianPos3D: (x, y, z) [kpc]
            [ 6.247 -5.121  0.   ]>,
        p=<CartesianVel3D: (x, y, z) [kpc / Myr]
            [0.359 0.033 0.   ]>,
        t=Q(1000., 'Myr'), frame=SimulationFrame() )

    """
    missing = ("y0", "t0", "t1")[len(args) :]
    return self(field, *args, *(kwargs.pop(k) for k in missing), **kwargs)


# -------------------------------------------
# Vectorized call


@Integrator.__call__.dispatch(precedence=1)
@eqx.filter_jit
def call(
    self: Integrator,
    field: AbstractOrbitField,
    y0: gt.BBtQP | gt.BBtQParr | gt.BBtSz6,
    t0: Shaped[AbstractQuantity, "*#batch"] | Shaped[ArrayLike, "*#batch"] | Time,
    t1: Shaped[AbstractQuantity, "*#batch"] | Shaped[ArrayLike, "*#batch"] | Time,
    /,
    *,
    saveat: Times | None = None,
    **kwargs: Any,
) -> gc.PhaseSpaceCoordinate | InterpolatedPhaseSpaceCoordinate:
    """Run the integrator, vectorizing in the initial/final times.

    I/O shapes:

    - y0=((*#B,3),(*#B,3)), t0=(*#B,), t1=(), saveat=() -> (*B,)
    - y0=((*#B,3),(*#B,3)), t0=(), t1=(*#B,), saveat=() -> (*B,)
    - y0=((*#B,3),(*#B,3)), t0=(*#B), t1=(*#B,), saveat=() -> (*B,)
    - y0=((*#B,3),(*#B,3)), t0=(*#B,), t1=(), saveat=(T,) -> (*B,T)
    - y0=((*#B,3),(*#B,3)), t0=(), t1=(*#B,), saveat=(T,) -> (*B,T)
    - y0=((*#B,3),(*#B,3)), t0=(*#B), t1=(*#B,), saveat=(T,) -> (*B,T)

    - y0=(*#batch,6), t0=(*#batch,), t1=(), saveat=() -> (*batch,)
    - y0=(*#batch,6), t0=(), t1=(*#batch,), saveat=() -> (*batch,)
    - y0=(*#batch,6), t0=(*#batch), t1=(*#batch,), saveat=() -> (*batch,)
    - y0=(*#batch,6), t0=(*#batch,), t1=(), saveat=(T,) -> (*batch,T)
    - y0=(*#batch,6), t0=(), t1=(*#batch,), saveat=(T,) -> (*batch,T)
    - y0=(*#batch,6), t0=(*#batch), t1=(*#batch,), saveat=(T,) -> (*batch,T)

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.orbits as go
    >>> import galax.potential as gp

    The integrator can be used to integrate a batch of initial conditions at
    once, returning a batch of final conditions (or a batch of conditions at
    the requested times):

    >>> w0 = gc.PhaseSpacePosition(q=u.Q([[10, 0, 0], [11, 0, 0]], "kpc"),
    ...                            p=u.Q([[0, 200, 0], [0, 210, 0]], "km/s"))

    Now we can integrate the phase-space position for 1 Gyr, getting the
    final position.  The integrator accepts any function for the equations
    of motion.  Here we will reproduce what happens with orbit integrations.

    >>> pot = gp.HernquistPotential(m_tot=1e12, r_s=5, units="galactic")
    >>> field = go.HamiltonianField(pot)

    >>> t0, t1 = u.Q(0, "Gyr"), u.Q(1, "Gyr")
    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", DeprecationWarning)
    ...     integrator = go.integrate.Integrator()
    >>> ws = integrator(field, w0, t0, t1)
    >>> ws.shape
    (2,)

    """
    y0_ = y0 if isinstance(y0, tuple) else (y0[..., 0:3], y0[..., 3:6])

    # Vectorize the call
    # This depends on the shape of saveat
    units = field.units
    saveat = None if saveat is None else FastQ.from_(saveat, units["time"])
    vec_call = jnp.vectorize(
        lambda *args: self._call_(*args, saveat=saveat, **kwargs),
        signature="(3),(3),(),()->" + ("()" if saveat is None else "(T)"),
        excluded=(0,),
    )

    out = vec_call(
        field,
        FastQ.from_(y0_[0], units["length"]),
        FastQ.from_(y0_[1], units["speed"]),
        FastQ.from_(t0, units["time"]),
        FastQ.from_(t1, units["time"]),
    )
    if not isinstance(out, InterpolatedPhaseSpaceCoordinate):
        return out

    # `jnp.vectorize` stacks the interpolant's arrays, each (*batch, 1, ...),
    # but leaves its static `batch_shape` at `()`. Rebuild it with the batch.
    scalar = out.interpolant.interp.scalar_interpolation
    batch = scalar.ts.shape[:-2]
    scalar = jax.tree.map(lambda x: jnp.squeeze(x, axis=len(batch)), scalar)
    interp = dfxtra.VectorizedDenseInterpolation(scalar, batch_shape=batch)
    return eqx.tree_at(lambda w: w.interpolant.interp, out, interp)


# -------------------------------------------
# w0 is a PhaseSpacePosition


@Integrator.__call__.dispatch
def call(
    self: Integrator,
    field: AbstractOrbitField,
    w0: gc.PhaseSpaceCoordinate | gc.PhaseSpacePosition,
    t0: Any,
    t1: Any,
    /,
    **kwargs: Any,
) -> gc.PhaseSpaceCoordinate | InterpolatedPhaseSpaceCoordinate:
    """Run the integrator.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.orbits as go
    >>> import galax.potential as gp

    We define initial conditions and a potential:

    >>> w0 = gc.PhaseSpacePosition(q=u.Q([10, 0, 0], "kpc"),
    ...                            p=u.Q([0, 200, 0], "km/s"))

    >>> pot = gp.HernquistPotential(m_tot=1e12, r_s=5, units="galactic")
    >>> field = go.HamiltonianField(pot)

    We can integrate the phase-space position:

    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", DeprecationWarning)
    ...     integrator = go.integrate.Integrator()
    >>> t0, t1 = u.Q(0, "Gyr"), u.Q(1, "Gyr")
    >>> w = integrator(field, w0, t0, t1)
    >>> w
    PhaseSpaceCoordinate( q=CartesianPos3D(...), p=CartesianVel3D(...),
                          t=Q(1000., 'Myr'), frame=SimulationFrame() )

    """
    return self(field, w0._qp(units=field.units), t0, t1, **kwargs)  # noqa: SLF001


@Integrator.__call__.dispatch
def call(
    self: Integrator,
    field: AbstractOrbitField,
    w0: gc.AbstractCompositePhaseSpaceCoordinate,
    t0: Any,
    t1: Any,
    /,
    **kwargs: Any,
) -> gc.CompositePhaseSpaceCoordinate:
    """Run the integrator on a composite phase-space position.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.orbits as go
    >>> import galax.potential as gp

    We define initial conditions and a potential:

    >>> w01 = gc.PhaseSpaceCoordinate(q=u.Q([10, 0, 0], "kpc"),
    ...                               p=u.Q([0, 200, 0], "km/s"),
    ...                               t=u.Q(0, "Gyr"))
    >>> w02 = gc.PhaseSpaceCoordinate(q=u.Q([0, 10, 0], "kpc"),
    ...                               p=u.Q([-200, 0, 0], "km/s"),
    ...                               t=u.Q(0, "Gyr"))
    >>> w0 = gc.CompositePhaseSpaceCoordinate(w01=w01, w02=w02)

    >>> pot = gp.HernquistPotential(m_tot=1e12, r_s=5, units="galactic")
    >>> field = go.HamiltonianField(pot)

    We can integrate the composite phase-space position:

    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", DeprecationWarning)
    ...     integrator = go.integrate.Integrator()
    >>> t0, t1 = u.Q(0, "Gyr"), u.Q(1, "Gyr")
    >>> w = integrator(field, w0, t0, t1)
    >>> print(w)
    CompositePhaseSpaceCoordinate(
        w01=PhaseSpaceCoordinate(
            q=<CartesianPos3D: (x, y, z) [kpc]
                [ 6.247 -5.121  0.   ]>,
            p=<CartesianVel3D: (x, y, z) [kpc / Myr]
                [0.359 0.033 0.   ]>,
            t=Q(1000., 'Myr'), frame=SimulationFrame() ),
        w02=PhaseSpaceCoordinate(
            q=<CartesianPos3D: (x, y, z) [kpc]
                [5.121 6.247 0.   ]>,
            p=<CartesianVel3D: (x, y, z) [kpc / Myr]
                [-0.033  0.359  0.   ]>,
            t=Q(1000., 'Myr'), frame=SimulationFrame() ) )

    """
    # TODO: Interpolated form
    return gc.CompositePhaseSpaceCoordinate(
        **{k: self(field, psp0, t0, t1, **kwargs) for k, psp0 in w0.items()}
    )
