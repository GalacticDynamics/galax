"""Orbit objects."""

__all__ = ["AbstractOrbit"]

from dataclasses import KW_ONLY, replace

from jaxtyping import Array, Bool
from typing import Any, ClassVar, cast

import equinox as eqx
from numpy import bool_, integer, ndarray
from plum import dispatch

import coordinax as cx
import quaxed.numpy as jnp

import galax.coordinates as gc
import galax.orbits.custom_types as gt
from .plot_helper import PlotOrbitDescriptor
from .summary import apocenter, eccentricity, estimate_period, pericenter, zmax
from galax.coordinates.utils import getitem, vector_batched_shape


class AbstractOrbit(gc.AbstractBasicPhaseSpaceCoordinate):
    """ABC for Orbit."""

    #: Positions
    q: eqx.AbstractVar[cx.vecs.AbstractPos3D]

    #: Velocities
    p: eqx.AbstractVar[cx.vecs.AbstractVel3D]

    #: Times
    t: eqx.AbstractVar[gt.BBtQuSz0]

    _: KW_ONLY

    #: The reference frame of the phase-space coordinate.
    frame: eqx.AbstractVar[gc.frames.SimulationFrame]  # TODO: support frames

    #: The interpolant of the orbit.
    interpolant: eqx.AbstractVar[gc.PhaseSpaceObjectInterpolant | None]

    _GETITEM_DYNAMIC_FILTER_SPEC: ClassVar = (True, True, True, False, False)
    _GETITEM_TIME_FILTER_SPEC: ClassVar = (False, False, True, False, False)

    # -------------------------------------------------------------------------

    plot: ClassVar = PlotOrbitDescriptor()
    """Plot the orbit."""

    # ==========================================================================
    # Interpolation

    def __call__(self, t: gt.BtFloatQuSz0) -> "AbstractOrbit":
        """Evaluate the interpolation."""
        interpolant = eqx.error_if(
            self.interpolant,
            self.interpolant is None,
            f"{self.__class__.__name__} was not integrated with interpolation.",
        )
        qp = interpolant(t)
        return replace(self, q=qp.q, p=qp.p, t=qp.t, interpolant=None, frame=self.frame)

    # ==========================================================================
    # Circulation

    def circulation(self, t: Any = None) -> Bool[Array, "*batch 3"]:
        """Return which axes the orbit circulates about.

        This calls `galax.orbits.circulation`, which documents the arguments.
        """
        from .api import circulation

        out = circulation(self) if t is None else circulation(self, t)
        return cast("Bool[Array, '*batch 3']", out)

    # ==========================================================================
    # Summaries

    def pericenter(self, **kwargs: Any) -> Any:
        """Return the pericenter.

        This calls [`pericenter`][galax.orbits.pericenter] on the orbit; see it for
        the keyword arguments.
        """
        return pericenter(self, **kwargs)

    def apocenter(self, **kwargs: Any) -> Any:
        """Return the apocenter.

        This calls [`apocenter`][galax.orbits.apocenter] on the orbit; see it for
        the keyword arguments.
        """
        return apocenter(self, **kwargs)

    def zmax(self, **kwargs: Any) -> Any:
        """Return the mean maximum $|z|$.

        This calls [`zmax`][galax.orbits.zmax] on the orbit; see it for
        the keyword arguments.
        """
        return zmax(self, **kwargs)

    def eccentricity(self, **kwargs: Any) -> Array:
        """Return the eccentricity.

        This calls [`eccentricity`][galax.orbits.eccentricity] on the orbit; see
        it for the keyword arguments.
        """
        return eccentricity(self, **kwargs)

    def estimate_period(self, **kwargs: Any) -> Any:
        """Estimate the periods in $x$, $y$ and $z$.

        This calls [`estimate_period`][galax.orbits.estimate_period] on the orbit; see
        it for the keyword arguments.
        """
        return estimate_period(self, **kwargs)

    # ==========================================================================
    # Array properties

    @property
    def _shape_tuple(self) -> tuple[gt.Shape, gc.ComponentShapeTuple]:
        """Batch, component shape."""
        qbatch, qshape = vector_batched_shape(self.q)
        pbatch, pshape = vector_batched_shape(self.p)
        qp_shape = jnp.broadcast_shapes(qbatch, pbatch)
        if self.t.shape not in ((), qp_shape, qp_shape[-1:]):
            msg = (
                f"an orbit's t must be a scalar, (T,) or the positions' shape "
                f"{qp_shape}, not {self.t.shape}."
            )
            raise ValueError(msg)
        return qp_shape, gc.ComponentShapeTuple(q=qshape, p=pshape, t=1)


#####################################################################

# =========================================================
# `__getitem__`


@dispatch
def _psc_getitem_time_index(orbit: AbstractOrbit, index: Any, /) -> Any:
    """Return the index into ``t`` for an index of the orbit.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.potential as gp
    >>> import galax.orbits as go

    >>> pot = gp.KeplerPotential(m_tot=1e11, units="galactic")
    >>> w0 = gc.PhaseSpaceCoordinate(
    ...     q=u.Q([8., 0., 0.], "kpc"),
    ...     p=u.Q([0., 230, 0.], "km/s"),
    ...     t=u.Q(0, "Myr"))
    >>> ts = u.Q(jnp.linspace(0, 1, 11), "Gyr")
    >>> orbit = go.compute_orbit(pot, w0, ts)

    >>> orbit[0:2]
    Orbit( q=CartesianPos3D(...), p=CartesianVel3D(...), t=Q([  0., 100.], 'Myr'),
           frame=SimulationFrame(), interpolant=None )

    An orbit at a single time keeps its time:

    >>> one = go.Orbit(q=u.Q([[0, 1, 2]], "kpc"), p=u.Q([[4, 5, 6]], "km/s"),
    ...                t=u.Q(0, "Gyr"), frame=gc.frames.simulation_frame)
    >>> one[jnp.array(0)].t
    Q(0, 'Gyr')

    """
    if orbit.t.ndim == 0:
        return Ellipsis
    if orbit.t.shape == orbit.shape:  # a row of times per orbit
        return index
    # A bare array reaches the time axis only as a bool mask over every axis.
    if isinstance(index, Array | ndarray) and not (
        index.dtype == bool and index.ndim == orbit.ndim
    ):
        return Ellipsis
    index = index if isinstance(index, tuple) else (index,)
    # `None`, bools (which add an axis), lists and arrays other than a 0-d int,
    # which acts like an int: index ``arange(T)``, broadcast like ``q``.
    if any(
        i is None
        or isinstance(i, bool | bool_ | list)
        or (isinstance(i, Array | ndarray) and (i.ndim or i.dtype == bool))
        for i in index
    ):
        return jnp.broadcast_to(jnp.arange(orbit.t.shape[-1]), orbit.shape)[index]
    # Ints, slices and `...`: the last entry reaches the time axis only if the
    # index has one entry per axis or holds `...`. A trailing `...` reaches
    # nothing, so drop it first.
    if index and index[-1] is Ellipsis:
        index = index[:-1]
    reaches = len(index) == orbit.ndim or any(i is Ellipsis for i in index)
    return index[-1] if reaches else Ellipsis


@getitem.dispatch  # type: ignore[attr-defined,misc]
def getitem(self: AbstractOrbit, index: int | integer, /) -> gc.PhaseSpaceCoordinate:
    """Return a `PhaseSpaceCoordinate`: one time of an orbit, or one orbit of a batch.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.potential as gp
    >>> import galax.orbits as go

    >>> pot = gp.KeplerPotential(m_tot=1e11, units="galactic")
    >>> w0 = gc.PhaseSpaceCoordinate(
    ...     q=u.Q([8., 0., 0.], "kpc"),
    ...     p=u.Q([0., 230, 0.], "km/s"),
    ...     t=u.Q(0, "Myr"))
    >>> ts = u.Q([0., 1.], "Gyr")
    >>> orbit = go.compute_orbit(pot, w0, ts)

    >>> orbit[0]
    PhaseSpaceCoordinate(
      q=CartesianPos3D(x=Q(8., 'kpc'), y=Q(0., 'kpc'), z=Q(0., 'kpc')),
      p=CartesianVel3D(...),
      t=Q(0., 'Myr'), frame=SimulationFrame()
    )
    >>> orbit[0].t
    Q(0., 'Myr')

    """
    t = self.t[_psc_getitem_time_index(self, index)]
    return gc.PhaseSpaceCoordinate(q=self.q[index], p=self.p[index], t=t)


@getitem.dispatch  # type: ignore[attr-defined,misc]
def _getitem_bool(self: AbstractOrbit, index: bool, /) -> Any:  # noqa: FBT001
    """Add an axis, like `None`: a bool is not an integer index here."""
    return self[(index,)]
