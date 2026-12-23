"""Orbit objects."""

__all__ = ["AbstractOrbit"]

from dataclasses import KW_ONLY, replace

from jaxtyping import Array, Bool, Int
from typing import Any, ClassVar, cast

import equinox as eqx
from numpy import ndarray
from plum import dispatch

import coordinax as cx
import quaxed.numpy as jnp

import galax.coordinates as gc
import galax.orbits.custom_types as gt
from .plot_helper import PlotOrbitDescriptor
from .summary import apocenter, eccentricity, estimate_period, pericenter, zmax
from galax.coordinates.utils import batched_shape, getitem, vector_batched_shape


class AbstractOrbit(gc.AbstractBasicPhaseSpaceCoordinate):
    """ABC for Orbit."""

    #: Positions
    q: eqx.AbstractVar[cx.vecs.AbstractPos3D]

    #: Velocities
    p: eqx.AbstractVar[cx.vecs.AbstractVel3D]

    #: Times
    t: eqx.AbstractVar[gt.QuSzTime | gt.QuSz1]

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
        tbatch, _ = batched_shape(self.t, expect_ndim=1)
        batch_shape = jnp.broadcast_shapes(qbatch, pbatch, tbatch)
        return batch_shape, gc.ComponentShapeTuple(q=qshape, p=pshape, t=1)


#####################################################################

# =========================================================
# `__getitem__`


@dispatch
def _psc_getitem_time_index(orbit: AbstractOrbit, index: tuple[Any, ...], /) -> Any:
    """Return the time index slicer. Default is to return as-is.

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
    >>> ts = u.Q(jnp.linspace(0, 1, 10), "Gyr")
    >>> orbit = go.compute_orbit(pot, w0, ts)

    >>> orbit[()] is orbit
    True

    >>> orbit[(slice(None),)]
    Orbit( q=CartesianPos3D(...), p=CartesianVel3D(...), t=Q( [...], 'Myr' ),
           frame=SimulationFrame(), interpolant=None )

    """
    # Handle the time index, subselecting the time component of the index
    # if the time component is a vector.
    return index[-1] if (orbit.t.ndim == 1 and len(index) == orbit.ndim) else index


@dispatch
def _psc_getitem_time_index(orbit: AbstractOrbit, index: slice, /) -> Any:
    """Slice the orbit.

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

    """
    # The index only applies to the time component if the slice reaches
    # the last axis, which is the time axis. Otherwise, the slice applies
    # to all components.
    return index if orbit.ndim == 1 else Ellipsis


@dispatch
def _psc_getitem_time_index(
    orbit: AbstractOrbit, index: Int[Array, "..."] | Bool[Array, "..."] | ndarray, /
) -> Any:
    """Get the orbit at specific indices.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.potential as gp
    >>> import galax.orbits as go

    >>> pot=gp.KeplerPotential(m_tot=1e12, units="galactic")
    >>> orbit = go.Orbit(
    ...     q=u.Q([[0, 1, 2]], "kpc"), p=u.Q([[4, 5, 6]], "km/s"),
    ...     t=u.Q(0, "Gyr"),
    ...     frame=gc.frames.simulation_frame)
    >>> print(orbit)
    Orbit(
        q=<CartesianPos3D: (x, y, z) [kpc]
            [[0 1 2]]>,
        p=<CartesianVel3D: (x, y, z) [km / s]
            [[4 5 6]]>,
        t=Q(0, 'Gyr'), frame=SimulationFrame(), interpolant=None )
    >>> orbit.ndim
    1

    When index.ndim < orbit.ndim:

    >>> print(orbit[jnp.array(0)])
    Orbit(
        q=<CartesianPos3D: (x, y, z) [kpc]
            [0 1 2]>,
        p=<CartesianVel3D: (x, y, z) [km / s]
            [4 5 6]>,
        t=Q(0, 'Gyr'), frame=SimulationFrame(), interpolant=None )

    Otherwise:

    TODO: something broken when index.ndim >= orbit.ndim.

    """
    return Ellipsis if index.ndim < orbit.ndim else index


@getitem.dispatch  # type: ignore[attr-defined,misc]
def getitem(self: AbstractOrbit, index: int, /) -> gc.PhaseSpaceCoordinate:
    """Get the orbit at a specific time.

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
    return gc.PhaseSpaceCoordinate(q=self.q[index], p=self.p[index], t=self.t[index])
