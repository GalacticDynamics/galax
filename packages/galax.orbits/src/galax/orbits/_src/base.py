"""Orbit objects."""

__all__ = ["AbstractOrbit"]

from dataclasses import KW_ONLY, replace

from jaxtyping import Array, Bool, Int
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

    #: Times: one row per orbit, ``(*batch, T)``, one shared row, ``(T,)``, or a
    #: scalar for an orbit at a single time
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


def _shared_time_indices(orbit: AbstractOrbit, index: Any, /) -> Any:
    """Positions in a shared ``(T,)`` row of the times ``index`` picks.

    For an index that may reach the time axis in a way that is hard to read off
    (a `None`, a bool scalar, a list or an array), index ``arange(T)``,
    broadcast to the orbit's shape, the same way as ``q``. The result's ``t``
    then has the result's full shape.
    """
    return jnp.broadcast_to(jnp.arange(orbit.t.shape[-1]), orbit.shape)[index]


@dispatch
def _psc_getitem_time_index(orbit: AbstractOrbit, index: tuple[Any, ...], /) -> Any:
    """Return the index into ``t`` for a tuple index.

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
    if orbit.t.ndim == 0:
        return Ellipsis
    if orbit.t.shape == orbit.shape:  # a row of times per orbit
        return index
    # `None`, bool scalars (which add an axis), lists and arrays.
    if any(
        i is None or isinstance(i, bool | bool_ | list | Array | ndarray) for i in index
    ):
        return _shared_time_indices(orbit, index)
    # Ints, slices and `...`: the last entry reaches the time axis only if the
    # index has one entry per axis or holds `...`. A trailing `...` reaches
    # nothing, so drop it first.
    if index and index[-1] is Ellipsis:
        index = index[:-1]
    reaches = len(index) == orbit.ndim or any(i is Ellipsis for i in index)
    return index[-1] if reaches else Ellipsis


@dispatch
def _psc_getitem_time_index(orbit: AbstractOrbit, index: None | bool_, /) -> Any:
    """Add a leading axis: the same as ``orbit[(index,)]``."""
    return _psc_getitem_time_index(orbit, (index,))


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
    # A slice indexes the first axis, which `t` has only with a row per orbit.
    return index if orbit.t.shape == orbit.shape else Ellipsis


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

    An orbit at a single time keeps its time:

    >>> print(orbit[jnp.array(0)])
    Orbit(
        q=<CartesianPos3D: (x, y, z) [kpc]
            [0 1 2]>,
        p=<CartesianVel3D: (x, y, z) [km / s]
            [4 5 6]>,
        t=Q(0, 'Gyr'), frame=SimulationFrame(), interpolant=None )

    """
    if orbit.t.ndim == 0:
        return Ellipsis
    if orbit.t.shape == orbit.shape:
        return index
    # An int array indexes the first axis; a bool array as many axes as it has.
    axes = index.ndim if jnp.issubdtype(index.dtype, jnp.bool_) else 1
    return Ellipsis if axes < orbit.ndim else _shared_time_indices(orbit, index)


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
    # On a batch with one shared row of times, `index` picks an orbit and
    # keeps all its times.
    t = self.t[index] if self.t.shape == self.shape else self.t
    return gc.PhaseSpaceCoordinate(q=self.q[index], p=self.p[index], t=t)


@getitem.dispatch  # type: ignore[attr-defined,misc]
def _getitem_bool(self: AbstractOrbit, index: bool, /) -> Any:  # noqa: FBT001
    """Add an axis, like `None`: a bool is not an integer index here."""
    return self[(index,)]
