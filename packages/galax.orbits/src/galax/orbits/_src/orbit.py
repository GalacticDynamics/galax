"""Orbit objects."""

__all__ = ["Orbit", "shared_time_out_axes"]

from dataclasses import KW_ONLY

from typing import Any

import equinox as eqx
import jax

import coordinax as cx
import unxt as u

import galax.coordinates as gc
import galax.orbits.custom_types as gt
from .base import AbstractOrbit


class Orbit(AbstractOrbit):
    """Represents an orbit.

    An orbit is a set of positions and velocities (conjugate momenta) as a
    function of time resulting from the integration of the equations of motion
    in a given potential.

    Examples
    --------
    We can create an orbit by integrating a point mass in a Kepler
    potential:

    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.orbits as go
    >>> import galax.potential as gp

    >>> potential = gp.KeplerPotential(m_tot=1e11, units="galactic")
    >>> w0 = gc.PhaseSpaceCoordinate(
    ...     q=u.Q([8., 0., 0.], "kpc"),
    ...     p=u.Q([0., 230, 0.], "km/s"),
    ...     t=u.Q(0, "Myr"))
    >>> ts = u.Q(jnp.linspace(0., 1., 10), "Gyr")

    >>> orbit = go.compute_orbit(potential, w0, ts)
    >>> orbit
    Orbit( q=CartesianPos3D(...), p=CartesianVel3D(...),
      t=Q( [ 0. , ..., 1000. ], 'Myr' ),
      frame=SimulationFrame(), interpolant=None )

    >>> orbit = go.compute_orbit(potential, w0, ts, dense=True)
    >>> orbit
    Orbit( q=CartesianPos3D(...), p=CartesianVel3D(...), t=Q( [...], 'Myr' ),
           frame=SimulationFrame(), interpolant=PhaseSpaceInterpolation(...) )

    >>> orbit(u.Q(0.5, "Gyr"))
    Orbit( q=CartesianPos3D(...), p=CartesianVel3D(...), t=Q(500., 'Myr'),
           frame=SimulationFrame(), interpolant=None )

    """

    q: cx.vecs.AbstractPos3D = eqx.field(converter=cx.vector)
    """Positions (x, y, z)."""

    p: cx.vecs.AbstractVel3D = eqx.field(converter=cx.vector)
    r"""Conjugate momenta ($v_x$, $v_y$, $v_z$)."""

    t: gt.BBtQuSz0 = eqx.field(converter=u.Q["time"].from_)
    """Times of the positions: one row per orbit, ``(*batch, T)``, one shared
    ``(T,)`` row, or a scalar for an orbit at a single time. Any other shape
    raises when the orbit's shape is read."""

    _: KW_ONLY

    frame: gc.frames.SimulationFrame  # TODO: support frames
    """The reference frame of the phase-space position."""

    interpolant: gc.PhaseSpaceObjectInterpolant | None = None
    """The interpolation function."""


def shared_time_out_axes(orbit: Any, /) -> Any:
    """``out_axes`` for `jax.vmap` that batch an orbit but not its times.

    `jax.vmap` stacks every output leaf, so vmapping a function that returns
    one orbit gives a batch of orbits whose ``t`` is ``(batch, T)``, one row
    per orbit. When every orbit is saved at the same times, pass these
    ``out_axes`` to keep a single shared ``(T,)`` row instead. `jax.vmap`
    raises if the times do depend on the batched inputs. For
    `galax.orbits.compute_orbit` that can happen with a ``saveat`` or a solver
    event, for example under its default adaptive step size.

    Parameters
    ----------
    orbit
        An orbit with the structure the vmapped function returns, for example
        from `jax.eval_shape` on one element.

    Returns
    -------
    Any
        A pytree like ``orbit``, with ``0`` for every array and `None` for
        ``t``.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.potential as gp
    >>> import galax.orbits as go

    >>> pot = gp.KeplerPotential(m_tot=1e11, units="galactic")
    >>> ts = u.Q(jnp.linspace(0, 1, 5), "Gyr")
    >>> def orbit_of(x):
    ...     q = u.Q(jnp.array([1.0, 0, 0]) * x, "kpc")
    ...     w0 = gc.PhaseSpaceCoordinate(q=q, p=u.Q([0.0, 200, 0], "km/s"),
    ...                                  t=u.Q(0, "Myr"))
    ...     return go.compute_orbit(pot, w0, ts)
    >>> xs = jnp.array([8.0, 10.0, 12.0])

    By default each orbit carries its own times:

    >>> jax.vmap(orbit_of)(xs).t.shape
    (3, 5)

    With these ``out_axes`` the orbits share one row of times:

    >>> axes = go.shared_time_out_axes(jax.eval_shape(orbit_of, xs[0]))
    >>> orbits = jax.vmap(orbit_of, out_axes=axes)(xs)
    >>> orbits.shape, orbits.t.shape
    ((3, 5), (5,))

    """
    return eqx.tree_at(lambda o: o.t, jax.tree.map(lambda _: 0, orbit), None)
