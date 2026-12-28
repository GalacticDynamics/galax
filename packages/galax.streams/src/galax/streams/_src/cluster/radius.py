"""Functions related to computing cluster radii.

This is public API.

"""

__all__ = [
    "tidal_radius",
    "AbstractTidalRadiusMethod",
    # specific methods
    "Hoerner1957",
    "tidal_radius_hoerner1957",
    "King1962PointMass",
    "tidal_radius_king1962_pointmass",
    "King1962",
    "tidal_radius_king1962",
    "tidal_strength",
]

import functools as ft

from typing import Any, NoReturn, final

import jax
from plum import convert, dispatch

import coordinax as cx
import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

import galax.coordinates as gc
import galax.potential as gp
import galax.streams.custom_types as gt
from galax.potential.utils import asfloat


class AbstractTidalRadiusMethod:
    """Abstract base class for tidal radius flags.

    Examples
    --------
    >>> import galax.streams.cluster as gsc

    >>> try: gsc.radius.AbstractTidalRadiusMethod()
    ... except TypeError as e: print(e)
    Cannot instantiate AbstractTidalRadiusMethod

    """

    def __new__(cls) -> NoReturn:
        msg = "Cannot instantiate AbstractTidalRadiusMethod"
        raise TypeError(msg)


@dispatch
def tidal_radius(pot: gp.AbstractPotential, *args: Any, **kwargs: Any) -> gt.BBtQorVSz0:
    """Compute radius, defaulting to King (1962) tidal radius."""
    return tidal_radius_king1962(pot, *args, **kwargs)


#####################################################################
# von Hoerner (1957) tidal radius


@final
class Hoerner1957(AbstractTidalRadiusMethod):
    pass


@dispatch
def tidal_radius(
    _: type[Hoerner1957], pot: gp.AbstractPotential, *args: Any, **kw: Any
) -> gt.BBtQuSz0:
    """Compute the tidal radius of a cluster in the potential."""
    return tidal_radius_hoerner1957(pot, *args, **kw)


# ---------------------------


def tidal_radius_hoerner1957(
    pot: gp.AbstractPotential, xyz: gt.BBtQuSz3, /, *, mass: gt.BBtQuSz0, t: gt.BBtQuSz0
) -> gt.BBtQuSz0:
    r"""Calculate the tidal radius of a star cluster based on von Hoerner (1957).

    Von Hoerner (1957) derived a theoretical tidal radius for a star cluster in
    a galaxy, accounting for the balance between the cluster's self-gravity and
    the galactic tidal field. The formula given is:

    $$ r_t = R \left(\frac{M_c}{2M_g}\right)^{1/3} $$

    where $R$ is the cluster's galactocentric distance, $M_c$ is the cluster's
    mass, and $M_g$ is the mass of the host galaxy enclosed at the distance $R$.

    This formula gives the instantaneous limiting radius for a cluster moving
    radially in a galactic potential. However, even von Hoerner recognized that
    this is an oversimplification and suggests using the limiting radius at the
    cluster's perigalactic point, as tidal stripping is strongest there and
    internal relaxation is too slow to regenerate lost stars between successive
    passages.

    ## Reference:

    von Hoerner, S. 1957, ApJ, 125, 451 ADS:
    https://ui.adsabs.harvard.edu/abs/1957ApJ...125..451V

    """
    # TODO: a way to select different mass calculator
    r = jnp.linalg.vector_norm(xyz, axis=-1)
    return jnp.cbrt(mass / (2 * gp.spherical_mass_enclosed(pot, xyz, t))) * r


#####################################################################


@final
class King1962PointMass(AbstractTidalRadiusMethod):
    r"""Tidal radius from King (1962) with a point mass.

    $$ r_t = R \left(\frac{M_c}{(3+e)M_g}\right)^{1/3} $$

    """


@dispatch
def tidal_radius(
    _: type[King1962PointMass], pot: gp.AbstractPotential, **kw: Any
) -> gt.BBtQuSz0:
    """Compute the tidal radius of a cluster in the potential."""
    return tidal_radius_king1962_pointmass(pot, **kw)


# ---------------------------


def tidal_radius_king1962_pointmass(
    pot: gp.AbstractPotential,
    /,
    *,
    rperi: gt.BBtQuSz0 | cx.vecs.AbstractPos3D,
    mass: gt.BBtQuSz0,
    t: gt.BBtQuSz0 | float,
    e: float = 0.0,
) -> gt.BBtQuSz0:
    r"""Calculate the tidal radius of a star cluster based on King (1962).

    $$ r_t = R_{peri} \left(\frac{M_c}{(3+e)M_g}\right)^{1/3} $$

    where $R$ is the cluster's galactocentric distance, $M_c$ is the cluster's
    mass, $M_g$ is the mass of the host galaxy enclosed at the distance $R$,
    and $e$ is the orbital eccentricity of the cluster.

    ## Reference:

    King, Ivan. 1957, Astronomical Journal:
    https://ui.adsabs.harvard.edu/abs/1962AJ.....67..471K/

    """
    # Parse to the quantity
    if isinstance(rperi, cx.vecs.AbstractPos3D):
        x = rperi
    else:
        x = u.Q(jnp.zeros((*rperi.shape, 3)), rperi.unit)
        x = x.at[..., 0].set(rperi)

    r = jnp.linalg.vector_norm(x, axis=-1)
    m_encl = gp.spherical_mass_enclosed(pot, x, t)  # TODO: flag to sel mass calculator
    return jnp.cbrt(mass / ((3 + e) * m_encl)) * r


#####################################################################


@final
class King1962(AbstractTidalRadiusMethod):
    r"""Calculate the tidal radius of a star cluster based on King (1962).

    $$ r_t^3 = \frac{G M_c}{\Omega^2 - \frac{d^2\Phi}{dr^2}} $$

    where $G$ is the gravitational constant, $M_c$ is the cluster mass, $\Omega$
    is the cluster's angular velocity, and $\frac{d^2\Phi}{dr^2}$ is the second
    derivative of the potential at the cluster's position.

    """


@dispatch
def tidal_radius(
    _: type[King1962], pot: gp.AbstractPotential, *args: Any, **kw: Any
) -> gt.BBtQorVSz0:
    """Compute the tidal radius of a cluster in the potential."""
    return tidal_radius_king1962(pot, *args, **kw)


# ---------------------------


@dispatch
@ft.partial(jax.jit)
def tidal_strength(
    pot: gp.AbstractPotential,
    xyz: gt.BBtSz3,
    v_xyz: gt.BBtSz3,
    /,
    *,
    t: gt.BBtSz0 | gt.BBtQuSz0,
) -> gt.BBtSz0:
    r"""Compute the tidal strength $\Omega^2 - d^2\Phi/dr^2$.

    This is the denominator of the King (1962) tidal radius,
    $r_t^3 = G M_c / (\Omega^2 - d^2\Phi/dr^2)$, so it is proportional to
    $1 / r_t^3$ at fixed cluster mass. Here $\Omega$ is the instantaneous
    angular speed $|\mathbf{x} \times \mathbf{v}| / r^2$ and $\Phi$ is the
    potential. The code computes $\Omega^2$ as
    $|(\mathbf{x} \times \mathbf{v}) / r^2|^2$, a sum of squares, which keeps
    the gradient finite for a radial orbit ($\mathbf{x} \times \mathbf{v} = 0$),
    where the norm of the vector has no derivative.
    The position and velocity are made floating point, and the cross product is
    divided by $r^2$ before it is squared, so the value never forms $r^4$.

    The tidal strength is negative where the potential's curvature outweighs
    the centrifugal term, as for a radial orbit through a cored centre. It is
    undefined at $r = 0$.

    Parameters
    ----------
    pot : `galax.potential.AbstractPotential`
        The potential.
    xyz, v_xyz : Array[float, (*batch, 3)]
        Position and velocity, in the potential's units. They can also be
        Quantities or `coordinax` vectors, a `coordinax.KinematicSpace`, a
        `coordinax.frames.AbstractCoordinate` or a phase-space coordinate.
        For a phase-space coordinate the time is taken from it.
    t : Array[float, (*batch,)] | Quantity[float, (*batch,), "time"]
        Time. Bare arrays are in the potential's units.

    Returns
    -------
    Array[float, (*batch,)] | Quantity[float, (*batch,), "1/time^2"]
        The tidal strength. A bare array is in 1 / (the potential's time unit)^2.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.potential as gp
    >>> import galax.streams.cluster as gsc

    For a point mass on a circular orbit, $\Omega^2 = GM/r^3$ and
    $d^2\Phi/dr^2 = -2GM/r^3$, so the tidal strength is $3GM/r^3$.

    >>> pot = gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units="galactic")
    >>> GM = pot.constants["G"] * u.Q(1e11, "Msun")
    >>> r = u.Q(8.0, "kpc")
    >>> vc = jnp.sqrt(GM / r).uconvert("kpc/Myr")
    >>> x = u.Q([8.0, 0.0, 0.0], "kpc")
    >>> v = u.Q([0.0, u.ustrip("kpc/Myr", vc), 0.0], "kpc/Myr")
    >>> T = gsc.tidal_strength(pot, x, v, t=u.Q(0.0, "Gyr"))
    >>> bool(jnp.allclose(u.ustrip("1/Myr2", T), u.ustrip("1/Myr2", 3 * GM / r**3)))
    True

    """
    t = u.ustrip(AllowValue, pot.units["time"], t)
    xyz, v_xyz = asfloat(xyz), asfloat(v_xyz)  # integers would wrap in r^2
    r2 = jnp.sum(xyz**2, axis=-1)
    omega2 = jnp.sum((jnp.linalg.cross(xyz, v_xyz) / r2[..., None]) ** 2, axis=-1)
    return omega2 - pot.d2potential_dr2(xyz, t)


@dispatch
@ft.partial(jax.jit)
def tidal_strength(
    pot: gp.AbstractPotential,
    x: gt.BBtQuSz3,
    v: gt.BBtQuSz3,
    /,
    *,
    t: gt.BBtQuSz0,
) -> gt.BBtQuSz0:
    """Compute from `unxt.Quantity`, in the potential's units."""
    usys = pot.units
    xyz = u.ustrip(AllowValue, usys["length"], x)
    v_xyz = u.ustrip(AllowValue, usys["speed"], v)
    return u.Q(tidal_strength(pot, xyz, v_xyz, t=t), usys["time"] ** -2)


@dispatch
def tidal_strength(
    pot: gp.AbstractPotential,
    x: cx.vecs.AbstractPos3D,
    v: cx.vecs.AbstractVel3D,
    /,
    *,
    t: gt.BBtQuSz0,
) -> gt.BBtQuSz0:
    """Compute from `coordinax.vecs.AbstractVector`s."""
    v = convert(cx.vconvert(cx.CartesianVel3D, v, x), u.Q)
    x = convert(cx.vconvert(cx.CartesianPos3D, x), u.Q)
    return tidal_strength(pot, x, v, t=t)


@dispatch
def tidal_strength(
    pot: gp.AbstractPotential,
    space: cx.KinematicSpace,
    /,
    *,
    t: gt.BBtQuSz0,
) -> gt.BBtQuSz0:
    """Compute from a `coordinax.KinematicSpace`."""
    return tidal_strength(pot, space["length"], space["speed"], t=t)


@dispatch
def tidal_strength(
    pot: gp.AbstractPotential,
    coord: cx.frames.AbstractCoordinate,
    /,
    *,
    t: gt.BBtQuSz0,
) -> gt.BBtQuSz0:
    """Compute from a `coordinax.frames.AbstractCoordinate`."""
    return tidal_strength(pot, coord.data, t=t)


@dispatch
def tidal_strength(
    pot: gp.AbstractPotential, w: gc.AbstractPhaseSpaceCoordinate, /
) -> gt.BBtQuSz0:
    """Compute from a phase-space coordinate, taking the time from it."""
    return tidal_strength(pot, w.q, w.p, t=w.t.squeeze())


# ---------------------------


@dispatch
@ft.partial(jax.jit)
def tidal_radius_king1962(
    pot: gp.AbstractPotential,
    xyz: gt.BBtSz3,
    v_xyz: gt.BBtSz3,
    /,
    *,
    mass: gt.BBtSz0 | gt.BBtQuSz0,  # cluster mass
    t: gt.BBtSz0 | gt.BBtQuSz0,
) -> gt.BBtSz0:
    """Compute from `jax.Array`."""
    mass = u.ustrip(AllowValue, pot.units["mass"], mass)
    GM = pot.constants["G"].value * mass  # TODO: G unit handling
    return jnp.cbrt(GM / tidal_strength(pot, xyz, v_xyz, t=t))


@dispatch
@ft.partial(jax.jit)
def tidal_radius_king1962(
    pot: gp.AbstractPotential,
    x: gt.BBtQuSz3 | cx.vecs.AbstractPos3D,
    v: gt.BBtQuSz3 | cx.vecs.AbstractVel3D,
    /,
    *,
    mass: gt.BBtQuSz0,
    t: gt.BBtQuSz0,
) -> gt.BBtQuSz0:
    """Compute from `unxt.Quantity` or `coordinax.vecs.AbstractVector`s."""
    return jnp.cbrt(pot.constants["G"] * mass / tidal_strength(pot, x, v, t=t))


@dispatch
def tidal_radius_king1962(
    pot: gp.AbstractPotential,
    space: cx.KinematicSpace,
    /,
    *,
    mass: gt.BBtQuSz0,
    t: gt.BBtQuSz0,
) -> gt.BBtQuSz0:
    """Compute the tidal radius of a cluster in the potential."""
    q, p = space["length"], space["speed"]
    return tidal_radius_king1962(pot, q, p, mass=mass, t=t)


@dispatch
def tidal_radius_king1962(
    pot: gp.AbstractPotential,
    coord: cx.frames.AbstractCoordinate,
    /,
    *,
    mass: gt.BBtQuSz0,
    t: gt.BBtQuSz0,
) -> gt.BBtQuSz0:
    """Compute the tidal radius of a cluster in the potential."""
    return tidal_radius_king1962(pot, coord.data, mass=mass, t=t)


@dispatch
def tidal_radius_king1962(
    pot: gp.AbstractPotential,
    w: gc.AbstractPhaseSpaceCoordinate,
    /,
    *,
    mass: gt.BBtQuSz0,
) -> gt.BBtQuSz0:
    """Compute the tidal radius of a cluster in the potential."""
    return tidal_radius_king1962(pot, w.q, w.p, mass=mass, t=w.t.squeeze())
