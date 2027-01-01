"""Distribution functions, and the methods of `galax.df`'s functions for them."""

__all__ = [
    "AbstractDF",
    "AbstractSphericalDF",
    "SphericalDF",
]

import abc
import functools as ft

from typing import Any

import equinox as eqx
import interpax
import jax
from jax.scipy.special import gamma
from plum import convert

import coordinax as cx
import quaxed.numpy as jnp
import unxt as u

import galax.coordinates as gc
import galax.potential as gp
from .abel import abel_integral, abel_nodes
from .anisotropy import Constant, Cuddeford, OsipkovMerritt
from .api import beta as beta_at, df_dispatch as dispatch
from .spherical_jeans import radial_gradient
from galax.potential.utils import safe_vector_norm, ustrip_float

# ===================================================================
# Classes


class AbstractDF(eqx.Module):
    r"""Base class of the distribution functions.

    A distribution function (DF) $f$ is the density of a tracer in phase space,
    so $\nu = \int f \, d^3v$ is its density in space. A DF holds no potential:
    the functions of `galax.df` take the potential as their first argument.
    """

    units: eqx.AbstractVar[u.AbstractUnitSystem]
    """The unit system, which must be the potential's."""


class AbstractSphericalDF(AbstractDF):
    r"""Base class of the distribution functions $f(E, L)$ of spherical systems.

    A subclass defines `_f(E, L)`, for the energy $E$ and the angular momentum
    $L$ per unit mass as arrays in `units`. $E$ is zero for a star at rest at
    infinity, so bound stars have $E < 0$, and $f = 0$ at $E \geq 0$.
    """

    @abc.abstractmethod
    def _f(self, E: Any, L: Any, /) -> Any:
        raise NotImplementedError


class SphericalDF(AbstractSphericalDF):
    r"""A tabulated distribution function of the Cuddeford (1991) form.

    `galax.df.solve` makes one from a `galax.df.CuddefordProblem`, whose
    reference defines $f_Q$ and $Q$. Between the nodes $\ln f_Q$ is a cubic in
    $\ln Q$ with the exact derivative at each node, and beyond the first and last
    node it is linear in $\ln Q$. That is wrong at the centre, so $f$ and its
    moments can't be used inside the first node.

    If $f_Q$ is negative or NaN at a node, `is_physical` is false, and $f$ and its
    moments are NaN where they need the table around that node.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> pot = gp.PlummerPotential(m_tot=u.Q(1e5, "Msun"), r_s=u.Q(5, "pc"),
    ...                           units="galactic")
    >>> method = gdf.Eddington(r_min=u.Q(0.01, "pc"), r_max=u.Q(1, "kpc"))
    >>> problem = gdf.CuddefordProblem(pot, gdf.SphericalTracer(), u.Q(0, "Gyr"))
    >>> df = gdf.solve(problem, method)
    >>> df.is_physical
    Array(True, dtype=bool)

    """

    anisotropy: Constant | OsipkovMerritt | Cuddeford
    """The anisotropy model, with its radius as an array in `units`."""

    r: Any
    """The radii of the nodes, increasing."""

    psi: Any
    r"""$\Psi = \Phi(\infty) - \Phi(r)$ at `r`, which are the values of $Q$."""

    f: Any
    r"""$f_Q$ at `psi`."""

    dlnf_dlnpsi: Any
    r"""$d\ln f_Q / d\ln Q$ at `psi`."""

    units: u.AbstractUnitSystem = eqx.field(static=True)
    """The unit system of the tables."""

    @property
    def is_physical(self) -> Any:
        r"""Whether $f_Q \geq 0$ at every node. False if it is NaN at one."""
        return jnp.all(self.f >= 0)

    def _f_Q(self, Q: Any, /) -> Any:
        # x = -ln Q increases with the radius of the node
        nodes = -jnp.log(self.psi)
        unbound = Q <= 0  # false for NaN, so that a NaN stays one
        # A value inside the table, so that the unused branch stays finite
        x = -jnp.log(jnp.where(unbound, self.psi[-1], Q))
        x_in = jnp.clip(x, nodes[0], nodes[-1])
        # f is 0 where the tracer density underflows far out
        f = jnp.where(self.f == 0, jnp.finfo(self.f.dtype).tiny, self.f)
        lnf = interpax.interp1d(
            jnp.ravel(x_in), nodes, jnp.log(f), fx=-self.dlnf_dlnpsi
        ).reshape(jnp.shape(x))
        slope = jnp.where(x < nodes[0], -self.dlnf_dlnpsi[0], 0.0)
        slope = jnp.where(x > nodes[-1], -self.dlnf_dlnpsi[-1], slope)
        return jnp.where(unbound, 0.0, jnp.exp(lnf + slope * (x - x_in)))

    def _f(self, E: Any, L: Any, /) -> Any:
        beta_0, inv_r_a = cuddeford_parameters(self.anisotropy)
        return L ** (-2 * beta_0) * self._f_Q(-E - (L * inv_r_a) ** 2 / 2)


def cuddeford_parameters(model: Any, /) -> tuple[Any, Any]:
    r"""Return $\beta_0$ and $1/r_a$ of a model of the Cuddeford family."""
    if not isinstance(model, Constant | OsipkovMerritt | Cuddeford):
        msg = (
            "the Cuddeford (1991) form needs a Constant, OsipkovMerritt or Cuddeford "
            f"anisotropy, got {type(model).__name__}"
        )
        raise TypeError(msg)
    if isinstance(model, Constant):
        return model.beta, 0.0
    return model.beta_0, 1 / model.r_a


def cuddeford_factor(beta_0: Any, inv_r_a: Any, r: Any, /) -> Any:
    r"""Return $r^{2\beta_0} (1 + r^2/r_a^2)^{1-\beta_0}$.

    $\nu$ times this is a function of $\Psi$ alone, with $f_Q$ its Abel
    transform (Cuddeford 1991).
    """
    return r ** (2 * beta_0) * (1 + (r * inv_r_a) ** 2) ** (1 - beta_0)


def abel_constant(beta_0: Any, /) -> Any:
    r"""Return $C = (2\pi)^{3/2} 2^{-\beta_0} \Gamma(1 - \beta_0)$.

    $\nu$ times `cuddeford_factor` is $C / \Gamma(3/2 - \beta_0)
    \int_0^\Psi (\Psi - Q)^{1/2 - \beta_0} f_Q(Q) \, dQ$.
    """
    return (2 * jnp.pi) ** 1.5 * 2.0**-beta_0 * gamma(1 - beta_0)


# ===================================================================
# Functions


def _check_units(pot: Any, df: AbstractDF) -> None:
    if pot.units != df.units:
        msg = f"the potential ({pot.units}) and the DF ({df.units}) differ in units"
        raise ValueError(msg)


def _with_unit(x: Any, unit: Any, like: Any) -> Any:
    """Return `x` as a Quantity if `like` is one, or a coordinax position."""
    has_unit = u.quantity.is_any_quantity(like) or isinstance(
        like, cx.vecs.AbstractPos3D
    )
    return u.Q(x, unit) if has_unit else x


@dispatch
def distribution_function(
    pot: gp.AbstractPotential,
    df: AbstractSphericalDF,
    q: Any,
    p: Any,
    t: Any,
    /,
    *,
    order: int = 96,
) -> Any:
    _check_units(pot, df)
    usys = pot.units
    f = _distribution_function(
        pot,
        df,
        ustrip_float(usys["length"], q),
        ustrip_float(usys["speed"], p),
        ustrip_float(usys["time"], t),
        order=order,
    )
    return _with_unit(f, usys["mass density"] / usys["speed"] ** 3, q)


@dispatch
def distribution_function(
    pot: gp.AbstractPotential,
    df: AbstractSphericalDF,
    q: cx.vecs.AbstractPos3D,
    p: cx.vecs.AbstractVel3D,
    t: Any,
    /,
    *,
    order: int = 96,
) -> Any:
    x = convert(cx.vconvert(cx.CartesianPos3D, q), u.Q)
    v = convert(cx.vconvert(cx.CartesianVel3D, p, q), u.Q)
    return distribution_function(pot, df, x, v, t, order=order)


@dispatch
def distribution_function(
    pot: gp.AbstractPotential,
    df: AbstractSphericalDF,
    w: gc.AbstractPhaseSpaceCoordinate,
    /,
    *,
    order: int = 96,
) -> Any:
    w = w.to_frame(gc.frames.simulation_frame)
    return distribution_function(pot, df, w.q, w.p, w.t, order=order)


@ft.partial(jax.jit, static_argnames=("order",))
def _distribution_function(
    pot: Any, df: AbstractSphericalDF, q: Any, p: Any, t: Any, *, order: int
) -> Any:
    batch = jnp.broadcast_shapes(q.shape[:-1], p.shape[:-1], t.shape)
    r = jnp.broadcast_to(jnp.linalg.vector_norm(q, axis=-1), batch)
    psi = abel_nodes(radial_gradient(pot, t), r, order).psi
    L = safe_vector_norm(jnp.linalg.cross(q, p))
    return df._f(jnp.sum(p**2, axis=-1) / 2 - psi, L)  # noqa: SLF001


def cartesian_position(usys: u.AbstractUnitSystem, q: Any, /) -> Any:
    """Return `q`, in any of its forms, as a bare Cartesian array in `usys`."""
    if isinstance(q, cx.vecs.AbstractPos3D):
        q = convert(cx.vconvert(cx.CartesianPos3D, q), u.Q)
    q_ = ustrip_float(usys["length"], q)
    if q_.shape[-1:] != (3,):
        msg = f"q must have shape (..., 3), got {q_.shape}"
        raise ValueError(msg)
    return q_


@dispatch
def density(
    pot: gp.AbstractPotential, df: SphericalDF, q: Any, t: Any, /, *, order: int = 192
) -> Any:
    _check_units(pot, df)
    usys = pot.units
    r = jnp.linalg.vector_norm(cartesian_position(usys, q), axis=-1)
    nu, _ = _moments(pot, df, r, ustrip_float(usys["time"], t), order=order)
    return _with_unit(nu, usys["mass density"], q)


@dispatch
def radial_velocity_dispersion(
    pot: gp.AbstractPotential, df: SphericalDF, r: Any, t: Any, /, *, order: int = 192
) -> Any:
    _check_units(pot, df)
    usys = pot.units
    r_, t_ = ustrip_float(usys["length"], r), ustrip_float(usys["time"], t)
    _, sigma_r = _moments(pot, df, r_, t_, order=order)
    return _with_unit(sigma_r, usys["speed"], r)


@dispatch
def tangential_velocity_dispersion(
    pot: gp.AbstractPotential, df: SphericalDF, r: Any, t: Any, /, *, order: int = 192
) -> Any:
    sigma_r = radial_velocity_dispersion(pot, df, r, t, order=order)
    r_ = ustrip_float(pot.units["length"], r)
    return sigma_r * jnp.sqrt(1 - beta_at(df.anisotropy, r_))


@ft.partial(jax.jit, static_argnames=("order",))
def _moments(
    pot: Any, df: SphericalDF, r: Any, t: Any, *, order: int
) -> tuple[Any, Any]:
    r"""Return $\nu$ and $\sigma_r$ at `r`.

    With $v_r = V \cos\theta$ and $v_t \sqrt{1 + r^2/r_a^2} = V \sin\theta$,
    $Q = \Psi - V^2/2$. The integrals over $\theta$ are beta functions, and those
    over $V$ are $\int_0^\Psi (\Psi - Q)^a f_Q \, dQ$ with $a = 1/2 - \beta_0$ for
    $\nu$ and one more for $\nu \sigma_r^2$.
    """
    r, t = jnp.broadcast_arrays(r, t)
    nodes = abel_nodes(radial_gradient(pot, t), r, order)
    f = df._f_Q(nodes.psi - nodes.drop) * nodes.dpsi_ds  # noqa: SLF001

    beta_0, inv_r_a = cuddeford_parameters(df.anisotropy)
    a = 0.5 - beta_0
    k0, k1 = abel_integral(nodes, a, f), abel_integral(nodes, a + 1, f)
    c = abel_constant(beta_0) / (gamma(a + 2) * cuddeford_factor(beta_0, inv_r_a, r))
    return c * k0, jnp.sqrt(k1 / ((a + 2) * k0))
