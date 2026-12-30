"""The axisymmetric Jeans equations: the motions of an `AxisymmetricTracer`."""

__all__: list[str] = []

import functools as ft

from collections.abc import Callable
from typing import Any

import jax
import numpy as np

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from .api import df_dispatch as dispatch
from .df import _with_unit, cartesian_position
from .spherical_jeans import _expand, _sqrt_velocity, tracer_density
from .tracer import AxisymmetricTracer
from galax.potential.utils import ustrip_float


def _tail(order: int, dtype: Any) -> tuple[Any, Any]:
    r"""Nodes $X(s)$ on $[0, \infty)$, and their weights with $dX/ds$.

    $X(s) = (1 - s^3)^{-2} - 1$. The cube puts nodes near 0, for thin discs. The
    power $-2$ keeps the furthest node of two nested rules below about $10^{14}$.
    Nodes beyond `_reach` are left out.
    """
    s, w = np.polynomial.legendre.leggauss(order)
    s, w = (s + 1) / 2, w / 2
    v = 1 - s**3
    x, dx = v**-2 - 1, 6 * s**2 * v**-3 * w
    on = x < _reach(dtype)
    return jnp.asarray(x[on], dtype=dtype), jnp.asarray(dx[on], dtype=dtype)


def _ramp(order: int, dtype: Any) -> tuple[Any, Any]:
    """Nodes on $[0, 1]$ that gather at both ends, and their weights."""
    s, w = np.polynomial.legendre.leggauss(order)
    s, w = (s + 1) / 2, w / 2
    total = s**3 + (1 - s) ** 3
    x, dx = s**3 / total, 3 * (s * (1 - s)) ** 2 / total**2 * w
    return jnp.asarray(x, dtype=dtype), jnp.asarray(dx, dtype=dtype)


def _reach(dtype: Any) -> float:
    """How far out nodes count, over the distance from the centre.

    The density of a Miyamoto-Nagai disc overflows float32 not far beyond this.
    """
    return float(jnp.finfo(dtype).eps ** -0.75)


def _sqrt_positive(x: Any) -> Any:
    """`sqrt(x)`, and 0 with a gradient of 0 where `x` is negative or 0."""
    off = x <= 0
    return jnp.where(off, 0.0, jnp.sqrt(jnp.where(off, 1.0, x)))


def _moments(
    potential: Any,
    nu: Callable[[Any], Any],
    R: Any,
    z: Any,
    t: Any,
    beta_z: Any,
    order: int,
    cap: Any,
) -> tuple[Any, Any, Any]:
    r"""Return $\nu$, $\nu \langle v_z^2 \rangle$ and $\nu D / R$.

    $D = \langle v_\phi^2 \rangle - \langle v_R^2 \rangle$. `R`, `z` and `t` have
    one batch shape. Nodes at $z' \geq$ `cap` have weight 0.
    """
    b = 1 / (1 - beta_z)
    z = jnp.abs(z)
    r = jnp.hypot(R, z)

    def fields(zp: Any) -> tuple[Any, Any, Any]:
        q = jnp.stack([R, jnp.zeros_like(R), zp], axis=-1)
        nu_q, vjp = jax.vjp(nu, q)
        (dnu,) = vjp(jnp.ones_like(nu_q))
        return nu_q, dnu, gp.gradient(potential, q, t)

    # One node at a time, and again in the backward pass, so that the memory does
    # not grow with the nodes of this rule times those along the line of sight
    @jax.checkpoint
    def body(carry: tuple[Any, Any], node: tuple[Any, Any]) -> tuple[Any, None]:
        x, w = node
        zp = z + r * x
        on = zp < cap
        nu_q, dnu, dphi = fields(jnp.where(on, zp, z))
        w = w * on
        pressure = carry[0] + w * nu_q * dphi[..., 2]
        commutator = carry[1] + w * (
            dnu[..., 0] * dphi[..., 2] - dnu[..., 2] * dphi[..., 0]
        )
        return (pressure, commutator), None

    nu_0, _, dphi_0 = fields(z)
    zero = jnp.zeros(R.shape, jnp.result_type(R, nu_0, dphi_0))
    (pressure, commutator), _ = jax.lax.scan(body, (zero, zero), _tail(order, R.dtype))
    nu_D_over_R = b * r * commutator + (1 - b) * nu_0 * dphi_0[..., 0]
    return nu_0, r * pressure, nu_D_over_R


def _at_a_point(
    potential: Any, stars: AxisymmetricTracer, q: Any, t: Any, order: int
) -> tuple[Any, Any, Any]:
    r"""Return $\langle v_z^2 \rangle$, $D / R^2$ and $(-y, x, 0)$.

    $D / R^2$ is NaN at the centre.
    """
    usys = potential.units
    q_, t_ = cartesian_position(usys, q), ustrip_float(usys["time"], t)
    dtype = jnp.result_type(q_, t_)
    batch = jnp.broadcast_shapes(q_.shape[:-1], t_.shape)
    q_ = jnp.broadcast_to(q_.astype(dtype), (*batch, 3))
    t_ = jnp.broadcast_to(t_.astype(dtype), batch)
    x, y, z = q_[..., 0], q_[..., 1], q_[..., 2]

    # D / R^2 is 0 / 0 on the axis, and its limit there is the angular speed squared
    # over kappa^2. So points on the axis move beside it, by a relative distance
    # whose square is lost in rounding.
    beside = float(jnp.finfo(dtype).eps) ** 0.5 * jnp.abs(z)
    R = jnp.hypot(jnp.where((x == 0) & (y == 0), beside, x), y)

    nu = tracer_density(potential, stars, t_)
    # The density over its value here, or a light tracer underflows in float32
    here = jax.lax.stop_gradient(nu(jnp.stack([R, jnp.zeros_like(R), z], axis=-1)))
    cap = _reach(dtype) * jnp.hypot(R, z)
    nu_0, nu_vz2, nu_D_over_R = _moments(
        potential, lambda q: nu(q) / here, R, z, t_, stars.beta_z, order, cap
    )
    e_phi_R = jnp.stack([-y, x, jnp.zeros_like(x)], axis=-1)
    return nu_vz2 / nu_0, nu_D_over_R / (nu_0 * R), e_phi_R


@dispatch
@ft.partial(jax.jit, static_argnames=("order",))
def mean_velocity(
    potential: gp.AbstractPotential,
    stars: AxisymmetricTracer,
    q: Any,
    t: Any,
    /,
    *,
    order: int = 96,
) -> Any:
    _, D_over_R2, e_phi_R = _at_a_point(potential, stars, q, t, order)
    omega = stars.kappa * _sqrt_positive(D_over_R2)
    return _with_unit(omega[..., None] * e_phi_R, potential.units["speed"], q)


@dispatch
@ft.partial(jax.jit, static_argnames=("order",))
def velocity_dispersion_tensor(
    potential: gp.AbstractPotential,
    stars: AxisymmetricTracer,
    q: Any,
    t: Any,
    /,
    *,
    order: int = 96,
) -> Any:
    vz2, D_over_R2, e_phi_R = _at_a_point(potential, stars, q, t, order)
    b = 1 / (1 - stars.beta_z)
    meridional = vz2[..., None, None] * jnp.diag(jnp.stack([b, b, jnp.ones_like(b)]))
    # <v_phi>^2 = kappa^2 max(D, 0) is not part of the spread
    azimuthal = D_over_R2 - stars.kappa**2 * jnp.maximum(D_over_R2, 0)
    outer = e_phi_R[..., :, None] * e_phi_R[..., None, :]
    tensor = meridional + azimuthal[..., None, None] * outer
    return _with_unit(tensor, potential.units["speed"] ** 2, q)


def _projected(
    potential: Any,
    stars: AxisymmetricTracer,
    xy: Any,
    t: Any,
    inclination: Any,
    order: int,
) -> tuple[Any, Any]:
    r"""Return $\langle v_{\rm los}^2 \rangle$ and $\langle v_{\rm los} \rangle$."""
    usys = potential.units
    xy_, t_ = ustrip_float(usys["length"], xy), ustrip_float(usys["time"], t)
    # An array is in the angle unit of the potential, and cos takes radians
    i_ = ustrip_float(usys["angle"], inclination)
    i_ = u.ustrip("rad", u.Q(i_, usys["angle"]))
    if xy_.shape[-1:] != (2,):
        msg = f"xy must have shape (..., 2), got {xy_.shape}"
        raise ValueError(msg)
    dtype = jnp.result_type(xy_, t_, i_)
    x, y, t_, i_ = jnp.broadcast_arrays(
        *(a.astype(dtype) for a in (xy_[..., 0], xy_[..., 1], t_, i_))
    )
    cos, sin = jnp.cos(i_), jnp.sin(i_)
    d = jnp.hypot(x, y)

    # The line of sight, with l = 0 at the point nearest to the centre, in three
    # pieces: from there to the plane z = 0, at l0, and outwards from both. A thin
    # disc needs nodes at l0. Seen edge-on there is no l0, or it is too far out to
    # matter. The integral does not depend on where it is split, so l0 carries no
    # gradient.
    crosses = jnp.abs(y * sin) < 1e5 * d * jnp.abs(cos)
    l0 = jnp.where(crosses, -y * sin / jnp.where(crosses, cos, 1.0), 0.0)
    l0 = jax.lax.stop_gradient(l0)
    away = jnp.where(l0 < 0, -d, d)
    far, w_far = (_expand(a, d) for a in _tail(order, dtype))
    near, w_near = (_expand(a, d) for a in _ramp(order, dtype))
    los = jnp.concat([l0 * near, l0 + away * far, -away * far])
    w = jnp.concat([jnp.abs(l0) * w_near, d * w_far, d * w_far])

    Y, z = sin * los - cos * y, sin * y + cos * los
    R = jnp.hypot(x, Y)
    nu = tracer_density(potential, stars, t_)
    # The density over its peak, or a light tracer underflows in float32
    peak = nu(jnp.stack([R, jnp.zeros_like(R), z], axis=-1)).max(axis=0)
    peak = jax.lax.stop_gradient(peak)
    cap = _reach(dtype) * d
    nu_0, nu_vz2, nu_D_over_R = _moments(
        potential, lambda q: nu(q) / peak, R, z, t_, stars.beta_z, order, cap
    )

    b = 1 / (1 - stars.beta_z)
    nu_v2 = nu_vz2 * cos**2 + (b * nu_vz2 + nu_D_over_R * x**2 / R) * sin**2
    # Not divided by nu, which can be 0 at the outer nodes
    nu_v = stars.kappa * x * sin * _sqrt_positive(nu_0 * nu_D_over_R / R)
    light = jnp.sum(w * nu_0, axis=0)
    return jnp.sum(w * nu_v2, axis=0) / light, jnp.sum(w * nu_v, axis=0) / light


@dispatch
@ft.partial(jax.jit, static_argnames=("order",))
def projected_velocity_dispersion(
    potential: gp.AbstractPotential,
    stars: AxisymmetricTracer,
    xy: Any,
    t: Any,
    /,
    *,
    inclination: Any,
    order: int = 96,
) -> Any:
    v2, v = _projected(potential, stars, xy, t, inclination, order)
    return _sqrt_velocity(potential, xy, v2 - v**2)


@dispatch
@ft.partial(jax.jit, static_argnames=("order",))
def projected_mean_velocity(
    potential: gp.AbstractPotential,
    stars: AxisymmetricTracer,
    xy: Any,
    t: Any,
    /,
    *,
    inclination: Any,
    order: int = 96,
) -> Any:
    _, v = _projected(potential, stars, xy, t, inclination, order)
    return _with_unit(v, potential.units["speed"], xy)
