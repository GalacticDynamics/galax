"""The spherical Jeans equation: the dispersions of a `SphericalTracer`."""

__all__: list[str] = []

import functools as ft

from collections.abc import Callable
from typing import Any, Final, NamedTuple

import jax

import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

import galax.potential as gp
from .anisotropy import AbstractAnisotropy
from .api import beta as beta_at, df_dispatch as dispatch, log_jeans_factor
from .tracer import AxisymmetricTracer, SphericalTracer
from galax.potential.utils import gauss_legendre, ustrip_float

_POWER: Final = 4.0
r"""$k$ in the substitution $r' = r (1 - s)^{-k}$, which maps $[r, \infty)$ to
$s \in [0, 1)$. The projections use it as $r' = R \cosh w$ with
$w = -k \ln(1 - v)$."""

_INNER_POWER: Final = 3
r"""$p$ in the substitution $r = R v^p$, which maps $(0, R]$ to $v \in (0, 1]$."""


def _on_x_axis(x: Any) -> Any:
    """Cartesian positions $(x, 0, 0)$, with the components on the last axis."""
    return jnp.stack([x, jnp.zeros_like(x), jnp.zeros_like(x)], axis=-1)


class _Inputs(NamedTuple):
    r"""The inputs in the potential's units, with $\nu$ and $d\Phi/dr$ as functions."""

    beta: AbstractAnisotropy
    r: Any
    nu: Callable[[Any], Any]
    """The tracer density at radii that broadcast against `r` from the right."""
    dphi_dr: Callable[[Any], Any]
    """The potential's radial derivative at such radii."""


def radial_gradient(pot: Any, t: Any, /) -> Any:
    r"""Return $d\Phi/dr$ as a function of radii that broadcast with `t`."""

    def dphi_dr(r: Any) -> Any:
        grad: Any = gp.gradient(pot, _on_x_axis(r), t)
        return grad[..., 0]

    return dphi_dr


def tracer_density(
    potential: Any, stars: SphericalTracer | AxisymmetricTracer, t: Any, /
) -> Callable[[Any], Any]:
    r"""Return $\nu$ as a function of Cartesian positions that broadcast with `t`.

    `t` and the positions are bare arrays in the units of `potential`.
    """
    model = potential if stars.density is None else stars.density
    # Positions and times for the tracer, in its own unit system.
    k_q = u.ustrip(model.units["length"], u.Q(1.0, potential.units["length"]))
    k_t = u.ustrip(model.units["time"], u.Q(1.0, potential.units["time"]))

    def nu(q: Any) -> Any:
        return gp.density(model, q * k_q, t * k_t)

    return nu


def _prepare(potential: Any, stars: SphericalTracer, r: Any, t: Any) -> _Inputs:
    usys = potential.units
    # The model's radii as bare arrays in the potential's length unit.
    beta = jax.tree.map(
        lambda x: u.ustrip(AllowValue, usys["length"], x),
        stars.beta,
        is_leaf=u.quantity.is_any_quantity,
    )
    r_, t_ = ustrip_float(usys["length"], r), ustrip_float(usys["time"], t)
    # Promote before broadcasting, which keeps each dtype: a float32 r with a
    # float64 t would otherwise put the tracer's radii in float32.
    dtype = jnp.result_type(r_, t_)
    r_, t_ = jnp.broadcast_arrays(r_.astype(dtype), t_.astype(dtype))

    nu = tracer_density(potential, stars, t_)
    return _Inputs(
        beta, r_, lambda x: nu(_on_x_axis(x)), radial_gradient(potential, t_)
    )


def _one_minus_tanh(w: Any) -> Any:
    r"""$1 - \sqrt{1 - R^2/r^2}$ at $r = R \cosh w$, accurate at large $w$."""
    return 2 * jax.nn.sigmoid(-2 * w)


def _expand(x: Any, like: Any) -> Any:
    """Add trailing axes to the nodes `x`, to broadcast against `like`."""
    return jnp.reshape(x, x.shape + (1,) * jnp.ndim(like))


@dispatch
@ft.partial(jax.jit, static_argnames=("order",))
def radial_velocity_dispersion(
    potential: gp.AbstractPotential,
    stars: SphericalTracer,
    r: Any,
    t: Any,
    /,
    *,
    order: int = 96,
) -> Any:
    inp = _prepare(potential, stars, r, t)
    nu_r = inp.nu(inp.r)
    lng_r = log_jeans_factor(inp.beta, inp.r)

    def integrand(s: Any) -> Any:
        # s has shape (order,), the result (order, *r.shape)
        one_minus_s = _expand(1 - s, inp.r)
        rp = inp.r * one_minus_s**-_POWER
        # g(r') dr' = g(r) exp(ln g(r') - ln g(r)) k r' / (1 - s) ds
        jac = _POWER / one_minus_s * jnp.exp(log_jeans_factor(inp.beta, rp) - lng_r)
        return jac * (inp.nu(rp) / nu_r) * rp * inp.dphi_dr(rp)

    sigma2 = gauss_legendre(integrand, order, dtype=inp.r.dtype)
    return _sqrt_velocity(potential, r, sigma2)


@dispatch
@ft.partial(jax.jit, static_argnames=("order",))
def tangential_velocity_dispersion(
    potential: gp.AbstractPotential,
    stars: SphericalTracer,
    r: Any,
    t: Any,
    /,
    *,
    order: int = 96,
) -> Any:
    inp = _prepare(potential, stars, r, t)
    sigma_r = radial_velocity_dispersion(potential, stars, r, t, order=order)
    return sigma_r * jnp.sqrt(1 - beta_at(inp.beta, inp.r))


def _sqrt_velocity(potential: Any, r: Any, sigma2: Any) -> Any:
    """Return `sqrt(sigma2)`, a Quantity if `r` is one."""
    sigma = jnp.sqrt(sigma2)
    unit = potential.units["velocity"]
    return u.Q(sigma, unit) if u.quantity.is_any_quantity(r) else sigma


@dispatch
@ft.partial(jax.jit, static_argnames=("order",))
def projected_velocity_dispersion(
    potential: gp.AbstractPotential,
    stars: SphericalTracer,
    R: Any,
    t: Any,
    /,
    *,
    order: int = 96,
) -> Any:
    inp = _prepare(potential, stars, R, t)

    def weight(w: Any, beta: Any) -> Any:
        return (1 - beta / jnp.cosh(w) ** 2) * jnp.cosh(w)

    def integrand(v: Any) -> Any:
        # r' = R cosh w', for the integrals over r' of the numerator and Sigma
        v = _expand(v, inp.r)
        wp = -_POWER * jnp.log1p(-v)
        rp = inp.r * jnp.cosh(wp)
        nu = inp.nu(rp)
        # over its peak, or nu dPhi/dr can underflow in float32
        dw_nu = _POWER / (1 - v) * (nu / jnp.max(nu, axis=0))
        kernel = _kernel(inp, wp, order, weight)
        return jnp.stack(
            [dw_nu * inp.dphi_dr(rp) * jnp.sinh(wp) * kernel, dw_nu * jnp.cosh(wp)],
            axis=1,
        )

    num, den = gauss_legendre(integrand, order, dtype=inp.r.dtype)
    return _sqrt_velocity(potential, R, inp.r * num / den)


def _kernel(inp: _Inputs, wp: Any, order: int, weight: Callable[..., Any]) -> Any:
    r"""Return $\int_0^{w'} f(w, \beta) \, g(r')/g(r) \, dw$ with $r = R \cosh w$.

    $f$ is `weight`.
    """
    lng_rp = log_jeans_factor(inp.beta, inp.r * jnp.cosh(wp))

    def integrand(x: Any) -> Any:
        w = _expand(x, wp) * wp
        r = inp.r * jnp.cosh(w)
        g_ratio = jnp.exp(lng_rp - log_jeans_factor(inp.beta, r))
        return weight(w, beta_at(inp.beta, r)) * g_ratio

    return wp * gauss_legendre(integrand, order, dtype=inp.r.dtype)


@dispatch
@ft.partial(jax.jit, static_argnames=("order",))
def aperture_velocity_dispersion(
    potential: gp.AbstractPotential,
    stars: SphericalTracer,
    R_ap: Any,
    t: Any,
    /,
    *,
    order: int = 96,
) -> Any:
    inp = _prepare(potential, stars, R_ap, t)
    lng_R = log_jeans_factor(inp.beta, inp.r)

    # Lengths below are in units of R_ap: y = r / R_ap.
    def weight(w: Any, beta: Any) -> Any:
        # y^2 dy times the part of a shell's dispersion that is in the aperture
        q = _one_minus_tanh(w)
        return (q * jnp.cosh(w) ** 2) * (1 - beta * q * (3 - q) / 3) * jnp.sinh(w)

    def integrand(v: Any) -> Any:
        v = _expand(v, inp.r)
        # y' in [0, 1]. Shells inside the sphere of radius R_ap are wholly in the
        # aperture, with the integral of (1 - 2 beta/3) y^2 g(y')/g(y) dy over
        # [0, y'] = y'^3 / 3 for any beta, since d(y^3/g)/dy = (3 - 2 beta) y^2/g.
        y1 = v**_INNER_POWER
        light1 = _INNER_POWER * v ** (_INNER_POWER - 1) * inp.nu(inp.r * y1) * y1**2
        # y' in [1, inf)
        wp = -_POWER * jnp.log1p(-v)
        y2 = jnp.cosh(wp)
        nu2 = _POWER / (1 - v) * inp.nu(inp.r * y2)
        g_ratio = jnp.exp(log_jeans_factor(inp.beta, inp.r * y2) - lng_R)
        kernel = g_ratio / 3 + _kernel(inp, wp, order, weight)
        den2 = nu2 * (_one_minus_tanh(wp) * y2 * y2) * jnp.sinh(wp)
        # The light over its peak, or nu dPhi/dr can under- or overflow in float32
        peak = jnp.max(light1 + den2, axis=0)
        light1, nu2, den2 = light1 / peak, nu2 / peak, den2 / peak
        num1 = light1 * y1 * inp.dphi_dr(inp.r * y1) / 3
        num2 = nu2 * inp.dphi_dr(inp.r * y2) * jnp.sinh(wp) * kernel
        return jnp.stack([num1 + num2, light1 + den2], axis=1)

    num, den = gauss_legendre(integrand, order, dtype=inp.r.dtype)
    return _sqrt_velocity(potential, R_ap, inp.r * num / den)
