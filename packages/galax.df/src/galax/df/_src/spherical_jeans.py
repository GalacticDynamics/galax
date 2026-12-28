"""The spherical Jeans equation."""

__all__ = [
    "aperture_velocity_dispersion",
    "line_of_sight_velocity_dispersion",
    "radial_velocity_dispersion",
]

import functools as ft

from collections.abc import Callable
from typing import Any, Final, NamedTuple

import jax

import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

import galax.potential as gp
from .anisotropy import AbstractAnisotropy, Constant
from .api import beta as beta_at, log_jeans_factor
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


def _prepare(potential: Any, r: Any, t: Any, beta: Any, density: Any) -> _Inputs:
    usys = potential.units
    if not isinstance(beta, AbstractAnisotropy):
        beta = Constant(beta)
    # The model's radii as bare arrays in the potential's length unit.
    beta = jax.tree.map(
        lambda x: u.ustrip(AllowValue, usys["length"], x),
        beta,
        is_leaf=u.quantity.is_any_quantity,
    )
    nu_model = potential if density is None else density
    # Positions and times for the tracer, in its own unit system.
    k_r = u.ustrip(nu_model.units["length"], u.Q(1.0, usys["length"]))
    k_t = u.ustrip(nu_model.units["time"], u.Q(1.0, usys["time"]))

    r_, t_ = ustrip_float(usys["length"], r), ustrip_float(usys["time"], t)
    # Promote before broadcasting, which keeps each dtype: a float32 r with a
    # float64 t would otherwise put the tracer's radii in float32.
    dtype = jnp.result_type(r_, t_)
    r_, t_ = jnp.broadcast_arrays(r_.astype(dtype), t_.astype(dtype))

    def nu(x: Any) -> Any:
        return gp.density(nu_model, _on_x_axis(x * k_r), t_ * k_t)

    return _Inputs(beta, r_, nu, radial_gradient(potential, t_))


def _one_minus_tanh(w: Any) -> Any:
    r"""$1 - \sqrt{1 - R^2/r^2}$ at $r = R \cosh w$, accurate at large $w$."""
    return 2 * jax.nn.sigmoid(-2 * w)


def _expand(x: Any, like: Any) -> Any:
    """Add trailing axes to the nodes `x`, to broadcast against `like`."""
    return jnp.reshape(x, x.shape + (1,) * jnp.ndim(like))


@ft.partial(jax.jit, static_argnames=("order",))
def radial_velocity_dispersion(
    potential: gp.AbstractPotential,
    r: Any,
    t: Any,
    /,
    *,
    beta: Any = 0.0,
    density: gp.AbstractPotential | gp.AbstractDensity | None = None,
    order: int = 96,
) -> Any:
    r"""Radial velocity dispersion from the spherical Jeans equation.

    For a tracer of density $\nu$ with anisotropy $\beta(r)$ in the potential
    $\Phi$, the Jeans equation gives

    $$
    \sigma_r^2(r) = \frac{1}{g(r) \nu(r)}
        \int_r^\infty g(r') \nu(r') \frac{d\Phi}{dr'} \, dr' ,
    $$

    with the integrating factor $g(r) = \exp \int 2 \beta(r) / r \, dr$ from
    `galax.df.anisotropy.log_jeans_factor`. For a constant $\beta$,
    $g(r) = r^{2\beta}$.

    This assumes spherical symmetry: $\nu$ and $d\Phi/dr$ are evaluated along
    the positive $x$ axis.

    The integral is computed by Gauss-Legendre quadrature of fixed `order`
    after the substitution $r' = r (1 - s)^{-4}$, which maps $[r, \infty)$ to
    $s \in [0, 1)$. The map scales with $r$, so at radii far inside the
    scale radius the nodes that resolve the scale radius are few and the
    error grows. It also grows at every radius when the integrand falls off
    slowly. For a tracer $\nu \propto r^{-\gamma}$ in a potential with a flat
    rotation curve the integrand falls off as $r'^{2\beta - \gamma - 1}$, so
    the integral converges only for $\beta < \gamma / 2$, with $\beta$ the
    anisotropy at large radii. Near that limit,
    for example $\gamma = 2$ with $\beta$ near 1, the default order is not
    accurate, and a higher `order` brings the error back down in float64 only
    slowly. At and beyond the limit $\sigma_r$ is infinite, and the result
    grows with `order` instead of converging. For a model whose $\beta$ nears
    its outer value only far outside $r$ that growth can be too small to see,
    so check $\beta < \gamma / 2$ at large radii directly.

    The result has the precision of `r` and `t`, unless the potential,
    `density` or `beta` holds a float64 array. The quadrature nodes are in the
    dtype of `r` and `t`, so such a float64 result from float32 inputs is
    accurate to float32. In float32 use the default order. Its last node is
    at $r' \approx 2 \times 10^{15} r$, so the density and gradient must stay
    finite that far out. The densities of `MiyamotoNagaiPotential` and
    `SatohPotential` do not, so these, and `MilkyWayPotential` through its
    disks, can give NaN in float32 with their own density; pass another
    `density` or use float64. `NFWPotential` gives NaN
    beyond about $10^4$ in the potential's length unit, which matters in
    parsecs. A higher order moves the last node further out and can overflow at
    any radius. Take gradients in float64: in float32 they can be NaN, or finite
    and wrong, even where $\sigma_r$ itself is accurate, for common models such
    as Hernquist, Plummer and Jaffe.

    Parameters
    ----------
    potential
        The potential $\Phi$.
    r
        The radius, $r > 0$, a Quantity or an array in the units of
        `potential`. Any shape.
    t
        The time, a Quantity or an array in the units of `potential`. It
        broadcasts against `r`.
    beta
        The velocity anisotropy: a model from `galax.df.anisotropy`, or a
        scalar $\beta \leq 1$ for `Constant(beta)`, which is not range-checked
        here because the function is jitted. The model's radii are Quantities
        or arrays in the units of `potential`. Its parameters must be scalars
        here; use `jax.vmap` for a batch of models. Below $\beta \approx -100$
        the default `order` loses accuracy, so raise it.
    density
        The tracer density $\nu$: a potential or a density. Its normalization
        does not matter, but it must be positive at `r`. The default `None`
        uses `potential`'s own density, so a point mass such as
        `KeplerPotential` needs a `density`.
    order
        The order of the Gauss-Legendre rule. At the default, 96, the tests
        hold $\sigma_r$ for a Hernquist model with $\beta = 0$ and a Plummer
        model with $\beta$ of $-0.5$, $0$, $0.5$, $0.9$ and $1$ to a relative
        error below $10^{-10}$ for $r$ from $10^{-3}$ to $10^3$ scale radii.
        They do the same for a Plummer model with `OsipkovMerritt(a)`,
        `Cuddeford(-0.5, 2a)` and `BaesVanHese(-0.3, 0.5, a, 0.75)`, with $a$
        the scale radius. A sharp transition (large $\delta$) far outside $r$
        needs a higher `order`: `BaesVanHese(-0.3, 0.5, a, 5)` has an error
        below $10^{-4}$ at $r = 10^{-3} a$ at the default, and needs 256 for
        $10^{-10}$.

    Returns
    -------
    sigma_r
        The radial velocity dispersion, a Quantity in the velocity unit of
        `potential` if `r` is a Quantity, otherwise an array in it.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"),
    ...                             units="galactic")
    >>> sigma = gdf.spherical_jeans.radial_velocity_dispersion(
    ...     pot, u.Q(10, "kpc"), u.Q(0, "Gyr")
    ... )
    >>> sigma.uconvert("km/s")
    Q(193.26389664, 'km / s')

    A tracer with its own density and a constant, tangentially biased anisotropy:

    >>> tracer = gp.HernquistDensity(m_tot=u.Q(1e9, "Msun"), r_s=u.Q(2, "kpc"),
    ...                              units="galactic")
    >>> gdf.spherical_jeans.radial_velocity_dispersion(
    ...     pot, u.Q([1, 5], "kpc"), u.Q(0, "Gyr"), beta=-0.5, density=tracer
    ... ).uconvert("km/s")
    Q([118.94867941, 153.64411022], 'km / s')

    The same tracer with nearly isotropic orbits well inside 2 kpc and radial
    orbits well outside:

    >>> om = gdf.anisotropy.OsipkovMerritt(u.Q(2, "kpc"))
    >>> gdf.spherical_jeans.radial_velocity_dispersion(
    ...     pot, u.Q([1, 5], "kpc"), u.Q(0, "Gyr"), beta=om, density=tracer
    ... ).uconvert("km/s")
    Q([193.67281107, 254.45591366], 'km / s')

    """
    inp = _prepare(potential, r, t, beta, density)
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


def _sqrt_velocity(potential: Any, r: Any, sigma2: Any) -> Any:
    """Return `sqrt(sigma2)`, a Quantity if `r` is one."""
    sigma = jnp.sqrt(sigma2)
    unit = potential.units["velocity"]
    return u.Q(sigma, unit) if u.quantity.is_any_quantity(r) else sigma


@ft.partial(jax.jit, static_argnames=("order",))
def line_of_sight_velocity_dispersion(
    potential: gp.AbstractPotential,
    R: Any,
    t: Any,
    /,
    *,
    beta: Any = 0.0,
    density: gp.AbstractPotential | gp.AbstractDensity | None = None,
    order: int = 96,
) -> Any:
    r"""Line-of-sight velocity dispersion from the spherical Jeans equation.

    For a tracer of density $\nu$ with anisotropy $\beta(r)$ and radial
    dispersion $\sigma_r$, seen at projected radius $R$ (Binney & Mamon 1982),

    $$
    \Sigma(R) \, \sigma_{\rm los}^2(R) = 2 \int_R^\infty
        \left( 1 - \beta(r) \frac{R^2}{r^2} \right)
        \frac{\nu(r) \, \sigma_r^2(r) \, r}{\sqrt{r^2 - R^2}} \, dr ,
    \qquad
    \Sigma(R) = 2 \int_R^\infty \frac{\nu(r) \, r}{\sqrt{r^2 - R^2}} \, dr .
    $$

    $\sigma_r$ is the one from `radial_velocity_dispersion`, with the same
    `potential`, `beta` and `density`, and the same assumption of spherical
    symmetry.

    Putting the Jeans solution for $\sigma_r^2$ into the first integral and
    swapping the order of integration leaves one integral of
    $\nu \, d\Phi/dr$ times a kernel, as in Mamon & Lokas (2005). The kernel is
    itself an integral of the anisotropy model, computed by quadrature, so any
    model works. Both rules have the fixed `order`: the density and the
    potential's gradient are evaluated `order` times for each `R`, and the
    anisotropy model about `order`$^2$ times.

    $\Sigma$ is finite only if $\nu$ falls off faster than $1/r$. If the rotation
    curve rises far out, $\nu \, r \, d\Phi/dr$ must do so too, or
    $\sigma_{\rm los}$ is infinite. Where $\Sigma$ is infinite the result can
    still look converged as `order` rises, so check that condition directly. The
    other conditions, and the behaviour at radii far inside the scale radius and
    in float32, are those of `radial_velocity_dispersion`.

    Parameters
    ----------
    potential
        The potential $\Phi$.
    R
        The projected radius, $R > 0$, a Quantity or an array in the units of
        `potential`. Any shape.
    t
        The time, a Quantity or an array in the units of `potential`. It
        broadcasts against `R`.
    beta
        The velocity anisotropy, as in `radial_velocity_dispersion`.
    density
        The tracer density $\nu$, a potential or a density. Its normalization
        does not matter, unless $\nu$ is so small that it underflows in float32,
        but $\Sigma(R)$ must not be zero. The default `None` uses `potential`'s
        own density.
    order
        The order of both Gauss-Legendre rules. At the default, 96, the tests
        hold $\sigma_{\rm los}$ for an isotropic Plummer model to a relative
        error below $10^{-10}$ for $R$ from $10^{-3}$ to $10^3$ scale radii,
        and do the same for constant $\beta$ of $-0.4$, $0.3$, $0.9$ and $1$
        and for `OsipkovMerritt(a)`, with $a$ the scale radius, at three radii
        from $10^{-2} a$ to $30 a$. A sharp transition in $\beta$ far outside
        $R$ needs a higher `order` than it does for $\sigma_r$.

    Returns
    -------
    sigma_los
        The line-of-sight velocity dispersion, a Quantity in the velocity unit
        of `potential` if `R` is a Quantity, otherwise an array in it.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"),
    ...                             units="galactic")
    >>> tracer = gp.HernquistDensity(m_tot=u.Q(1e9, "Msun"), r_s=u.Q(2, "kpc"),
    ...                              units="galactic")
    >>> om = gdf.anisotropy.OsipkovMerritt(u.Q(2, "kpc"))
    >>> gdf.spherical_jeans.line_of_sight_velocity_dispersion(
    ...     pot, u.Q([1, 5], "kpc"), u.Q(0, "Gyr"), beta=om, density=tracer
    ... ).uconvert("km/s")
    Q([197.82531435, 149.44989652], 'km / s')

    """
    inp = _prepare(potential, R, t, beta, density)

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


@ft.partial(jax.jit, static_argnames=("order",))
def aperture_velocity_dispersion(
    potential: gp.AbstractPotential,
    R_ap: Any,
    t: Any,
    /,
    *,
    beta: Any = 0.0,
    density: gp.AbstractPotential | gp.AbstractDensity | None = None,
    order: int = 96,
) -> Any:
    r"""Velocity dispersion inside a circular aperture.

    This is the line-of-sight velocity dispersion of all the tracer inside
    projected radius $R_{\rm ap}$, as a spectrum of the whole aperture measures
    it:

    $$
    \sigma_{\rm ap}^2(R_{\rm ap}) =
        \frac{\int_0^{R_{\rm ap}} \Sigma \, \sigma_{\rm los}^2 \, R \, dR}
             {\int_0^{R_{\rm ap}} \Sigma \, R \, dR} ,
    $$

    with $\Sigma$ and $\sigma_{\rm los}$ as in
    `line_of_sight_velocity_dispersion`. For a tracer whose density falls off
    faster than $r^{-3}$, in a potential whose rotation curve is flat or falling
    far out, it tends in a very large aperture to the virial value, which does
    not depend on $\beta$.

    The integral over $R$ is done in closed form. The rest is computed as in
    `line_of_sight_velocity_dispersion`, with separate rules inside and outside
    the sphere of radius $R_{\rm ap}$: the density and the potential's gradient
    are evaluated `2 * order` times for each `R_ap`, and the anisotropy
    model about `order`$^2$ times.

    The conditions and limits of `line_of_sight_velocity_dispersion` apply. An
    aperture also contains the centre, where $\nu$ must be shallower than
    $r^{-3}$ and $\nu \, d\Phi/dr$ shallower than $r^{-4}$. Around a point mass
    the second condition needs $\nu$ shallower than $r^{-2}$. Near these limits
    the default order is not accurate, and a higher `order` brings the error
    down only slowly. At and beyond them the result has no meaning, even where
    it looks converged as `order` rises, so check the conditions directly.

    The first node is at $r \approx 4 \times 10^{-12} R_{\rm ap}$. In float32
    the density and gradient must stay finite that far in, which a point mass
    or a steep cusp can break in a small aperture.

    Parameters
    ----------
    potential
        The potential $\Phi$.
    R_ap
        The radius of the aperture, $R_{\rm ap} > 0$, a Quantity or an array in
        the units of `potential`. Any shape.
    t
        The time, a Quantity or an array in the units of `potential`. It
        broadcasts against `R_ap`.
    beta
        The velocity anisotropy, as in `radial_velocity_dispersion`.
    density
        The tracer density $\nu$, a potential or a density. Its normalization
        does not matter, unless $\nu$ is so small that it underflows in float32.
        It can be zero at `R_ap`, for an aperture larger than the tracer. The
        default `None` uses `potential`'s own density.
    order
        The order of the Gauss-Legendre rules. At the default, 96, the tests
        hold $\sigma_{\rm ap}$ for an isotropic Plummer model to a relative
        error below $10^{-10}$ for $R_{\rm ap}$ from $10^{-3}$ to $10^3$ scale
        radii. In a larger aperture the error grows: at $10^4$ scale radii it is
        below $10^{-6}$ at the default, and 256 brings it below $10^{-10}$.

    Returns
    -------
    sigma_ap
        The velocity dispersion in the aperture, a Quantity in the velocity unit
        of `potential` if `R_ap` is a Quantity, otherwise an array in it.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"),
    ...                             units="galactic")
    >>> tracer = gp.HernquistDensity(m_tot=u.Q(1e9, "Msun"), r_s=u.Q(2, "kpc"),
    ...                              units="galactic")
    >>> gdf.spherical_jeans.aperture_velocity_dispersion(
    ...     pot, u.Q(3, "kpc"), u.Q(0, "Gyr"), beta=0.3, density=tracer
    ... ).uconvert("km/s")
    Q(163.31657441, 'km / s')

    """
    inp = _prepare(potential, R_ap, t, beta, density)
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
