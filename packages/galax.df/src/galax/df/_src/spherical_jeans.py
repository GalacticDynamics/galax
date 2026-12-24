"""The spherical Jeans equation."""

__all__ = ["radial_velocity_dispersion"]

import functools as ft

from typing import Any, Final

import jax

import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

import galax.potential as gp
from .anisotropy import AbstractAnisotropy, Constant
from .api import log_jeans_factor
from galax.potential.utils import gauss_legendre, ustrip_float

_POWER: Final = 4.0
r"""$k$ in the substitution $r' = r (1 - s)^{-k}$, which maps $[r, \infty)$ to
$s \in [0, 1)$."""


def _on_x_axis(x: Any) -> Any:
    """Cartesian positions $(x, 0, 0)$, with the components on the last axis."""
    return jnp.stack([x, jnp.zeros_like(x), jnp.zeros_like(x)], axis=-1)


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
    finite that far out. The densities of `IsochronePotential`,
    `MiyamotoNagaiPotential` and `SatohPotential` do not, so these, and
    `MilkyWayPotential` through its disks, can give NaN in float32 with their
    own density; pass another `density` or use float64. A higher order moves the
    last node further out and can overflow at any radius. Gradients also need
    the density's derivative to stay finite that far out. In float32 some
    densities, among them Hernquist, Plummer and a Plummer-like `ZhaoPotential`,
    give NaN gradients with respect to `r` and to their scale radii, so take
    gradients in float64.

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
        here; use `jax.vmap` for a batch of models.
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

    nu_r: Any = gp.density(nu_model, _on_x_axis(r_ * k_r), t_ * k_t)
    lng_r = log_jeans_factor(beta, r_)

    def integrand(s: Any) -> Any:
        # s has shape (order,), the result (order, *r_.shape)
        one_minus_s = jnp.reshape(1 - s, s.shape + (1,) * jnp.ndim(r_))
        rp = r_ * one_minus_s**-_POWER
        nu: Any = gp.density(nu_model, _on_x_axis(rp * k_r), t_ * k_t)
        grad: Any = gp.gradient(potential, _on_x_axis(rp), t_)
        dphi_dr = grad[..., 0]
        # g(r') dr' = g(r) exp(ln g(r') - ln g(r)) k r' / (1 - s) ds
        jac = _POWER / one_minus_s * jnp.exp(log_jeans_factor(beta, rp) - lng_r)
        return jac * (nu / nu_r) * rp * dphi_dr

    sigma2 = gauss_legendre(integrand, order, dtype=dtype)
    sigma = jnp.sqrt(sigma2)
    return u.Q(sigma, usys["velocity"]) if u.quantity.is_any_quantity(r) else sigma
