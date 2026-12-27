"""Eddington inversion: the distribution function of a given tracer density."""

__all__ = ["check_potential", "invert"]

import functools as ft

from typing import Any

import jax
from jax.scipy.special import gamma

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from .abel import abel_integral, abel_nodes, derivative, plain_integral
from .anisotropy import (
    AbstractAnisotropy,
    Constant,
    Cuddeford,
    OsipkovMerritt,
    _check,
)
from .df import (
    SphericalDF,
    _check_units,
    abel_constant,
    cuddeford_factor,
    cuddeford_parameters,
)
from .spherical_jeans import _prepare, radial_gradient
from galax.potential.utils import ustrip_float


def invert(
    potential: gp.AbstractPotential,
    t: Any,
    /,
    *,
    density: gp.AbstractPotential | gp.AbstractDensity | None = None,
    beta: Any = 0.0,
    r_min: Any,
    r_max: Any,
    n_grid: int = 256,
    order: int = 192,
) -> SphericalDF:
    r"""Return the distribution function of a tracer in a spherical potential.

    For a tracer of density $\nu$ in the potential $\Phi$ there is one
    isotropic distribution function, which Eddington (1916) found. With
    $\Psi(r) = \Phi(\infty) - \Phi(r)$ and $\mathcal{E} = -E$,

    $$
    f(\mathcal{E}) = \frac{1}{\sqrt{8} \, \pi^2} \left[
        \int_0^{\mathcal{E}} \frac{d^2\nu}{d\Psi^2}
        \frac{d\Psi}{\sqrt{\mathcal{E} - \Psi}}
        + \frac{1}{\sqrt{\mathcal{E}}}
        \left. \frac{d\nu}{d\Psi} \right|_{\Psi = 0} \right] .
    $$

    Cuddeford (1991) extends it to $f = L^{-2\beta_0} f_Q(Q)$ with
    $Q = -E - L^2 / (2 r_a^2)$, whose anisotropy is
    `galax.df.anisotropy.Cuddeford(beta_0, r_a)`. There $\nu$ becomes
    $\nu \, r^{2\beta_0} (1 + r^2/r_a^2)^{1 - \beta_0}$, the powers of
    $\mathcal{E} - \Psi$ and $\mathcal{E}$ become $\beta_0 - 1/2$, and the
    factor in front becomes
    $1 / [(2\pi)^{3/2} \, 2^{-\beta_0} \, \Gamma(1 - \beta_0) \,
    \Gamma(1/2 + \beta_0)]$. At $\beta_0 = -1/2$ the result is the limit of this.

    This assumes spherical symmetry: $\nu$ and $d\Phi/dr$ are evaluated along
    the positive $x$ axis. $\nu$ must have two continuous derivatives and must
    fall off fast enough far out: faster than $r^{-2}$ for a finite $r_a$, and
    than $r^{-2\beta_0}$ for a constant anisotropy. $\Phi(\infty)$ must be
    finite, so a potential such as `LogarithmicPotential` has no such $f$, and
    the result for one has no meaning even if it is finite.
    For $\beta_0 < 1/2$ a positive $f_Q$ outside all the mass needs more: for
    $\nu \propto r^{-n}$, $n > 5/2 - \beta_0$ for a finite $r_a$ and
    $n > 1/2 + \beta_0$ for a constant anisotropy. The default `order` is not
    accurate close to these limits.

    The integral is done along the radius, with a Gauss-Legendre rule of fixed
    `order` and derivatives from automatic differentiation. The result is
    differentiable with respect to the parameters of `potential`, `density` and
    `beta`. Write a density of your own in terms of $r / r_s$, as the spherical
    density classes in `galax.potential` are. In high powers of a length its
    derivatives can overflow, in SI units above all, and the result is then NaN,
    or wrong with no sign of it. This happens for a `LogarithmicPotential` tracer
    in SI units, so use galactic units for that one.

    Not every tracer can have every anisotropy. Check `is_physical` on the
    result: it is false if $f_Q$ is negative at a node, and then no distribution
    function of this form has that density. A quadrature that fails can also
    make $f_Q$ negative or NaN, so check that a higher `order` agrees. The
    test covers only the radii of the table, so use a small `r_min` for it. For
    example, in a potential that is finite at the centre a density cusp
    $\nu \propto r^{-\gamma}$ needs $\gamma \geq 2\beta_0$ (An & Evans 2006).

    Parameters
    ----------
    potential
        The potential $\Phi$.
    t
        The time, a scalar Quantity or a number in the units of `potential`.
    density
        The tracer density $\nu$: a potential or a density. The default `None`
        uses `potential`'s own density.
    beta
        The velocity anisotropy: a number, or `Constant`, `OsipkovMerritt` or
        `Cuddeford` from `galax.df.anisotropy`. The central anisotropy must be
        in $-1/2 \leq \beta_0 < 1$. `BaesVanHese` has no $f_Q(Q)$, so it raises
        an error.
    r_min, r_max
        The first and last radius of the table, Quantities or numbers in the
        units of `potential`. The tracer is not truncated at `r_max`. Inside
        `r_min` the results are wrong, so use an `r_min` below the radii you
        need. The stars at a radius come from orbits that reach much further
        out, so use an `r_max` at least 100 times the radii you need, and also
        at least 100 times the scale radii of the potential, the tracer and the
        anisotropy. A tracer that falls as $r^{-3}$ with a finite $r_a$, such as
        an NFW halo, needs a much larger `r_max`.
        With a tracer that falls steeply, such as a `PlummerDensity`, a
        reverse-mode gradient can be NaN when `r_max` or `order` is large.
        A smaller `r_max` or `order` avoids this, and `jax.jvp` still works
        there.
    n_grid
        The number of nodes, spaced evenly in $\ln r$. Between nodes the error
        falls as `n_grid`$^{-4}$.
    order
        The order of the Gauss-Legendre rule. At the default, 192, the tests
        hold $f$ at the nodes of isotropic Hernquist and Plummer models to a
        relative error below $10^{-10}$ for radii from $10^{-3}$ to $10^3$ scale
        radii. Over the same range, Hernquist, Jaffe, NFW and Plummer models with
        $\beta_0$ from $-0.5$ to 0.3 and $r_a$ equal to the scale radius are
        within $10^{-5}$ of the result at order 400. The error is largest at
        small radii for $\beta_0 < 0$. For an `r_min` below $10^{-3}$ scale radii
        raise `order`: at the default $f$ can be far off, negative or NaN there.

    Returns
    -------
    df
        The distribution function, for use with the functions of `galax.df` and
        this `potential`.

    Raises
    ------
    ValueError
        If the radii are not float64, or a parameter is out of range. In float32
        $\nu$ and its derivatives leave the range at the outer nodes, so enable
        `jax_enable_x64`.
    TypeError
        If `beta` is another anisotropy model.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    The isotropic distribution function of the stars in a halo:

    >>> pot = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20, "kpc"),
    ...                       units="galactic")
    >>> stars = gp.HernquistDensity(m_tot=u.Q(5e10, "Msun"), r_s=u.Q(3, "kpc"),
    ...                             units="galactic")
    >>> t = u.Q(0, "Gyr")
    >>> df = gdf.eddington.invert(pot, t, density=stars, r_min=u.Q(0.01, "kpc"),
    ...                           r_max=u.Q(1e4, "kpc"))
    >>> df.is_physical
    Array(True, dtype=bool)

    The same stars can't have strongly radial orbits at the centre, because
    their cusp $\nu \propto r^{-1}$ is too shallow:

    >>> gdf.eddington.invert(pot, t, density=stars, beta=0.8,
    ...                      r_min=u.Q(0.01, "kpc"), r_max=u.Q(1e4, "kpc")
    ... ).is_physical
    Array(False, dtype=bool)

    """
    if not isinstance(beta, AbstractAnisotropy):
        beta = Constant(beta)
    if not isinstance(beta, Constant | OsipkovMerritt | Cuddeford):
        msg = f"no f(Q) distribution function has {type(beta).__name__} anisotropy"
        raise TypeError(msg)
    beta_0, _ = cuddeford_parameters(beta)
    _check((beta_0 >= -0.5) & (beta_0 < 1), "invert needs -1/2 <= beta_0 < 1")

    length = potential.units["length"]
    lo, hi = ustrip_float(length, r_min), ustrip_float(length, r_max)
    _check((lo > 0) & (lo < hi), "invert needs 0 < r_min < r_max")
    lnr = jnp.linspace(jnp.log(lo), jnp.log(hi), n_grid)
    if lnr.dtype != jnp.float64:
        msg = "invert needs float64 radii, which need jax_enable_x64"
        raise ValueError(msg)
    out: SphericalDF = _invert(potential, t, density, beta, lnr, order)
    return out


@ft.partial(jax.jit, static_argnames=("order",))
def _invert(
    potential: Any, t: Any, density: Any, beta: Any, lnr: Any, order: int
) -> SphericalDF:
    inp = _prepare(potential, jnp.exp(lnr), t, beta, density)
    beta_0, inv_r_a = cuddeford_parameters(inp.beta)
    usys = potential.units
    tracer = potential if density is None else density
    k_nu = u.ustrip(usys["mass density"], u.Q(1.0, tracer.units["mass density"]))
    mu = 0.5 + beta_0

    def nu_tilde(lnr: Any) -> Any:
        r = jnp.exp(lnr)
        return k_nu * inp.nu(r) * cuddeford_factor(beta_0, inv_r_a, r)

    def dnu_dpsi(lnr: Any) -> Any:
        r = jnp.exp(lnr)
        return -derivative(nu_tilde, lnr)[1] / (r * inp.dphi_dr(r))

    def node(lnr: Any) -> tuple[Any, Any]:
        r"""Return $\ln \Psi$ and $f_Q$ at $Q = \Psi$.

        With $\mu = 1/2 + \beta_0$, $C \, \Gamma(\mu) f_Q =
        \int_0^\Psi (\Psi - \Psi')^{\mu - 1} \tilde\nu'' \, d\Psi'
        + \Psi^{\mu - 1} \tilde\nu'(0)$, where $\tilde\nu'(0)$ is
        $\tilde\nu'(\Psi)$ less the integral of $\tilde\nu''$.
        """
        nodes = abel_nodes(inp.dphi_dr, jnp.exp(lnr), order)
        d2nu = -derivative(dnu_dpsi, jnp.log(nodes.r))[1] * nodes.jac
        # Far out the two integrands cancel to third order in 1 - s, and the rules
        # for them have different weights. So there both go in the plain rule,
        # with a factor that falls as s^4 where (Psi - Psi')^(mu - 1) is singular
        # and tends to 1 to third order far out.
        far = d2nu * (1 - (1 - nodes.s**4) ** 3)
        power = nodes.psi ** (mu - 1)
        f = abel_integral(nodes, mu - 1, d2nu - far) + mu * (
            power * dnu_dpsi(lnr)
            + plain_integral(nodes, nodes.drop ** (mu - 1) * far - power * d2nu)
        )
        return jnp.log(nodes.psi), f / (abel_constant(beta_0) * gamma(mu + 1))

    (lnpsi, f), (dlnpsi, df) = derivative(node, lnr)
    # f underflows with the tracer density far out. It is 0 from where its square,
    # which the gradient of the slope divides by, would underflow.
    scale = jax.lax.stop_gradient(jnp.nanmax(jnp.abs(f)))
    f = jnp.where(jnp.abs(f) < 1e-150 * scale, 0.0, f)
    slope = jnp.where(
        f == 0, 0.0, df / scale / (jnp.where(f == 0, 1.0, f / scale) * dlnpsi)
    )
    return SphericalDF(inp.beta, jnp.exp(lnr), jnp.exp(lnpsi), f, slope, usys)


def check_potential(
    potential: gp.AbstractPotential, df: SphericalDF, t: Any, /
) -> None:
    r"""Raise an error if `df` was made for another potential.

    This compares $\Psi = \Phi(\infty) - \Phi(r)$ of `potential` at time `t`
    with the table in `df`, to a relative error of $10^{-6}$. The functions of
    `galax.df` don't make this check themselves, because they have to work under
    `jax.jit`. Call it outside `jax.jit`.

    Raises
    ------
    ValueError
        If the potentials differ, or their unit systems do.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> pot = gp.PlummerPotential(m_tot=u.Q(1e5, "Msun"), r_s=u.Q(5, "pc"),
    ...                           units="galactic")
    >>> t = u.Q(0, "Gyr")
    >>> df = gdf.eddington.invert(pot, t, r_min=u.Q(0.01, "pc"),
    ...                           r_max=u.Q(1, "kpc"))
    >>> gdf.eddington.check_potential(pot, df, t)

    >>> other = gp.PlummerPotential(m_tot=u.Q(2e5, "Msun"), r_s=u.Q(5, "pc"),
    ...                             units="galactic")
    >>> try:
    ...     gdf.eddington.check_potential(other, df, t)
    ... except ValueError as e:
    ...     print(e)
    the DF was made for another potential

    """
    _check_units(potential, df)
    t_ = ustrip_float(potential.units["time"], t)
    psi = abel_nodes(radial_gradient(potential, t_), df.r, 192).psi
    if not jnp.allclose(psi, df.psi, rtol=1e-6, atol=0):
        msg = "the DF was made for another potential"
        raise ValueError(msg)
