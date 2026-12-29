"""The problem of finding a distribution function, and its Eddington inversion."""

__all__ = ["CuddefordProblem", "Eddington", "check_potential", "solve"]

import functools as ft
from dataclasses import KW_ONLY

from typing import Any

import equinox as eqx
import jax
from jax.scipy.special import gamma
from plum import dispatch  # the shared one, so that `solve` is `gp.solve`

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from .abel import abel_integral, abel_nodes, derivative, plain_integral
from .anisotropy import _check
from .df import (
    SphericalDF,
    _check_units,
    abel_constant,
    cuddeford_factor,
    cuddeford_parameters,
)
from .spherical_jeans import _prepare, radial_gradient
from .tracer import SphericalTracer
from galax.potential.utils import ustrip_float


class CuddefordProblem(eqx.Module):
    r"""The problem of finding a distribution function of the Cuddeford (1991) form.

    `galax.df.solve` solves it. The unknown is the function $f_Q$ in

    $$
    f(E, L) = L^{-2\beta_0} f_Q(Q) , \qquad
    Q = -E - \frac{L^2}{2 r_a^2} ,
    $$

    with $f = 0$ at $Q \leq 0$. $E$ and $L$ are the energy and angular momentum
    per unit mass, and $E$ is zero for a star at rest at infinity. The equation
    is that $f$ has the density of the tracer in the potential $\Phi$,

    $$
    \int f(E, L) \, d^3v = \nu(r) .
    $$

    $\Phi$, $\nu$, $\beta_0$ and $r_a$ are given. The last two are the tracer's
    anisotropy, which is `Cuddeford(beta_0, r_a)` from `galax.df.anisotropy`, or
    one of its special cases: `OsipkovMerritt` has $\beta_0 = 0$, and `Constant`
    has $r_a \to \infty$. `Constant(0)` is the isotropic $f(E)$.

    The form is part of the problem, because a density and $\beta(r)$ don't
    determine $f(E, L)$, even for $\beta = 0$.

    In this form there is at most one solution, but it can be negative. Then no
    distribution function of this form has that density, and `is_physical` on
    the result is false if $f_Q$ is negative at one of the radii of its table.
    For example, in a potential that is finite at the centre a density cusp
    $\nu \propto r^{-\gamma}$ needs $\gamma \geq 2\beta_0$ (An & Evans 2006).

    The problem also needs:

    - Spherical symmetry. $d\Phi/dr$ is evaluated along the positive $x$ axis,
      as $\nu$ is.
    - A finite $\Phi(\infty)$. A potential such as `LogarithmicPotential` has no
      such $f$, and the result for one has no meaning even if it is finite.
    - A tracer that falls off fast enough far out. If $\nu \propto r^{-n}$
      outside all the mass, a positive $f_Q$ needs $n > 5/2 - \beta_0$ for a
      finite $r_a$ and $n > 1/2 + \beta_0$ for a constant anisotropy.
    - $\beta_0 < 1$. Otherwise the integral over velocity diverges at $L = 0$.

    Raises
    ------
    TypeError
        If `potential` is not a potential, `tracer` is not a `SphericalTracer`, or
        the anisotropy is another model, such as `BaesVanHese`.
    ValueError
        If $\beta_0 \geq 1$. Under `jax.jit` and `jax.vmap` the value is not
        known, so this is not checked.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    The isotropic distribution function of the stars in a halo:

    >>> pot = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20, "kpc"),
    ...                       units="galactic")
    >>> density = gp.HernquistDensity(m_tot=u.Q(5e10, "Msun"), r_s=u.Q(3, "kpc"),
    ...                               units="galactic")
    >>> t = u.Q(0, "Gyr")
    >>> problem = gdf.CuddefordProblem(pot, gdf.SphericalTracer(density), t)
    >>> method = gdf.Eddington(r_min=u.Q(0.01, "kpc"), r_max=u.Q(1e4, "kpc"))
    >>> gdf.solve(problem, method).is_physical
    Array(True, dtype=bool)

    The same stars can't have strongly radial orbits at the centre, because
    their cusp $\nu \propto r^{-1}$ is too shallow:

    >>> radial = gdf.SphericalTracer(density, beta=0.8)
    >>> gdf.solve(gdf.CuddefordProblem(pot, radial, t), method).is_physical
    Array(False, dtype=bool)

    """

    potential: gp.AbstractPotential
    r"""The potential $\Phi$ that the tracer moves in."""

    tracer: SphericalTracer
    r"""The tracer: its density $\nu$ and its anisotropy."""

    t: Any
    """The time, a scalar Quantity or a number in the units of `potential`."""

    def __check_init__(self) -> None:
        for name, cls, kind in (
            ("potential", gp.AbstractPotential, "a potential"),
            ("tracer", SphericalTracer, "a SphericalTracer"),
        ):
            got = getattr(self, name)
            if not isinstance(got, cls):
                msg = f"{name} must be {kind}, got {type(got).__name__}"
                raise TypeError(msg)
        beta_0, _ = cuddeford_parameters(self.tracer.beta)
        _check(beta_0 < 1, "CuddefordProblem needs a central anisotropy beta_0 < 1")


class Eddington(eqx.Module):
    r"""Eddington inversion, a method for `galax.df.solve`.

    It solves a `galax.df.CuddefordProblem`, whose reference defines the symbols.
    With $\Psi(r) = \Phi(\infty) - \Phi(r)$, $\mu = \beta_0 + 1/2$ and
    $\tilde\nu = \nu \, r^{2\beta_0} (1 + r^2/r_a^2)^{1 - \beta_0}$,

    $$
    f_Q(Q) = \frac{2^{\beta_0}}{(2\pi)^{3/2} \, \Gamma(1 - \beta_0) \,
        \Gamma(\mu)} \left[
        \int_0^Q \frac{d^2\tilde\nu}{d\Psi^2} (Q - \Psi)^{\mu - 1} \, d\Psi
        + Q^{\mu - 1} \left. \frac{d\tilde\nu}{d\Psi} \right|_{\Psi = 0}
    \right] .
    $$

    Eddington (1916) found it for isotropic orbits, and Cuddeford (1991) extended
    it to this form. At $\beta_0 = -1/2$ the result is the limit of this. A lower
    $\beta_0$ needs a third derivative of $\tilde\nu$, which this method does not
    have, so `galax.df.solve` raises an error for one. The method needs float64.
    In float32 $\nu$ and its derivatives leave the range at the outer nodes.

    $\nu$ must have two continuous derivatives, and $\tilde\nu$ must vanish far
    out: $\nu$ must fall faster than $r^{-2}$ for a finite $r_a$, and than
    $r^{-2\beta_0}$ for a constant anisotropy. For $\beta_0 > 1/2$ this can be
    more than the problem itself needs. The default `order` is not accurate close
    to this limit or to the ones in `CuddefordProblem`.

    The integral is done along the radius, with a Gauss-Legendre rule of fixed
    `order` and derivatives from automatic differentiation. The result is
    differentiable with respect to the parameters of the potential, the density
    and the anisotropy. Write a density of your own in terms of $r / r_s$, as the
    spherical density classes in `galax.potential` are. In high powers of a
    length its derivatives can overflow, in SI units above all, and the result is
    then NaN, or wrong with no sign of it.

    A quadrature that fails can make $f_Q$ negative or NaN, so if `is_physical`
    is false, check that a higher `order` agrees. `is_physical` covers only the
    radii of the table, so use a small `r_min` for it.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"),
    ...                             units="galactic")
    >>> problem = gdf.CuddefordProblem(pot, gdf.SphericalTracer(), u.Q(0, "Gyr"))
    >>> method = gdf.Eddington(r_min=u.Q(0.01, "kpc"), r_max=u.Q(1e4, "kpc"))
    >>> df = gdf.solve(problem, method)
    >>> df.r.shape
    (256,)

    """

    _: KW_ONLY

    r_min: Any
    r"""The first radius of the table, $r > 0$.

    A Quantity or a number in the units of the potential, as is `r_max`. Inside
    it the results are wrong, so use a radius below those you need.
    """

    r_max: Any
    r"""The last radius of the table. The tracer is not truncated there.

    The stars at a radius come from orbits that reach much further out, so use at
    least 100 times the radii you need, and also at least 100 times the scale
    radii of the potential, the tracer and the anisotropy. A tracer that falls as
    $r^{-3}$ with a finite $r_a$, such as an NFW halo, needs much more.

    With a tracer that falls steeply, such as a `PlummerDensity`, a reverse-mode
    gradient can be NaN when `r_max` or `order` is large. A smaller one avoids
    this, and `jax.jvp` still works there.
    """

    n_grid: int = eqx.field(default=256, static=True)
    r"""The number of nodes, spaced evenly in $\ln r$.

    Between nodes the error falls as `n_grid`$^{-4}$.
    """

    order: int = eqx.field(default=192, static=True)
    r"""The order of the Gauss-Legendre rule.

    At the default, 192, the tests hold $f$ at the nodes of isotropic Hernquist
    and Plummer models to a relative error below $10^{-10}$ for radii from
    $10^{-3}$ to $10^3$ scale radii. Over the same range, Hernquist, Jaffe, NFW
    and Plummer models with $\beta_0$ from $-0.5$ to 0.3 and $r_a$ equal to the
    scale radius are within $10^{-5}$ of the result at order 400. The error is
    largest at small radii for $\beta_0 < 0$. For an `r_min` below $10^{-3}$ scale
    radii raise `order`: at the default $f$ can be far off, negative or NaN there.
    """


@dispatch
def solve(problem: CuddefordProblem, method: Eddington, /) -> SphericalDF:
    r"""Return the distribution function that solves a `CuddefordProblem`.

    `galax.df.solve` is `galax.potential.solve`, which also takes a
    `galax.df.CuddefordProblem`.

    Parameters
    ----------
    problem
        The potential, the tracer and the time.
    method
        How to solve it: `galax.df.Eddington`.

    Returns
    -------
    df
        The distribution function, for use with the functions of `galax.df` and
        the potential of `problem`. Check its `is_physical`.

    Raises
    ------
    ValueError
        If a parameter is out of the range of the method, or the radii are not
        float64, which needs `jax_enable_x64`. Under `jax.jit` and `jax.vmap` the
        parameters have no known values, so they are not checked.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.df as gdf
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"),
    ...                             units="galactic")
    >>> stars = gdf.SphericalTracer(beta=0.3)
    >>> problem = gdf.CuddefordProblem(pot, stars, u.Q(0, "Gyr"))
    >>> method = gdf.Eddington(r_min=u.Q(0.01, "kpc"), r_max=u.Q(1e4, "kpc"))
    >>> df = gdf.solve(problem, method)
    >>> df.is_physical
    Array(True, dtype=bool)

    """
    beta_0, _ = cuddeford_parameters(problem.tracer.beta)
    # The problem has not checked its beta_0 if it was made by a transformation
    _check((beta_0 >= -0.5) & (beta_0 < 1), "Eddington needs -1/2 <= beta_0 < 1")

    length = problem.potential.units["length"]
    lo, hi = ustrip_float(length, method.r_min), ustrip_float(length, method.r_max)
    _check((lo > 0) & (lo < hi), "Eddington needs 0 < r_min < r_max")
    lnr = jnp.linspace(jnp.log(lo), jnp.log(hi), method.n_grid)
    if lnr.dtype != jnp.float64:
        msg = "Eddington needs float64 radii, which need jax_enable_x64"
        raise ValueError(msg)
    out: SphericalDF = _invert(problem, lnr, method.order)
    return out


@ft.partial(jax.jit, static_argnames=("order",))
def _invert(problem: CuddefordProblem, lnr: Any, order: int) -> SphericalDF:
    potential, stars = problem.potential, problem.tracer
    inp = _prepare(potential, stars, jnp.exp(lnr), problem.t)
    beta_0, inv_r_a = cuddeford_parameters(inp.beta)
    usys = potential.units
    nu_model = potential if stars.density is None else stars.density
    k_nu = u.ustrip(usys["mass density"], u.Q(1.0, nu_model.units["mass density"]))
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
    >>> method = gdf.Eddington(r_min=u.Q(0.01, "pc"), r_max=u.Q(1, "kpc"))
    >>> problem = gdf.CuddefordProblem(pot, gdf.SphericalTracer(), t)
    >>> df = gdf.solve(problem, method)
    >>> gdf.check_potential(pot, df, t)

    >>> other = gp.PlummerPotential(m_tot=u.Q(2e5, "Msun"), r_s=u.Q(5, "pc"),
    ...                             units="galactic")
    >>> try:
    ...     gdf.check_potential(other, df, t)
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
