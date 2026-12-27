"""Private module that defines `JaffePotential` and its functions.

The public API is `galax.potential.jaffe`.
"""

__all__ = [
    # class
    "JaffePotential",
    "JaffeDensity",
    # functions
    "d2potential_dr2",
    "density",
    "dpotential_dr",
    "gradient",
    "hessian",
    "laplacian",
    "mass_enclosed",
    "potential",
]

import functools as ft

from typing import Annotated, final

import jax

import quaxed.numpy as jnp

import galax.potential.custom_types as gt
from galax.potential._src.base_single import (
    AbstractSinglePotential,
    LaplacianFromDensityMixin,
)
from galax.potential._src.density import AbstractSingleDensity
from galax.potential._src.kernels import (
    mass_from_dpotential,
    poisson_laplacian,
    radial_gradient,
    radial_second_derivative,
    spherical_gradient,
    spherical_hessian,
)
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.powers import Powers
from galax.potential._src.symmetry import SpatialSymmetry
from galax.potential._src.utils import r_spherical


@final
class JaffePotential(LaplacianFromDensityMixin, AbstractSinglePotential):
    r"""Jaffe potential.

    The model is spherical, with a central density cusp and a finite total
    mass. The density goes as :math:`r^{-2}` well inside the scale radius
    ``r_s`` and as :math:`r^{-4}` well outside it. The parameter ``m_tot`` is
    the total mass, and half of it lies inside ``r_s``. Jaffe [Jaffe1983]_
    introduced the model as a
    simple description of the distribution of light in spherical galaxies whose
    projected profile is close to the de Vaucouleurs :math:`R^{1/4}` law.

    The density is

    .. math::

        \rho(r) = \frac{m_{\mathrm{tot}}\, r_s}{4 \pi\, r^2 (r + r_s)^2}

    and the potential is

    .. math::

        \Phi(r) = -\frac{G m_{\mathrm{tot}}}{r_s}
                  \ln\left(1 + \frac{r_s}{r}\right)

    where :math:`r` is the distance from the centre, :math:`m_{\mathrm{tot}}`
    is the total mass, :math:`r_s` is the scale radius and :math:`G` is the
    gravitational constant. The potential satisfies Poisson's equation
    :math:`\nabla^2 \Phi = 4 \pi G \rho`.

    The mass enclosed within radius :math:`r` is

    .. math::

        M(<r) = m_{\mathrm{tot}} \frac{r}{r + r_s}

    which tends to :math:`m_{\mathrm{tot}}` as :math:`r \to \infty` and equals
    :math:`m_{\mathrm{tot}} / 2` at the half-mass radius :math:`r = r_s`. The
    circular speed is :math:`v_c^2 = G M(<r)/r = G m_{\mathrm{tot}} / (r +
    r_s)`, and the escape speed is :math:`v_{\mathrm{esc}}^2 = -2 \Phi`.

    Notes
    -----
    The density and the potential both diverge at the origin, the potential
    logarithmically, so ``r`` must be positive. The enclosed mass and the
    circular speed stay finite. At large radius the potential approaches the
    point-mass potential :math:`-G m_{\mathrm{tot}} / r`. The inner slope of
    the density is steeper than the :math:`r^{-1}` of
    :class:`~galax.potential.HernquistPotential`, and the outer slope is the
    same.

    References
    ----------
    .. [Jaffe1983] Jaffe, W. (1983). A simple model for the distribution of
       light in spherical galaxies. Monthly Notices of the Royal Astronomical
       Society, 202, 995-999.
       `ADS <https://ui.adsabs.harvard.edu/abs/1983MNRAS.202..995J>`__;
       `doi:10.1093/mnras/202.4.995 <https://doi.org/10.1093/mnras/202.4.995>`__.
    """

    m_tot: AbstractParameter = ParameterField(dimensions="mass", doc="Total mass.")  # type: ignore[assignment]
    r_s: AbstractParameter = ParameterField(dimensions="length", doc="Scale length.")  # type: ignore[assignment]

    spatial_symmetry = SpatialSymmetry.SPHERICAL
    """`SpatialSymmetry.SPHERICAL`: the density depends only on $r$."""

    @ft.partial(jax.jit)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        # Parse inputs
        r = r_spherical(xyz, self.units["length"])

        params = self.params(t)
        return potential(params, r)  # type: ignore[no-any-return]

    @ft.partial(jax.jit)
    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        # Parse inputs
        r = r_spherical(xyz, self.units["length"])

        params = self.params(t)
        return density(params, r)  # type: ignore[no-any-return]


@final
class JaffeDensity(AbstractSingleDensity):
    """The Jaffe density, with a steep central cusp and a finite total mass.

    The density goes as $r^{-2}$ well inside the scale radius `r_s` and as
    $r^{-4}$ well outside it.

    This class centralizes the density-related quantities of this
    parameterization. It takes the parameters of `JaffePotential`, with the same
    names, order and defaults, and computes its density with
    `galax.potential.jaffe.density`, the function the potential also uses.

    For more information, see `galax.potential.JaffePotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> rho = gp.JaffeDensity(m_tot=u.Q(1e11, "Msun"), r_s=u.Q(10, "kpc"),
    ...                       units="galactic")
    >>> rho.density(u.Q([2.0, 0.0, 0.0], "kpc"), u.Q(0.0, "Gyr"))
    Q(1.38155333e+08, 'solMass / kpc3')

    The module function `galax.potential.jaffe.density` gives the same value
    from bare numbers in the unit system of the density, with the parameters
    from `params`:

    >>> gp.jaffe.density(rho.params(0.0), 2.0)
    Array(1.38155333e+08, dtype=float64, weak_type=True)

    """

    m_tot: AbstractParameter = ParameterField(dimensions="mass", doc="Total mass.")  # type: ignore[assignment]

    r_s: AbstractParameter = ParameterField(dimensions="length", doc="Scale length.")  # type: ignore[assignment]

    spatial_symmetry = SpatialSymmetry.SPHERICAL
    """`SpatialSymmetry.SPHERICAL`: the density depends only on $r$."""

    @ft.partial(jax.jit)
    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        r = r_spherical(xyz, self.units["length"])
        return density(self.params(t), r)  # type: ignore[no-any-return]


# ===================================================================


@ft.partial(jax.jit)
def potential(
    p: gt.Params, r: gt.Sz0, /
) -> Annotated[gt.FloatSz0, Powers(length=2, mass=2)]:
    r"""Potential function for the Jaffe potential.

    .. math::

        \Phi(r) = -\frac{G m_{\mathrm{tot}}}{r_s}
                  \ln\left(1 + \frac{r_s}{r}\right)

    where :math:`G` is the gravitational constant, :math:`m_{\mathrm{tot}}` is
    the total mass and :math:`r_s` is the scale radius.
    """
    _result = -p["G"] * p["m_tot"] / p["r_s"] * jnp.log(1 + p["r_s"] / r)
    return _result  # type: ignore[no-any-return]


@ft.partial(jax.jit)
def density(
    p: gt.Params, r: gt.Sz0, /
) -> Annotated[gt.FloatSz0, Powers(length=4, mass=2)]:
    r"""Density function for the Jaffe potential.

    .. math::

        \rho(r) = \frac{m_{\mathrm{tot}}\, r_s}{4 \pi\, r^2 (r + r_s)^2}

    where :math:`m_{\mathrm{tot}}` is the total mass and :math:`r_s` is the
    scale radius.
    """
    # In terms of r / r_s: each derivative adds powers of the denominator, and
    # powers of a length in SI units overflow, which gives a wrong result.
    s = r / p["r_s"]
    rho0 = p["m_tot"] / (4 * jnp.pi * p["r_s"] ** 3)
    return rho0 / (s * (1 + s)) ** 2  # type: ignore[no-any-return]


# Derived quantities, built from the kernels above.
dpotential_dr = radial_gradient(potential, powers=Powers(length=3, mass=2))
d2potential_dr2 = radial_second_derivative(
    dpotential_dr, powers=Powers(length=4, mass=2)
)
mass_enclosed = mass_from_dpotential(dpotential_dr, powers=Powers(length=3, mass=2))
laplacian = poisson_laplacian(density)
gradient = spherical_gradient(dpotential_dr, powers=Powers(length=3, mass=2))
hessian = spherical_hessian(
    dpotential_dr, d2potential_dr2, laplacian, powers=Powers(length=4, mass=2)
)
