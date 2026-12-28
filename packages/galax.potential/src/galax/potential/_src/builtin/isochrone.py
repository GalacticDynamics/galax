"""Private module that defines `IsochronePotential` and its functions.

The public API is `galax.potential.isochrone`.
"""

__all__ = [
    # class
    "IsochronePotential",
    "IsochroneDensity",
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
from dataclasses import KW_ONLY

from typing import Annotated, final

import equinox as eqx
import jax

import quaxed.numpy as jnp
import unxt as u
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from galax.potential._src.base import default_constants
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
from galax.potential._src.utils import r2_spherical, r_spherical


@final
class IsochronePotential(LaplacianFromDensityMixin, AbstractSinglePotential):
    r"""Isochrone potential.

    The model is spherical, with a constant-density core and a finite total mass. The
    potential is harmonic near the centre and approaches the point-mass potential far
    from it, and the scale radius ``r_s`` marks the transition between the two. The
    parameter ``m_tot`` is the total mass. Hénon [Henon1959]_ introduced the model, and
    it is called isochrone because the radial period of an orbit in it depends only on
    the orbit's energy.

    The potential is

    .. math::

        \Phi(r) = -\frac{G m_{\mathrm{tot}}}{r_s + s},
        \qquad s = \sqrt{r^2 + r_s^2}

    and the density, which follows from Poisson's equation
    :math:`\nabla^2 \Phi = 4 \pi G \rho`, is

    .. math::

        \rho(r) = \frac{m_{\mathrm{tot}}\, r_s
                  \left(3 r_s s + 2 r^2 + 3 r_s^2\right)}
                  {4 \pi\, s^3 (r_s + s)^3}

    where :math:`r` is the distance from the centre, :math:`m_{\mathrm{tot}}`
    is the total mass, :math:`r_s` is the scale radius and :math:`G` is the
    gravitational constant.

    The mass enclosed within radius :math:`r` is

    .. math::

        M(<r) = \frac{m_{\mathrm{tot}}\, r^3}{s\, (r_s + s)^2}

    which tends to :math:`m_{\mathrm{tot}}` as :math:`r \to \infty`. The
    circular speed is :math:`v_c^2 = G M(<r)/r` and the escape speed is
    :math:`v_{\mathrm{esc}}^2 = -2 \Phi = 2 G m_{\mathrm{tot}} / (r_s + s)`.
    The central density is :math:`\rho(0) = 3 m_{\mathrm{tot}} / (16 \pi
    r_s^3)`, the central potential is :math:`\Phi(0) = -G m_{\mathrm{tot}} /
    (2 r_s)`, and the half-mass radius is :math:`\approx 3.06\, r_s`.

    Notes
    -----
    Near the centre :math:`\Phi \approx -G m_{\mathrm{tot}} / (2 r_s) + G
    m_{\mathrm{tot}}\, r^2 / (8 r_s^3)`, which is the potential of a harmonic
    oscillator. At large radius :math:`\Phi \to -G m_{\mathrm{tot}} / r` and
    the density falls as :math:`m_{\mathrm{tot}} r_s / (2 \pi r^4)`, the same
    :math:`r^{-4}` slope as :class:`~galax.potential.HernquistPotential`. Like
    :class:`~galax.potential.PlummerPotential` it has a constant-density core.

    References
    ----------
    .. [Henon1959] Hénon, M. (1959). L'amas isochrone: I. Annales
       d'Astrophysique, 22, 126.
       `ADS <https://ui.adsabs.harvard.edu/abs/1959AnAp...22..126H>`__.
    """

    m_tot: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="mass", doc="Total mass of the potential."
    )

    r_s: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="length",
        doc=r"""Scale radius of the potential.

    The value of :math:`r_s` defines the transition between the inner, more
    harmonic oscillator-like behavior of the potential, and the outer, :math:`1
    / r` Keplerian falloff.
    """,
    )

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )

    spatial_symmetry = SpatialSymmetry.SPHERICAL
    """`SpatialSymmetry.SPHERICAL`: the density depends only on $r$."""

    @ft.partial(jax.jit)
    def _potential(  # TODO: inputs w/ units
        self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /
    ) -> gt.BBtSz0:
        r2 = r2_spherical(xyz, self.units["length"])
        return _potential_r2(self.params(t), r2)

    @ft.partial(jax.jit)
    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        # Parse inputs
        r = r_spherical(xyz, self.units["length"])

        params = self.params(t)
        return density(params, r)  # type: ignore[no-any-return]


@final
class IsochroneDensity(AbstractSingleDensity):
    """The isochrone density, the density of the isochrone potential.

    The density has a flat core inside the scale radius `r_s` and falls as
    $r^{-4}$ well outside it, with total mass `m_tot`.

    This class centralizes the density-related quantities of this
    parameterization. It takes the parameters of `IsochronePotential`, with the
    same names, order and defaults, and computes its density with
    `galax.potential.isochrone.density`, the function the potential also uses.

    For more information, see `galax.potential.IsochronePotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> rho = gp.IsochroneDensity(m_tot=u.Q(1e11, "Msun"), r_s=u.Q(5, "kpc"),
    ...                           units="galactic")
    >>> rho.density(u.Q([2.0, 0.0, 0.0], "kpc"), u.Q(0.0, "Gyr"))
    Q(37254361.81587037, 'solMass / kpc3')

    The module function `galax.potential.isochrone.density` gives the same value
    from bare numbers in the unit system of the density, with the parameters
    from `params`:

    >>> gp.isochrone.density(rho.params(0.0), 2.0)
    Array(37254361.81587037, dtype=float64, weak_type=True)

    """

    m_tot: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="mass", doc="Total mass of the density."
    )

    r_s: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="length",
        doc=r"""Scale radius of the density.

    The value of :math:`r_s` defines the transition between the inner, more
    harmonic oscillator-like behavior of the density, and the outer, :math:`1
    / r` Keplerian falloff.
    """,
    )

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
    r"""Potential function for the isochrone potential.

    .. math::

        \Phi(r) = -\frac{G m_{\mathrm{tot}}}{r_s + \sqrt{r^2 + r_s^2}}

    where :math:`G` is the gravitational constant, :math:`m_{\mathrm{tot}}` is
    the total mass and :math:`r_s` is the scale radius.
    """
    return _potential_r2(p, r**2)


def _potential_r2(p: gt.Params, r2: gt.Sz0, /) -> gt.FloatSz0:
    """`potential` from ``r**2``: smooth, to every order, at the origin."""
    r_s = p["r_s"]
    return -p["G"] * p["m_tot"] / (r_s + jnp.sqrt(r2 + r_s**2))  # type: ignore[no-any-return]


@ft.partial(jax.jit)
def density(
    p: gt.Params, r: gt.Sz0, /
) -> Annotated[gt.FloatSz0, Powers(length=4, mass=2)]:
    r"""Density function for the isochrone potential.

    Derived from the potential via Poisson's equation.

    .. math::

        \rho(r) = \frac{m_{\mathrm{tot}}}{4 \pi\, r_s^3}
                  \frac{2 + 1 / s}{s^2 (1 + s)^2},
        \qquad s = \sqrt{1 + r^2 / r_s^2}

    where :math:`m_{\mathrm{tot}}` is the total mass and :math:`r_s` is the
    scale radius.
    """
    # In terms of r / r_s: each derivative adds powers of the denominator, and
    # powers of a length in SI units overflow, which gives a wrong result.
    # The mass comes before 1 / r_s**3, since m / r_s**3 can overflow float32.
    s = jnp.sqrt(1 + (r / p["r_s"]) ** 2)
    m = p["m_tot"] * (2 + 1 / s) / (4 * jnp.pi * (s * (1 + s)) ** 2)
    return m / p["r_s"] ** 3  # type: ignore[no-any-return]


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
