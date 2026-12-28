"""Private module that defines `GaussianPotential` and its functions.

The public API is `galax.potential.gaussian`.
"""

__all__ = [
    # class
    "GaussianPotential",
    "GaussianDensity",
    # functions
    "d2potential_dr2",
    "density",
    "dpotential_dr",
    "gradient",
    "hessian",
    "laplacian",
    "m_of_rho0",
    "mass_enclosed",
    "potential",
    "psi",
    "rho0_of_m",
]

import functools as ft
import math
from dataclasses import KW_ONLY

from typing import Annotated, Final, final

import equinox as eqx
import jax

import quaxed.numpy as jnp
import quaxed.scipy.special as jsp
import unxt as u
from unxt.quantity import AllowValue
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from galax.potential._src.base import default_constants
from galax.potential._src.base_single import (
    AbstractSinglePotential,
    LaplacianFromDensityMixin,
)
from galax.potential._src.density import AbstractSingleDensity
from galax.potential._src.kernels import (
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
from galax.potential._src.utils import (
    horner,
    r_spherical,
    radial_derivatives,
    scaled_r2,
)


@final
class GaussianPotential(LaplacianFromDensityMixin, AbstractSinglePotential):
    r"""Gaussian potential.

    A spherical mass distribution whose density is a Gaussian in radius. The
    density is finite at the centre (a core with zero slope), falls faster than
    any power law, and integrates to a finite total mass, so the potential is
    finite everywhere and tends to the Kepler potential at large radii. The
    parameters are the total mass ``m_tot`` and the scale radius ``r_s``, which
    is the standard deviation of the Gaussian along each Cartesian axis. The
    potential and the enclosed mass have closed forms.

    The density is

    .. math::

        \rho(r) = \rho_0 \exp\left(-\frac{r^2}{2 r_s^2}\right),
        \qquad
        \rho_0 = \frac{m_{\mathrm{tot}}}{(2 \pi)^{3/2} r_s^3},

    where :math:`\rho_0` is the central density. With :math:`x = r / r_s`,
    the mass enclosed within :math:`r` is

    .. math::

        M(<r) = m_{\mathrm{tot}} \left[
            \mathrm{erf}\left(\frac{x}{\sqrt{2}}\right)
            - \sqrt{\frac{2}{\pi}}\, x\, e^{-x^2 / 2} \right]
            = m_{\mathrm{tot}}\, P\left(\tfrac{3}{2}, \tfrac{x^2}{2}\right),

    where :math:`P` is the regularized lower incomplete gamma function. The
    potential, which follows from Poisson's equation with
    :math:`\Phi(r) \to 0` as :math:`r \to \infty`, is

    .. math::

        \Phi(r) = -\frac{G m_{\mathrm{tot}}}{r}
                  \mathrm{erf}\left(\frac{r}{\sqrt{2}\, r_s}\right),

    where :math:`G` is the gravitational constant. The central potential is
    finite, :math:`\Phi(0) = -\sqrt{2 / \pi}\, G m_{\mathrm{tot}} / r_s`, and
    for :math:`r \gg r_s` the potential approaches
    :math:`-G m_{\mathrm{tot}} / r`. The circular speed is
    :math:`v_c^2 = G M(<r) / r`, which peaks at :math:`r \approx 2.137\, r_s`.
    Half of the mass lies within :math:`r \approx 1.538\, r_s`, the root of
    :math:`P(3/2, x^2/2) = 1/2`.

    Notes
    -----
    There is no cusp and no truncation: the density never reaches zero but is
    below :math:`10^{-6} \rho_0` beyond :math:`r \approx 5.3\, r_s`. The density
    is the three-dimensional normal distribution with covariance
    :math:`r_s^2` times the identity. The potential at exactly :math:`r = 0` is
    evaluated from its limit. The model is not attributed to a particular
    paper, so there is no reference list. The closed forms above follow from
    integrating the Gaussian density.

    """

    m_tot: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="mass", doc="Total mass of the potential."
    )

    r_s: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="length", doc="Scale radius of the potential."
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
        r"""Potential energy.

        .. math::

            \Phi(r) = -\frac{G m_\mathrm{tot}}{r} \mathrm{erf}\left(\frac{r}{\sqrt{2}
            r_s}\right)
        """
        xyz = u.ustrip(AllowValue, self.units["length"], xyz)
        return _potential_xyz(self.params(t), xyz)

    @ft.partial(jax.jit)
    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BtFloatSz0:
        r"""Density.

        .. math::

            \rho_0 = \frac{m_\mathrm{tot}}{(2 \pi)^{3/2} r_s^3}
            \rho(r) = \rho_0 \exp\left(-\frac{r^2}{2 r_s^2}\right)

        """
        # Parse inputs
        r = r_spherical(xyz, self.units["length"])

        params = self.params(t)
        return density(params, r)  # type: ignore[no-any-return]

    @ft.partial(jax.jit)
    def _mass_enclosed(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BtFloatSz0:
        r"""Enclosed mass.

        .. math::

            M(<r) = m_\mathrm{tot} \left[ \mathrm{erf}\left(\frac{x}{\sqrt{2}}\right) -
            \sqrt{\frac{2}{\pi}} x \exp\left(-\frac{x^2}{2}\right) \right]

        Examples
        --------
        >>> import unxt as u
        >>> import galax.potential as gp

        >>> pot = gp.GaussianPotential(m_tot=1e11, r_s=15, units="galactic")

        >>> q = u.Q([10, 0, 0], "kpc")
        >>> t = u.Q(0, "Gyr")
        >>> pot._mass_enclosed(q, t)
        Array(6.90842509e+09, dtype=float64)

        """
        # Parse inputs
        r = r_spherical(xyz, self.units["length"])

        params = self.params(t)
        return mass_enclosed(params, r)  # type: ignore[no-any-return]


@final
class GaussianDensity(AbstractSingleDensity):
    r"""The Gaussian density, which falls as a Gaussian in radius.

    The density is $\rho_0 \exp(-r^2 / 2 r_s^2)$, with the central density
    $\rho_0$ set by the total mass `m_tot`.

    This class centralizes the density-related quantities of this
    parameterization. It takes the parameters of `GaussianPotential`, with the
    same names, order and defaults, and computes its density with
    `galax.potential.gaussian.density`, the function the potential also uses.

    For more information, see `galax.potential.GaussianPotential`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> rho = gp.GaussianDensity(m_tot=u.Q(1e11, "Msun"), r_s=u.Q(10, "kpc"),
    ...                          units="galactic")
    >>> rho.density(u.Q([2.0, 0.0, 0.0], "kpc"), u.Q(0.0, "Gyr"))
    Q(6223637.77061651, 'solMass / kpc3')

    The module function `galax.potential.gaussian.density` gives the same value
    from bare numbers in the unit system of the density, with the parameters
    from `params`:

    >>> gp.gaussian.density(rho.params(0.0), 2.0)
    Array(6223637.77061651, dtype=float64, weak_type=True)

    """

    m_tot: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="mass", doc="Total mass of the density."
    )

    r_s: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="length", doc="Scale radius of the density."
    )

    spatial_symmetry = SpatialSymmetry.SPHERICAL
    """`SpatialSymmetry.SPHERICAL`: the density depends only on $r$."""

    @ft.partial(jax.jit)
    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        r = r_spherical(xyz, self.units["length"])
        return density(self.params(t), r)  # type: ignore[no-any-return]


# =============================================================


# -----------------------------------------------


@ft.partial(jax.jit)
def rho0_of_m(p: gt.Params, /) -> gt.Sz0:
    r"""Central density for the Gaussian model.

    The Gaussian profile is parametrized by a total mass
    :math:`m_{\mathrm{tot}}` and a scale radius :math:`r_s`. The central
    density is given by

    .. math::

        \rho_0 = \frac{m_{\mathrm{tot}}}{(2 \pi)^{3/2} r_s^3}.

    Examples
    --------
    >>> import jax.numpy as jnp

    A quick sanity check:

    >>> rho0_of_m({"m_tot": 1.0, "r_s": 1.0}) - 1 / (2 * jnp.pi) ** 1.5
    Array(0., dtype=float64, weak_type=True)

    """
    return p["m_tot"] / ((2 * jnp.pi) ** 1.5 * p["r_s"] ** 3)  # type: ignore[no-any-return]


@ft.partial(jax.jit)
def psi(p: gt.Params, w: gt.BBtSz0, /) -> gt.BtFloatSz0:
    r"""Integrate the density over the squared radius, from ``w`` outwards.

    $$
    \Psi(w) = \int_w^\infty \rho(\sqrt{w'})\, dw'
        = 2 \rho_0 r_s^2 \exp\left(-\frac{w}{2 r_s^2}\right),
    $$

    with $\rho_0$ from `galax.potential.gaussian.rho0_of_m`. It is the $\Psi$
    of `galax.potential.solvers.ellipsoidal_quadrature`, and it is elementwise
    in ``w``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import galax.potential as gp

    >>> gp.gaussian.psi({"m_tot": (2 * jnp.pi) ** 1.5, "r_s": 1.0}, 0.0)
    Array(2., dtype=float64, weak_type=True)

    """
    return 2 * rho0_of_m(p) * p["r_s"] ** 2 * jnp.exp(-(w / p["r_s"] ** 2) / 2)  # type: ignore[no-any-return]


@ft.partial(jax.jit)
def m_of_rho0(p: gt.Params, /) -> gt.Sz0:
    r"""Total mass for the Gaussian model.

    The Gaussian profile is parametrized by a central density :math:`\rho_0`
    (the parameter ``rho0`` of this function) and a scale radius :math:`r_s`.
    The total mass is given by

    .. math::

        m_{\mathrm{tot}} = (2 \pi)^{3/2} \rho_0 r_s^3.

    Examples
    --------
    >>> import jax.numpy as jnp

    A quick sanity check:
    >>> m_of_rho0({"rho0": 1.0, "r_s": 1.0}) - (2 * jnp.pi) ** 1.5
    Array(0., dtype=float64, weak_type=True)

    """
    return (2 * jnp.pi) ** 1.5 * p["rho0"] * p["r_s"] ** 3  # type: ignore[no-any-return]


# -----------------------------------------------


@ft.partial(jax.jit)
def density(
    p: gt.Params, r: gt.BBtSz0, /
) -> Annotated[gt.BtFloatSz0, Powers(length=4, mass=2)]:
    r"""Density profile for the Gaussian model.

    .. math::

        \rho(r) = \rho_0 \exp\left(-\frac{r^2}{2 r_s^2}\right)

    where :math:`\rho_0` is the central density and :math:`r_s` is the scale
    radius. The class is parametrized by the total mass :math:`m_{\mathrm{tot}}`
    instead of :math:`\rho_0`, which is given by
    :func:`~galax.potential.gaussian.rho0_of_m`:

    .. math::

        \rho_0 = \frac{m_{\mathrm{tot}}}{(2 \pi)^{3/2} r_s^3}.

    """
    x = r / p["r_s"]
    rho0: gt.Sz0 = rho0_of_m(p)
    return rho0 * jnp.exp(-(x**2) / 2)  # type: ignore[no-any-return]


def _x_exp(x: gt.BBtSz0, /) -> gt.BBtSz0:
    r"""$x e^{-x^2/2}$, shared by `mass_enclosed` and `dmass_dr`.

    Further factors of $x$ multiply this, so they give 0 rather than
    $\infty \cdot 0$ where both a power of $x$ overflows and the exponential
    underflows.
    """
    return x * jnp.exp(-(x**2) / 2)  # type: ignore[no-any-return]


@ft.partial(jax.jit)
def mass_enclosed(
    p: gt.Params, r: gt.BBtSz0, /
) -> Annotated[gt.BtFloatSz0, Powers(mass=2)]:
    r"""Enclosed mass for the Gaussian model.

    .. math::

        M(<r) = m_{\mathrm{tot}} \left[
            \mathrm{erf}\left(\frac{x}{\sqrt{2}}\right)
            - \sqrt{\frac{2}{\pi}}\, x\, e^{-x^2 / 2} \right]

    where :math:`x = r / r_s` is the dimensionless radius and
    :math:`m_{\mathrm{tot}}` is the total mass. The bracket is the regularized
    incomplete gamma function :math:`P(3/2, z)` with :math:`z = x^2/2`; its two
    terms cancel to :math:`\sim x^3` as :math:`x \to 0`, so up to :math:`x = 1`
    it is summed as the series of positive terms

    .. math::

        P(3/2, z) = \frac{x^3 e^{-z}}{\sqrt{2\pi}}
            \sum_{k \geq 0} \frac{z^k}{(3/2)(5/2) \cdots (k + 3/2)},

    whose 15 terms reach :math:`10^{-17}` there. Beyond, the direct difference
    cancels by at most a factor 3.5.

    """
    x = r / p["r_s"]
    z = x**2 / 2
    xe = _x_exp(x)
    small = x <= 1
    c = jnp.asarray(_GAMMA_SERIES, dtype=z.dtype)
    series = jnp.polyval(c, jnp.where(small, z, 0.5), unroll=len(_GAMMA_SERIES))
    core = xe * x * x * series / math.sqrt(2 * math.pi)
    direct = jsp.erf(x / math.sqrt(2)) - math.sqrt(2 / math.pi) * xe
    return p["m_tot"] * jnp.where(small, core, direct)  # type: ignore[no-any-return]


_GAMMA_SERIES: Final = tuple(
    1 / math.prod(j + 1.5 for j in range(k + 1)) for k in range(14, -1, -1)
)
r"""$1 / ((3/2)(5/2) \cdots (k + 3/2))$ for $k \leq 14$, highest degree first."""


@ft.partial(jax.jit)
def dmass_dr(p: gt.Params, r: gt.BBtSz0, /) -> gt.BtFloatSz0:
    r""":math:`dM/dr = 4\pi r^2 \rho`, for `radial_derivatives`."""
    x = r / p["r_s"]
    dbracket = math.sqrt(2 / math.pi) * _x_exp(x) * x
    return p["m_tot"] / p["r_s"] * dbracket


@ft.partial(jax.jit)
@radial_derivatives(mass_enclosed, dmass_dr)
def potential(
    p: gt.Params, r: gt.BBtSz0, /
) -> Annotated[gt.BtFloatSz0, Powers(mass=2)]:
    r"""Potential for the Gaussian model.

    .. math::

        \Phi(r) = -\frac{G m_{\mathrm{tot}}}{r}
                  \mathrm{erf}\left(\frac{r}{\sqrt{2}\, r_s}\right)

    where :math:`G` is the gravitational constant, :math:`m_{\mathrm{tot}}` is
    the total mass and :math:`r_s` is the scale radius. At :math:`r = 0` this is
    the :math:`0/0` limit
    :math:`\Phi(0) = -G m_{\mathrm{tot}} \sqrt{2/\pi} / r_s`, which is
    substituted explicitly since the profile is finite (unlike the Kepler
    potential) at the centre.

    """
    r_s = p["r_s"]
    # erf(x)/x -> sqrt(2/pi)/r_s as r -> 0; guard the division so autodiff
    # doesn't see a 0/0 either.
    safe_r = jnp.where(r == 0, 1.0, r)
    x = safe_r / r_s
    phi0 = -p["G"] * p["m_tot"] / safe_r
    phi = phi0 * jsp.erf(x / jnp.sqrt(2.0))
    phi_origin = -p["G"] * p["m_tot"] * jnp.sqrt(2.0 / jnp.pi) / r_s
    return jnp.where(r == 0, phi_origin, phi)  # type: ignore[no-any-return]


_ERF_SERIES: Final = tuple(
    1 / math.prod(j + 1.5 for j in range(k)) for k in range(20, -1, -1)
)
r"""$1 / ((3/2)(5/2) \cdots (k + 1/2))$ for $k \leq 20$, highest degree first."""


def _potential_xyz(p: gt.Params, xyz: gt.Sz3, /) -> gt.FloatSz0:
    r"""`potential` at a position: smooth, to every order, at the origin.

    With :math:`z = r^2 / (2 r_s^2)`, up to :math:`r = r_s` it is the series
    of positive terms

    .. math::

        \Phi = -\sqrt{\frac{2}{\pi}} \frac{G m_{\mathrm{tot}}}{r_s}\, e^{-z}
            \sum_{k \geq 0} \frac{z^k}{(3/2)(5/2) \cdots (k + 1/2)},

    with 21 terms, which keep the 8th derivative within 1e-15 relative at the
    switch. Beyond, `potential`.
    """
    r_s = p["r_s"]
    z = scaled_r2(xyz, r_s) / 2
    small = z <= 0.5
    zc = jnp.where(small, z, 0.5)
    phi0 = -p["G"] * p["m_tot"] * math.sqrt(2 / math.pi) / r_s
    series = phi0 * jnp.exp(-zc) * horner(_ERF_SERIES, zc)
    # Where `small` this branch is discarded: any positive value keeps it finite.
    r = jnp.sqrt(jnp.where(small, 1.0, jnp.sum(jnp.square(xyz), axis=-1)))
    return jnp.where(small, series, potential(p, r))  # type: ignore[no-any-return]


# Derived quantities, built from the kernels above.
dpotential_dr = radial_gradient(potential, powers=Powers(length=2, mass=2))
d2potential_dr2 = radial_second_derivative(
    dpotential_dr, powers=Powers(length=3, mass=2)
)
laplacian = poisson_laplacian(density)
gradient = spherical_gradient(dpotential_dr, powers=Powers(length=2, mass=2))
hessian = spherical_hessian(
    dpotential_dr, d2potential_dr2, laplacian, powers=Powers(length=3, mass=2)
)
