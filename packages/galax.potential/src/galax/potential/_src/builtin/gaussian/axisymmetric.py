"""Private module that defines `AxisymmetricGaussianPotential` and its functions.

The public API is `galax.potential.axisymmetricgaussian`.
"""

__all__ = [
    # class
    "AxisymmetricGaussianPotential",
    # functions
    "density",
    "gradient",
    "hessian",
    "laplacian",
    "potential",
    "rho0_of_m",
]

import functools as ft
from dataclasses import KW_ONLY

from typing import Annotated, Any, final

import equinox as eqx
import jax

import unxt as u
from unxt.quantity import AllowValue
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from galax.potential._src.base import default_constants
from galax.potential._src.base_single import (
    AbstractSinglePotential,
    LaplacianFromDensityMixin,
)
from galax.potential._src.builtin.gaussian.base import GaussianDensity
from galax.potential._src.builtin.gaussian.triaxial import (
    density as _triaxial_density,
    mass_over_ratios,
    potential as _triaxial_potential,
    rho0_of_m as _triaxial_rho0_of_m,
)
from galax.potential._src.kernels import (
    cartesian_gradient,
    cartesian_hessian,
    poisson_laplacian,
)
from galax.potential._src.ops.stretch import ZStretch
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.powers import Powers
from galax.potential._src.solvers.base import AbstractSolvedPotential
from galax.potential._src.solvers.ellipsoidal import EllipsoidalQuadrature
from galax.potential._src.symmetry import SpatialSymmetry
from galax.potential._src.xfm.xop import TransformedDensity


@final
class AxisymmetricGaussianPotential(
    LaplacianFromDensityMixin, AbstractSinglePotential, AbstractSolvedPotential
):
    r"""Axisymmetric (oblate or prolate) Gaussian potential.

    A flattened or elongated mass distribution of finite total mass whose
    density is a Gaussian in the spheroidal radius :math:`\xi`. The parameter
    ``m_tot`` is the total mass, ``r_s`` the standard deviation of the Gaussian
    along the :math:`x` and :math:`y` axes, and ``q2`` the axis ratio
    :math:`z / R`: :math:`q_2 < 1` is oblate and :math:`q_2 > 1` is prolate. The
    density is finite and positive everywhere. It is the :math:`q_1 = 1` case of
    :class:`~galax.potential.TriaxialGaussianPotential`, and for :math:`q_2 = 1`
    it is :class:`~galax.potential.GaussianPotential`.

    The density is

    .. math::

        \rho(R, z) = \rho_0 \exp\left(-\frac{\xi^2}{2 r_s^2}\right),
        \qquad \rho_0 = \frac{m_{\mathrm{tot}}}{q_2 (2 \pi)^{3/2} r_s^3},

    where :math:`\xi^2 = R^2 + z^2 / q_2^2` and :math:`R^2 = x^2 + y^2`. The
    factor :math:`q_2` in :math:`\rho_0` keeps :math:`m_{\mathrm{tot}}` equal to
    the total mass for every flattening. The potential has no closed form. With
    :math:`\Phi \to 0` at infinity it is the one-dimensional integral

    .. math::

        \Phi(R, z) = -2 \pi G \rho_0 r_s^2 q_2 \int_0^1
            \frac{2 \exp\left(-\xi^2(s) / 2 r_s^2\right)}
                 {\sqrt{(q_2^2 - 1) s^2 + 1}} \, ds,

    with :math:`\xi^2(s) = s^2 \left[R^2 + z^2 / (1 + (q_2^2 - 1) s^2)\right]`,
    where :math:`G` is the gravitational constant. It is evaluated by
    Gauss-Legendre quadrature of order ``integration_order``.

    Notes
    -----
    The integral is Chandrasekhar's (1969) [Chandrasekhar1969AxiGaussian]_
    potential of a heterogeneous spheroid, in the form of Merritt & Fridman
    (1996) [MerrittFridman1996AxiGaussian]_, after the change of variable
    :math:`\tau = 1 / s^2 - 1`. At the centre the potential is finite,
    :math:`\Phi(0) = -\sqrt{2 / \pi}\, (G m_{\mathrm{tot}} / r_s)\, f(q_2)` with
    :math:`f = \arcsin(e) / e` and :math:`e = \sqrt{1 - q_2^2}` for :math:`q_2 <
    1`, and :math:`f = \operatorname{arcsinh}(e) / e` with :math:`e =
    \sqrt{q_2^2 - 1}` for :math:`q_2 > 1`. Far from the centre :math:`\Phi \to
    -G m_{\mathrm{tot}} / r`. The density at the centre is :math:`\rho_0`.

    The integral stops where the density is below :math:`e^{-50}` of its central
    value, at :math:`\xi = 10 r_s`, and the order-``integration_order``
    Gauss-Legendre rule is spread over what is left. Inside :math:`10 r_s`
    (times the largest axis ratio, if above 1) nothing is cut. Against a
    30-digit mpmath integration, for axis ratios from 0.3 to 1.5, the relative
    error of the order-50 potential is at most 3e-14 from :math:`10^{-3}` to
    :math:`30 r_s`. From :math:`100` to :math:`10^4 r_s` the potential, gradient
    and Hessian are within 3e-14 in float64 and 1e-6 in float32 of the closed
    form for the spherical case and of a 40-digit integration for :math:`q_2 =
    0.1`. The figures from :math:`100 r_s` out are test tolerances; the one
    inside :math:`30 r_s` is a measurement. The cut is looser for a prolate
    model: with an axis ratio of 3 we measured errors within 3e-14 in the far
    field, and with 5 up to 4e-12 in the potential, 1e-10 in the gradient and
    3e-9 in the Hessian. The cut costs time at every radius: on one CPU core
    in float64 the potential is up to 3 times slower than with the plain
    order-50 rule of earlier versions, the gradient up to 2 times and the
    Hessian up to 1.5 times.

    ``integration_order`` trades accuracy for time as for
    :class:`~galax.potential.TriaxialGaussianPotential`, whose notes have a
    table of the error and the time for each order. This model is the triaxial
    one with :math:`q_1 = 1`.

    It is a solved potential: its ``source`` is
    `galax.potential.GaussianDensity`, of mass ``m_tot / q2``, stretched by
    `galax.potential.ops.ZStretch`, and its ``solver`` is
    `galax.potential.solvers.EllipsoidalQuadrature`, so
    ``gp.SolvedPotential(pot.source, pot.solver, constants=pot.constants)``
    gives the same potential, to rounding. The module function computes the
    same integral with the dimensionless integrand and the amplitude applied
    after the sum, which keeps the float32 Hessian finite near the centre. It
    stops the integral at an upper bound for where the ellipsoidal radius
    reaches 10 ``r_s``, the solver exactly there.

    The functions are in `galax.potential.axisymmetricgaussian`. The gradient
    and Hessian of this class come from automatic differentiation of the
    potential.

    References
    ----------
    .. [Chandrasekhar1969AxiGaussian] Chandrasekhar, S. (1969). Ellipsoidal Figures of
       Equilibrium. Yale University Press. Theorem 12.
       `ADS <https://ui.adsabs.harvard.edu/abs/1969efe..book.....C>`__.
    .. [MerrittFridman1996AxiGaussian] Merritt, D., & Fridman, T. (1996). Triaxial
       Galaxies with Cusps. The Astrophysical Journal, 460, 136.
       `ADS <https://ui.adsabs.harvard.edu/abs/1996ApJ...460..136M>`__.
       The potential is their eq. 2a.

    """

    m_tot: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="mass", doc="Total mass of the potential."
    )

    r_s: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="length", doc="Scale radius of the potential."
    )

    q2: AbstractParameter = ParameterField(  # type: ignore[assignment]
        default=u.StaticQuantity(1.0, ""),
        dimensions="dimensionless",
        doc="Axis ratio z/R. q2 < 1 is oblate, q2 > 1 is prolate.",
    )

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )

    integration_order: int = eqx.field(default=50, static=True)
    """Order of the Gauss-Legendre quadrature.

    See :func:`numpy.polynomial.legendre.leggauss` for details.
    """

    # ==========================================================================

    _axis_ratios = ("q2",)
    """The axis ratios, which `fits_dtype` counts as stretching the radii."""

    spatial_symmetry = SpatialSymmetry.ZROTATION_ZREFLECTION
    """`SpatialSymmetry.ZROTATION_ZREFLECTION`: the density depends on $R$ and $|z|$."""

    @property
    def source(self) -> TransformedDensity:  # type: ignore[override]
        """Return `galax.potential.GaussianDensity` stretched along z.

        The stretch multiplies the mass by ``q2``, so the base has mass
        ``m_tot / q2``, and this potential keeps ``m_tot`` as its total mass.
        """
        m = mass_over_ratios(self.m_tot, self.q2)
        base = GaussianDensity(m_tot=m, r_s=self.r_s, units=self.units)
        return TransformedDensity(base, ZStretch(self.q2))

    @property
    def solver(self) -> EllipsoidalQuadrature:  # type: ignore[override]
        """`galax.potential.solvers.EllipsoidalQuadrature` with ``integration_order``.

        Its plain rule with a cutoff is the one this class uses.
        """
        return EllipsoidalQuadrature(cutoff_order=self.integration_order)

    @ft.partial(jax.jit, static_argnames=("ustrip",))
    def rho0(
        self, t: gt.BBtQuSz0, /, *, ustrip: bool = False
    ) -> gt.BtFloatQuSz0 | gt.BtFloatSz0:
        r"""Central density.

        $$ \rho_0 = \frac{m_\mathrm{tot}}{q_2 (2 \pi)^{3/2} r_s^3} $$

        """
        return rho0_of_m(self.params(t, ustrip=ustrip))

    # ==========================================================================

    @ft.partial(jax.jit, inline=True)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        # Parse inputs
        xyz = u.ustrip(AllowValue, self.units["length"], xyz)

        # Compute parameters
        p = self.params(t)
        return potential(  # type: ignore[no-any-return]
            p,
            xyz,
            integration_order=self.integration_order,
        )

    @ft.partial(jax.jit, inline=True)
    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        # Parse inputs
        xyz = u.ustrip(AllowValue, self.units["length"], xyz)

        # Compute parameters
        p = self.params(t)
        return density(p, xyz)  # type: ignore[no-any-return]


# ===================================================================
# Functions
#
# The axisymmetric model is the `q1 = 1` case of the triaxial one, so each
# function calls its triaxial counterpart with `q1 = 1`.


def _triaxial(p: dict[str, Any], /) -> dict[str, Any]:
    """``p`` with the axis ratio ``q1 = 1`` that the triaxial functions need."""
    return {**p, "q1": 1.0}


@ft.partial(jax.jit)
def rho0_of_m(p: dict[str, Any], /) -> Any:
    r"""Central density for the axisymmetric Gaussian model.

    .. math::

        \rho_0 = \frac{m_{\mathrm{tot}}}{q_2 (2 \pi)^{3/2} r_s^3}.

    """
    return _triaxial_rho0_of_m(_triaxial(p))


@ft.partial(jax.jit)
def density(p: gt.Params, xyz: gt.Sz3) -> Annotated[gt.Sz0, Powers(length=4, mass=2)]:
    r"""Density of the axisymmetric Gaussian model.

    .. math::

        \rho(R, z) = \rho_0 \exp\left(-\frac{\xi^2}{2 r_s^2}\right),
        \qquad \xi^2 = R^2 + \frac{z^2}{q_2^2},

    with :math:`\rho_0` from :func:`~galax.potential.axisymmetricgaussian.rho0_of_m`.

    """
    return _triaxial_density(_triaxial(p), xyz)  # type: ignore[no-any-return]


@ft.partial(jax.jit, static_argnames=("integration_order",))
def potential(
    p: gt.Params,
    xyz: gt.Sz3,
    *,
    integration_order: int = 50,
) -> Annotated[gt.Sz0, Powers(length=4, mass=2)]:
    r"""Potential of the axisymmetric Gaussian model.

    .. math::

        \Phi = -2 \pi G \rho_0 r_s^2 q_2 \int_0^1
            \frac{2 \exp\left(-\xi^2(s) / 2 r_s^2\right)}
                 {\sqrt{(q_2^2 - 1) s^2 + 1}} \, ds,
        \qquad
        \xi^2(s) = s^2 \left[R^2 + \frac{z^2}{1 + (q_2^2 - 1) s^2}\right],

    by Gauss-Legendre quadrature of order ``integration_order``, which is a
    static argument; the integral stops at :math:`\xi = 10 r_s`, see
    :class:`~galax.potential.AxisymmetricGaussianPotential`. Without runtime
    typechecking a leading batch of positions also works, as the class uses it,
    but it is not part of the contract. The result has the dtype of ``xyz`` and
    ``p``: float32 stays float32 with x64 on, and an integer position gives the
    default float.

    """
    return _triaxial_potential(  # type: ignore[no-any-return]
        _triaxial(p),
        xyz,
        integration_order=integration_order,
    )


# Derived quantities, built from the kernels above.
laplacian = poisson_laplacian(density)
gradient = cartesian_gradient(potential, powers=Powers(length=4, mass=2))
hessian = cartesian_hessian(potential, powers=Powers(length=5, mass=2))
