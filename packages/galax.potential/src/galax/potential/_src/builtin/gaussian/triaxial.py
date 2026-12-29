"""Private module that defines `TriaxialGaussianPotential` and its functions.

The public API is `galax.potential.triaxialgaussian`.
"""

__all__ = [
    # class
    "TriaxialGaussianPotential",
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

import quaxed.numpy as jnp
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
from galax.potential._src.kernels import (
    cartesian_gradient,
    cartesian_hessian,
    poisson_laplacian,
)
from galax.potential._src.ops.stretch import Stretch
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.constant import Constant
from galax.potential._src.params.core import Custom
from galax.potential._src.params.field import ParameterField
from galax.potential._src.powers import Powers
from galax.potential._src.solvers.base import AbstractSolvedPotential
from galax.potential._src.solvers.ellipsoidal import EllipsoidalQuadrature
from galax.potential._src.solvers.laws import Newtonian
from galax.potential._src.symmetry import SpatialSymmetry
from galax.potential._src.utils import chandrasekhar_integral
from galax.potential._src.xfm.xop import TransformedDensity


@final
class TriaxialGaussianPotential(
    LaplacianFromDensityMixin, AbstractSinglePotential, AbstractSolvedPotential
):
    r"""Triaxial Gaussian potential.

    A mass distribution of finite total mass whose density is a Gaussian in the
    ellipsoidal radius :math:`\xi`, with three different widths along the
    Cartesian axes. The parameter ``m_tot`` is the total mass, ``r_s`` the
    standard deviation along the :math:`x` axis, and ``q1`` and ``q2`` the axis
    ratios :math:`y / x` and :math:`z / x`. The density is finite and positive
    everywhere. For :math:`q_1 = q_2 = 1` it is
    :class:`~galax.potential.GaussianPotential`, and for :math:`q_1 = 1` it is
    :class:`~galax.potential.AxisymmetricGaussianPotential`.

    The density is

    .. math::

        \rho(\mathbf{x}) = \rho_0 \exp\left(-\frac{\xi^2}{2 r_s^2}\right),
        \qquad \rho_0 = \frac{m_{\mathrm{tot}}}{|q_1 q_2| (2 \pi)^{3/2} r_s^3},

    where :math:`\xi^2 = x^2 + y^2 / q_1^2 + z^2 / q_2^2`. The factor
    :math:`|q_1 q_2|` in :math:`\rho_0` keeps :math:`m_{\mathrm{tot}}` equal to the
    total mass for every axis ratio. The potential has no closed form. With
    :math:`\Phi \to 0` at infinity it is the one-dimensional integral

    .. math::

        \Phi = -2 \pi G \rho_0 r_s^2 |q_1 q_2| \int_0^1
            \frac{2 \exp\left(-\xi^2(s) / 2 r_s^2\right)}
                 {\sqrt{\left[(q_1^2 - 1) s^2 + 1\right]
                        \left[(q_2^2 - 1) s^2 + 1\right]}} \, ds,

    with

    .. math::

        \xi^2(s) = s^2 \left[x^2 + \frac{y^2}{1 + (q_1^2 - 1) s^2}
                                 + \frac{z^2}{1 + (q_2^2 - 1) s^2}\right],

    where :math:`G` is the gravitational constant. It is evaluated by
    Gauss-Legendre quadrature of order ``integration_order``.

    Notes
    -----
    The integral is Chandrasekhar's (1969) [Chandrasekhar1969TriGaussian]_
    potential of a heterogeneous ellipsoid, in the form of Merritt & Fridman
    (1996) [MerrittFridman1996TriGaussian]_, after the change of variable
    :math:`\tau = 1 / s^2 - 1`. The potential at the centre is finite, and far
    from the centre :math:`\Phi \to -G m_{\mathrm{tot}} / r`. The density at the
    centre is :math:`\rho_0`.

    The integral stops where the density is below :math:`e^{-50}` of its central
    value, at :math:`\xi = 10 r_s`, and the order-``integration_order``
    Gauss-Legendre rule is spread over what is left. Inside :math:`10 r_s`
    (times the largest :math:`|q|`, if above 1) nothing is cut. Against a
    30-digit mpmath integration, for axis ratios from 0.3 to 1.5, the relative
    error of the order-50 potential is at most 3e-14 from :math:`10^{-3}` to
    :math:`30 r_s`. From :math:`100` to :math:`10^4 r_s` the potential, gradient
    and Hessian are within 3e-14 in float64 and 1e-6 in float32 of the closed
    form for the spherical case and of a 40-digit integration for :math:`q_1 =
    0.2`, :math:`q_2 = 0.1`. The figures from :math:`100 r_s` out are test
    tolerances; the one inside :math:`30 r_s` is a measurement. The cut is
    looser for a prolate model: with an axis ratio of 3 we measured errors
    within 3e-14 in the far field, and with 5 up to 4e-12 in the potential,
    1e-10 in the gradient and 3e-9 in the Hessian. The cut costs time at every
    radius: on one CPU core in float64 the potential is up to 3 times slower
    than with the plain order-50 rule of earlier versions, the gradient up to 2
    times and the Hessian up to 1.5 times.

    ``integration_order`` trades accuracy for time, as in the table. The errors
    are the largest relative errors of the potential, gradient and Hessian in
    float64 that we measured from :math:`10^{-3}` to :math:`10^4 r_s`, rounded
    up: for the spherical model and axis ratios of (0.5, 0.3) in the first
    column, and for (0.2, 0.1) in the second. A strongly flattened model needs
    many more nodes, and its error is largest inside about :math:`0.1 r_s`. From order
    40 up the first column is round-off. The errors are test tolerances at
    :math:`10^{-3}`, :math:`0.1` and :math:`10^4 r_s`. The time is that of the
    potential, the gradient and the Hessian on one CPU core in float64, as a
    multiple of that of the plain order-50 rule of earlier versions, rounded up
    from measurements on a busy machine; the default row comes from more runs
    than the others, and the gradient at order 30 was slower than at 40 in
    both runs. The operation counts, from XLA, are the steadier comparison.
    That of the potential grows in proportion to the order; those of the
    gradient and the Hessian jump between orders 30 and 40.

    .. list-table::
        :header-rows: 1

        * - ``integration_order``
          - error, spherical and (0.5, 0.3)
          - error, (0.2, 0.1)
          - time
          - operations
        * - 10
          - 6e-3
          - 0.3
          - 0.5, 1, 0.5
          - 0.4, 0.3, 0.3
        * - 20
          - 7e-7
          - 4e-2
          - 1, 1.5, 1
          - 0.7, 0.6, 0.5
        * - 30
          - 1e-10
          - 4e-3
          - 1, 2.5, 1
          - 1.0, 0.8, 0.8
        * - 40
          - 4e-14
          - 3e-4
          - 1.5, 1.5, 1
          - 1.4, 1.6, 1.3
        * - 50 (default)
          - 4e-14
          - 2e-5
          - 3, 2, 1.5
          - 1.7, 1.9, 1.6
        * - 64
          - 4e-14
          - 3e-7
          - 2.5, 2, 2
          - 2.2, 2.4, 2.0
        * - 80
          - 4e-14
          - 3e-9
          - 2.5, 2, 2
          - 2.8, 3.0, 2.5
        * - 100
          - 1e-13
          - 2e-11
          - 3, 3, 2.5
          - 3.5, 3.8, 3.1

    It is a solved potential: its ``source`` is
    `galax.potential.GaussianDensity`, of mass ``m_tot / |q1 q2|``, stretched
    by `galax.potential.ops.Stretch`, and its ``solver`` is
    `galax.potential.solvers.EllipsoidalQuadrature`, so
    ``gp.SolvedPotential(pot.source, pot.solver, pot.law, constants=pot.constants)``
    gives the same potential for positive axis ratios, and for negative ones of
    magnitude at most 1. The module function computes the same integral with
    the dimensionless integrand and the amplitude applied after the sum. It
    stops the integral at an upper bound for where the ellipsoidal radius
    reaches 10 ``r_s``, the solver exactly there, so the two agree within the
    quadrature errors given above. For moderate axis ratios at the default
    order that is rounding.

    The functions are in `galax.potential.triaxialgaussian`. The gradient and
    Hessian of this class come from automatic differentiation of the potential.

    References
    ----------
    .. [Chandrasekhar1969TriGaussian] Chandrasekhar, S. (1969). Ellipsoidal Figures of
       Equilibrium. Yale University Press. Theorem 12.
       `ADS <https://ui.adsabs.harvard.edu/abs/1969efe..book.....C>`__.
    .. [MerrittFridman1996TriGaussian] Merritt, D., & Fridman, T. (1996). Triaxial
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

    q1: AbstractParameter = ParameterField(  # type: ignore[assignment]
        default=u.StaticQuantity(1.0, ""),
        dimensions="dimensionless",
        doc="Scale length in the y/x direction.",
    )

    q2: AbstractParameter = ParameterField(  # type: ignore[assignment]
        default=u.StaticQuantity(1.0, ""),
        dimensions="dimensionless",
        doc="Scale length in the z/x direction.",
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

    _axis_ratios = ("q1", "q2")
    """The axis ratios, which `fits_dtype` counts as stretching the radii."""

    spatial_symmetry = SpatialSymmetry.PLANE_REFLECTION
    """`SpatialSymmetry.PLANE_REFLECTION`: the potential is even in $x$, $y$ and $z$."""

    @property
    def source(self) -> TransformedDensity:  # type: ignore[override]
        """`galax.potential.GaussianDensity` stretched by `galax.potential.ops.Stretch`.

        The stretch multiplies the mass by ``|q1 q2|``, so the base has mass
        ``m_tot / |q1 q2|``, and this potential keeps ``m_tot`` as its total
        mass.
        """
        m = mass_over_ratios(self.m_tot, self.q1, self.q2)
        base = GaussianDensity(m_tot=m, r_s=self.r_s, units=self.units)
        return TransformedDensity(base, Stretch(self.q1, self.q2))

    @property
    def solver(self) -> EllipsoidalQuadrature:  # type: ignore[override]
        """`galax.potential.solvers.EllipsoidalQuadrature` with ``integration_order``.

        Its plain rule with a cutoff is the one this class uses.
        """
        return EllipsoidalQuadrature(cutoff_order=self.integration_order)

    @property
    def law(self) -> Newtonian:  # type: ignore[override]
        """`galax.potential.solvers.Newtonian`, the law the quadrature solves."""
        return Newtonian()

    @ft.partial(jax.jit, static_argnames=("ustrip",))
    def rho0(
        self, t: gt.BBtQuSz0, /, *, ustrip: bool = False
    ) -> gt.BtFloatQuSz0 | gt.BtFloatSz0:
        r"""Central density.

        $$ \rho_0 = \frac{m_\mathrm{tot}}{|q_1 q_2| (2 \pi)^{3/2} r_s^3} $$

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


@ft.partial(jax.jit)
def rho0_of_m(p: dict[str, Any], /) -> Any:
    r"""Central density for the triaxial Gaussian model.

    .. math::

        \rho_0 = \frac{m_{\mathrm{tot}}}{|q_1 q_2| (2 \pi)^{3/2} r_s^3}.

    """
    q1, q2 = jnp.abs(p["q1"]), jnp.abs(p["q2"])
    return p["m_tot"] / (q1 * q2 * (2 * jnp.pi) ** 1.5 * p["r_s"] ** 3)


@ft.partial(jax.jit)
def density(p: gt.Params, xyz: gt.Sz3) -> Annotated[gt.Sz0, Powers(length=4, mass=2)]:
    r"""Density of the triaxial Gaussian model.

    .. math::

        \rho(\mathbf{x}) = \rho_0 \exp\left(-\frac{\xi^2}{2 r_s^2}\right),
        \qquad \xi^2 = x^2 + \frac{y^2}{q_1^2} + \frac{z^2}{q_2^2},

    with :math:`\rho_0` from :func:`~galax.potential.triaxialgaussian.rho0_of_m`.

    """
    xi2 = (
        xyz[..., 0] ** 2
        + xyz[..., 1] ** 2 / p["q1"] ** 2
        + xyz[..., 2] ** 2 / p["q2"] ** 2
    ) / p["r_s"] ** 2
    return rho0_of_m(p) * jnp.exp(-xi2 / 2)  # type: ignore[no-any-return]


@ft.partial(jax.jit, static_argnames=("integration_order",))
def potential(
    p: gt.Params,
    xyz: gt.Sz3,
    *,
    integration_order: int = 50,
) -> Annotated[gt.Sz0, Powers(length=4, mass=2)]:
    r"""Potential of the triaxial Gaussian model.

    .. math::

        \Phi = -2 \pi G \rho_0 r_s^2 |q_1 q_2| \int_0^1
            \frac{2 \exp\left(-\xi^2(s) / 2 r_s^2\right)}
                 {\sqrt{\left[(q_1^2 - 1) s^2 + 1\right]
                        \left[(q_2^2 - 1) s^2 + 1\right]}} \, ds,

    with :math:`\xi^2(s) = s^2 \left[x^2 + y^2 / (1 + (q_1^2 - 1) s^2) + z^2 /
    (1 + (q_2^2 - 1) s^2)\right]`, by Gauss-Legendre quadrature of order
    ``integration_order``, which is a static argument; the integral stops at
    :math:`\xi = 10 r_s`, see
    :class:`~galax.potential.TriaxialGaussianPotential`. Without runtime
    typechecking a leading batch of positions also works, as the class uses it,
    but it is not part of the contract. The result has the dtype of ``xyz`` and
    ``p``: float32 stays float32 with x64 on, and an integer position gives the
    default float.

    """
    r_s, q1, q2 = p["r_s"], jnp.abs(p["q1"]), jnp.abs(p["q2"])
    integral = chandrasekhar_integral(
        lambda p, w: 2.0 * jnp.exp(-(w / p["r_s"] ** 2) / 2),
        p,
        xyz,
        q1,
        q2,
        integration_order,
        # The density is below exp(-50) of its central value beyond 10 r_s.
        support=10.0 * r_s,
    )
    return (-2.0 * jnp.pi * p["G"] * rho0_of_m(p) * r_s**2 * q1 * q2) * integral  # type: ignore[no-any-return]


def _mass_over(t: Any, m: Any, *ratios: Any) -> Any:
    """Return ``m(t) / prod(|q(t)|)``."""
    out = m(t)
    for q in ratios:
        out = out / jnp.abs(q(t))
    return out


def mass_over_ratios(m: Any, *ratios: Any) -> Any:
    """Return the parameter ``m / prod(|ratios|)``, a `Constant` if all are.

    The parameters are passed to `Custom` as ``args``, so their arrays stay
    leaves of the result.
    """
    if all(isinstance(x, Constant) for x in (m, *ratios)):
        return Constant(_mass_over(None, m, *ratios))
    return Custom(_mass_over, args=(m, *ratios))


# Derived quantities, built from the kernels above.
laplacian = poisson_laplacian(density)
gradient = cartesian_gradient(potential, powers=Powers(length=4, mass=2))
hessian = cartesian_hessian(potential, powers=Powers(length=5, mass=2))
