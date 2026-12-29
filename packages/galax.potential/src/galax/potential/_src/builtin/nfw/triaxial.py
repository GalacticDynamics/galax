"""Private module that defines `TriaxialNFWPotential` and its functions.

The public API is `galax.potential.triaxialnfw`.
"""

__all__ = [
    # class
    "TriaxialNFWPotential",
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

from typing import Annotated, final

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
from galax.potential._src.builtin.nfw.base import NFWDensity, rho0_of_m
from galax.potential._src.kernels import (
    cartesian_gradient,
    cartesian_hessian,
    poisson_laplacian,
)
from galax.potential._src.ops.stretch import Stretch
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.powers import Powers
from galax.potential._src.solvers.base import AbstractSolvedPotential
from galax.potential._src.solvers.ellipsoidal import EllipsoidalQuadrature
from galax.potential._src.solvers.laws import Newtonian
from galax.potential._src.symmetry import SpatialSymmetry
from galax.potential._src.utils import chandrasekhar_integral
from galax.potential._src.xfm.xop import TransformedDensity


@final
class TriaxialNFWPotential(
    LaplacianFromDensityMixin, AbstractSinglePotential, AbstractSolvedPotential
):
    r"""Triaxial NFW potential.

    The NFW density law on ellipsoids: the density is the spherical NFW profile
    of the ellipsoidal radius :math:`\xi`, with different axis lengths along the
    Cartesian axes. The parameter ``m`` is the mass scale (it is the mass
    parameter of :class:`~galax.potential.NFWPotential`), ``r_s`` is the scale
    radius along the :math:`x` axis, and ``q1`` and ``q2`` are the axis ratios
    :math:`y / x` and :math:`z / x`. For :math:`q_1 = q_2 = 1` it is
    :class:`~galax.potential.NFWPotential`.

    The density is

    .. math::

        \rho(\mathbf{x}) = \frac{\rho_0}{(\xi / r_s) (1 + \xi / r_s)^2},
        \qquad \rho_0 = \frac{m}{4 \pi r_s^3},

    where :math:`\xi^2 = x^2 + y^2 / q_1^2 + z^2 / q_2^2`. The density diverges
    at the centre as :math:`\rho_0 r_s / \xi`, and falls as :math:`\xi^{-3}`
    far out, so the total mass diverges logarithmically, as for the spherical
    NFW. The potential has no closed form. With :math:`\Phi \to 0` at infinity
    it is the one-dimensional integral

    .. math::

        \Phi = -2 \pi G \rho_0 r_s^2 |q_1 q_2| \int_0^1
            \frac{2 / (1 + \xi(s) / r_s)}
                 {\sqrt{\left[(q_1^2 - 1) s^2 + 1\right]
                        \left[(q_2^2 - 1) s^2 + 1\right]}} \, ds,

    with

    .. math::

        \xi^2(s) = s^2 \left[x^2 + \frac{y^2}{1 + (q_1^2 - 1) s^2}
                                 + \frac{z^2}{1 + (q_2^2 - 1) s^2}\right],

    where :math:`G` is the gravitational constant. It is evaluated by a graded
    Gauss-Legendre rule; see the notes.

    Notes
    -----
    The integral is Chandrasekhar's (1969) [Chandrasekhar1969TriNFW]_ potential
    of a heterogeneous ellipsoid, in the form of Merritt & Fridman (1996)
    [MerrittFridman1996TriNFW]_, after the change of variable :math:`\tau = 1 /
    s^2 - 1`. The potential at the centre is finite, and for :math:`q_1 = q_2 =
    1` it is :math:`-G m / r_s`. Far from the centre it is :math:`-G m |q_1 q_2|
    \ln(r / r_s) / r` to leading order in the logarithm.

    The density diverges at exactly :math:`\xi = 0`, and the gradient and the
    Hessian of the potential there are NaN, as they come from automatic
    differentiation of a square root of zero. Evaluate away from the origin.

    The integral is evaluated by a graded Gauss-Legendre rule: :math:`[0, 1]` is
    cut into 13 panels that shrink geometrically towards :math:`s = 0` and
    :math:`s = 1`, with ``integration_order`` nodes on each, 208 in all by
    default. The panels near :math:`s = 0` resolve the integrand far out, where
    it changes on :math:`s \sim r_s / r`, and those near :math:`s = 1` resolve
    the peak that the denominator of the integrand makes there for a strongly
    flattened model. The nodes do not depend on the position. Against the
    closed form (spherical) or a 40-digit mpmath integration (flattened), the
    potential, gradient and Hessian are within 3e-14 in float64 and 1e-6 in
    float32 from :math:`100` to :math:`10^4 r_s`, for the spherical case and
    for :math:`q_1 = 0.2`, :math:`q_2 = 0.1`. These are test tolerances. The
    panels reach :math:`s = 2.6 \times 10^{-6}`, so the error grows beyond
    about :math:`10^6 r_s`. The 208 nodes cost time at every radius: on one CPU
    core in float64 the potential is up to 3.5 times slower than with the plain
    order-50 rule of earlier versions and the gradient up to 4 times, and
    the Hessian takes 1.6 times as many operations over a batch of positions.

    ``integration_order`` trades accuracy for time, as in the table. The error
    is the largest relative error of the potential, gradient and Hessian in
    float64 that we measured from :math:`10^{-3}` to :math:`10^4 r_s`, for the
    spherical model and for axis ratios of (0.5, 0.3) and (0.2, 0.1), rounded
    up. It does not depend on the axis ratios, and from 6 to 16 nodes per panel
    it is largest far out. The errors are test tolerances at :math:`10^{-3}`,
    :math:`0.1` and :math:`10^4 r_s`. The time is that of the potential and
    the gradient on one CPU core in float64, as a multiple of that of the plain
    order-50 rule of earlier versions, rounded up from measurements on a busy
    machine; the default row comes from more runs than the others. The
    Hessian has a dash in place of a time. The operation counts, from XLA over
    a batch of positions, are the steadier comparison: they grow in proportion
    to the number of nodes.

    .. list-table::
        :header-rows: 1

        * - ``integration_order``
          - nodes
          - error
          - time
          - operations
        * - 4
          - 52
          - 4e-4
          - 1, 1, -
          - 0.9, 1.0, 0.4
        * - 6
          - 78
          - 8e-6
          - 1.5, 1.5, -
          - 1.4, 1.5, 0.6
        * - 8
          - 104
          - 2e-7
          - 2, 2, -
          - 1.9, 2.0, 0.8
        * - 10
          - 130
          - 3e-9
          - 2, 2.5, -
          - 2.4, 2.5, 1.0
        * - 12
          - 156
          - 6e-11
          - 2, 3, -
          - 2.8, 2.9, 1.2
        * - 14
          - 182
          - 2e-12
          - 2.5, 4, -
          - 3.2, 3.4, 1.4
        * - 16 (default)
          - 208
          - 3e-14
          - 3.5, 4, -
          - 3.7, 3.9, 1.6
        * - 20
          - 260
          - 2e-15
          - 4, 5, -
          - 4.6, 4.9, 2.0

    It is a solved potential: its ``source`` is `galax.potential.NFWDensity`
    stretched by `galax.potential.ops.Stretch`, and its ``solver`` is
    `galax.potential.solvers.EllipsoidalQuadrature`, so
    ``gp.SolvedPotential(pot.source, pot.solver, pot.law, constants=pot.constants)``
    gives the same potential, to rounding, for positive axis ratios. The module
    function computes the same integral with the dimensionless integrand and
    the amplitude applied after the sum.

    The functions are in `galax.potential.triaxialnfw`. The gradient and Hessian
    of this class come from automatic differentiation of the potential, whose
    integral supplies its own gradient and Hessian as the sums over the nodes
    of the derivatives of its terms.

    References
    ----------
    .. [Chandrasekhar1969TriNFW] Chandrasekhar, S. (1969). Ellipsoidal Figures of
       Equilibrium. Yale University Press. Theorem 12.
       `ADS <https://ui.adsabs.harvard.edu/abs/1969efe..book.....C>`__.
    .. [MerrittFridman1996TriNFW] Merritt, D., & Fridman, T. (1996). Triaxial
       Galaxies with Cusps. The Astrophysical Journal, 460, 136.
       `ADS <https://ui.adsabs.harvard.edu/abs/1996ApJ...460..136M>`__.
       The potential is their eq. 2a.

    """

    m: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="mass", doc="mass scale of the potential."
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

    integration_order: int = eqx.field(default=16, static=True)
    """Order of the Gauss-Legendre rule on each panel of the graded rule.

    See the class notes and :func:`numpy.polynomial.legendre.leggauss`.
    """

    # ==========================================================================

    _axis_ratios = ("q1", "q2")
    """The axis ratios, which `fits_dtype` counts as stretching the radii."""

    spatial_symmetry = SpatialSymmetry.PLANE_REFLECTION
    """`SpatialSymmetry.PLANE_REFLECTION`: the potential is even in $x$, $y$ and $z$."""

    @property
    def source(self) -> TransformedDensity:  # type: ignore[override]
        """`galax.potential.NFWDensity` stretched by `galax.potential.ops.Stretch`.

        It takes the parameters ``m`` and ``r_s`` of this potential, and ``q1``
        and ``q2`` as the axis ratios.
        """
        base = NFWDensity(m=self.m, r_s=self.r_s, units=self.units)
        return TransformedDensity(base, Stretch(self.q1, self.q2))

    @property
    def solver(self) -> EllipsoidalQuadrature:  # type: ignore[override]
        """Return `galax.potential.solvers.EllipsoidalQuadrature` of this order."""
        return EllipsoidalQuadrature(order=self.integration_order)

    @property
    def law(self) -> Newtonian:  # type: ignore[override]
        """`galax.potential.solvers.Newtonian`, the law the quadrature solves."""
        return Newtonian()

    @ft.partial(jax.jit, static_argnames=("ustrip",))
    def rho0(
        self, t: gt.BBtQuSz0, /, *, ustrip: bool = False
    ) -> gt.BtFloatQuSz0 | gt.BtFloatSz0:
        r"""Characteristic density.

        $$ \rho_0 = \frac{m}{4 \pi r_s^3} $$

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
def density(p: gt.Params, xyz: gt.Sz3) -> Annotated[gt.Sz0, Powers(length=4, mass=2)]:
    r"""Density of the triaxial NFW model.

    .. math::

        \rho(\mathbf{x}) = \frac{\rho_0}{(\xi / r_s) (1 + \xi / r_s)^2},
        \qquad \xi^2 = x^2 + \frac{y^2}{q_1^2} + \frac{z^2}{q_2^2},

    with :math:`\rho_0` from :func:`~galax.potential.triaxialnfw.rho0_of_m`.
    The density is infinite at exactly :math:`\xi = 0`.

    """
    xi2 = (
        xyz[..., 0] ** 2
        + xyz[..., 1] ** 2 / p["q1"] ** 2
        + xyz[..., 2] ** 2 / p["q2"] ** 2
    )
    x = jnp.sqrt(xi2) / p["r_s"]
    return rho0_of_m(p) / x / (1.0 + x) ** 2  # type: ignore[no-any-return]


@ft.partial(jax.jit, static_argnames=("integration_order",))
def potential(
    p: gt.Params,
    xyz: gt.Sz3,
    *,
    integration_order: int = 16,
) -> Annotated[gt.Sz0, Powers(length=4, mass=2)]:
    r"""Potential of the triaxial NFW model.

    .. math::

        \Phi = -2 \pi G \rho_0 r_s^2 |q_1 q_2| \int_0^1
            \frac{2 / (1 + \xi(s) / r_s)}
                 {\sqrt{\left[(q_1^2 - 1) s^2 + 1\right]
                        \left[(q_2^2 - 1) s^2 + 1\right]}} \, ds,

    with :math:`\xi^2(s) = s^2 \left[x^2 + y^2 / (1 + (q_1^2 - 1) s^2) + z^2 /
    (1 + (q_2^2 - 1) s^2)\right]`, by a graded Gauss-Legendre rule with
    ``integration_order`` nodes on each of its 13 panels;
    ``integration_order`` is a static argument. See
    :class:`~galax.potential.TriaxialNFWPotential`. Without runtime typechecking
    a leading batch of positions also works, as the class uses it, but it is not
    part of the contract. The result has the dtype of ``xyz`` and ``p``:
    float32 stays float32 with x64 on, and an integer position gives the default
    float.

    """
    r_s, q1, q2 = p["r_s"], jnp.abs(p["q1"]), jnp.abs(p["q2"])
    integral = chandrasekhar_integral(
        lambda p, w: 2.0 / (1.0 + jnp.sqrt(w) / p["r_s"]),
        p,
        xyz,
        q1,
        q2,
        integration_order,
    )
    return (-2.0 * jnp.pi * p["G"] * rho0_of_m(p) * r_s**2 * q1 * q2) * integral  # type: ignore[no-any-return]


# Derived quantities, built from the kernels above.
laplacian = poisson_laplacian(density)
gradient = cartesian_gradient(potential, powers=Powers(length=4, mass=2))
hessian = cartesian_hessian(potential, powers=Powers(length=5, mass=2))
