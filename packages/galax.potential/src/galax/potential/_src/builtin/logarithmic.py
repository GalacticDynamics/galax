"""Private module that defines `LogarithmicPotential` and its functions.

The public API is `galax.potential.logarithmic`.
"""

__all__ = [
    # class
    "LogarithmicPotential",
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
from galax.potential._src.kernels import (
    mass_from_dpotential,
    poisson_laplacian,
    radial_gradient,
    spherical_gradient,
    spherical_hessian,
)
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.powers import Powers
from galax.potential._src.symmetry import SpatialSymmetry
from galax.potential._src.utils import r2_spherical, r_spherical


@final
class LogarithmicPotential(LaplacianFromDensityMixin, AbstractSinglePotential):
    r"""Logarithmic Potential.

    The spherical ($q=1$) case of the flattened logarithmic potential
    of Binney & Tremaine 2008, *Galactic Dynamics*, 2nd ed., Sec. 2.3 (a
    classic flat-rotation-curve, cored-halo model). The potential is

    $$
    \Phi(r) = \frac{1}{2} v_c^2 \ln\left(r_s^2 + r^2\right)
    $$

    and the corresponding density, from the same section with $q=1$, is

    $$
    \rho(r) = \frac{v_c^2 (3 r_s^2 + r^2)}{4\pi G (r_s^2+r^2)^2}.
    $$

    The mass enclosed within radius $r$ is $M(<r) = v_c^2 r^3 /
    [G (r_s^2 + r^2)]$, and the circular speed is $v_c r /
    \sqrt{r_s^2 + r^2}$, which tends to $v_c$ far out. The mass grows
    linearly with $r$ at large radius, so there is no finite total mass
    and the potential diverges logarithmically.

    """

    v_c: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="speed", doc="Circular velocity."
    )
    r_s: AbstractParameter = ParameterField(dimensions="length", doc="Scale length.")  # type: ignore[assignment]

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )

    spatial_symmetry = SpatialSymmetry.SPHERICAL
    """`SpatialSymmetry.SPHERICAL`: the density depends only on $r$."""

    @ft.partial(jax.jit)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        r2 = r2_spherical(xyz, self.units["length"])
        return _potential_r2(self.params(t), r2)

    @ft.partial(jax.jit)
    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        # Parse inputs
        r = r_spherical(xyz, self.units["length"])

        # Compute
        params = self.params(t)
        return density(params, r)  # type: ignore[no-any-return]


# ====================================================================


@ft.partial(jax.jit)
def potential(
    p: gt.Params, r: gt.Sz0, /
) -> Annotated[gt.FloatSz0, Powers(length=2, other=2)]:
    r"""Potential for the logarithmic potential.

    $$
    \Phi(r) = \frac{1}{2} v_c^2 \ln\left(r_s^2 + r^2\right)
    $$

    where $v_c$ is the asymptotic circular speed and $r_s$ is the
    scale length.
    """
    return _potential_r2(p, r**2)


def _potential_r2(p: gt.Params, r2: gt.Sz0, /) -> gt.FloatSz0:
    """`potential` from ``r**2``: smooth, to every order, at the origin."""
    return 0.5 * p["v_c"] ** 2 * jnp.log(p["r_s"] ** 2 + r2)  # type: ignore[no-any-return]


@ft.partial(jax.jit)
def density(
    p: gt.Params, r: gt.Sz0, /
) -> Annotated[gt.FloatSz0, Powers(length=3, other=3)]:
    r"""Density for the logarithmic potential.

    $$
    \rho(r) = \frac{v_c^2 (3 r_s^2 + r^2)}{4\pi G (r_s^2+r^2)^2}
    $$

    """
    # Divide by s2 twice, not by s2**2: each derivative adds powers of the
    # denominator, and powers of a length in SI units overflow, which gives a
    # wrong result. Not in terms of r / r_s, since r_s can be 0. G is divided out
    # first: it is small in galactic units, and powers of 1 / G overflow float32.
    # Keep the inner parentheses: XLA turns a / s2 / s2 into a / (s2 * s2).
    r2, r_s2 = r**2, p["r_s"] ** 2
    s2 = r_s2 + r2
    factor = p["v_c"] ** 2 / (4 * jnp.pi * p["G"])
    return factor * ((3 * r_s2 + r2) / s2) / s2  # type: ignore[no-any-return]


@ft.partial(jax.jit)
def d2potential_dr2(
    p: gt.Params, r: gt.Sz0, /
) -> Annotated[gt.FloatSz0, Powers(length=4, other=3)]:
    r"""Second radial derivative of the logarithmic potential.

    $$
    \Phi''(r) = \frac{v_c^2 (r_s^2 - r^2)}{(r_s^2 + r^2)^2}
    $$

    """
    # Divided by s2 twice, for the same reason as in `density`.
    r2, r_s2 = r**2, p["r_s"] ** 2
    s2 = r_s2 + r2
    return p["v_c"] ** 2 * ((r_s2 - r2) / s2) / s2


# Derived quantities, built from the kernels above.
dpotential_dr = radial_gradient(potential, powers=Powers(length=3, other=3))
mass_enclosed = mass_from_dpotential(dpotential_dr, powers=Powers(length=3, other=3))
laplacian = poisson_laplacian(density)
gradient = spherical_gradient(dpotential_dr, powers=Powers(length=3, other=3))
hessian = spherical_hessian(
    dpotential_dr, d2potential_dr2, laplacian, powers=Powers(length=4, other=3)
)
