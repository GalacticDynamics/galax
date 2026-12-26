"""Private module that defines `LMJ09LogarithmicPotential` and its functions.

The public API is `galax.potential.lmj09logarithmic`.
"""

__all__ = [
    # class
    "LMJ09LogarithmicPotential",
    # functions
    "density",
    "gradient",
    "hessian",
    "laplacian",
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
    cartesian_gradient,
    cartesian_hessian,
    poisson_laplacian,
)
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.powers import Powers
from galax.potential._src.symmetry import SpatialSymmetry
from galax.potential._src.utils import ustrip_float


@final
class LMJ09LogarithmicPotential(LaplacianFromDensityMixin, AbstractSinglePotential):
    r"""Logarithmic Potential from LMJ09.

    https://ui.adsabs.harvard.edu/abs/2009ApJ...703L..67L/abstract

    The potential is a triaxial logarithmic potential, rotated by the angle
    $\phi$ in the $x$-$y$ plane,

    $$
    \Phi = \frac{1}{2} v_c^2 \ln\left(r_s^2 + \frac{x^2}{q_1^2}
            + \frac{y^2}{q_2^2} + \frac{z^2}{q_3^2}\right).
    $$

    The corresponding (triaxial) density, derived from the potential above
    via Poisson's equation, is (using the bar-frame coordinates $x,
    y, z$ after undoing the $\phi$ rotation):

    $$
    \rho(x,y,z) = \frac{v_c^2}{4\pi G D^2} \left[
        D \left(q_1^2q_2^2 + q_1^2q_3^2 + q_2^2q_3^2\right)
        - 2\left(q_1^4q_2^4 z^2 + q_1^4q_3^4 y^2 + q_2^4q_3^4 x^2\right)
        \right]
    $$

    where $D = q_1^2 q_2^2 q_3^2 r_s^2 + q_1^2 q_2^2 z^2 + q_1^2 q_3^2
    y^2 + q_2^2 q_3^2 x^2$.

    """

    v_c: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="speed", doc="Circular velocity."
    )
    r_s: AbstractParameter = ParameterField(dimensions="length", doc="Scale length.")  # type: ignore[assignment]

    q1: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="dimensionless", doc="X flattening."
    )
    q2: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="dimensionless", doc="Y flattening."
    )
    q3: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="dimensionless", doc="Z flattening"
    )

    phi: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="angle", doc="Rotation in X-Y plane."
    )

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )

    _axis_ratios = ("q1", "q2", "q3")
    """The axis ratios, which `fits_dtype` counts as stretching the radii."""

    spatial_symmetry = SpatialSymmetry.ZREFLECTION
    """`SpatialSymmetry.ZREFLECTION`: the potential is even in $z$. The rotation by
    `phi` turns the other two symmetry planes about the z-axis."""

    @ft.partial(jax.jit)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        # Parse inputs
        xyz = ustrip_float(self.units["length"], xyz)

        # Compute
        params = self.params(t)
        return potential(params, xyz)  # type: ignore[no-any-return]

    @ft.partial(jax.jit)
    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        # Parse inputs
        xyz = ustrip_float(self.units["length"], xyz)

        # Compute
        params = self.params(t)
        return density(params, xyz)  # type: ignore[no-any-return]


# ====================================================================


@ft.partial(jax.jit)
def potential(
    p: gt.Params, xyz: gt.Sz3, /
) -> Annotated[gt.Sz0, Powers(length=2, other=2)]:
    r"""Potential for the LMJ09 logarithmic potential.

    $$
    \Phi = \frac{1}{2} v_c^2 \ln\left(r_s^2 + \frac{x^2}{q_1^2}
            + \frac{y^2}{q_2^2} + \frac{z^2}{q_3^2}\right)
    $$

    where $(x, y)$ are the coordinates rotated by the angle
    $\phi$ in the $x$-$y$ plane, $x = X \cos\phi + Y
    \sin\phi$, $y = -X \sin\phi + Y \cos\phi$.

    Without runtime typechecking a leading batch of points also works, but it is
    not part of the contract.
    """
    sphi, cphi = jnp.sin(p["phi"]), jnp.cos(p["phi"])
    x = xyz[..., 0] * cphi + xyz[..., 1] * sphi
    y = -xyz[..., 0] * sphi + xyz[..., 1] * cphi
    r2 = (x / p["q1"]) ** 2 + (y / p["q2"]) ** 2 + (xyz[..., 2] / p["q3"]) ** 2
    return 0.5 * p["v_c"] ** 2 * jnp.log(p["r_s"] ** 2 + r2)  # type: ignore[no-any-return]


@ft.partial(jax.jit)
def density(
    p: gt.Params, xyz: gt.Sz3, /
) -> Annotated[gt.Sz0, Powers(length=6, other=3)]:
    r"""Density for the LMJ09 logarithmic potential.

    From Poisson's equation, with $(x, y, z)$ the bar-frame coordinates
    of `potential` and $D = q_1^2 q_2^2 q_3^2 r_s^2 + q_1^2 q_2^2 z^2 +
    q_1^2 q_3^2 y^2 + q_2^2 q_3^2 x^2$,

    $$
    \rho = \frac{v_c^2}{4\pi G D^2} \left[
        D \left(q_1^2q_2^2 + q_1^2q_3^2 + q_2^2q_3^2\right)
        - 2\left(q_1^4q_2^4 z^2 + q_1^4q_3^4 y^2 + q_2^4q_3^4 x^2\right)
        \right].
    $$

    Without runtime typechecking a leading batch of points also works, but it is
    not part of the contract.
    """
    sphi, cphi = jnp.sin(p["phi"]), jnp.cos(p["phi"])
    x = xyz[..., 0] * cphi + xyz[..., 1] * sphi
    y = -xyz[..., 0] * sphi + xyz[..., 1] * cphi
    z = xyz[..., 2]

    q1sq, q2sq, q3sq = p["q1"] ** 2, p["q2"] ** 2, p["q3"] ** 2
    D = q1sq * q2sq * q3sq * p["r_s"] ** 2 + q1sq * q2sq * z**2 + q1sq * q3sq * y**2
    D = D + q2sq * q3sq * x**2
    numer = D * (q1sq * q2sq + q1sq * q3sq + q2sq * q3sq) - 2 * (
        q1sq**2 * q2sq**2 * z**2 + q1sq**2 * q3sq**2 * y**2 + q2sq**2 * q3sq**2 * x**2
    )
    return p["v_c"] ** 2 * numer / (4 * jnp.pi * p["G"] * D**2)  # type: ignore[no-any-return]


# Derived quantities, built from the kernels above.
laplacian = poisson_laplacian(density)
gradient = cartesian_gradient(potential, powers=Powers(length=3, other=3))
hessian = cartesian_hessian(potential, powers=Powers(length=4, other=3))
