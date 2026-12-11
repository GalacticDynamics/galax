"""Private module that defines `Vogelsberger08TriaxialNFWPotential` and its functions.

The public API is `galax.potential.vogelsberger08triaxialnfw`.
"""

__all__ = [
    # class
    "Vogelsberger08TriaxialNFWPotential",
    # functions
    "density",
    "gradient",
    "hessian",
    "laplacian",
    "potential",
]

import functools as ft
from dataclasses import KW_ONLY

from typing import final

import equinox as eqx
import jax

import unxt as u
from unxt.quantity import AllowValue
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from .base import potential as nfw_potential
from galax.potential._src.base import default_constants
from galax.potential._src.base_single import AbstractSinglePotential
from galax.potential._src.kernels import (
    cartesian_gradient,
    cartesian_hessian,
    cartesian_laplacian,
    poisson_density,
)
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.symmetry import Symmetry
from galax.potential._src.utils import safe_sqrt, safe_vector_norm


@final
class Vogelsberger08TriaxialNFWPotential(AbstractSinglePotential):
    r"""Triaxial NFW Potential from DOI 10.1111/j.1365-2966.2007.12746.x.

    The NFW potential evaluated at the radius

    $$
    \tilde{r} = \frac{(r_a + r)\, r_e}{r_a + r_e}, \qquad
    r_e = \sqrt{x^2 + y^2/q_1^2 + z^2/q_2^2}, \qquad r_a = a_r r_s,
    $$

    with $q_2^2 = 3 - q_1^2$ and $r$ the spherical radius. The
    isopotential surfaces are ellipsoids inside $r_a$ and near spheres
    outside it. The density is $\nabla^2 \Phi / (4 \pi G)$ of the
    expression above, found by automatic differentiation. At exactly the
    origin the Hessian and the Laplacian are 0, set by the floor in
    `safe_sqrt`, and not the cusp of the NFW profile, so evaluate it away from
    the origin.

    !!! note
        This class does not reproduce the parametrization of the paper
        (arXiv:0711.1105 v1, Eqs. 35-36). The paper's ellipsoidal radius has
        axes $(a, b, c)$ with $a^2 + b^2 + c^2 = 3$, so two ratios are free, and
        $r_a$ is a free scale; its example takes $r_a = r_s$. Here $a = 1$,
        $b = q_1$ and $c = q_2$ with $q_2^2 = 3 - q_1^2$, so $a^2 + b^2 + c^2 =
        4$ here, not 3, only `q1` is free, and $r_a = a_r r_s$. The paper's
        sphere $q_1 = q_2 = 1$ cannot be reached, and the default `q1 = 1` gives
        $q_2 = \sqrt{2}$, so the default is not spherical. The formulas above
        are what the code computes.
    """

    m: AbstractParameter = ParameterField(dimensions="mass", doc="Scale mass.")  # type: ignore[assignment]
    # TODO: note the different definitions of m.

    r_s: AbstractParameter = ParameterField(dimensions="length", doc="Scale radius.")  # type: ignore[assignment]

    q1: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="dimensionless",
        default=u.StaticQuantity(1.0, ""),
        doc=r"""y/x axis ratio.

    The z/x axis ratio is $q_2 = \sqrt{3 - q_1^2}$.
    """,
    )

    a_r: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="dimensionless",
        default=u.StaticQuantity(1.0, ""),
        doc="""Transition radius relative to $r_s$.

    $r_a = a_r r_s$ is a transition scale where the potential shape
    changes from ellipsoidal to near spherical.
    """,
    )

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )

    symmetry = Symmetry.PLANE_REFLECTION
    """`Symmetry.PLANE_REFLECTION`: the potential is even in $x$, $y$ and $z$."""

    @ft.partial(jax.jit)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        # Parse inputs
        xyz = u.ustrip(AllowValue, self.units["length"], xyz)

        # Compute
        params = self.params(t)
        return potential(params, xyz)  # type: ignore[no-any-return]


# ====================================================================


@ft.partial(jax.jit)
def potential(p: gt.Params, xyz: gt.Sz3, /) -> gt.Sz0:
    r"""Potential for the Vogelsberger et al. (2008) triaxial NFW potential.

    $$
    \Phi(\mathbf{x}) = \Phi_{\mathrm{NFW}}\left(\tilde{r}\right),
    \qquad
    \tilde{r} = \frac{(r_a + r)\, r_e}{r_a + r_e},
    \qquad r_a = a_r r_s,
    $$

    where $\Phi_{\mathrm{NFW}}$ is `galax.potential.nfw.potential`,
    $r$ is the spherical radius and $r_e = \sqrt{x^2 + y^2/q_1^2 +
    z^2/q_2^2}$ with $q_2^2 = 3 - q_1^2$; the square root is `safe_sqrt`.
    The radius $\tilde{r}$ tends to $r_e$ well inside $r_a$ and
    to $r$ well outside it.

    Without runtime typechecking a leading batch of points also works, but it is
    not part of the contract.
    """
    q1sq = p["q1"] ** 2
    q2sq = 3 - q1sq
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    r_e = safe_sqrt(x**2 + y**2 / q1sq + z**2 / q2sq)
    r_a = p["a_r"] * p["r_s"]
    r_tilde = (r_a + safe_vector_norm(xyz)) * r_e / (r_a + r_e)
    # NFW's radial function of r~, whose derivatives do not cancel.
    return nfw_potential(p, r_tilde)  # type: ignore[no-any-return]


# Derived quantities, built from the kernel above.
laplacian = cartesian_laplacian(potential)
density = poisson_density(laplacian)
gradient = cartesian_gradient(potential)
hessian = cartesian_hessian(potential)
