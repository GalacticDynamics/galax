"""Private module that defines `HenonHeilesPotential` and its functions.

The public API is `galax.potential.henonheiles`.
"""

__all__ = [
    # class
    "HenonHeilesPotential",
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
from galax.potential._src.base_single import AbstractSinglePotential
from galax.potential._src.kernels import (
    cartesian_gradient,
    cartesian_hessian,
    poisson_density,
)
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.powers import Powers
from galax.potential._src.symmetry import SpatialSymmetry
from galax.potential._src.utils import ustrip_float


@final
class HenonHeilesPotential(AbstractSinglePotential):
    r"""Henon-Heiles potential.

    This is a modified version of the [classical Henon-Heiles
    potential](https://en.wikipedia.org/wiki/Hénon-Heiles_system).

    $$
    \Phi\, t_s^2 = \frac{1}{2} (x^2 + y^2) + \lambda (x^2 y - y^3 / 3)
    $$

    where $\lambda$ is `coeff` and $t_s$ is `timescale`. The
    timescale is introduced to convert the potential to specific energy, from
    the classical area units. The potential does not depend on $z$.

    The cubic terms are harmonic, so the Laplacian is constant,
    $\nabla^2 \Phi = 2 / t_s^2$, and so is the density,

    $$
    \rho = \frac{1}{2 \pi G\, t_s^2}.
    $$

    The density needs the gravitational constant, so it fails if `constants`
    has no `"G"`; the Laplacian does not.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.HenonHeilesPotential(coeff=u.Q(1, "1 / kpc"),
    ...                               timescale=u.Q(1, "Myr"),
    ...                               units="galactic")
    >>> pot
    HenonHeilesPotential(
      units=unitsystem(...),
      constants=ImmutableMap({'G': ...}),
      coeff=Constant(...),
      timescale=Constant(...)
    )

    >>> q = u.Q([1.0, 0, 0], "kpc")
    >>> t = u.Q(0, "Gyr")
    >>> pot.potential(q, t)
    Q(0.5, 'kpc2 / Myr2')

    """

    coeff: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="wavenumber", doc="Coefficient for the cubic terms."
    )

    timescale: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="time",
        doc="""Timescale of the potential.

    The [classical Henon-Heiles
    potential](https://en.wikipedia.org/wiki/Hénon-Heiles_system) has a
    potential with units of area. `galax` requires the potential to have units
    of specific energy, so we introduce a timescale parameter to convert the
    potential to specific energy.

    """,
    )

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )

    spatial_symmetry = SpatialSymmetry.ZREFLECTION
    """`SpatialSymmetry.ZREFLECTION`: the potential does not depend on $z$."""

    @ft.partial(jax.jit)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        # Parse inputs
        xyz = ustrip_float(self.units["length"], xyz)

        # Compute
        params = self.params(t)
        return potential(params, xyz)  # type: ignore[no-any-return]

    @ft.partial(jax.jit)
    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        # Parse inputs
        xyz = ustrip_float(self.units["length"], xyz)

        # Compute
        params = self.params(t)
        return density(params, xyz)  # type: ignore[no-any-return]


# ====================================================================


@ft.partial(jax.jit)
def potential(
    p: gt.Params, xyz: gt.Sz3, /
) -> Annotated[gt.Sz0, Powers(length=3, other=3)]:
    r"""Potential of the Henon-Heiles model.

    $$
    \Phi = \frac{1}{t_s^2} \left[ \frac{1}{2} (x^2 + y^2)
           + \lambda (x^2 y - y^3 / 3) \right]
    $$

    where $\lambda$ is `p["coeff"]` and $t_s$ is
    `p["timescale"]`.

    Without runtime typechecking a leading batch of points also works, but it is
    not part of the contract.
    """
    x2, y = xyz[..., 0] ** 2, xyz[..., 1]
    R2 = x2 + y**2
    _result = (R2 / 2 + p["coeff"] * (x2 * y - y**3 / 3.0)) / p["timescale"] ** 2
    return _result


@ft.partial(jax.jit)
def laplacian(
    p: gt.Params, xyz: gt.Sz3, /
) -> Annotated[gt.FloatSz0, Powers(length=3, other=2)]:
    r"""Laplacian of the Henon-Heiles potential, uniform in space.

    $$
    \nabla^2 \Phi = \frac{2}{t_s^2}
    $$

    The cubic terms are harmonic. The result does not need the gravitational
    constant.

    Without runtime typechecking a leading batch of points also works, but it is
    not part of the contract.
    """
    # `xyz` sets the shape and the dtype of a float32 position.
    return 2 / p["timescale"] ** 2 * jnp.ones_like(xyz[..., 0])  # type: ignore[no-any-return]


# Derived quantities, built from the kernels above.
density = poisson_density(laplacian, powers=Powers(length=4, other=3))
gradient = cartesian_gradient(potential, powers=Powers(length=4, other=2))
hessian = cartesian_hessian(potential, powers=Powers(length=4, other=2))
