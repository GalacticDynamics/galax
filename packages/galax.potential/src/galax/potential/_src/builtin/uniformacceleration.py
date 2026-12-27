"""Private module that defines `UniformAccelerationPotential` and its functions.

The public API is `galax.potential.uniformacceleration`.
"""

__all__ = [
    # class
    "UniformAccelerationPotential",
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
from galax.potential._src.kernels import cartesian_gradient, cartesian_hessian
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.powers import Powers
from galax.potential._src.utils import ustrip_float


@final
class UniformAccelerationPotential(AbstractSinglePotential):
    r"""A spatially uniform acceleration.

    Every point accelerates by the same vector $\mathbf{a}(t)$, which is the
    potential

    $$
    \Phi(\mathbf{x}, t) = -\mathbf{a}(t) \cdot \mathbf{x}.
    $$

    The density and the Laplacian are zero. In a frame whose origin
    accelerates by $\mathbf{A}(t)$, a tracer feels the extra acceleration
    $-\mathbf{A}(t)$, so `UniformAccelerationPotential(a=-A)` is that
    frame's fictitious force, and $\Phi$ is that force's potential.

    `a` is a vector of three components, constant or a
    `galax.potential.params` parameter of time that returns one, such as
    `galax.potential.params.Custom` with a spline in its `args`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.UniformAccelerationPotential(
    ...     a=u.Q([1e-3, 0.0, 0.0], "kpc/Myr2"), units="galactic")
    >>> q = u.Q([2.0, 0.0, 0.0], "kpc")
    >>> t = u.Q(0.0, "Gyr")

    >>> pot.potential(q, t)
    Q(-0.002, 'kpc2 / Myr2')

    >>> pot.acceleration(q, t)
    Q([0.001, 0. , 0. ], 'kpc / Myr2')

    """

    a: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="acceleration", doc="The acceleration, a vector of three components."
    )

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )

    @ft.partial(jax.jit)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        xyz = ustrip_float(self.units["length"], xyz)
        return potential(self.params(t), xyz)  # type: ignore[no-any-return]

    @ft.partial(jax.jit)
    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        xyz = ustrip_float(self.units["length"], xyz)
        return density(self.params(t), xyz)  # type: ignore[no-any-return]


# ====================================================================


@ft.partial(jax.jit)
def potential(
    p: gt.Params, xyz: gt.Sz3, /
) -> Annotated[gt.Sz0, Powers(length=1, other=1)]:
    r"""Potential of a uniform acceleration.

    $$
    \Phi(\mathbf{x}) = -\mathbf{a} \cdot \mathbf{x}
    $$

    where $\mathbf{a}$ is `p["a"]`, of shape `(3,)`.

    Without runtime typechecking a leading batch of points also works, but it is
    not part of the contract.
    """
    return -jnp.sum(p["a"] * xyz, axis=-1)  # type: ignore[no-any-return]


@ft.partial(jax.jit)
def laplacian(
    p: gt.Params,  # noqa: ARG001
    xyz: gt.Sz3,
    /,
) -> Annotated[gt.FloatSz0, Powers()]:
    r"""Laplacian of a uniform acceleration's potential, which is zero.

    Without runtime typechecking a leading batch of points also works, but it is
    not part of the contract.
    """
    return jnp.zeros(xyz.shape[:-1], dtype=xyz.dtype)  # type: ignore[no-any-return]


@ft.partial(jax.jit)
def density(
    p: gt.Params,  # noqa: ARG001
    xyz: gt.Sz3,
    /,
) -> Annotated[gt.FloatSz0, Powers()]:
    r"""Density of a uniform acceleration, which is zero.

    It is zero, so it does not need `p["G"]`.

    Without runtime typechecking a leading batch of points also works, but it is
    not part of the contract.
    """
    return jnp.zeros(xyz.shape[:-1], dtype=xyz.dtype)  # type: ignore[no-any-return]


# Derived quantities, built from the kernels above.
gradient = cartesian_gradient(potential, powers=Powers(other=1))
hessian = cartesian_hessian(potential, powers=Powers(length=1, other=1))
