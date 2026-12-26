"""Private module that defines `NullPotential` and its functions.

The public API is `galax.potential.null`.
"""

__all__ = [
    # class
    "NullPotential",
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

from typing import Annotated, Any, final

import equinox as eqx
import jax

import quaxed.numpy as jnp
import unxt as u
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from galax.potential._src.base import default_constants
from galax.potential._src.base_single import AbstractSinglePotential
from galax.potential._src.powers import Powers
from galax.potential._src.symmetry import SpatialSymmetry


@final
class NullPotential(AbstractSinglePotential):
    r"""Null potential, i.e. no potential.

    The potential, and everything derived from it, is zero everywhere:
    $\Phi = 0$ and $\rho = 0$. The class is spherical, and the
    functions in `galax.potential.null` return zeros of the shape and dtype of
    their input.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.NullPotential()
    >>> pot
    NullPotential(
      constants=ImmutableMap({'G': ...})
    )

    >>> q = u.Q([1, 0, 0], "kpc")
    >>> t = u.Q(0, "Gyr")
    >>> pot.potential(q, t)
    Q(0., 'kpc2 / Myr2')

    """

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(
        default=u.unitsystems.galactic, converter=u.unitsystem, static=True
    )
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )

    spatial_symmetry = SpatialSymmetry.SPHERICAL
    """`SpatialSymmetry.SPHERICAL`: the density depends only on $r$."""

    # Every method is a constant zero of the shape of the input, written for a
    # batch: the nbody runtime-typecheck test calls the class on a batch of points
    # under the beartype hook, which rejects the one-point module functions.
    @ft.partial(jax.jit, inline=True)
    def _potential(self, q: gt.BBtQorVSz3, _: Any, /) -> gt.BBtSz0:
        return jnp.zeros(q.shape[:-1], dtype=q.dtype)  # type: ignore[no-any-return]

    @ft.partial(jax.jit, inline=True)
    def _density(self, xyz: gt.BBtQorVSz3, _: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        """See `density`."""
        return jnp.zeros(xyz.shape[:-1], dtype=xyz.dtype)  # type: ignore[no-any-return]

    @ft.partial(jax.jit, inline=True)
    def _laplacian(self, xyz: gt.BBtQorVSz3, /, _: gt.BBtQorVSz0) -> gt.BBtFloatSz0:
        """See `laplacian`."""
        return jnp.zeros(xyz.shape[:-1], dtype=xyz.dtype)  # type: ignore[no-any-return]

    @ft.partial(jax.jit, inline=True)
    def _gradient(self, q: gt.BBtQorVSz3, /, _: gt.BBtQorVSz0) -> gt.BBtSz3:
        """See `gradient`."""
        _result = jnp.zeros(q.shape[:-1] + (3,), dtype=q.dtype)
        return _result  # type: ignore[no-any-return]

    @ft.partial(jax.jit, inline=True)
    def _hessian(self, q: gt.BBtQorVSz3, _: gt.BBtQorVSz0, /) -> gt.BBtSz33:
        """See `hessian`."""
        _result = jnp.zeros(q.shape[:-1] + (3, 3), dtype=q.dtype)
        return _result  # type: ignore[no-any-return]


# ====================================================================
# Every function is zero, in the shape of its input, and it takes the same
# arguments as the function of that name in the other spherical modules, so that
# `galax.potential.null` can stand in for them.


@ft.partial(jax.jit)
def _zero(p: gt.Params, r: gt.Sz0, /) -> Annotated[gt.Sz0, Powers()]:  # noqa: ARG001
    r"""Return exactly zero, with the shape of `r`."""
    return jnp.zeros_like(r)  # type: ignore[no-any-return]


# The six radial functions are the same zero.
potential = density = laplacian = mass_enclosed = dpotential_dr = _zero
d2potential_dr2 = _zero


@ft.partial(jax.jit)
def gradient(p: gt.Params, xyz: gt.Sz3, /) -> Annotated[gt.Sz3, Powers()]:  # noqa: ARG001
    r"""Gradient of the null potential: zeros, with the shape of `xyz`.

    Without runtime typechecking a leading batch of points also works, but it is
    not part of the contract.
    """
    return jnp.zeros_like(xyz)  # type: ignore[no-any-return]


@ft.partial(jax.jit)
def hessian(p: gt.Params, xyz: gt.Sz3, /) -> Annotated[gt.Sz33, Powers()]:  # noqa: ARG001
    r"""Hessian of the null potential: zeros, of shape `(3, 3)` for one point.

    Without runtime typechecking a leading batch of points also works, but it is
    not part of the contract.
    """
    return jnp.zeros((*xyz.shape, 3), dtype=xyz.dtype)  # type: ignore[no-any-return]
