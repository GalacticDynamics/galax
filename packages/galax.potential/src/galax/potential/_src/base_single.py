__all__ = ["AbstractSinglePotential", "LaplacianFromDensityMixin"]

import functools as ft
from dataclasses import KW_ONLY

import equinox as eqx
import jax

import quaxed.numpy as jnp
import unxt as u
from xmmutablemap import ImmutableMap

import galax.potential.custom_types as gt
from .base import AbstractPotential, _all_constant, default_constants
from .symmetry import TimeSymmetry


class AbstractSinglePotential(AbstractPotential):
    """Abstract base class for all potential objects.

    Its time symmetry is `galax.potential.TimeSymmetry.STATIC` when every
    parameter is a `galax.potential.params.Constant`, and
    `galax.potential.TimeSymmetry.NONE` otherwise. A subclass whose own code
    uses the time ``t`` directly, not only through `params`, must override
    ``time_symmetry`` to say it is not static.
    """

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
    constants: ImmutableMap[str, u.AbstractQuantity] = eqx.field(
        default=default_constants, converter=ImmutableMap
    )

    def __post_init__(self) -> None:
        self._apply_unitsystem()

    @property
    def time_symmetry(self) -> TimeSymmetry:
        """`TimeSymmetry.STATIC` when every parameter is a `Constant`."""
        return TimeSymmetry.STATIC if _all_constant(self) else TimeSymmetry.NONE


class LaplacianFromDensityMixin(AbstractSinglePotential):
    """Mixin for potentials with a closed-form ``_density``.

    Provides ``_laplacian`` via Poisson's equation, ``laplacian(Phi) =
    4 pi G density``, which is exact and much cheaper than the default
    ``jax.hessian(potential)`` + trace. Mix in alongside
    ``AbstractSinglePotential`` on any potential that already overrides
    ``_density`` with a closed-form expression.
    """

    @ft.partial(jax.jit)
    def _laplacian(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        return 4 * jnp.pi * self.constants["G"].value * self._density(xyz, t)  # type: ignore[no-any-return]
