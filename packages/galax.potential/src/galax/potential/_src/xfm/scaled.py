"""A potential multiplied by a function of time."""

__all__ = ["ScaledPotential"]

import functools as ft

from typing import final

import jax

import quaxed.numpy as jnp

import galax.potential.custom_types as gt
from .base import AbstractTransformedPotential
from galax.potential._src.base import AbstractPotential, _all_constant
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.symmetry import SpatialSymmetry, TimeSymmetry


@final
class ScaledPotential(AbstractTransformedPotential):
    r"""A potential multiplied by a dimensionless function of time.

    $$
        \Phi(x, t) = s(t)\, \Phi_\mathrm{base}(x, t)
    $$

    The gradient, Hessian, Laplacian and density are the base's own, scaled in
    the same way. Use it to grow or remove a potential whose strength isn't a
    single mass parameter, such as a multipole expansion.

    It has the base's spatial symmetry. With a
    `galax.potential.params.Constant` scale it also keeps the base's time
    symmetry; any other scale makes it `galax.potential.TimeSymmetry.NONE`.

    Parameters
    ----------
    base_potential : `galax.potential.AbstractPotential`
        The potential that is scaled.
    scale : `galax.potential.params.AbstractParameter`
        The dimensionless scale $s(t)$: a number, a dimensionless Quantity or a
        parameter, such as a `galax.potential.params.Custom` of a function.

    Examples
    --------
    A bar that grows smoothly from nothing to its full strength in 2 Gyr:

    >>> import unxt as u
    >>> import galax.potential as gp

    >>> bar = gp.TriaxialHernquistPotential(m_tot=u.Q(1e10, "Msun"),
    ...     r_s=u.Q(2, "kpc"), q1=0.4, q2=0.3, units="galactic")
    >>> ramp = gp.params.QuinticRamp(t_start=u.Q(0, "Gyr"), t_end=u.Q(2, "Gyr"))
    >>> pot = gp.ScaledPotential(bar, scale=ramp)

    >>> x = u.Q([3.0, 0.0, 0.0], "kpc")
    >>> pot.potential(x, u.Q(1, "Gyr")) / bar.potential(x, u.Q(1, "Gyr"))
    Q(0.5, '')
    >>> pot.potential(x, u.Q(3, "Gyr")) / bar.potential(x, u.Q(3, "Gyr"))
    Q(1., '')

    """

    base_potential: AbstractPotential
    """The potential that is scaled."""

    scale: AbstractParameter = ParameterField(  # type: ignore[assignment]
        dimensions="dimensionless", doc="the factor that multiplies the base"
    )

    @property
    def spatial_symmetry(self) -> SpatialSymmetry:
        """The base's symmetry."""
        return self.base_potential.spatial_symmetry

    @property
    def time_symmetry(self) -> TimeSymmetry:
        """The base's time symmetry when the scale is constant, else `NONE`."""
        if not _all_constant(self):
            return TimeSymmetry.NONE
        return self.base_potential.time_symmetry

    @ft.partial(jax.jit)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        return self.params(t)["scale"] * self.base_potential._potential(xyz, t)  # type: ignore[no-any-return]  # noqa: SLF001

    # Point by point, as `AbstractPotential`'s derivatives are: a base's own
    # method may not take a different time for each point.

    @ft.partial(jnp.vectorize, excluded=(0,), signature="(3),()->(3)")
    @ft.partial(jax.jit)
    def _gradient(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz3:
        return self.params(t)["scale"] * self.base_potential._gradient(xyz, t)  # type: ignore[no-any-return]  # noqa: SLF001

    @ft.partial(jnp.vectorize, excluded=(0,), signature="(3),()->(3,3)")
    @ft.partial(jax.jit)
    def _hessian(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz33:
        return self.params(t)["scale"] * self.base_potential._hessian(xyz, t)  # type: ignore[no-any-return]  # noqa: SLF001

    @ft.partial(jnp.vectorize, excluded=(0,), signature="(3),()->()")
    @ft.partial(jax.jit)
    def _laplacian(self, xyz: gt.BBtQorVSz3, /, t: gt.BBtQorVSz0) -> gt.BBtSz0:
        return self.params(t)["scale"] * self.base_potential._laplacian(xyz, t)  # type: ignore[no-any-return]  # noqa: SLF001

    @ft.partial(jnp.vectorize, excluded=(0,), signature="(3),()->()")
    @ft.partial(jax.jit)
    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        return self.params(t)["scale"] * self.base_potential._density(xyz, t)  # type: ignore[no-any-return]  # noqa: SLF001
