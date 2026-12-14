"""Densities."""

__all__ = ["DensityOf"]

from typing import final

import unxt as u

import galax.potential.custom_types as gt
from .base import AbstractDensity, AbstractPotential
from .symmetry import Symmetry


@final
class DensityOf(AbstractDensity):
    """The density of a potential, read from the potential's own ``_density``.

    The units and the symmetry are the potential's. It covers every potential,
    including those with no density class of their own.

    Parameters
    ----------
    potential : `galax.potential.AbstractPotential`
        The potential.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(15, "kpc"),
    ...                       units="galactic")
    >>> rho = gp.DensityOf(pot)

    >>> rho.symmetry
    <Symmetry.SPHERICAL: 'spherical'>

    >>> xyz = u.Q([8.0, 0.0, 0.0], "kpc")
    >>> t = u.Q(0, "Gyr")
    >>> bool(rho.density(xyz, t) == pot.density(xyz, t))
    True

    """

    potential: AbstractPotential

    @property
    def units(self) -> u.AbstractUnitSystem:
        """The unit system of the potential."""
        return self.potential.units

    @property
    def symmetry(self) -> Symmetry:
        """The symmetry of the potential."""
        return self.potential.symmetry

    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        return self.potential._density(xyz, t)  # type: ignore[no-any-return]  # noqa: SLF001
