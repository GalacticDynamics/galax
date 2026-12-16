"""Densities."""

__all__ = ["AbstractSingleDensity", "DensityOf"]

from dataclasses import KW_ONLY

from types import MappingProxyType
from typing import Any, ClassVar, final

import equinox as eqx
from plum import dispatch

import unxt as u

import galax.potential.custom_types as gt
from .base import (
    AbstractDensity,
    AbstractPotential,
    _all_constant,
    _convert_fields,
    _eval_fields,
    _rebuild_param_objs,
)
from .params.attr import ParamObjsAttribute
from .symmetry import SpatialSymmetry, TimeSymmetry


class AbstractSingleDensity(AbstractDensity):
    """Abstract base class for densities with parameters.

    The parameters are declared as `~galax.potential.params.ParameterField`, as
    on a potential, and `params` evaluates them. A density has no constants, so
    unlike a potential's, ``params`` has no ``"G"``.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> rho = gp.HernquistDensity(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5000, "pc"),
    ...                           units="galactic")
    >>> sorted(rho.params(0.0))
    ['m_tot', 'r_s']

    The parameters are converted to the unit system of the density:

    >>> rho.params(0.0, ustrip=False)["r_s"]
    Q(5., 'kpc')

    """

    _: KW_ONLY
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Initialize the subclass."""
        super().__init_subclass__(**kwargs)

        _rebuild_param_objs(cls)

    def __post_init__(self) -> None:
        _convert_fields(self)

    @property
    def time_symmetry(self) -> TimeSymmetry:
        """`TimeSymmetry.STATIC` when every parameter is a `Constant`."""
        return TimeSymmetry.STATIC if _all_constant(self) else TimeSymmetry.NONE

    param_objs: ClassVar = ParamObjsAttribute(MappingProxyType({}))

    def params(self, t: Any, /, *, ustrip: bool = True) -> dict[str, Any]:
        """Evaluate the parameters at time ``t``.

        See `galax.potential.params.eval_params`.
        """
        return eval_params(self, t, ustrip=ustrip)


@dispatch
def eval_params(
    dens: AbstractSingleDensity, t: Any, /, *, ustrip: bool = True
) -> dict[str, Any]:
    """Evaluate the parameters of a density at time ``t``.

    The same as for a potential, but with no ``"G"``: a density has no
    constants.
    """
    return _eval_fields(dens, t, ustrip=ustrip)


@final
class DensityOf(AbstractDensity):
    """The density of a potential, read from the potential's own ``_density``.

    The units, the symmetry and the time symmetry are the potential's. It
    covers every potential, including those with no density class of their own.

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

    >>> rho.spatial_symmetry
    <SpatialSymmetry.SPHERICAL: 'spherical'>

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
    def spatial_symmetry(self) -> SpatialSymmetry:
        """The symmetry of the potential."""
        return self.potential.spatial_symmetry

    @property
    def time_symmetry(self) -> TimeSymmetry:
        """The time symmetry of the potential."""
        return self.potential.time_symmetry

    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        return self.potential._density(xyz, t)  # type: ignore[no-any-return]  # noqa: SLF001
