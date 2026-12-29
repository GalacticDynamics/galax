"""Densities."""

__all__ = ["AbstractSingleDensity", "DensityOf", "density_of"]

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
    `galax.potential.density_of` returns a built-in potential's paired density
    class instead, where it has one.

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


# The potentials with a density class of their own, potential class -> density
# class, with the same parameter names. galax.potential._src.solvers.register
# fills it in.
_DENSITY_CLASSES: dict[type[AbstractPotential], type[AbstractSingleDensity]] = {}


@dispatch
def density_of(pot: AbstractPotential, /) -> AbstractDensity:
    r"""Return the density of a potential, as its paired density class if any.

    For a built-in potential paired with a density class, such as
    `galax.potential.NFWPotential` and `galax.potential.NFWDensity`, it returns
    that class with the same parameter objects, time-dependent ones included,
    and the same units. For any other potential, composites included, it
    returns `galax.potential.DensityOf`, which wraps the potential. Both have
    the potential's density. A `galax.potential.solve` of a
    `galax.potential.PotentialProblem` of the density class under the law
    `galax.potential.solvers.Newtonian`, the default, returns the potential's
    class. `galax.potential.ZhaoPotential` is not paired: for
    $\beta \le 2$ it does not go to 0 far away, so a solve of
    `galax.potential.ZhaoDensity` cannot return it.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(15, "kpc"),
    ...                       units="galactic")
    >>> rho = gp.density_of(pot)
    >>> type(rho).__name__
    'NFWDensity'

    >>> xyz = u.Q([8.0, 0.0, 0.0], "kpc")
    >>> t = u.Q(0, "Gyr")
    >>> bool(rho.density(xyz, t) == pot.density(xyz, t))
    True

    A potential with no density class gets a `galax.potential.DensityOf`:

    >>> pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
    >>> type(gp.density_of(pot)).__name__
    'DensityOf'

    """
    cls = _DENSITY_CLASSES.get(type(pot))
    if cls is None:
        return DensityOf(pot)
    return cls(**pot.param_objs, units=pot.units)
