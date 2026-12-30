"""The base class shared by potentials and densities."""

__all__ = ["AbstractMassModel"]

import abc
from dataclasses import KW_ONLY

from typing import TYPE_CHECKING, Any

import equinox as eqx
from plum import dispatch

import unxt as u

import galax.potential.custom_types as gt
from . import api
from .symmetry import SpatialSymmetry, TimeSymmetry


class AbstractMassModel(eqx.Module):
    """Abstract base class for potentials and densities, f(x, t).

    It declares only what they share: how to evaluate the model, its density,
    its unit system and its symmetry. A potential's density is the one Poisson's
    equation gives it.

    Examples
    --------
    A subclass defines ``__call__`` and ``_density``, holds a unit system and
    may declare a `SpatialSymmetry`. A class-level ``spatial_symmetry`` written
    as the equivalent string (or `None`) is also converted to a
    `SpatialSymmetry` when the class is defined, and a string ``time_symmetry``
    to a `TimeSymmetry`:

    >>> import equinox as eqx
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> class Toy(gp.AbstractMassModel):
    ...     units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
    ...     spatial_symmetry = gp.SpatialSymmetry.SPHERICAL
    ...
    ...     def _density(self, xyz, t, /):
    ...         return jnp.exp(-jnp.sum(xyz**2, axis=-1))
    ...
    ...     def __call__(self, xyz, t):
    ...         return self._density(xyz, t)

    >>> Toy.spatial_symmetry
    <SpatialSymmetry.SPHERICAL: 'spherical'>

    >>> model = Toy(units="galactic")
    >>> model.spatial_symmetry
    <SpatialSymmetry.SPHERICAL: 'spherical'>
    >>> model(jnp.asarray([1.0, 0.0, 0.0]), 0.0)
    Array(0.36787944, dtype=float64)

    `galax.potential.density` takes any mass model:

    >>> gp.density(model, jnp.asarray([1.0, 0.0, 0.0]), 0.0)
    Array(0.36787944, dtype=float64)

    `unxt.unitsystem_of` gives a model's unit system:

    >>> u.unitsystem_of(model) == u.unitsystems.galactic
    True

    """

    _: KW_ONLY
    units: eqx.AbstractVar[u.AbstractUnitSystem]
    """The unit system of the model."""

    if TYPE_CHECKING:
        # Keeps mypy from deriving `__init__(*, units)` for subclasses with their own.
        def __init__(self, *args: Any, **kwargs: Any) -> None: ...

    @abc.abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Evaluate the model."""
        raise NotImplementedError  # pragma: no cover

    @abc.abstractmethod
    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        """Compute the density at the given position(s).

        Parameters
        ----------
        xyz : Array[float, (*batch, 3)]
            The Cartesian position(s), as a bare array in the unit system of
            the model.
        t : Array[float, (*batch,)]
            The time(s), as a bare array in the unit system of the model.

        Returns
        -------
        rho : Array[float, (*batch,)]
            The density in the unit system of the model.
        """
        raise NotImplementedError  # pragma: no cover

    def density(self, *args: Any, **kwargs: Any) -> gt.BBtFloatSz0 | gt.BBtFloatQuSz0:
        """Compute the density at the given position(s).

        See `galax.potential.density` for the inputs it accepts.
        """
        return api.density(self, *args, **kwargs)

    @property
    def spatial_symmetry(self) -> SpatialSymmetry:
        """The symmetry this model asserts about itself.

        Defaults to `SpatialSymmetry.NONE`, no symmetry asserted. Subclasses override
        this to declare more, which lets callers pass inputs that are only
        well defined under that symmetry (e.g. a `coordinax.vecs.RadialPos`).
        """
        return SpatialSymmetry.NONE

    @property
    def time_symmetry(self) -> TimeSymmetry:
        """The symmetry in time this model asserts about itself.

        Defaults to `TimeSymmetry.NONE`, the safe answer: a call that passes no
        time then raises an error asking for one. Subclasses override this
        from the types of what they hold, never from values.
        """
        return TimeSymmetry.NONE

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        # A class-level ``spatial_symmetry`` written as a string (or the `None` alias)
        # becomes a `SpatialSymmetry`, so a typo fails here rather than quietly
        # comparing unequal later. Properties (composites, wrappers) and
        # dataclass fields (`MultipoleProfilePotential`'s, with its own
        # converter) are not strings and are left alone.
        symmetry = cls.__dict__.get("spatial_symmetry", ...)
        if symmetry is None or isinstance(symmetry, str):
            type(cls).__setattr__(cls, "spatial_symmetry", SpatialSymmetry(symmetry))  # type: ignore[arg-type]
        # Likewise ``time_symmetry``: left as a string, ``"static"`` would fail
        # every ``is TimeSymmetry.STATIC`` check and a typo would pass unseen.
        time_symmetry = cls.__dict__.get("time_symmetry")
        if isinstance(time_symmetry, str):
            type(cls).__setattr__(cls, "time_symmetry", TimeSymmetry(time_symmetry))


@dispatch
def unitsystem_of(obj: AbstractMassModel, /) -> u.AbstractUnitSystem:
    """Return the unit system of a potential or density."""
    return obj.units
