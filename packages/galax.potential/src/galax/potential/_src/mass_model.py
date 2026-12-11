"""The base class shared by potentials and densities."""

__all__ = ["AbstractMassModel"]

import abc
from dataclasses import KW_ONLY

from typing import TYPE_CHECKING, Any

import equinox as eqx

import unxt as u

from .symmetry import Symmetry


class AbstractMassModel(eqx.Module):
    """Abstract base class for potentials and densities, f(x, t).

    It declares only what they share: how to evaluate the model, its unit
    system and its symmetry.

    Examples
    --------
    A subclass defines ``__call__`` and holds a unit system. A class-level
    ``symmetry`` written as a string (or `None`) becomes a `Symmetry` when the
    class is defined, so a misspelling fails there:

    >>> import equinox as eqx
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> class Toy(gp.AbstractMassModel):
    ...     units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)
    ...     symmetry = "spherical"
    ...
    ...     def __call__(self, xyz, t):
    ...         return jnp.exp(-jnp.sum(xyz**2, axis=-1))

    >>> Toy.symmetry
    <Symmetry.SPHERICAL: 'spherical'>

    >>> model = Toy(units="galactic")
    >>> model.symmetry
    <Symmetry.SPHERICAL: 'spherical'>
    >>> model(jnp.asarray([1.0, 0.0, 0.0]), 0.0)
    Array(0.36787944, dtype=float64)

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

    @property
    def symmetry(self) -> Symmetry:
        """The symmetry this model asserts about itself.

        Defaults to `Symmetry.NONE`, no symmetry asserted. Subclasses override
        this to declare more, which lets callers pass inputs that are only
        well defined under that symmetry (e.g. a `coordinax.vecs.RadialPos`).
        A class attribute may be written as a plain string or `None`; it is
        converted to a `Symmetry` when the class is defined.
        """
        return Symmetry.NONE

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        # A class-level ``symmetry`` written as a string (or the `None` alias)
        # becomes a `Symmetry`, so a typo fails here rather than quietly
        # comparing unequal later. Properties (composites, wrappers) and
        # dataclass fields (`MultipoleProfilePotential`'s, with its own
        # converter) are not strings and are left alone.
        symmetry = cls.__dict__.get("symmetry", ...)
        if symmetry is None or isinstance(symmetry, str):
            type(cls).__setattr__(cls, "symmetry", Symmetry(symmetry))  # type: ignore[arg-type]
