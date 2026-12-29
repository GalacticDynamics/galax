"""Orbit fields.

This is private API.

"""

__all__ = ["AbstractOrbitField"]

from jaxtyping import Array, PyTree
from typing import Any, ClassVar, override

from plum import dispatch

from .utils import parse_to_t_y
from galax.integrate import AbstractField


class AbstractOrbitField(AbstractField):
    """ABC for fields for computing orbits.

    Note that this provides a default implementation for the `terms` property,
    which is a jitted `diffrax.ODETerm` object. This is a convenience for the
    user and may be overridden, e.g. to support an SDE or other differential
    equation types.

    """

    #: Whether the field couples the elements of a batch, as an N-body field
    #: does. `galax.orbits.OrbitSolver` then solves the batch as one system.
    couples_batch: ClassVar[bool] = False

    @override  # specify the signature of the `__call__` method.
    @dispatch.abstract
    def __call__(self, *_: Any, **kw: Any) -> tuple[Any, Any]:
        raise NotImplementedError  # pragma: no cover

    @override
    @AbstractField.parse_inputs.dispatch  # type: ignore[attr-defined,misc]
    def parse_inputs(
        self: "AbstractOrbitField", *args: Any, ustrip: bool = True, **kwargs: Any
    ) -> tuple[Array, PyTree[Array]]:
        """Parse inputs for the field.

        TODO: consolidate with ``parse_to_t_y``.

        """
        del ustrip
        t0, y0 = parse_to_t_y(None, *args, ustrip=self.units, **kwargs)
        return t0, y0
