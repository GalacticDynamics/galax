"""Flattened transformation on a potential."""

__all__ = ["FlattenedInThePotential"]

from functools import partial

import jax

import unxt as u

import galax.potential.custom_types as gt
from .base import AbstractTransformedPotential
from galax.potential._src.base import AbstractPotential, _fields_time_symmetry
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.field import ParameterField
from galax.potential._src.symmetry import (
    Symmetry,
    TimeSymmetry,
    from_invariances,
    invariances,
)
from galax.potential._src.utils import ustrip_float


class FlattenedInThePotential(AbstractTransformedPotential):
    r"""Flattening in the Potential (not density).

    This is a transformation of the potential, not the density. The
    transformation is done by scaling the position coordinates then evaluating
    the potential at the transformed coordinates. This potential flattens the z-axis of
    the potential.

    - `q_z`: the scaling of the z-axis

    This is applied as

    $$
        \Phi'(x, y, z) = \Phi(x, y, z / a)
    $$

    So a `q_z` of 2 means that the z-axis is twice as long as the x- or y-axis.

    See also `galax.potential.TriaxialInThePotential` for a triaxial equivalent of this
    wrapper class.

    Example
    -------
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.potential as gp

    >>> opot = gp.HernquistPotential(1e12, 10.0, units="galactic")
    >>> xpot = gp.FlattenedInThePotential(opot, q_z=2.0)

    >>> x1 = u.Q([1, 0, 0], "kpc")
    >>> x2 = u.Q([0, 0, 1], "kpc")
    >>> t = u.Q(0, "Gyr")

    >>> opot.potential(x1, t) == xpot.potential(x1, t)
    Q(True, '')

    >>> opot.potential(x2, t)
    Q(-0.40895474, 'kpc2 / Myr2')

    >>> xpot.potential(x2, t)
    Q(-0.42842878, 'kpc2 / Myr2')

    >>> opot.potential(x2 / 2.0, t) == xpot.potential(x2, t)
    Q(True, '')

    """

    #: the original potential
    base_potential: AbstractPotential

    q_z: AbstractParameter = ParameterField(  # type: ignore[assignment]
        default=u.StaticQuantity(1, ""),
        dimensions="dimensionless",
        doc="ratio of the z-axis to the x- or y-axis (or cylindrical radius)",
    )

    @property
    def symmetry(self) -> Symmetry:
        """The base's symmetry, less any rotation that moves the z-axis.

        Scaling z keeps rotations about z and the plane reflections.
        """
        return from_invariances(
            invariances(self.base_potential.symmetry) - {"rotation"}
        )

    @property
    def time_symmetry(self) -> TimeSymmetry:
        """The base's time symmetry when ``q_z`` is constant, else `NONE`.

        Scaling z commutes with a rotation about z, so a rotating base stays
        rotating.
        """
        if _fields_time_symmetry(self) is TimeSymmetry.STATIC:
            return self.base_potential.time_symmetry
        return TimeSymmetry.NONE

    @partial(jax.jit)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        xyz = ustrip_float(self.units["length"], xyz)
        # Transform the position
        p = self.params(t)
        xyz = xyz.at[..., 2].divide(p["q_z"].astype(xyz.dtype))

        # Evaluate the potential energy at the transformed position, time.
        return self.base_potential._potential(xyz, t)  # noqa: SLF001
