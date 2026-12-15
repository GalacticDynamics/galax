"""Triaxial transformation on a potential."""

__all__ = ["TriaxialInThePotential"]

import functools as ft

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


class TriaxialInThePotential(AbstractTransformedPotential):
    r"""Triaxiality in the Potential (not density).

    This is a transformation of the potential, not the density. The
    transformation is done by scaling the position coordinates then evaluating
    the potential at the transformed coordinates. Two ratios are used to scale
    the coordinates:

    - `y_over_x`: the ratio of the y-axis to the x-axis.
    - `z_over_x`: the ratio of the z-axis to the x-axis.

    This is applied as

    $$
        \Phi'(x, y, z) = \Phi(x, y / a_{y/x}, z / a_{z/x})
    $$

    So a `y_over_x` of 2 means that the y-axis is twice as long as the x-axis,
    which is achieved by shifting the y coordinate to twice its value.

    Note that as with all parameters in `galax`, the triaxiality ratios can be
    time dependent.

    Example
    -------
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.potential as gp

    >>> opot = gp.KeplerPotential(1e12, units="galactic")
    >>> xpot = gp.TriaxialInThePotential(opot, y_over_x=2.0)

    >>> x = u.Q([1, 0, 0], "kpc")
    >>> y = u.Q([0, 1, 0], "kpc")
    >>> t = u.Q(0, "Gyr")

    >>> opot.potential(x, t) == xpot.potential(x, t)
    Q(True, '')

    >>> opot.potential(y, t)
    Q(-4.49850215, 'kpc2 / Myr2')

    >>> xpot.potential(y, t)
    Q(-8.9970043, 'kpc2 / Myr2')

    >>> opot.potential(y / 2, t) == xpot.potential(y, t)
    Q(True, '')

    """

    #: the original potential
    base_potential: AbstractPotential

    y_over_x: AbstractParameter = ParameterField(  # type: ignore[assignment]
        default=u.StaticQuantity(1, ""),
        dimensions="dimensionless",
        doc="ratio of the y-axis to the x-axis",
    )

    z_over_x: AbstractParameter = ParameterField(  # type: ignore[assignment]
        default=u.StaticQuantity(1, ""),
        dimensions="dimensionless",
        doc="ratio of the z-axis to the x-axis",
    )

    @property
    def symmetry(self) -> Symmetry:
        """The base's plane reflections, the only symmetries axis scaling keeps."""
        return from_invariances(
            invariances(self.base_potential.symmetry)
            & {"x_reflection", "y_reflection", "z_reflection"}
        )

    @property
    def time_symmetry(self) -> TimeSymmetry:
        """`TimeSymmetry.STATIC` for a static base and constant axis ratios.

        Anything else is `TimeSymmetry.NONE`. A stretch along fixed axes skews
        the axis a rotating base turns about, so a rotating base is not kept.
        """
        static = (
            self.base_potential.time_symmetry is TimeSymmetry.STATIC
            and _fields_time_symmetry(self) is TimeSymmetry.STATIC
        )
        return TimeSymmetry.STATIC if static else TimeSymmetry.NONE

    @ft.partial(jax.jit)
    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        xyz = ustrip_float(self.units["length"], xyz)
        # Transform the position
        p = self.params(t)
        xyz = xyz.at[..., 1].divide(p["y_over_x"].astype(xyz.dtype))
        xyz = xyz.at[..., 2].divide(p["z_over_x"].astype(xyz.dtype))

        # Evaluate the potential energy at the transformed position, time.
        return self.base_potential._potential(xyz, t)  # noqa: SLF001
