"""Wrapper to add frame operations to a potential."""

__all__ = ["TransformedPotential", "time_symmetry_kept"]


from dataclasses import replace

from typing import Any, TypeAlias, final

import equinox as eqx
from plum import dispatch

import coordinax.ops as cxo
import unxt as u

import galax.potential.custom_types as gt
from .base import AbstractTransformedPotential
from galax.potential._src.base import AbstractPotential
from galax.potential._src.symmetry import TimeSymmetry


@final
class TransformedPotential(AbstractTransformedPotential):
    """Transformation of the potential.

    Examples
    --------
    In this example, we create a triaxial Hernquist potential and apply a few
    coordinate transformations.

    >>> import unxt as u
    >>> import coordinax as cx
    >>> import galax.coordinates as gc
    >>> import galax.potential as gp
    >>> from unxt.quantity import AllowValue

    Now we define a triaxial Hernquist potential with a time-dependent mass:

    >>> mfunc = gp.params.Custom(lambda t: u.Q(1e12 * (1 + u.ustrip(AllowValue, "Gyr", t) / 10), "Msun"))
    >>> pot = gp.TriaxialHernquistPotential(m_tot=mfunc, r_s=1,
    ...                                     q1=1, q2=0.5, units="galactic")

    Let's see the triaxiality of the potential:

    >>> t = u.Q(0, "Gyr")
    >>> w1 = gc.PhaseSpaceCoordinate(q=u.Q([1, 0, 0], "kpc"),
    ...                              p=u.Q([0, 1, 0], "km/s"),
    ...                              t=t)

    The triaxiality can be seen in the potential energy of the three positions:

    >>> pot.potential(w1)
    Q(-2.24925108, 'kpc2 / Myr2')

    >>> q = u.Q([0, 1, 0], "kpc")
    >>> pot.potential(q, t)
    Q(-2.24925108, 'kpc2 / Myr2')

    >>> q = u.Q([0, 0, 1], "kpc")
    >>> pot.potential(q, t)
    Q(-1.49950072, 'kpc2 / Myr2')

    Let's apply a spatial translation to the potential:

    >>> op1 = cx.ops.GalileanSpatialTranslation.from_([3, 0, 0], "kpc")
    >>> op1
    GalileanSpatialTranslation(CartesianPos3D( ... ))

    >>> xpot1 = gp.TransformedPotential(base_potential=pot, xop=op1)
    >>> xpot1
    TransformedPotential(
      base_potential=TriaxialHernquistPotential( ... ),
      xop=GalileanSpatialTranslation(CartesianPos3D( ... ))
    )

    Now the potential energy is different because the potential has been
    translated by 3 kpc in the x-direction:

    >>> xpot1.potential(w1)
    Q(-1.49950072, 'kpc2 / Myr2')

    This is the same as evaluating the untranslated potential at [-2, 0, 0] kpc:

    >>> q = u.Q([-2, 0, 0], "kpc")
    >>> pot.potential(q, u.Q(0, "Gyr"))
    Q(-1.49950072, 'kpc2 / Myr2')

    We can also apply a time translation to the potential:

    >>> op2 = cx.ops.GalileanTranslation.from_([1_000, 0, 0, 0], "kpc")
    >>> op2.translation.t.uconvert("Myr")  # doctest: +SKIP
    Q(3.26156378, 'Myr')

    >>> xpot2 = gp.TransformedPotential(base_potential=pot, xop=op2)

    We can see that the potential energy is the same as before, since we have
    been evaluating the potential at ``w1.t=t=0``:

    >>> xpot2.potential(w1)
    Q(-2.24851747, 'kpc2 / Myr2')

    But if we evaluate the potential at a different time, the potential energy
    will be different:

    >>> from dataclasses import replace
    >>> w2 = replace(w1, t=u.Q(10, "Myr"))
    >>> xpot2.potential(w2)
    Q(-2.25076672, 'kpc2 / Myr2')

    Now let's boost the potential by 200 km/s in the y-direction:

    >>> op3 = cx.ops.GalileanBoost.from_([0, 200, 0], "km/s")
    >>> op3
    GalileanBoost(CartesianVel3D( ... ))

    >>> xpot3 = gp.TransformedPotential(base_potential=pot, xop=op3)
    >>> xpot3.potential(w2)
    Q(-1.37421204, 'kpc2 / Myr2')

    Alternatively we can rotate the potential by 90 degrees about the y-axis:

    >>> import quaxed.numpy as jnp
    >>> op4 = cx.ops.GalileanRotation.from_euler("y", u.Q(90, "deg"))
    >>> op4
    GalileanRotation(rotation=f64[3,3])

    >>> xpot4 = gp.TransformedPotential(base_potential=pot, xop=op4)
    >>> xpot4.potential(w1)
    Q(-1.49950072, 'kpc2 / Myr2')

    >>> q = u.Q([0, 0, 1], "kpc")
    >>> xpot4.potential(q, t)
    Q(-2.24925108, 'kpc2 / Myr2')

    If you look all the way back to the first examples, you will see that the
    potential energy at [1, 0, 0] and [0, 0, 1] have swapped, as expected for a
    90 degree rotation about the y-axis!

    Lastly, we can apply a sequence of transformations to the potential. There
    are two ways to do this. The first is to create a pre-defined composite
    operator, like a :class:`~galax.coordinates.ops.GalileanOperator`:

    >>> op5 = cx.ops.GalileanOperator(rotation=op4, translation=op2, velocity=op3)
    >>> op5
    GalileanOperator(
      rotation=GalileanRotation(rotation=f64[3,3]),
      translation=GalileanTranslation(...),
      velocity=GalileanBoost(...)
    )

    >>> xpot5 = gp.TransformedPotential(base_potential=pot, xop=op5)
    >>> xpot5.potential(w2)
    Q(-1.16598068, 'kpc2 / Myr2')

    The second way is to create a custom sequence of operators. In this case we
    will make a sequence that mimics the previous example:

    >>> op6 = op4 | op2 | op3
    >>> xpot6 = gp.TransformedPotential(base_potential=pot, xop=op6)
    >>> xpot6.potential(w2)
    Q(-1.16598068, 'kpc2 / Myr2')

    We've seen that the potential can be time-dependent, but so far the
    operators have been Galilean. Let's fix the time-dependent mass of the
    potential but make the frame operator time-dependent in a more interesting
    way. We will also exaggerate the triaxiality of the potential to make the
    effect of the rotation more obvious:

    >>> pot2 = gp.TriaxialHernquistPotential(m_tot=u.Q(1e12, "Msun"),
    ...     r_s=u.Q(1, "kpc"), q1=0.1, q2=0.1, units="galactic")

    >>> op7 = gc.ops.ConstantRotationZOperator(Omega_z=u.Q(90, "deg/Gyr"))
    >>> xpot7 = gp.TransformedPotential(base_potential=pot2, xop=op7)

    The potential energy at a given position will change with time:

    >>> xpot7.potential(w1).value  # t=0 Gyr
    Array(-2.24925108, dtype=float64)
    >>> xpot7.potential(w2).value  # t=1 Gyr
    Array(-2.23568166, dtype=float64)

    """  # noqa: E501

    base_potential: AbstractPotential

    xop: cxo.AbstractOperator = eqx.field(default=cxo.Identity())
    """Transformation to reference frame of the potential.

    The default is no transformation, ie the coordinates are specified in the
    'simulation' frame.

    """

    @property
    def time_symmetry(self) -> TimeSymmetry:
        """The base's time symmetry, as far as the operator keeps it.

        See `time_symmetry_kept` for the rules.

        Examples
        --------
        >>> import unxt as u
        >>> import coordinax as cx
        >>> import galax.potential as gp

        >>> pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
        >>> op = cx.ops.GalileanSpatialTranslation.from_([3, 0, 0], "kpc")
        >>> gp.TransformedPotential(pot, op).time_symmetry
        <TimeSymmetry.STATIC: 'static'>

        A boost moves the potential over time:

        >>> op = cx.ops.GalileanBoost.from_([0, 200, 0], "km/s")
        >>> gp.TransformedPotential(pot, op).time_symmetry
        <TimeSymmetry.NONE: 'none'>

        """
        return time_symmetry_kept(self.xop, self.base_potential)  # type: ignore[no-any-return]

    def _potential(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz0:
        """Compute the potential energy at the given position(s).

        This method applies the operators to the coordinates and then evaluates
        the potential energy at the transformed coordinates.

        Parameters
        ----------
        q : Array[float, (3,)]
            The position(s) at which to compute the potential energy.
        t : float
            The time at which to compute the potential energy.

        Returns
        -------
        Array[float, (...)]
            The potential energy at the given position(s).

        """
        # Make inverse operator  # TODO: pre-compute and cache
        inv = self.xop.inverse
        # Transform the position, time.
        xyz = u.Q.from_(xyz, self.units["length"])  # TODO: no munge
        t = u.Q.from_(t, self.units["time"])  # TODO: no munge
        tp, qp = inv(t, xyz)
        # Evaluate the potential energy at the transformed position, time.
        return self.base_potential._potential(qp, tp)  # noqa: SLF001


#####################################################################


@dispatch
def simplify_op(pot: TransformedPotential, /) -> TransformedPotential:
    """Simplify the operators in a TransformedPotential.

    Examples
    --------
    >>> import unxt as u
    >>> import coordinax as cx
    >>> import galax.coordinates as gc
    >>> import galax.potential as gp

    >>> pot = gp.KeplerPotential(1e12, units="galactic")
    >>> op = cx.ops.GalileanRotation.from_euler("z", u.Q(0, "deg"))
    >>> xpot = gp.TransformedPotential(pot, op)
    >>> xpot
    TransformedPotential(
      base_potential=KeplerPotential( ... ),
      xop=GalileanRotation(rotation=f64[3,3])
    )

    >>> cx.ops.simplify_op(xpot)
    TransformedPotential(
      base_potential=KeplerPotential( ... ),
      xop=Identity()
    )

    """
    return replace(pot, xop=cxo.simplify_op(pot.xop))  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Time symmetry kept by an operator. Decided from the operator's type only,
# never from its values. Rules for new operators are added by dispatch.

# Operators whose action on positions does not depend on time. They keep a
# static base static, but may move the z-axis, so a rotating base is not kept.
# A `GalileanTranslation` also shifts time, which doesn't matter to a static
# base.
_StaticMap: TypeAlias = (
    cxo.GalileanRotation | cxo.GalileanSpatialTranslation | cxo.GalileanTranslation
)


@dispatch
def time_symmetry_kept(xop: cxo.AbstractOperator, base: Any, /) -> TimeSymmetry:  # noqa: ARG001
    """Return the time symmetry of ``base`` transformed by ``xop``.

    ``base`` is a potential or density. With no rule for the operator, this is
    `galax.potential.TimeSymmetry.NONE`. That includes the boosts, and so a
    `coordinax.ops.GalileanOperator`, which always carries a boost, even a
    zero one.

    Examples
    --------
    >>> import unxt as u
    >>> import coordinax as cx
    >>> import galax.potential as gp
    >>> from galax.potential._src.xfm.xop import time_symmetry_kept

    >>> pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
    >>> time_symmetry_kept(cx.ops.GalileanBoost.from_([0, 200, 0], "km/s"), pot)
    <TimeSymmetry.NONE: 'none'>

    """
    return TimeSymmetry.NONE


@dispatch
def time_symmetry_kept(xop: cxo.Identity, base: Any, /) -> TimeSymmetry:  # noqa: ARG001
    """Return the base's time symmetry, which the identity keeps.

    >>> import unxt as u
    >>> import coordinax as cx
    >>> import galax.potential as gp
    >>> from galax.potential._src.xfm.xop import time_symmetry_kept

    >>> pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
    >>> time_symmetry_kept(cx.ops.Identity(), pot)
    <TimeSymmetry.STATIC: 'static'>

    """
    return base.time_symmetry


@dispatch
def time_symmetry_kept(xop: _StaticMap, base: Any, /) -> TimeSymmetry:  # noqa: ARG001
    """Return `STATIC` for a static base: a fixed rotation or translation keeps it.

    Anything else is `galax.potential.TimeSymmetry.NONE`. A rotating base is not
    kept, because the operator may move the z-axis, even a rotation that
    happens to be about z: telling would mean reading the matrix.

    >>> import unxt as u
    >>> import coordinax as cx
    >>> import galax.potential as gp
    >>> from galax.potential._src.xfm.xop import time_symmetry_kept

    >>> pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
    >>> op = cx.ops.GalileanRotation.from_euler("x", u.Q(30, "deg"))
    >>> time_symmetry_kept(op, pot)
    <TimeSymmetry.STATIC: 'static'>

    """
    static = base.time_symmetry is TimeSymmetry.STATIC
    return TimeSymmetry.STATIC if static else TimeSymmetry.NONE


@dispatch
def time_symmetry_kept(xop: cxo.Pipe, base: Any, /) -> TimeSymmetry:
    """Return `STATIC` for a static base and a pipe of fixed rotations and translations.

    Anything else is `galax.potential.TimeSymmetry.NONE`.

    >>> import unxt as u
    >>> import coordinax as cx
    >>> import galax.potential as gp
    >>> from galax.potential._src.xfm.xop import time_symmetry_kept

    >>> pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
    >>> op = (cx.ops.GalileanRotation.from_euler("x", u.Q(30, "deg"))
    ...       | cx.ops.GalileanSpatialTranslation.from_([3, 0, 0], "kpc"))
    >>> time_symmetry_kept(op, pot)
    <TimeSymmetry.STATIC: 'static'>

    """
    # ponytail: only fixed maps compose here. Asking each operator's rule about
    # the original base would be wrong once a rule depends on the base's
    # spatial symmetry (a rotation about z after a tilt), so that needs a fold.
    static = base.time_symmetry is TimeSymmetry.STATIC and all(
        isinstance(op, cxo.Identity | _StaticMap) for op in xop.operators
    )
    return TimeSymmetry.STATIC if static else TimeSymmetry.NONE
