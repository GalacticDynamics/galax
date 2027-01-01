"""Potentials and densities moved by a coordinate operator."""

__all__ = [
    "AbstractTransformed",
    "TransformedDensity",
    "TransformedPotential",
    "invariances_kept",
    "rotation_matrix",
    "time_symmetry_kept",
]

import abc
import functools as ft
from dataclasses import replace

from jaxtyping import Array
from typing import TYPE_CHECKING, Any, TypeAlias, final

import equinox as eqx
import jax
from plum import dispatch

import coordinax.ops as cxo
import quaxed.numpy as jnp
import unxt as u

import galax.potential.custom_types as gt
from .base import AbstractTransformedPotential
from galax.potential._src.base import AbstractDensity, AbstractPotential
from galax.potential._src.mass_model import AbstractMassModel
from galax.potential._src.symmetry import (
    SpatialSymmetry,
    TimeSymmetry,
    from_invariances,
    invariances,
)


class AbstractTransformed(AbstractMassModel):
    """A mass model moved by a coordinate operator, ``f(x, t) = f_base(F_t^-1(t, x))``.

    The shared half of `galax.potential.TransformedPotential` and
    `galax.potential.TransformedDensity`. Their spatial and time symmetries
    come from rules written once per operator type, `invariances_kept` and
    `time_symmetry_kept`, which read the types of the operator and its
    parameters and never their values.
    """

    xop: eqx.AbstractVar[cxo.AbstractOperator]
    """The operator that moves the base. It is active: it moves points."""

    if TYPE_CHECKING:
        # As on `AbstractMassModel`: the subclasses' own fields make `__init__`.
        def __init__(self, *args: Any, **kwargs: Any) -> None: ...

    @property
    @abc.abstractmethod
    def base(self) -> AbstractMassModel:
        """The model that is moved."""
        raise NotImplementedError  # pragma: no cover

    @property
    def spatial_symmetry(self) -> SpatialSymmetry:
        """The base's invariances that the operator keeps.

        See `invariances_kept` for the rules.
        """
        return from_invariances(
            invariances_kept(self.xop, invariances(self.base.spatial_symmetry))
        )

    @property
    def time_symmetry(self) -> TimeSymmetry:
        """The base's time symmetry, as far as the operator keeps it.

        See `time_symmetry_kept` for the rules.
        """
        return time_symmetry_kept(self.xop, self.base)  # type: ignore[no-any-return]


def _apply_inverse(
    xop: cxo.AbstractOperator, units: u.AbstractUnitSystem, xyz: Any, t: Any, /
) -> tuple[Any, Any]:
    """Move ``(t, xyz)`` back by ``xop``: the point of the base to evaluate."""
    xyz = u.Q.from_(xyz, units["length"])
    t = u.Q.from_(t, units["time"])
    return xop.inverse(t, xyz)  # type: ignore[no-any-return]


@final
class TransformedPotential(AbstractTransformed, AbstractTransformedPotential):
    r"""A potential moved by a coordinate operator.

    $\Phi(x, t) = \Phi_\mathrm{base}(F_t^{-1}(t, x))$, where $F_t$ is the
    operator at time $t$. The operator is active, so it moves the potential's
    points: a rotation by 90 deg about $z$ turns a bar along $x$ to lie along
    $y$.

    Under a rotation (a `galax.potential.ops.ZRotation` or a
    `coordinax.ops.GalileanRotation`) the gradient, Hessian, Laplacian and
    density are the base's own, turned with it. Under any other operator they
    are derivatives of the moved potential.

    The symmetries follow from the base's own symmetries and from the types of
    the operator and its parameters, never from their numbers: a translation by
    zero counts as a translation. The identity keeps both. A
    `coordinax.ops.GalileanRotation` keeps the spatial symmetry of a spherical
    base only, and a coordinax translation keeps none; both leave a static base
    static. A chain of operators, ``op1 | op2``, keeps no spatial symmetry, and
    leaves a static base static only when every part is the identity or a
    coordinax rotation or translation. A boost gives
    `galax.potential.SpatialSymmetry.NONE` and
    `galax.potential.TimeSymmetry.NONE`, as does any operator with no rule of
    its own. The operators in `galax.potential.ops` describe theirs.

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
    operator, like a `coordinax.ops.GalileanOperator`:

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
    potential but make the operator time-dependent in a more interesting way: a
    rotation about the z axis at a constant rate, `galax.potential.ops.ZRotation`.
    We will also exaggerate the triaxiality of the potential to make the
    effect of the rotation more obvious:

    >>> pot2 = gp.TriaxialHernquistPotential(m_tot=u.Q(1e12, "Msun"),
    ...     r_s=u.Q(1, "kpc"), q1=0.1, q2=0.1, units="galactic")

    >>> angle = gp.params.Linear(slope=u.Q(90, "deg/Gyr"), point_value=u.Q(0, "deg"))
    >>> op7 = gp.ops.ZRotation(angle)
    >>> xpot7 = gp.TransformedPotential(base_potential=pot2, xop=op7)

    The potential energy at a given position will change with time:

    >>> xpot7.potential(w1).value  # t=0 Gyr
    Array(-2.24925108, dtype=float64)
    >>> xpot7.potential(w2).value  # t=10 Myr
    Array(-2.23568166, dtype=float64)

    A static potential stays static when it is translated, but not when it is
    boosted:

    >>> gp.TransformedPotential(pot2, op1).time_symmetry
    <TimeSymmetry.STATIC: 'static'>
    >>> gp.TransformedPotential(pot2, op3).time_symmetry
    <TimeSymmetry.NONE: 'none'>

    """  # noqa: E501

    base_potential: AbstractPotential

    xop: cxo.AbstractOperator = eqx.field(default=cxo.Identity())
    """The operator that moves the base. It is active: it moves points.

    The default is the identity, which leaves the base where it is.
    """

    @property
    def base(self) -> AbstractPotential:
        """The base potential."""
        return self.base_potential

    @ft.partial(jax.jit)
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
        tp, qp = _apply_inverse(self.xop, self.units, xyz, t)
        # Evaluate the potential energy at the transformed position, time.
        return self.base_potential._potential(qp, tp)  # noqa: SLF001

    # Under a rotation the derivatives are the base's own, so that a base with
    # an analytic or spline derivative keeps it. They go point by point, as
    # `AbstractPotential`'s do: a base's own method may not take a different
    # time for each point.

    def _rotation(self, t: Any, /) -> Array | None:
        """Return the operator's matrix at ``t``, or `None` if it is no rotation."""
        return rotation_matrix(self.xop, u.Q.from_(t, self.units["time"]))  # type: ignore[no-any-return]

    @ft.partial(jnp.vectorize, excluded=(0,), signature="(3),()->(3)")
    @ft.partial(jax.jit)
    def _gradient(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz3:
        if (rot := self._rotation(t)) is None:
            return super()._gradient(xyz, t)  # type: ignore[no-any-return]
        tp, qp = _apply_inverse(self.xop, self.units, xyz, t)
        return jnp.matvec(rot, self.base_potential._gradient(qp, tp))  # type: ignore[no-any-return]  # noqa: SLF001

    @ft.partial(jnp.vectorize, excluded=(0,), signature="(3),()->(3,3)")
    @ft.partial(jax.jit)
    def _hessian(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtSz33:
        if (rot := self._rotation(t)) is None:
            return super()._hessian(xyz, t)  # type: ignore[no-any-return]
        tp, qp = _apply_inverse(self.xop, self.units, xyz, t)
        hess = self.base_potential._hessian(qp, tp)  # noqa: SLF001
        return rot @ hess @ rot.T  # type: ignore[no-any-return]

    @ft.partial(jnp.vectorize, excluded=(0,), signature="(3),()->()")
    @ft.partial(jax.jit)
    def _laplacian(self, xyz: gt.BBtQorVSz3, /, t: gt.BBtQorVSz0) -> gt.BBtSz0:
        if self._rotation(t) is None:
            return super()._laplacian(xyz, t)  # type: ignore[no-any-return]
        tp, qp = _apply_inverse(self.xop, self.units, xyz, t)
        return self.base_potential._laplacian(qp, tp)  # type: ignore[no-any-return]  # noqa: SLF001

    @ft.partial(jnp.vectorize, excluded=(0,), signature="(3),()->()")
    @ft.partial(jax.jit)
    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        if self._rotation(t) is None:
            return super()._density(xyz, t)  # type: ignore[no-any-return]
        tp, qp = _apply_inverse(self.xop, self.units, xyz, t)
        return self.base_potential._density(qp, tp)  # type: ignore[no-any-return]  # noqa: SLF001


@final
class TransformedDensity(AbstractTransformed, AbstractDensity):
    r"""A density moved by a coordinate operator.

    $\rho(x, t) = \rho_\mathrm{base}(F_t^{-1}(t, x))$, the mirror of
    `galax.potential.TransformedPotential`. The operator is active, so it moves
    the density's points. The units are the base's, and the symmetries follow
    the same rules as for a transformed potential.

    Under a `galax.potential.ops.Stretch` the density keeps its value along
    the moved points, so the total mass is multiplied by $|\det F|$ =
    ``|y_over_x * z_over_x|``. Scale the base's mass to keep it.

    Parameters
    ----------
    base_density : `galax.potential.AbstractDensity`
        The density that is moved.
    xop : `coordinax.ops.AbstractOperator`
        The operator that moves it. Default: the identity.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> rho = gp.NFWDensity(m=u.Q(1e12, "Msun"), r_s=u.Q(15, "kpc"),
    ...                     units="galactic")
    >>> erho = gp.TransformedDensity(rho, gp.ops.Stretch(1.0, 0.5))
    >>> t = u.Q(0, "Gyr")
    >>> bool(erho.density(u.Q([0, 0, 4], "kpc"), t)
    ...      == rho.density(u.Q([0, 0, 8], "kpc"), t))
    True

    """

    base_density: AbstractDensity
    """The density that is moved."""

    xop: cxo.AbstractOperator = eqx.field(default=cxo.Identity())
    """The operator that moves the base. It is active: it moves points."""

    @property
    def base(self) -> AbstractDensity:
        """The base density."""
        return self.base_density

    @property
    def units(self) -> u.AbstractUnitSystem:
        """The unit system of the base."""
        return self.base_density.units

    def _density(self, xyz: gt.BBtQorVSz3, t: gt.BBtQorVSz0, /) -> gt.BBtFloatSz0:
        tp, qp = _apply_inverse(self.xop, self.units, xyz, t)
        return self.base_density._density(qp, tp)  # noqa: SLF001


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
    return replace(pot, xop=cxo.simplify_op(pot.xop))


# ---------------------------------------------------------------------------
# The matrix of an operator that is a rotation about the origin.


@dispatch
def rotation_matrix(xop: cxo.AbstractOperator, t: Any, /) -> Array | None:  # noqa: ARG001
    """Return the matrix R(t) of a rotation ``x -> R(t) x``, shape (..., 3, 3).

    With no rule for the operator this is `None`: it isn't known to be a
    rotation. A rule makes `galax.potential.TransformedPotential` turn the
    base's own derivatives instead of differentiating the moved potential.

    Examples
    --------
    >>> import coordinax as cx
    >>> import unxt as u
    >>> from galax.potential._src.xfm.xop import rotation_matrix

    >>> op = cx.ops.GalileanSpatialTranslation.from_([3, 0, 0], "kpc")
    >>> rotation_matrix(op, u.Q(0, "Gyr")) is None
    True

    >>> op = cx.ops.GalileanRotation.from_euler("z", u.Q(90, "deg"))
    >>> rotation_matrix(op, u.Q(0, "Gyr")).round(2)
    Array([[ 0., -1.,  0.],
           [ 1.,  0.,  0.],
           [ 0.,  0.,  1.]], dtype=float64)

    """
    return None


@dispatch
def rotation_matrix(xop: cxo.GalileanRotation, t: Any, /) -> Array | None:  # noqa: ARG001
    """Return the operator's fixed matrix."""
    return xop.rotation


# ---------------------------------------------------------------------------
# Spatial invariances kept by an operator. Decided from the operator's type
# only, never from its values. Rules for new operators are added by dispatch.


@dispatch
def invariances_kept(
    xop: cxo.AbstractOperator,  # noqa: ARG001
    base: frozenset[str],  # noqa: ARG001
    /,
) -> frozenset[str]:
    """Return the invariances of a base, ``base``, that ``xop`` keeps.

    ``base`` is the set of invariances the base asserts, as
    ``galax.potential._src.symmetry.invariances`` gives it. With no rule for
    the operator, nothing is kept.

    Examples
    --------
    >>> import coordinax as cx
    >>> from galax.potential._src.xfm.xop import invariances_kept

    >>> op = cx.ops.GalileanSpatialTranslation.from_([3, 0, 0], "kpc")
    >>> invariances_kept(op, frozenset({"rotation", "z_rotation"}))
    frozenset()

    """
    return frozenset()


@dispatch
def invariances_kept(xop: cxo.Identity, base: frozenset[str], /) -> frozenset[str]:  # noqa: ARG001
    """Return every invariance of the base: the identity keeps them all.

    >>> import coordinax as cx
    >>> from galax.potential._src.xfm.xop import invariances_kept

    >>> invariances_kept(cx.ops.Identity(), frozenset({"z_reflection"}))
    frozenset({'z_reflection'})

    """
    return base


@dispatch
def invariances_kept(
    xop: cxo.GalileanRotation,  # noqa: ARG001
    base: frozenset[str],
    /,
) -> frozenset[str]:
    """Return everything for a spherical base, else nothing.

    A rotation that happens to be about z is treated as any other: telling
    would mean reading the matrix. Write that one as a
    `galax.potential.ops.ZRotation`, which keeps more.

    >>> import coordinax as cx
    >>> import unxt as u
    >>> from galax.potential._src.xfm.xop import invariances_kept

    >>> op = cx.ops.GalileanRotation.from_euler("z", u.Q(30, "deg"))
    >>> invariances_kept(op, frozenset({"z_rotation", "z_reflection"}))
    frozenset()

    """
    return base if "rotation" in base else frozenset()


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
    """Return `STATIC` for a static base and a pipe of coordinax's fixed maps.

    Those are its Galilean rotations and translations and its identity. Anything
    else is `galax.potential.TimeSymmetry.NONE`, a pipe with a constant
    `galax.potential.ops.Translate` too.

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
    # the original base would be wrong for a rule that depends on the base's
    # spatial symmetry (a rotation about z after a tilt), so that needs a fold.
    static = base.time_symmetry is TimeSymmetry.STATIC and all(
        isinstance(op, cxo.Identity | _StaticMap) for op in xop.operators
    )
    return TimeSymmetry.STATIC if static else TimeSymmetry.NONE
