"""Stretches of space along the Cartesian axes."""

__all__ = ["Stretch", "ZStretch", "flatten"]

from typing import Any, final

import equinox as eqx
from plum import dispatch

import coordinax.ops as cxo
import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

from galax.potential._src.base import AbstractDensity, AbstractPotential
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.constant import Constant
from galax.potential._src.params.core import Custom
from galax.potential._src.params.field import converter_parameter
from galax.potential._src.symmetry import SpatialSymmetry, TimeSymmetry, invariances
from galax.potential._src.xfm.xop import (
    TransformedDensity,
    TransformedPotential,
    invariances_kept,
    time_symmetry_kept,
)


def _dimensionless(value: Any, /) -> AbstractParameter:
    """Convert to a dimensionless parameter; a bare number is dimensionless."""
    q = value.value if isinstance(value, Constant) else value
    if isinstance(q, u.AbstractQuantity):
        if u.dimension_of(q) != u.dimension("dimensionless"):
            msg = f"A stretch ratio is dimensionless, not {q.unit}."
            raise ValueError(msg)
    elif not isinstance(value, AbstractParameter) and not callable(value):
        value = u.Q(value, "")
    return converter_parameter(value)


def _ratio(param: AbstractParameter, t: Any, /) -> Any:
    """Return the value of a dimensionless parameter at ``t``, as a bare array."""
    return u.ustrip(AllowValue, "", param(t))


def _inverse(t: Any, param: AbstractParameter, /) -> Any:
    return 1 / param(t)


def _reciprocal(param: AbstractParameter, /) -> AbstractParameter:
    """``1 / param``, kept a `Constant` when ``param`` is one.

    Otherwise ``param`` is passed to `Custom` as ``args``, so its arrays stay
    leaves of the result.
    """
    if isinstance(param, Constant):
        return Constant(1 / param.value)
    return Custom(_inverse, args=(param,))


def _scale(q: u.AbstractQuantity, a: Any, b: Any, /) -> u.AbstractQuantity:
    """Multiply the ``y`` of ``q`` by ``a`` and its ``z`` by ``b``, bare arrays."""
    one = jnp.ones_like(a)
    factors = jnp.stack(jnp.broadcast_arrays(one, a, b), axis=-1)
    return q * factors.astype(jnp.result_type(q.dtype, float))


@final
class Stretch(cxo.AbstractOperator):  # type: ignore[misc]
    r"""Stretch space along the $y$ and $z$ axes.

    The operator is active: it moves the point $(x, y, z)$ to
    $(x, a y, b z)$, with $a$ = `y_over_x` and $b$ = `z_over_x`. A
    `galax.potential.TransformedPotential` or
    `galax.potential.TransformedDensity` with this operator evaluates its base
    at $(x, y / a, z / b)$, so a spherical base becomes an ellipsoid with axis
    ratios $a$ and $b$. The density keeps its value along the moved points, so
    the mass is multiplied by $|\det F| = |a b|$.

    The axis ratios are dimensionless parameters: a number, a dimensionless
    quantity, a callable of time, or a `galax.potential.params.AbstractParameter`.
    A number is read as a `galax.potential.params.Constant`, which needs no unit
    system.

    It keeps only the base's plane reflections, and keeps a static base static
    when both ratios are `Constant`. A rotating base is not kept, since a
    stretch in $y$ does not commute with a rotation about $z$. For a stretch
    along $z$ alone, use `galax.potential.ops.ZStretch`, which keeps more.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> op = gp.ops.Stretch(y_over_x=0.5, z_over_x=0.25)
    >>> _, q = op(u.Q(0, "Gyr"), u.Q([2.0, 2.0, 2.0], "kpc"))
    >>> q
    Q([2. , 1. , 0.5], 'kpc')

    >>> _, q = op.inverse(u.Q(0, "Gyr"), q)
    >>> q
    Q([2., 2., 2.], 'kpc')

    Applied to a spherical density it gives an ellipsoidal one:

    >>> rho = gp.HernquistDensity(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"),
    ...                           units="galactic")
    >>> erho = gp.TransformedDensity(rho, op)
    >>> erho.spatial_symmetry
    <SpatialSymmetry.PLANE_REFLECTION: 'plane_reflection'>
    >>> t = u.Q(0, "Gyr")
    >>> bool(erho.density(u.Q([0, 0.5, 0], "kpc"), t)
    ...      == rho.density(u.Q([1, 0, 0], "kpc"), t))
    True

    """

    y_over_x: AbstractParameter = eqx.field(default=1.0, converter=_dimensionless)
    """The stretch of the $y$ axis relative to $x$, dimensionless."""

    z_over_x: AbstractParameter = eqx.field(default=1.0, converter=_dimensionless)
    """The stretch of the $z$ axis relative to $x$, dimensionless."""

    @property
    def is_inertial(self) -> bool:
        """Whether both ratios are `Constant`, read from their types.

        A constant linear map keeps uniform motion uniform, and a ratio that
        changes with time does not.
        """
        return isinstance(self.y_over_x, Constant) and isinstance(
            self.z_over_x, Constant
        )

    @property
    def inverse(self) -> "Stretch":
        """The stretch by the reciprocal ratios."""
        return Stretch(_reciprocal(self.y_over_x), _reciprocal(self.z_over_x))

    @cxo.AbstractOperator.__call__.dispatch(precedence=1)  # type: ignore[misc]
    def __call__(
        self: "Stretch", t: u.AbstractQuantity, q: u.AbstractQuantity, /
    ) -> tuple[u.AbstractQuantity, u.AbstractQuantity]:
        """Stretch Cartesian positions of shape ``(*batch, 3)`` at time ``t``."""
        return t, _scale(q, _ratio(self.y_over_x, t), _ratio(self.z_over_x, t))


@final
class ZStretch(cxo.AbstractOperator):  # type: ignore[misc]
    r"""Stretch space along the $z$ axis.

    The operator is active: it moves the point $(x, y, z)$ to $(x, y, q_z z)$.
    It is `galax.potential.ops.Stretch` with ``y_over_x = 1``, as its own type
    so that the symmetry it keeps is known from the type: everything of the
    base's except invariance under arbitrary rotations, so a base invariant under
    rotation about $z$ stays so. With a `Constant` ``q_z`` it keeps the base's
    time symmetry, rotating included, since a stretch along $z$ commutes with a
    rotation about $z$. The mass of a density is multiplied by $|q_z|$.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> op = gp.ops.ZStretch(q_z=0.5)
    >>> _, q = op(u.Q(0, "Gyr"), u.Q([2.0, 2.0, 2.0], "kpc"))
    >>> q
    Q([2., 2., 1.], 'kpc')

    >>> rho = gp.HernquistDensity(m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"),
    ...                           units="galactic")
    >>> gp.TransformedDensity(rho, op).spatial_symmetry
    <SpatialSymmetry.ZROTATION_ZREFLECTION: 'zrotation_zreflection'>

    """

    q_z: AbstractParameter = eqx.field(default=1.0, converter=_dimensionless)
    """The stretch of the $z$ axis relative to $x$ and $y$, dimensionless."""

    @property
    def is_inertial(self) -> bool:
        """Whether ``q_z`` is a `Constant`, read from its type."""
        return isinstance(self.q_z, Constant)

    @property
    def inverse(self) -> "ZStretch":
        """The stretch by the reciprocal ratio."""
        return ZStretch(_reciprocal(self.q_z))

    @cxo.AbstractOperator.__call__.dispatch(precedence=1)  # type: ignore[misc]
    def __call__(
        self: "ZStretch", t: u.AbstractQuantity, q: u.AbstractQuantity, /
    ) -> tuple[u.AbstractQuantity, u.AbstractQuantity]:
        """Stretch Cartesian positions of shape ``(*batch, 3)`` at time ``t``."""
        return t, _scale(q, 1.0, _ratio(self.q_z, t))


# ---------------------------------------------------------------------------
# Symmetry rules, read from the operator's type and its parameters' types.


@invariances_kept.dispatch
def invariances_kept(xop: Stretch, base: frozenset[str], /) -> frozenset[str]:  # noqa: ARG001
    """Keep only the base's plane reflections."""
    return base & invariances(SpatialSymmetry.PLANE_REFLECTION)


@invariances_kept.dispatch
def invariances_kept(xop: ZStretch, base: frozenset[str], /) -> frozenset[str]:  # noqa: ARG001
    """Keep everything but the rotations that move the z axis."""
    return base - {"rotation"}


@time_symmetry_kept.dispatch
def time_symmetry_kept(xop: Stretch, base: Any, /) -> TimeSymmetry:
    """Return `STATIC` for a static base and constant ratios, else `NONE`."""
    static = xop.is_inertial and base.time_symmetry is TimeSymmetry.STATIC
    return TimeSymmetry.STATIC if static else TimeSymmetry.NONE


@time_symmetry_kept.dispatch
def time_symmetry_kept(xop: ZStretch, base: Any, /) -> TimeSymmetry:
    """Return the base's time symmetry for a constant ``q_z``, else `NONE`."""
    return base.time_symmetry if xop.is_inertial else TimeSymmetry.NONE


# ---------------------------------------------------------------------------


@dispatch
def flatten(
    base: AbstractPotential | AbstractDensity, q_z: Any = 1.0
) -> TransformedPotential | TransformedDensity:
    r"""Flatten a potential or a density along the $z$ axis.

    $\Phi(x, y, z) = \Phi_\mathrm{base}(x, y, z / q_z)$, so the $z$ axis of an
    equipotential is $q_z$ times as long as the base's. Given a potential, it
    flattens the potential, not the density. For that, flatten the density and
    `galax.potential.solve` it.

    Parameters
    ----------
    base : `galax.potential.AbstractPotential` | `galax.potential.AbstractDensity`
        The potential or density that is flattened.
    q_z : `galax.potential.params.AbstractParameter` | Callable | Any
        The ratio of the $z$ axis to the $x$ and $y$ axes, dimensionless. It
        may depend on time.

    Returns
    -------
    `galax.potential.TransformedPotential` | `galax.potential.TransformedDensity`
        The base with the operator `galax.potential.ops.ZStretch`. For ratios
        in both $y$ and $z$, use `galax.potential.ops.Stretch`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> pot = gp.HernquistPotential(1e12, 10.0, units="galactic")
    >>> flat = gp.flatten(pot, q_z=0.5)

    >>> t = u.Q(0, "Gyr")
    >>> flat.potential(u.Q([0, 0, 1], "kpc"), t)
    Q(-0.37487518, 'kpc2 / Myr2')
    >>> pot.potential(u.Q([0, 0, 2], "kpc"), t)
    Q(-0.37487518, 'kpc2 / Myr2')

    It stays symmetric about the $z$ axis:

    >>> flat.spatial_symmetry
    <SpatialSymmetry.ZROTATION_ZREFLECTION: 'zrotation_zreflection'>

    """
    cls = (
        TransformedDensity
        if isinstance(base, AbstractDensity)
        else TransformedPotential
    )
    return cls(base, ZStretch(q_z))
