"""Rotation about the z axis."""

__all__ = ["ZRotation"]

import functools as ft
from dataclasses import replace

from jaxtyping import Array
from typing import Any, final

import equinox as eqx
import jax
from plum import convert

import coordinax as cx
import coordinax.ops as cxo
import quaxed.numpy as jnp
import unxt as u

import galax.coordinates as gc
from galax.potential._src.params.base import AbstractParameter
from galax.potential._src.params.constant import Constant
from galax.potential._src.params.core import Custom, Integrated, Linear
from galax.potential._src.params.field import converter_parameter
from galax.potential._src.symmetry import TimeSymmetry, invariances
from galax.potential._src.utils import ustrip_float
from galax.potential._src.xfm.xop import (
    invariances_kept,
    rotation_matrix,
    time_symmetry_kept,
)


def _as_parameter(value: Any, /, *, dimension: str, needs: str) -> AbstractParameter:
    """Convert to a parameter. A bare number is refused: it has no unit."""
    q = value.value if isinstance(value, Constant) else value
    # Parameters are callable, and are checked when they are evaluated.
    if not callable(q) and u.dimension_of(q) != u.dimension(dimension):
        msg = f"{needs}, not {q!r}."
        raise ValueError(msg)
    return converter_parameter(value)


def _minus(t: Any, param: AbstractParameter, /) -> Any:
    return -param(t)


def _negative(param: AbstractParameter, /) -> AbstractParameter:
    """``-param``, of the same type when the time symmetry is read from it."""
    if isinstance(param, Constant):
        return Constant(-param.value)
    if type(param) is Linear:
        return replace(param, slope=-param.slope, point_value=-param.point_value)
    if isinstance(param, Integrated):
        return replace(param, rate=_negative(param.rate), value=-param.value)
    return Custom(_minus, args=(param,))


def _is_uniform(angle: AbstractParameter, /) -> bool:
    """Whether the type of ``angle`` says that it changes at a constant rate."""
    return type(angle) is Linear or (
        isinstance(angle, Integrated) and isinstance(angle.rate, Constant)
    )


@final
class ZRotation(cxo.AbstractOperator):  # type: ignore[misc]
    r"""Rotate space about the $z$ axis by an angle that may depend on time.

    The operator is active: it turns points by $\theta(t)$ = `angle`,
    counter-clockwise as seen from $+z$, so that

    $$
        (x, y, z) \mapsto (x \cos\theta - y \sin\theta,\,
                           x \sin\theta + y \cos\theta,\, z).
    $$

    A `galax.potential.TransformedPotential` with this operator is the base
    turned by $\theta(t)$, e.g. a bar with a pattern speed. A phase-space
    coordinate is moved as a point is, so its velocity is turned too and gains
    $\dot\theta\, \hat{z} \times x'$, where $x'$ is the turned position.

    Parameters
    ----------
    angle : `galax.potential.params.AbstractParameter` | Quantity | Callable
        The angle itself, not a rate. A Quantity is read as a
        `galax.potential.params.Constant`, and a callable of time as a
        `galax.potential.params.Custom`. A bare number is refused, since the
        operator has no unit system to read it in. For a pattern speed, use
        `galax.potential.params.Linear`, or
        `galax.potential.params.Integrated` for one that changes.

    Notes
    -----
    A base that is invariant under rotation about $z$ keeps all its symmetries,
    in space and time. Any other base keeps only its $z \to -z$ reflection, and
    its time symmetry depends on the type of `angle`: a `Constant` keeps the
    base's, and a constant rate (a `Linear`, or an `Integrated` with a
    `Constant` rate) makes a static or rotating base
    `galax.potential.TimeSymmetry.ZROTATING`. Any other angle makes it
    `galax.potential.TimeSymmetry.NONE`.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.potential as gp

    A rotation by a fixed angle takes the $x$ axis to the $y$ axis:

    >>> op = gp.ops.ZRotation(u.Q(90, "deg"))
    >>> _, q = op(u.Q(0, "Gyr"), u.Q([1.0, 0.0, 0.0], "kpc"))
    >>> q.round(2)
    Q([0., 1., 0.], 'kpc')

    A bar along $x$ that turns at a pattern speed of 40 deg/Gyr, from an angle
    of 25 deg at $t = 0$:

    >>> bar = gp.TriaxialHernquistPotential(m_tot=u.Q(1e10, "Msun"),
    ...     r_s=u.Q(2, "kpc"), q1=0.4, q2=0.3, units="galactic")
    >>> angle = gp.params.Linear(slope=u.Q(40, "deg/Gyr"), point_value=u.Q(25, "deg"))
    >>> pot = gp.TransformedPotential(bar, gp.ops.ZRotation(angle))

    At 1.625 Gyr it has turned by 90 deg, and lies along $y$:

    >>> t = u.Q(1.625, "Gyr")
    >>> pot.potential(u.Q([0.0, 3.0, 0.0], "kpc"), t).round(6)
    Q(-0.008997, 'kpc2 / Myr2')
    >>> bar.potential(u.Q([3.0, 0.0, 0.0], "kpc"), t).round(6)
    Q(-0.008997, 'kpc2 / Myr2')

    Its symmetries are read from the types of the operator and the angle:

    >>> pot.spatial_symmetry
    <SpatialSymmetry.ZREFLECTION: 'zreflection'>
    >>> pot.time_symmetry
    <TimeSymmetry.ZROTATING: 'zrotating'>

    """

    angle: AbstractParameter = eqx.field(
        converter=ft.partial(
            _as_parameter,
            dimension="angle",
            needs="ZRotation needs an angle such as u.Q(90, 'deg')",
        )
    )
    """The angle, counter-clockwise as seen from $+z$, as a parameter."""

    @property
    def is_inertial(self) -> bool:
        """Whether the type of the angle says that it is fixed."""
        return isinstance(self.angle, Constant)

    @property
    def inverse(self) -> "ZRotation":
        """The rotation by minus the angle."""
        return ZRotation(_negative(self.angle))

    @cxo.AbstractOperator.__call__.dispatch(precedence=1)
    def __call__(
        self: "ZRotation", t: u.AbstractQuantity, q: u.AbstractQuantity, /
    ) -> tuple[u.AbstractQuantity, u.AbstractQuantity]:
        """Rotate Cartesian vectors of shape ``(*batch, 3)`` at time ``t``."""
        # A fixed angle doesn't use `t`, so `op(q, p)` would pass unnoticed.
        if u.dimension_of(t) != u.dimension("time"):
            msg = f"ZRotation takes a time and a vector, op(t, x), not {t!r}."
            raise ValueError(msg)
        return t, jnp.matvec(rotation_matrix(self, t), q)

    @cxo.AbstractOperator.__call__.dispatch(precedence=1)
    def __call__(
        self: "ZRotation", t: u.AbstractQuantity, q: cx.vecs.AbstractPos3D, /
    ) -> tuple[u.AbstractQuantity, cx.vecs.AbstractPos3D]:
        """Rotate a position at time ``t``."""
        xyz = convert(q.vconvert(cx.CartesianPos3D), u.Q)
        return t, cx.CartesianPos3D.from_(self(t, xyz)[1]).vconvert(type(q))

    @cxo.AbstractOperator.__call__.dispatch
    def __call__(
        self: "ZRotation", w: gc.PhaseSpaceCoordinate, /
    ) -> gc.PhaseSpaceCoordinate:
        r"""Rotate a phase-space coordinate at its own time.

        The velocity is that of the moved point, $R p + \dot{R} x$. An orbit is
        not accepted, because its interpolant would not be rotated.
        """
        xyz = convert(w.q.vconvert(cx.CartesianPos3D), u.Q)
        vel = convert(w.p.vconvert(cx.CartesianVel3D, w.q), u.Q)
        t = ustrip_float(w.t.unit, w.t)
        new_xyz, dxyz_dt = jax.jvp(
            lambda t: self(u.Q(t, w.t.unit), xyz)[1].ustrip(xyz.unit),
            (t,),
            (jnp.ones_like(t),),
        )
        new_vel = self(w.t, vel)[1] + u.Q(dxyz_dt, xyz.unit / w.t.unit)

        q = cx.CartesianPos3D.from_(u.Q(new_xyz, xyz.unit)).vconvert(type(w.q))
        p = cx.CartesianVel3D.from_(new_vel).vconvert(type(w.p), q)
        return replace(w, q=q, p=p)


@cxo.simplify_op.dispatch  # type: ignore[misc]
def simplify_op(op: ZRotation, /) -> cxo.AbstractOperator:
    """Simplify a rotation by a `Constant` zero angle to the identity.

    >>> import coordinax as cx
    >>> import unxt as u
    >>> import galax.potential as gp

    >>> cx.ops.simplify_op(gp.ops.ZRotation(u.Q(0, "deg")))
    Identity()

    """
    if isinstance(op.angle, Constant) and jnp.all(op.angle.value.value == 0):
        return cxo.Identity()
    return op


@rotation_matrix.dispatch  # type: ignore[misc]
def rotation_matrix(xop: ZRotation, t: u.AbstractQuantity, /) -> Array:
    """Return the matrix of the rotation at ``t``, shape ``(..., 3, 3)``."""
    # Strict `ustrip`: an angle without a unit is an error, not radians.
    theta = u.ustrip("rad", xop.angle(t))
    c, s = jnp.cos(theta), jnp.sin(theta)
    zero, one = jnp.zeros_like(c), jnp.ones_like(c)
    entries = [c, -s, zero, s, c, zero, zero, zero, one]
    return jnp.stack(entries, axis=-1).reshape(*c.shape, 3, 3)  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Symmetry rules, read from the operator's type and its angle's type.


@invariances_kept.dispatch  # type: ignore[misc]
def invariances_kept(xop: ZRotation, base: frozenset[str], /) -> frozenset[str]:  # noqa: ARG001
    """Keep everything if the base doesn't notice the turn, else z -> -z only."""
    return base if "z_rotation" in base else base & {"z_reflection"}


@time_symmetry_kept.dispatch  # type: ignore[misc]
def time_symmetry_kept(xop: ZRotation, base: Any, /) -> TimeSymmetry:
    """Return the time symmetry of ``base`` turned about z.

    A fixed angle keeps the base's, and so does any angle for a static base
    that is invariant under rotation about z. At a constant rate a static or a
    rotating base rotates, since two constant rates add.
    """
    kept = base.time_symmetry
    if isinstance(xop.angle, Constant) or (
        kept is TimeSymmetry.STATIC
        and "z_rotation" in invariances(base.spatial_symmetry)
    ):
        return kept  # type: ignore[no-any-return]
    if _is_uniform(xop.angle) and kept is not TimeSymmetry.NONE:
        return TimeSymmetry.ZROTATING
    return TimeSymmetry.NONE
