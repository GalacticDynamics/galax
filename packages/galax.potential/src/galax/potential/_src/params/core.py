"""Parameters on a Potential."""

__all__ = [
    "Linear",
    "Integrated",
    "SmoothSwitch",
    "Custom",
]

import functools as ft

from collections.abc import Callable
from typing import Any, cast, final

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp

import unxt as u
from dataclassish.converters import Unless
from unxt.quantity import AllowValue

import galax.potential.custom_types as gt
from .base import AbstractParameter
from .constant import Constant

t0 = u.Q(0, "Myr")


def _increment_as_angle(
    increment: u.AbstractQuantity, value: u.AbstractQuantity, /
) -> u.AbstractQuantity:
    """Read a dimensionless ``increment`` as radians when ``value`` is an angle.

    A frequency (e.g. km/s/kpc) times a time is dimensionless, but added to an
    angle it is a rotation in radians.

    Examples
    --------
    >>> import unxt as u
    >>> from galax.potential._src.params.core import _increment_as_angle

    >>> _increment_as_angle(u.Q(2.0, ""), u.Q(1.0, "deg"))
    Q(2., 'rad')

    """
    if u.dimension_of(value) == u.dimension("angle") and u.dimension_of(
        increment
    ) == u.dimension("dimensionless"):
        return u.Q(u.ustrip(AllowValue, "", increment), "rad")
    return increment


class Linear(AbstractParameter):
    """Linear time dependence Parameter.

    This is in point-slope form, where the parameter is given by

    .. math::

        p(t) = m * (t - ti) + p(ti)

    Parameters
    ----------
    slope : Quantity[float, (), "[parameter]/[time]"]
        The slope of the linear parameter.
    point_value : Quantity[float, (), "[parameter]"]
        The value of the parameter at the ``point_time``.
    point_time : Array[float, (), "time"]
        The time at which the parameter is equal to ``point_value``. Defaults to
        0 Myr.

    Notes
    -----
    When ``point_value`` is an angle and ``slope`` is a frequency, such as a
    pattern speed in km/s/kpc, then ``slope * (t - point_time)`` is
    dimensionless and is read as radians.

    Examples
    --------
    >>> import galax.potential as gp
    >>> import unxt as u
    >>> import quaxed.numpy as jnp

    >>> lp = gp.params.Linear(slope=u.Q(-1e3, "Msun/yr"),
    ...     point_time=u.Q(0, "Myr"), point_value=u.Q(1e12, "Msun"))

    >>> lp(u.Q(0, "Gyr")).uconvert("Msun")
    Q(1.e+12, 'solMass')

    >>> jnp.round(lp(u.Q(1.0, "Gyr")), 3)
    Q(0., 'Gyr solMass / yr')

    The parameter can then be used as a potential's field:

    >>> pot = gp.KeplerPotential(m_tot=lp, units="galactic")

    A frequency slope on an angle is an angular rate:

    >>> bar = gp.params.Linear(slope=u.Q(52.2, "km/(s kpc)"),
    ...                        point_value=u.Q(25, "deg"))
    >>> jnp.round(bar(u.Q(100, "Myr")).uconvert("deg"), 1)
    Q(330.9, 'deg')

    """

    slope: gt.QuSzAny = eqx.field(converter=u.Q.from_)
    point_value: gt.QuSzAny = eqx.field(converter=u.Q.from_)
    point_time: gt.BBtQuSz0 = eqx.field(default=t0, converter=u.Quantity["time"].from_)

    def __check_init__(self) -> None:
        """Check the initialization of the class."""
        # TODO: check point_value and slope * point_time have the same dimensions

    @ft.partial(jax.jit, static_argnames=("ustrip",))
    def __call__(
        self, t: gt.BBtQuSz0, *, ustrip: u.AbstractUnit | None = None, **_: Any
    ) -> gt.QuSzAny | gt.SzAny:
        """Return the parameter value.

        .. math::

            p(t) = m * (t - ti) + p(ti)

        Returns
        -------
        Array[float, "*shape"]
            The constant parameter value.

        Examples
        --------
        >>> from galax.potential.params import Linear
        >>> import unxt as u
        >>> import quaxed.numpy as jnp

        >>> lp = Linear(slope=u.Q(-1, "Msun/yr"),
        ...                      point_time=u.Q(0, "Myr"),
        ...                      point_value=u.Q(1e9, "Msun"))

        >>> lp(u.Q(0, "Gyr")).uconvert("Msun")
        Q(1.e+09, 'solMass')

        >>> jnp.round(lp(u.Q(1, "Gyr")), 3)
        Q(0., 'Gyr solMass / yr')

        """
        increment = _increment_as_angle(
            self.slope * (t - self.point_time), self.point_value
        )
        out = increment + self.point_value
        return out if ustrip is None else u.ustrip(AllowValue, ustrip, out)


#####################################################################
# Integrated Parameter


@final
class Integrated(AbstractParameter):
    r"""A quantity given by integrating its rate of change.

    .. math::

        p(t) = p_0 + \int_{t_0}^{t} r(t')\, dt'

    where :math:`r` is the ``rate``, :math:`p_0` is the ``value``, and
    :math:`t_0` is the ``point_time``. The integral is in closed form, so only a
    `~galax.potential.params.Constant` or a `~galax.potential.params.Linear`
    rate is accepted. For any other rate, write the quantity itself as a
    `~galax.potential.params.Custom`.

    Parameters
    ----------
    rate : AbstractParameter | Quantity
        The rate of change of the quantity. A Quantity is converted to a
        `~galax.potential.params.Constant`.
    value : Quantity
        The value of the quantity at ``point_time``.
    point_time : Quantity[float, (), "time"]
        The time at which the quantity is equal to ``value``. Defaults to 0 Myr.

    Notes
    -----
    When ``value`` is an angle and the rate is a frequency, such as a pattern
    speed in km/s/kpc, the dimensionless increment is read as radians, as it is
    for `~galax.potential.params.Linear`.

    Examples
    --------
    >>> import galax.potential as gp
    >>> import unxt as u
    >>> import quaxed.numpy as jnp

    A bar angle from a pattern speed:

    >>> angle = gp.params.Integrated(rate=u.Q(10.0, "deg/Myr"), value=u.Q(5.0, "deg"))
    >>> angle(u.Q(3.0, "Myr"))
    Q(35., 'deg')

    A bar that slows down at a steady rate, whose angular speed is
    10 deg/Myr at 1 Myr and falls by 2 deg/Myr per Myr:

    >>> rate = gp.params.Linear(slope=u.Q(-2.0, "deg/Myr2"),
    ...     point_time=u.Q(1.0, "Myr"), point_value=u.Q(10.0, "deg/Myr"))
    >>> angle = gp.params.Integrated(rate=rate, value=u.Q(0.0, "deg"))
    >>> angle(u.Q(3.0, "Myr"))
    Q(27., 'deg')

    """

    rate: AbstractParameter = eqx.field(converter=Unless(AbstractParameter, Constant))
    value: gt.QuSzAny = eqx.field(converter=u.Q.from_)
    point_time: gt.BBtQuSz0 = eqx.field(default=t0, converter=u.Quantity["time"].from_)

    def __check_init__(self) -> None:
        """Check that the rate has a closed-form integral."""
        if not isinstance(self.rate, Constant | Linear):
            msg = (
                "Integrated has a closed form only for a Constant or Linear "
                f"rate, not {type(self.rate).__name__}. Write the quantity "
                "itself as params.Custom."
            )
            raise TypeError(msg)

    @ft.partial(jax.jit, static_argnames=("ustrip",))
    def __call__(
        self, t: gt.BBtQuSz0, *, ustrip: u.AbstractUnit | None = None, **_: Any
    ) -> gt.QuSzAny | gt.SzAny:
        """Return the value of the quantity at time ``t``.

        The integral of a rate that is linear in time is the duration times the
        rate at the middle of the interval. A constant rate has zero slope.
        """
        rate = self.rate
        if isinstance(rate, Constant):
            increment = rate.value * (t - self.point_time)
        else:
            rate = cast("Linear", rate)  # checked in `__check_init__`
            t_mid = (t + self.point_time) / 2
            increment = (t - self.point_time) * (
                rate.point_value + rate.slope * (t_mid - rate.point_time)
            )
        increment = _increment_as_angle(increment, self.value)
        out = (increment + self.value).uconvert(self.value.unit)
        return out if ustrip is None else u.ustrip(AllowValue, ustrip, out)


#####################################################################
# Smooth switch


@final
class SmoothSwitch(AbstractParameter):
    r"""A dimensionless ramp from 0 to 1, smooth at both ends.

    With :math:`\xi = \mathrm{clip}(2 (t - t_{start}) / (t_{end} - t_{start})
    - 1, -1, 1)`, the value is

    .. math::

        \epsilon = \frac{3}{16}\xi^5 - \frac{5}{8}\xi^3
                   + \frac{15}{16}\xi + \frac{1}{2}

    (Dehnen 2000, AJ 119, 800; doi:10.1086/301226). It is 0 up to
    ``t_start``, 1 from ``t_end`` on, and its first and second derivatives
    vanish at both ends. It equals the quintic smoothstep
    :math:`6x^5 - 15x^4 + 10x^3` for :math:`x = (t - t_{start}) / (t_{end} -
    t_{start})`. galpy's ``DehnenSmoothWrapperPotential`` uses
    ``t_end = tform + tsteady``.

    Parameters
    ----------
    t_start, t_end : Quantity[float, (), "time"]
        The times at which the ramp starts and ends. ``t_end`` must be later
        than ``t_start``.

    Examples
    --------
    >>> import galax.potential as gp
    >>> import unxt as u

    >>> s = gp.params.SmoothSwitch(t_start=u.Q(1, "Gyr"), t_end=u.Q(3, "Gyr"))
    >>> s(u.Q(0, "Gyr"))
    Q(0., '')
    >>> s(u.Q(2, "Gyr"))
    Q(0.5, '')
    >>> s(u.Q(5, "Gyr"))
    Q(1., '')

    """

    t_start: gt.BBtQuSz0 = eqx.field(converter=u.Quantity["time"].from_)
    t_end: gt.BBtQuSz0 = eqx.field(converter=u.Quantity["time"].from_)

    def _duration(self) -> u.AbstractQuantity:
        """Return ``t_end - t_start``, an error if it is not positive.

        The result is used by `__call__`, so the check also runs when the
        parameter is built inside `jax.jit`, where an unused result is dropped.
        """
        dt = self.t_end - self.t_start
        return eqx.error_if(
            dt,
            ~(u.ustrip(AllowValue, dt.unit, dt) > 0),
            "SmoothSwitch needs t_end > t_start.",
        )

    def __check_init__(self) -> None:
        """Check that the ramp ends after it starts, for concrete times."""
        self._duration()

    @ft.partial(jax.jit, static_argnames=("ustrip",))
    def __call__(
        self, t: gt.BBtQuSz0, *, ustrip: u.AbstractUnit | None = None, **_: Any
    ) -> gt.QuSzAny | gt.SzAny:
        """Return the ramp value at time ``t``."""
        x = (t - self.t_start) / self._duration()
        xi = jnp.clip(2 * u.ustrip(AllowValue, "", x) - 1, -1, 1)
        eps = (3 / 16) * xi**5 - (5 / 8) * xi**3 + (15 / 16) * xi + 0.5
        out = u.Q(eps, "")
        return out if ustrip is None else u.ustrip(AllowValue, ustrip, out)


#####################################################################
# User-defined Parameter
# For passing a function as a parameter.


@final
class Custom(AbstractParameter):
    """User-defined Parameter.

    Parameters
    ----------
    func : Callable[..., Array[float, (*shape,)]]
        The function to use to compute the parameter value. Called as
        ``func(t, *args, **kwargs)``, so it takes the time first and must
        accept whatever ``args`` and ``kwargs`` hold -- plus any keywords the
        call site adds, for which a trailing ``**_`` is the usual answer.
    args : tuple
        Extra positional arguments passed to ``func`` after ``t``. Put any
        *data* the function needs here rather than closing over it -- see
        below.
    kwargs : dict
        The same, by name. Use it once positional stops reading clearly.
        Keywords given at the call site override these. A stored ``ustrip``
        is *not* this method's own argument -- it is forwarded to ``func``
        like any other key -- so it is not a way to set a default unit.

    Examples
    --------
    >>> from galax.potential.params import Custom
    >>> import unxt as u
    >>> from unxts.parametric import ParametricQuantity

    >>> def func(t: u.Quantity["time"]) -> ParametricQuantity["mass"]:
    ...     return u.Q(1e9, "Msun/Gyr") * t

    >>> up = Custom(func=func)
    >>> up(u.Q(1e3, "Myr"))
    Q(1.e+12, 'Myr solMass / Gyr')

    Data the function needs goes in ``args``, not in a closure:

    >>> def scaled(t, m0):
    ...     return m0 * u.ustrip("Gyr", t)

    >>> up = Custom(func=scaled, args=(u.Q(1e9, "Msun"),))
    >>> up(u.Q(2.0, "Gyr"))
    Q(2.e+09, 'solMass')

    By name, and overridable at the call site:

    >>> def ramp(t, *, m0, rate):
    ...     return m0 + rate * u.ustrip("Gyr", t)

    >>> up = Custom(func=ramp,
    ...                      kwargs={"m0": u.Q(1e9, "Msun"), "rate": u.Q(1e9, "Msun")})
    >>> up(u.Q(2.0, "Gyr"))
    Q(3.e+09, 'solMass')

    >>> up(u.Q(2.0, "Gyr"), rate=u.Q(0.0, "Msun"))
    Q(1.e+09, 'solMass')

    ``func`` is a *static* field -- it is hashed, not traced -- so arrays
    captured in a closure are invisible to JAX. They are not pytree leaves,
    which costs two things that are easy to miss. A closure is hashed by
    identity, so rebuilding one over the *same* data is a fresh `jax.jit`
    cache entry and recompiles; and `equinox.tree_serialise_leaves` writes
    nothing for it, so saving a potential silently drops the data. ``args``
    is an ordinary field, so its arrays are leaves and both work.

    Being leaves is also the constraint: everything in ``args`` and
    ``kwargs`` passes through this method's `jax.jit`, so it must be a JAX
    type. Arrays, Quantities, ``None``, Python scalars and nested
    tuples/dicts of those are fine; a string, a function or a `unxt` unit
    object raises ``TypeError: Error interpreting argument ... as an
    abstract array``. Anything genuinely static belongs in a closure over
    ``func``, which is where the static field still earns its keep.

    """

    # `Callable[..., Any]`, not `ParameterCallable`: with `args` the function
    # takes whatever data it was given after `t`, so its signature is the
    # caller's business. `ParameterCallable` still describes `__call__` below,
    # which is what a *parameter* must look like and is unchanged.
    func: Callable[..., Any] = eqx.field(static=True)
    args: tuple[Any, ...] = eqx.field(default=())
    kwargs: dict[str, Any] = eqx.field(default_factory=dict)

    @ft.partial(jax.jit, static_argnames=("ustrip",))
    def __call__(
        self, t: gt.BBtQuSz0, *, ustrip: u.AbstractUnit | None = None, **kwargs: Any
    ) -> gt.QuSzAny | gt.SzAny:
        # Call-site keywords win over stored ones, which is what makes the
        # stored ones defaults rather than a second, invisible call site.
        #
        # A *call-site* `ustrip` is consumed by this method and never reaches
        # `func`, being a named parameter. A *stored* one is not: `self.kwargs`
        # is merged into what gets forwarded, so `kwargs={"ustrip": ...}` goes
        # to `func` like any other key. Storing one is therefore not a way to
        # set this method's `ustrip`, and for the only value anyone would want
        # there -- a unit -- it does not even get that far, failing the leaf
        # constraint below first.
        out = self.func(t, *self.args, **{**self.kwargs, **kwargs})
        return out if ustrip is None else u.ustrip(AllowValue, ustrip, out)
