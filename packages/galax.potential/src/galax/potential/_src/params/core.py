"""Parameters on a Potential."""

__all__ = [
    "Linear",
    "Integrated",
    "QuinticRamp",
    "LogisticRamp",
    "PiecewiseConstant",
    "Custom",
]

import functools as ft

from collections.abc import Callable
from typing import Any, final

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
from plum import NotFoundLookupError

import unxt as u
from unxt.quantity import AllowValue

import galax.potential.custom_types as gt
from .base import AbstractParameter
from .constant import Constant

t0 = u.Q(0, "Myr")


def _check_rate_dimension(rate: Any, value: Any) -> None:
    """Raise if ``rate`` times a time does not have the dimension of ``value``."""
    rate_dim, want = u.dimension_of(rate), u.dimension_of(value)
    got = rate_dim * u.dimension("time")
    if got != want:
        msg = (
            f"A rate of {rate_dim} over a time gives {got}, not {want}, "
            "the dimension of the value."
        )
        if want == u.dimension("angle"):
            msg += " An angle needs an angular rate such as deg/Myr or rad/Myr."
        raise ValueError(msg)


def _as_rate(x: Any) -> AbstractParameter:
    """Convert whatever `Constant` takes to a `Constant` rate."""
    if isinstance(x, AbstractParameter):
        return x
    try:
        return Constant(x)
    except (TypeError, NotFoundLookupError) as e:
        msg = (
            "Integrated needs a rate with units: a Quantity such as "
            f"u.Q(10.0, 'deg/Myr'), a Constant or a Linear, not {type(x).__name__}."
        )
        raise TypeError(msg) from e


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
    When ``point_value`` is an angle, the ``slope`` must be an angular rate such
    as ``deg/Myr`` or ``rad/Myr``. A frequency such as ``km/(s kpc)`` is refused.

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

    """

    slope: gt.QuSzAny = eqx.field(converter=u.Q.from_)
    point_value: gt.QuSzAny = eqx.field(converter=u.Q.from_)
    point_time: gt.BBtQuSz0 = eqx.field(default=t0, converter=u.Q["time"].from_)

    def __check_init__(self) -> None:
        """Check that ``slope * time`` has the dimension of ``point_value``."""
        _check_rate_dimension(self.slope, self.point_value)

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
        out = self.slope * (t - self.point_time) + self.point_value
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
    As for `~galax.potential.params.Linear`, the rate of an angle must be an
    angular rate such as ``deg/Myr`` or ``rad/Myr``.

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

    rate: AbstractParameter = eqx.field(converter=_as_rate)
    value: gt.QuSzAny = eqx.field(converter=u.Q.from_)
    point_time: gt.BBtQuSz0 = eqx.field(default=t0, converter=u.Q["time"].from_)

    def __check_init__(self) -> None:
        """Check that the rate has a closed-form integral and the right unit."""
        if type(self.rate) not in (Constant, Linear):
            msg = (
                "Integrated has a closed form only for a Constant or Linear "
                f"rate, not {type(self.rate).__name__}. Write the quantity "
                "itself as params.Custom."
            )
            raise TypeError(msg)
        _check_rate_dimension(self.rate(self.point_time), self.value)

    @ft.partial(jax.jit, static_argnames=("ustrip",))
    def __call__(
        self, t: gt.BBtQuSz0, *, ustrip: u.AbstractUnit | None = None, **_: Any
    ) -> gt.QuSzAny | gt.SzAny:
        """Return the value of the quantity at time ``t``.

        The integral of a rate that is linear in time is the duration times the
        mean of the rate at the two ends of the interval (the trapezoid rule is
        exact for a straight line). The ends are used, not the midpoint, since
        ``(t + point_time) / 2`` loses precision at large times.
        """
        increment = (
            (t - self.point_time) * (self.rate(t) + self.rate(self.point_time)) / 2
        )
        out = (increment + self.value).uconvert(self.value.unit)
        return out if ustrip is None else u.ustrip(AllowValue, ustrip, out)


#####################################################################
# Quintic ramp


@final
class QuinticRamp(AbstractParameter):
    r"""A dimensionless ramp from 0 to 1, smooth at both ends.

    With :math:`\xi = \mathrm{clip}(2 (t - t_{start}) / (t_{end} - t_{start})
    - 1, -1, 1)`, the value is

    .. math::

        \epsilon = \frac{3}{16}\xi^5 - \frac{5}{8}\xi^3
                   + \frac{15}{16}\xi + \frac{1}{2}

    (Dehnen 2000, AJ 119, 800; doi:10.1086/301226). It is 0 up to
    ``t_start`` (to round-off, about 1e-16 in float64, just after it), 1 from
    ``t_end`` on, and its first and second derivatives vanish at both ends. It
    equals the quintic smoothstep :math:`6x^5 - 15x^4 + 10x^3` for
    :math:`x = (t - t_{start}) / (t_{end} - t_{start})`. galpy's
    ``DehnenSmoothWrapperPotential`` uses ``t_end = tform + tsteady``.

    Parameters
    ----------
    t_start, t_end : Quantity[float, (), "time"]
        The times at which the ramp starts and ends. ``t_end`` must be later
        than ``t_start``.

    Examples
    --------
    >>> import galax.potential as gp
    >>> import unxt as u

    >>> s = gp.params.QuinticRamp(t_start=u.Q(1, "Gyr"), t_end=u.Q(3, "Gyr"))
    >>> s(u.Q(0, "Gyr"))
    Q(0., '')
    >>> s(u.Q(2, "Gyr"))
    Q(0.5, '')
    >>> s(u.Q(5, "Gyr"))
    Q(1., '')

    """

    t_start: gt.BBtQuSz0 = eqx.field(converter=u.Q["time"].from_)
    t_end: gt.BBtQuSz0 = eqx.field(converter=u.Q["time"].from_)

    def _duration(self) -> u.AbstractQuantity:
        """Return ``t_end - t_start``, an error if it is not positive.

        The result is used by `__call__`, so the check also runs when the
        parameter is built inside `jax.jit`, where an unused result is dropped.
        """
        dt = self.t_end - self.t_start
        return eqx.error_if(
            dt,
            ~(u.ustrip(AllowValue, dt.unit, dt) > 0),
            "QuinticRamp needs t_end > t_start.",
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
# Logistic ramp


@final
class LogisticRamp(AbstractParameter):
    r"""A dimensionless logistic step from 0 to 1.

    .. math::

        \sigma(t) = \frac{1}{1 + e^{-(t - t_{mid}) / w}}

    It is 0.5 at ``t_mid`` with slope :math:`1 / (4 w)` there, and it tends to 0
    before ``t_mid`` and to 1 after it. A negative ``width`` gives a falling step
    from 1 to 0.

    Parameters
    ----------
    t_mid : Quantity[float, (), "time"]
        The time at which the step is 0.5.
    width : Quantity[float, (), "time"]
        The width :math:`w` of the step: it goes from 0.12 to 0.88 over
        :math:`4 w`. It must not be zero, and a negative value gives a falling
        step. The check runs when the ramp is called.

    Examples
    --------
    >>> import galax.potential as gp
    >>> import unxt as u

    >>> s = gp.params.LogisticRamp(t_mid=u.Q(2, "Gyr"), width=u.Q(0.1, "Gyr"))
    >>> s(u.Q(2, "Gyr"))
    Q(0.5, '')

    Multiplying a mass by the step switches the mass on, as in a potential
    whose mass starts at 2 Gyr:

    >>> m_of_t = gp.params.Custom(
    ...     func=lambda t, m, s: m * s(t), args=(u.Q(1e12, "Msun"), s))
    >>> pot = gp.KeplerPotential(m_tot=m_of_t, units="galactic")
    >>> q = u.Q([8.0, 0.0, 0.0], "kpc")
    >>> pot.potential(q, u.Q(2.0, "Gyr")) / pot.potential(q, u.Q(5.0, "Gyr"))
    Q(0.5, '')

    """

    t_mid: gt.BBtQuSz0 = eqx.field(converter=u.Q["time"].from_)
    width: gt.BBtQuSz0 = eqx.field(converter=u.Q["time"].from_)

    def _width(self) -> u.AbstractQuantity:
        """Return ``width``, an error if it is zero or NaN.

        The check is in `__call__`, not at construction, so that it also runs under
        `jax.jit` and a construction costs no device sync.
        """
        return eqx.error_if(
            self.width,
            ~(jnp.abs(u.ustrip(AllowValue, self.width.unit, self.width)) > 0),
            "LogisticRamp needs a non-zero width.",
        )

    @ft.partial(jax.jit, static_argnames=("ustrip",))
    def __call__(
        self, t: gt.BBtQuSz0, *, ustrip: u.AbstractUnit | None = None, **_: Any
    ) -> gt.QuSzAny | gt.SzAny:
        """Return the step value at time ``t``."""
        x = (t - self.t_mid) / self._width()
        out = u.Q(jax.nn.sigmoid(u.ustrip(AllowValue, "", x)), "")
        return out if ustrip is None else u.ustrip(AllowValue, ustrip, out)


#####################################################################
# Piecewise-constant function of time


@final
class PiecewiseConstant(AbstractParameter):
    r"""A function of time that is constant on each of a set of bins.

    The value at :math:`t` is ``values[k]`` where ``edges[k] <= t < edges[k+1]``.
    Before the first edge and after the last, the value holds the first and last
    ``values``, so the function is defined for all times.

    Gradients flow to ``values``. The ``edges`` are data, with zero gradient almost
    everywhere.

    Parameters
    ----------
    edges : Quantity[float, (n + 1,), "time"]
        The bin edges, increasing. The order is checked when the parameter is called.
    values : Quantity[float, (n,)]
        The value on each bin, in any unit.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import galax.potential as gp
    >>> import unxt as u

    >>> m = gp.params.PiecewiseConstant(
    ...     edges=u.Q(jnp.asarray([0.0, 1.0, 3.0, 4.0]), "Gyr"),
    ...     values=u.Q(jnp.asarray([1e11, 3e11, 2e11]), "Msun"))
    >>> m(u.Q(0.5, "Gyr"))
    Q(1.e+11, 'solMass')
    >>> m(u.Q(2.0, "Gyr"))
    Q(3.e+11, 'solMass')
    >>> m(u.Q(9.0, "Gyr"))
    Q(2.e+11, 'solMass')

    A potential whose mass steps from bin to bin:

    >>> pot = gp.KeplerPotential(m_tot=m, units="galactic")
    >>> q = u.Q([8.0, 0.0, 0.0], "kpc")
    >>> pot.potential(q, u.Q(2.0, "Gyr")) / pot.potential(q, u.Q(0.5, "Gyr"))
    Q(3., '')

    """

    edges: gt.QuSzAny = eqx.field(converter=u.Q["time"].from_)
    values: gt.QuSzAny = eqx.field(converter=u.Q.from_)

    def __check_init__(self) -> None:
        """Check the shapes (one more edge than values); `__call__` checks the order."""
        n_edges, n_values = self.edges.shape, self.values.shape
        if len(n_values) != 1 or n_values[0] < 1 or n_edges != (n_values[0] + 1,):
            msg = (
                "PiecewiseConstant needs one more edge than values, in 1-D "
                f"arrays with at least one value, not edges of shape {n_edges} "
                f"and values of shape {n_values}."
            )
            raise ValueError(msg)

    @ft.partial(jax.jit, static_argnames=("ustrip",))
    def __call__(
        self, t: gt.BBtQuSz0, *, ustrip: u.AbstractUnit | None = None, **_: Any
    ) -> gt.QuSzAny | gt.SzAny:
        """Return the value of the bin that contains time ``t``.

        The order of the edges is checked on the edges and values that pick the
        bin, so the check also runs under `jax.jit` when fitting ``values``, and
        ``EQX_ON_ERROR=nan`` gives NaN for floating-point values.
        """
        e = u.ustrip(AllowValue, self.edges.unit, self.edges)
        e, values = eqx.error_if(
            (e, self.values),
            ~jnp.all(e[1:] > e[:-1]),
            "PiecewiseConstant needs increasing edges.",
        )
        k = jnp.searchsorted(e, u.ustrip(self.edges.unit, t), side="right") - 1
        out = values[jnp.clip(k, 0, values.shape[0] - 1)]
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

    >>> def func(t: u.Q["time"]) -> ParametricQuantity["mass"]:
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
