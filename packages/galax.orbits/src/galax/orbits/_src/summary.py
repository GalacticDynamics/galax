"""Orbit summaries: pericenter, apocenter, zmax, eccentricity and period.

This is private API.

"""

__all__ = ["apocenter", "eccentricity", "estimate_period", "pericenter", "zmax"]

from collections.abc import Callable
from jaxtyping import Array
from typing import Any, Final

from plum import dispatch

import coordinax as cx
import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

import galax.coordinates as gc

Reduce = Callable[..., Array] | None

# gala's `peak_to_peak_period` default, which gala applies in the orbit's units.
_AMPLITUDE_THRESHOLD: Final = u.Q(0.01, "kpc")

# ===================================================================
# Array cores


def _value(x: Any) -> tuple[Array, Any]:
    """Return the values of ``x`` in its own unit, and that unit (or `None`)."""
    unit = u.unit_of(x)
    return (jnp.asarray(x), None) if unit is None else (u.ustrip(unit, x), unit)


def _wrap(x: Array, unit: Any) -> Any:
    return x if unit is None else u.Q(x, unit)


def _check_times(t: Any, f: Any, /) -> None:
    """Raise unless ``t`` is ``(T,)`` or ``(*batch, T)`` for ``f`` of ``(..., T)``."""
    if jnp.ndim(t) == 0 or jnp.shape(t)[-1] != jnp.shape(f)[-1]:
        msg = (
            "t must have shape (T,) or (*batch, T), with the T of the "
            f"positions, not {jnp.shape(t)}."
        )
        raise ValueError(msg)


def _neighbours(t: Array, f: Array) -> tuple[Array, ...]:
    """Each sample of ``f`` and ``t``, broadcast together, with its two neighbours.

    The first and last samples get NaN for their missing neighbour, so they
    never compare as a peak or an extremum.
    """

    def shifted(x: Array) -> tuple[Array, Array, Array]:
        x = x.astype(jnp.result_type(x, float))
        nan = jnp.full((*x.shape[:-1], 1), jnp.nan, dtype=x.dtype)
        return (
            jnp.concat([nan, x[..., :-1]], axis=-1),
            x,
            jnp.concat([x[..., 1:], nan], axis=-1),
        )

    t, f = jnp.broadcast_arrays(t, f)
    (f0, f1, f2), (t0, t1, t2) = shifted(f), shifted(t)
    return f0, f1, f2, t0, t1, t2


def _maxima(t: Array, f: Array, *, approximate: bool) -> tuple[Array, Array]:
    """Return the local maxima of ``f`` and their times, NaN elsewhere.

    A sample is a maximum when it is above both neighbours or equal to both,
    so a flat series counts at every interior sample. A sample equal to only
    one neighbour does not count: it may be a shoulder of a rising stretch.
    Unless ``approximate``, each maximum moves to the vertex of the parabola
    through it and its two neighbours.
    """
    f0, f1, f2, t0, t1, t2 = _neighbours(t, f)
    is_max = ((f1 > f0) & (f1 > f2)) | ((f1 == f0) & (f1 == f2))
    if approximate:
        val, tmax = f1, t1
    else:
        # The parabola through the three samples, about t1:
        # f(t) = f1 + b (t - t1) + a (t - t1)^2, from divided differences, so
        # uneven or decreasing times work. At a maximum a <= 0, and a = 0 only
        # when the three samples are equal; then the sample is kept. A maximum
        # next to a repeated time is kept too. Every other sample gets the
        # steps of the parabola -(t - t1)^2, which has dt = 0, so a NaN sample
        # or a repeated time can't make the value or the gradient NaN.
        h0, h1 = t1 - t0, t2 - t1
        refine = is_max & (h0 != 0) & (h1 != 0)

        def safe(x: Array, other: float) -> Array:
            return jnp.where(refine, x, other)  # type: ignore[no-any-return]

        h0, h1 = safe(h0, 1.0), safe(h1, 1.0)
        d0, d1 = safe(f1 - f0, 1.0) / h0, safe(f2 - f1, -1.0) / h1
        a = (d1 - d0) / (h0 + h1)
        b = (d0 * h1 + d1 * h0) / (h0 + h1)
        flat = a == 0
        dt = jnp.where(flat, 0, -b / (2 * jnp.where(flat, 1, a)))
        val, tmax = f1 + b * dt / 2, t1 + dt
    return jnp.where(is_max, val, jnp.nan), jnp.where(is_max, tmax, jnp.nan)


def _extremum(t: Any, f: Any, *, sign: int, reduce: Reduce, approximate: bool) -> Any:
    """Reduce the local maxima of ``sign * f``; see `pericenter`."""
    _check_times(t, f)
    (tv, tunit), (fv, funit) = _value(t), _value(f)
    vals, times = _maxima(tv, sign * fv, approximate=approximate)
    vals = sign * vals
    if reduce is None:
        return _wrap(vals, funit), _wrap(times, tunit)
    return _wrap(reduce(vals, axis=-1), funit)


# ===================================================================
# pericenter, apocenter, zmax


def pericenter(
    orbit: gc.AbstractBasicPhaseSpaceCoordinate,
    /,
    *,
    reduce: Reduce = jnp.nanmean,
    approximate: bool = False,
) -> Any:
    r"""Return the pericenter of an orbit: the mean of the local minima of $r$.

    This follows `gala.dynamics.Orbit.pericenter`. A local minimum is an
    interior sample of the spherical radius $r$ that is below both neighbours;
    the first and last samples never count. Each minimum is moved to
    the vertex of the parabola through it and its two neighbouring samples,
    unless `approximate=True`. The time samples may be unevenly spaced or
    decreasing.

    Unlike gala, a sample equal to both neighbours also counts. A circular
    orbit, whose $r$ is the same at every sample, therefore has a pericenter
    equal to its radius, where gala finds no minimum. An integrated circular
    orbit has small errors in $r$, from the solver tolerance and, in float32,
    from round-off, so its pericenter and apocenter differ from the radius by
    about that error. In the same way an
    orbit with $z = 0$ at every sample, such as one in the xy plane, has
    [`zmax`][galax.orbits.zmax] 0 in Cartesian or cylindrical positions, where
    gala gives NaN (other position types may leave round-off in $z$). A sample
    equal to only one neighbour does not count, so a minimum exactly two samples
    wide is missed, as in gala. An orbit with no local minimum of $r$ gives
    NaN: one that only moves outward or only inward, or one too short to pass a
    pericenter.

    Parameters
    ----------
    orbit
        The orbit: any phase-space coordinate, such as an `Orbit`, with
        positions of shape `(*batch, T)` and times of shape `(T,)` or
        `(*batch, T)`.
    reduce
        Called as `reduce(values, axis=-1)` on the minima, with NaN at the other
        samples, in the unit of the orbit's positions. The default `jnp.nanmean`
        gives gala's default; `jnp.nanmin` gives the smallest pericenter. `None`
        returns every minimum instead.
    approximate
        Skip the parabola and use the sampled minima, as gala's
        `approximate=True` does.

    Returns
    -------
    Quantity or tuple of Quantity
        A length Quantity of shape `(*batch,)`. With `reduce=None`, a tuple
        `(pericenters, times)` of Quantities with shape `(*batch, T)`, NaN at
        the samples that are not minima.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.potential as gp
    >>> import galax.orbits as go

    An orbit in a Kepler potential, started at its apocenter of 10 kpc. Its
    semi-major axis is $a = 7.119$ kpc, so its pericenter is
    $2a - 10 = 4.237$ kpc:

    >>> pot = gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units="galactic")
    >>> w0 = gc.PhaseSpaceCoordinate(
    ...     q=u.Q([10.0, 0, 0], "kpc"), p=u.Q([0, 160.0, 0], "km/s"),
    ...     t=u.Q(0.0, "Gyr"))
    >>> orbit = go.compute_orbit(pot, w0, u.Q(jnp.linspace(0, 2, 2001), "Gyr"))

    >>> go.pericenter(orbit).round(3)
    Q(4.237, 'kpc')

    The method calls this function:

    >>> orbit.pericenter().round(3)
    Q(4.237, 'kpc')

    `reduce=None` gives every pericenter and its time, with NaN at the
    other samples:

    >>> peris, times = go.pericenter(orbit, reduce=None)
    >>> times[~jnp.isnan(times)][:3].round(1)
    Q([ 89. , 266.9, 444.8], 'Myr')

    The first pericenter is half a radial period, $\pi \sqrt{a^3 / G M}$
    = 89.0 Myr, after the start.

    """
    return _extremum(
        orbit.t, orbit.q.norm(), sign=-1, reduce=reduce, approximate=approximate
    )


def apocenter(
    orbit: gc.AbstractBasicPhaseSpaceCoordinate,
    /,
    *,
    reduce: Reduce = jnp.nanmean,
    approximate: bool = False,
) -> Any:
    r"""Return the apocenter of an orbit: the mean of the local maxima of $r$.

    This is [`pericenter`][galax.orbits.pericenter] with maxima in place of
    minima; see it for the arguments and the details. A circular orbit has an
    apocenter equal to its radius (up to the integration error, once integrated),
    and an orbit with no local maximum gives NaN.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.potential as gp
    >>> import galax.orbits as go

    A circular orbit of radius 8 kpc:

    >>> pot = gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units="galactic")
    >>> v = jnp.sqrt(pot.constants["G"] * u.Q(1e11, "Msun") / u.Q(8, "kpc"))
    >>> w0 = gc.PhaseSpaceCoordinate(
    ...     q=u.Q([8.0, 0, 0], "kpc"), p=u.Q([0, 1, 0], "") * v,
    ...     t=u.Q(0.0, "Gyr"))
    >>> orbit = go.compute_orbit(pot, w0, u.Q(jnp.linspace(0, 1, 101), "Gyr"))
    >>> go.apocenter(orbit).round(6)
    Q(8., 'kpc')
    >>> orbit.apocenter().round(6)
    Q(8., 'kpc')

    """
    return _extremum(
        orbit.t, orbit.q.norm(), sign=1, reduce=reduce, approximate=approximate
    )


def zmax(
    orbit: gc.AbstractBasicPhaseSpaceCoordinate,
    /,
    *,
    reduce: Reduce = jnp.nanmean,
    approximate: bool = False,
) -> Any:
    r"""Return the mean of the local maxima of $|z|$ over an orbit.

    This follows `gala.dynamics.Orbit.zmax` and works as
    [`pericenter`][galax.orbits.pericenter] does, with the local maxima of $|z|$
    in place of the local minima of $r$; see it for the arguments and the
    details.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.potential as gp
    >>> import galax.orbits as go

    A circular orbit of radius 8 kpc tilted 30 degrees out of the xy plane
    reaches $|z| = 8 \sin 30^\circ = 4$ kpc:

    >>> pot = gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units="galactic")
    >>> v = jnp.sqrt(pot.constants["G"] * u.Q(1e11, "Msun") / u.Q(8, "kpc"))
    >>> w0 = gc.PhaseSpaceCoordinate(
    ...     q=u.Q([8.0, 0, 0], "kpc"),
    ...     p=u.Q([0, jnp.cos(jnp.pi / 6), jnp.sin(jnp.pi / 6)], "") * v,
    ...     t=u.Q(0.0, "Gyr"))
    >>> orbit = go.compute_orbit(pot, w0, u.Q(jnp.linspace(0, 2, 2001), "Gyr"))
    >>> go.zmax(orbit).round(4)
    Q(4., 'kpc')
    >>> orbit.zmax().round(4)
    Q(4., 'kpc')

    """
    z = jnp.abs(cx.vconvert(cx.CartesianPos3D, orbit.q).z)
    return _extremum(orbit.t, z, sign=1, reduce=reduce, approximate=approximate)


def eccentricity(
    orbit: gc.AbstractBasicPhaseSpaceCoordinate, /, *, approximate: bool = False
) -> Array:
    r"""Return the eccentricity of an orbit from its apocenter and pericenter.

    $$ e = \frac{r_\mathrm{apo} - r_\mathrm{peri}}{r_\mathrm{apo} + r_\mathrm{peri}} $$

    with the mean apocenter and pericenter from
    [`apocenter`][galax.orbits.apocenter] and
    [`pericenter`][galax.orbits.pericenter], as in
    `gala.dynamics.Orbit.eccentricity`. A circular orbit gives 0 up to the
    integration error, and an orbit without both a local minimum and a local
    maximum of $r$ gives NaN.

    Parameters
    ----------
    orbit
        The orbit, with positions of shape `(*batch, T)`.
    approximate
        Passed on to [`apocenter`][galax.orbits.apocenter] and
        [`pericenter`][galax.orbits.pericenter].

    Returns
    -------
    Array
        The eccentricity, of shape `(*batch,)`.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.potential as gp
    >>> import galax.orbits as go

    The Kepler orbit in the example of [`pericenter`][galax.orbits.pericenter]
    has apocenter 10 kpc and semi-major axis $a = 7.119$ kpc, so
    $e = 10/a - 1 = 0.405$:

    >>> pot = gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units="galactic")
    >>> w0 = gc.PhaseSpaceCoordinate(
    ...     q=u.Q([10.0, 0, 0], "kpc"), p=u.Q([0, 160.0, 0], "km/s"),
    ...     t=u.Q(0.0, "Gyr"))
    >>> orbit = go.compute_orbit(pot, w0, u.Q(jnp.linspace(0, 2, 2001), "Gyr"))
    >>> go.apocenter(orbit).round(3)
    Q(10., 'kpc')
    >>> go.eccentricity(orbit).round(3)
    Array(0.405, dtype=float64)
    >>> orbit.eccentricity().round(3)
    Array(0.405, dtype=float64)

    """
    apo = apocenter(orbit, approximate=approximate)
    peri = pericenter(orbit, approximate=approximate)
    return u.ustrip("", (apo - peri) / (apo + peri))  # type: ignore[no-any-return]


# ===================================================================
# estimate_period


def _period(t: Array, f: Array, threshold: Array) -> Array:
    """Peak-to-peak period of ``f`` (..., T) at times ``t`` (..., T), as gala's."""
    f0, f1, f2, _, tt, _ = _neighbours(t, f)

    def spacing(m: Array) -> tuple[Array, Array]:
        # The mean spacing of consecutive peaks telescopes to
        # (last - first) / (n - 1). Using max - min makes it positive for
        # decreasing times too.
        n = m.sum(axis=-1)
        span = jnp.max(jnp.where(m, tt, -jnp.inf), axis=-1, initial=-jnp.inf) - (
            jnp.min(jnp.where(m, tt, jnp.inf), axis=-1, initial=jnp.inf)
        )
        mean_f = jnp.where(m, f1, 0).sum(axis=-1) / n
        return jnp.where(n >= 2, span / jnp.maximum(n - 1, 1), jnp.nan), mean_f

    t_max, f_max = spacing((f1 > f0) & (f1 > f2))
    t_min, f_min = spacing((f1 < f0) & (f1 < f2))
    # gala neglects oscillations whose mean peak minus mean dip is below threshold.
    period = (t_max + t_min) / 2
    return jnp.where(jnp.abs(f_max - f_min) < threshold, jnp.nan, period)  # type: ignore[no-any-return]


@dispatch.abstract
def estimate_period(*args: Any, **kwargs: Any) -> Any:
    r"""Estimate the period of an orbit from the spacing of its peaks.

    This follows `gala.dynamics.Orbit.estimate_period` and
    `gala.dynamics.util.peak_to_peak_period`. A peak (dip) is an interior
    sample that is above (below) both neighbours. The period is the mean of
    the mean time between consecutive peaks and the mean time between
    consecutive dips. It is NaN when there are fewer than two peaks or two
    dips, or when the mean peak value and the mean dip value differ by less
    than `amplitude_threshold`, which keeps small numerical wiggles from counting as an
    oscillation. Unlike gala, an orbit integrated backwards in time gives a
    positive period.

    The overloads are:

    - `estimate_period(orbit, *, amplitude_threshold=Q(0.01, "kpc"))` returns
      the periods in Cartesian $x$, $y$ and $z$, a time Quantity of shape
      `(*batch, 3)`.
    - `estimate_period(t, f, *, amplitude_threshold=Q(0.01, "kpc"))` returns
      the period of one series `f` of shape `(*batch, T)` sampled at times `t`
      of shape `(T,)` or `(*batch, T)`, with shape `(*batch,)`. Use it for,
      say, the radial period. The default threshold is for a length `f`; for
      any other `f`, pass `amplitude_threshold` in its units. For a Quantity
      `f` it may be in any compatible unit, and for a plain array `f` it must
      be a plain number in the units of `f`.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.potential as gp
    >>> import galax.orbits as go

    A circular orbit of radius 8 kpc in the xy plane has the period
    $2 \pi R / v$ in $x$ and $y$, and no oscillation in $z$:

    >>> pot = gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units="galactic")
    >>> v = jnp.sqrt(pot.constants["G"] * u.Q(1e11, "Msun") / u.Q(8, "kpc"))
    >>> w0 = gc.PhaseSpaceCoordinate(
    ...     q=u.Q([8.0, 0, 0], "kpc"), p=u.Q([0, 1, 0], "") * v,
    ...     t=u.Q(0.0, "Gyr"))
    >>> orbit = go.compute_orbit(pot, w0, u.Q(jnp.linspace(0, 2, 2001), "Gyr"))
    >>> go.estimate_period(orbit).round(1)
    Q([212., 212.,  nan], 'Myr')
    >>> (2 * jnp.pi * u.Q(8, "kpc") / v).uconvert("Myr").round(1)
    Q(212., 'Myr')

    The method calls this function:

    >>> orbit.estimate_period().round(1)
    Q([212., 212.,  nan], 'Myr')

    The radial period of the eccentric orbit in the example of
    [`pericenter`][galax.orbits.pericenter], from $r(t)$, is
    $2 \pi \sqrt{a^3 / G M} = 177.9$ Myr:

    >>> w0 = gc.PhaseSpaceCoordinate(
    ...     q=u.Q([10.0, 0, 0], "kpc"), p=u.Q([0, 160.0, 0], "km/s"),
    ...     t=u.Q(0.0, "Gyr"))
    >>> orbit = go.compute_orbit(pot, w0, u.Q(jnp.linspace(0, 2, 2001), "Gyr"))
    >>> go.estimate_period(orbit.t, orbit.q.norm()).round(1)
    Q(177.9, 'Myr')

    """
    raise NotImplementedError  # pragma: no cover


@estimate_period.dispatch  # type: ignore[attr-defined,misc]
def _estimate_period_series(
    t: Any, f: Any, /, *, amplitude_threshold: Any = _AMPLITUDE_THRESHOLD
) -> Any:
    _check_times(t, f)
    (tv, tunit), (fv, funit) = _value(t), _value(f)
    if funit is None and u.unit_of(amplitude_threshold) is not None:
        msg = (
            "estimate_period(t, f) with a plain array f needs a plain "
            "amplitude_threshold."
        )
        raise TypeError(msg)
    threshold = (
        amplitude_threshold
        if funit is None
        else u.ustrip(AllowValue, funit, amplitude_threshold)
    )
    return _wrap(_period(tv, fv, threshold), tunit)


@estimate_period.dispatch  # type: ignore[attr-defined,misc]
def _estimate_period_orbit(
    orbit: gc.AbstractBasicPhaseSpaceCoordinate,
    /,
    *,
    amplitude_threshold: Any = _AMPLITUDE_THRESHOLD,
) -> Any:
    q = cx.vconvert(cx.CartesianPos3D, orbit.q)
    xyz = jnp.stack([q.x, q.y, q.z], axis=-2)  # (*batch, 3, T)
    # A scalar t is passed on as it is, so that `_check_times` raises.
    t = orbit.t[..., None, :] if orbit.t.ndim else orbit.t
    return estimate_period(t, xyz, amplitude_threshold=amplitude_threshold)
