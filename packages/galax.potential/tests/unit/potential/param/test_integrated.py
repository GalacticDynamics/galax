"""Tests for `galax.potential.params.Integrated`."""

import math
from fractions import Fraction

from types import MappingProxyType

import astropy.units as au
import jax
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.potential.params as gpp


def test_constant_rate() -> None:
    p = gpp.Integrated(rate=u.Q(10, "deg/Myr"), value=u.Q(5, "deg"))
    assert isinstance(p.rate, gpp.Constant)
    assert jnp.isclose(p(u.Q(3, "Myr")).ustrip("deg"), 35)


def test_linear_rate_steady_slowdown() -> None:
    # rate(t') = 10 + 2 (t' - 1) deg/Myr; its integral from 0 to 3 Myr is 33 deg.
    rate = gpp.Linear(
        slope=u.Q(2, "deg/Myr2"),
        point_time=u.Q(1, "Myr"),
        point_value=u.Q(10, "deg/Myr"),
    )
    p = gpp.Integrated(rate=rate, value=u.Q(0, "deg"))
    assert jnp.isclose(p(u.Q(3, "Myr")).ustrip("deg"), 33)


def test_point_time_shifts_the_lower_limit() -> None:
    p = gpp.Integrated(
        rate=u.Q(10, "deg/Myr"), value=u.Q(5, "deg"), point_time=u.Q(1, "Myr")
    )
    assert jnp.isclose(p(u.Q(1, "Myr")).ustrip("deg"), 5)
    assert jnp.isclose(p(u.Q(3, "Myr")).ustrip("deg"), 25)


def test_angle_needs_an_angular_rate() -> None:
    p = gpp.Integrated(rate=u.Q(0.05, "rad/Myr"), value=u.Q(25, "deg"))
    out = p(u.Q(100, "Myr"))
    assert jnp.isclose(out.ustrip("rad"), u.ustrip("rad", u.Q(25, "deg")) + 5.0)
    assert u.dimension_of(out) == u.dimension("angle")


def test_frequency_rate_on_angle_value_is_refused() -> None:
    with pytest.raises(ValueError, match="angular rate"):
        gpp.Integrated(rate=u.Q(52.2, "km/(s kpc)"), value=u.Q(25, "deg"))


def test_linear_rate_with_wrong_dimension_is_refused() -> None:
    rate = gpp.Linear(slope=u.Q(1.0, "kpc/Myr2"), point_value=u.Q(1.0, "kpc/Myr"))
    with pytest.raises(ValueError, match="dimension of the value"):
        gpp.Integrated(rate=rate, value=u.Q(0.0, "deg"))


@pytest.mark.parametrize(
    "rate",
    [
        10 * au.deg / au.Myr,
        {"value": 10.0, "unit": "deg/Myr"},
        MappingProxyType({"value": 10.0, "unit": "deg/Myr"}),
    ],
    ids=["astropy", "dict", "mapping"],
)
def test_whatever_constant_takes_is_a_rate(rate) -> None:
    p = gpp.Integrated(rate=rate, value=u.Q(5.0, "deg"))
    assert jnp.isclose(p(u.Q(3.0, "Myr")).ustrip("deg"), 35.0)


def test_rate_without_units_is_refused() -> None:
    with pytest.raises(TypeError, match="rate with units"):
        gpp.Integrated(rate=10.0, value=u.Q(0.0, "deg"))


def test_linear_rate_batch_and_jit_with_mixed_time_units() -> None:
    # rate(t') = 10 + 2 (t' - 1 Myr) deg/Myr, with the times given in Gyr.
    rate = gpp.Linear(
        slope=u.Q(2, "deg/Myr2"),
        point_time=u.Q(1, "Myr"),
        point_value=u.Q(10, "deg/Myr"),
    )
    p = gpp.Integrated(rate=rate, value=u.Q(0, "deg"), point_time=u.Q(0.001, "Gyr"))
    ts = u.Q(jnp.asarray([0.001, 0.002, 0.004]), "Gyr")  # 1, 2, 4 Myr
    # integral from 1 Myr: 10 dt + dt**2, for dt = 0, 1, 3 Myr.
    out = jax.jit(lambda t: p(t, ustrip=u.unit("deg")))(ts)
    assert jnp.allclose(out, jnp.asarray([0.0, 11.0, 39.0]))


def test_custom_rate_is_refused() -> None:
    rate = gpp.Custom(lambda _t, **_: u.Q(1.0, "deg/Myr"))
    with pytest.raises(TypeError, match="Custom"):
        gpp.Integrated(rate=rate, value=u.Q(0, "deg"))


@pytest.mark.parametrize(
    ("v", "s", "t_r", "t0", "t"),
    [
        (10.0, 2.0, 1.0, 0.0, 3.0),  # ordinary
        (10.0, 2.0, 1.0, 2.5, 2.5),  # zero duration
        (10.0, 0.0, 1.0, 0.0, 3.0),  # zero slope
        (10.0, -2.0, 1.0, 0.0, 3.0),  # negative slope
        (1.0, 1e-3, 0.0, 1e4, 1e4 + 1.0),  # large times, short interval
        (1.0, 1e-3, 5e3, 0.0, 1e4),  # large times, long interval
        (0.0, 1e-3, 1e4, 1e4, 1e4 + 0.1),  # starts at rest at a large time
        (10.0, 2.0, 1.0, 3.0, 0.0),  # negative duration
    ],
)
def test_linear_rate_no_worse_than_the_old_closed_form(
    v: float, s: float, t_r: float, t0: float, t: float
) -> None:
    """Integrating by the end values is at least as accurate as the old closed form.

    The reference is exact rational arithmetic on the same float inputs. The old
    closed form is ``v (t - t0) + (s / 2) [(t - t_r)**2 - (t0 - t_r)**2]``.
    """
    q = Fraction
    exact = q(v) * (q(t) - q(t0)) + q(s) / 2 * (
        (q(t) - q(t_r)) ** 2 - (q(t0) - q(t_r)) ** 2
    )
    old = v * (t - t0) + (s / 2) * ((t - t_r) ** 2 - (t0 - t_r) ** 2)

    rate = gpp.Linear(
        slope=u.Q(s, "deg/Myr2"),
        point_time=u.Q(t_r, "Myr"),
        point_value=u.Q(v, "deg/Myr"),
    )
    p = gpp.Integrated(rate=rate, value=u.Q(0.0, "deg"), point_time=u.Q(t0, "Myr"))
    new = float(p(u.Q(t, "Myr"), ustrip=u.unit("deg")))

    err_new = abs(q(new) - exact)
    err_old = abs(q(old) - exact)
    ulp = abs(q(math.ulp(float(exact))))
    assert err_new <= max(err_old, 2 * ulp)


def test_subclass_of_a_closed_form_rate_is_refused() -> None:
    """A subclass may change ``__call__``, so its integral is not known."""

    class MyLinear(gpp.Linear):
        pass

    rate = MyLinear(slope=u.Q(0.0, "deg/Myr2"), point_value=u.Q(1.0, "deg/Myr"))
    with pytest.raises(TypeError, match="MyLinear"):
        gpp.Integrated(rate=rate, value=u.Q(0.0, "deg"))


def test_constant_rate_batch_and_jit_ustrip_is_a_bare_array() -> None:
    p = gpp.Integrated(rate=u.Q(10, "deg/Myr"), value=u.Q(5, "deg"))
    ts = u.Q(jnp.asarray([0.0, 1.0, 3.0]), "Myr")
    out = jax.jit(lambda t: p(t, ustrip=u.unit("deg")))(ts)
    assert isinstance(out, jax.Array)
    assert jnp.allclose(out, jnp.asarray([5.0, 15.0, 35.0]))
