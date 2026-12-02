"""Tests for `galax.potential.params.Integrated`."""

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


def test_linear_rate_with_shifted_lower_limit() -> None:
    # same rate as above, integrated from 1 to 3 Myr: 10 * 2 + 2 * (2**2 - 0) / 2 = 24.
    rate = gpp.Linear(
        slope=u.Q(2, "deg/Myr2"),
        point_time=u.Q(1, "Myr"),
        point_value=u.Q(10, "deg/Myr"),
    )
    p = gpp.Integrated(rate=rate, value=u.Q(0, "deg"), point_time=u.Q(1, "Myr"))
    assert jnp.isclose(p(u.Q(3, "Myr")).ustrip("deg"), 24)


def test_frequency_rate_on_angle_value_is_radians() -> None:
    omega = u.Q(52.2, "km/(s kpc)")
    p = gpp.Integrated(rate=omega, value=u.Q(25, "deg"))
    t = u.Q(100, "Myr")
    expected = u.Q(25, "deg") + u.Q(u.ustrip("", omega * t), "rad")
    assert jnp.isclose(p(t).ustrip("rad"), expected.ustrip("rad"))
    assert u.dimension_of(p(t)) == u.dimension("angle")


def test_ustrip_batch_and_jit() -> None:
    p = gpp.Integrated(rate=u.Q(10, "deg/Myr"), value=u.Q(5, "deg"))
    ts = u.Q(jnp.asarray([0.0, 1.0, 3.0]), "Myr")
    out = jax.jit(lambda t: p(t, ustrip=u.unit("deg")))(ts)
    assert jnp.allclose(out, jnp.asarray([5.0, 15.0, 35.0]))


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
