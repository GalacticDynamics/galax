"""Tests for `galax.potential.params.SmoothSwitch`."""

import jax
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.potential.params as gpp

S = gpp.SmoothSwitch(t_start=u.Q(1, "Gyr"), t_end=u.Q(3, "Gyr"))


def f(t_gyr: float) -> float:
    return S(u.Q(t_gyr, "Gyr"), ustrip=u.unit(""))


def test_limits_and_midpoint() -> None:
    assert f(0.0) == 0.0
    assert f(1.0) == 0.0
    assert jnp.isclose(f(2.0), 0.5)
    assert f(3.0) == 1.0
    assert f(10.0) == 1.0


def test_equals_quintic_smoothstep() -> None:
    x = 0.3  # fraction of the way from t_start to t_end
    assert jnp.isclose(f(1.0 + 2 * x), 6 * x**5 - 15 * x**4 + 10 * x**3)


def test_first_and_second_derivatives_vanish_at_the_ends() -> None:
    d1 = jax.grad(f)
    d2 = jax.grad(d1)
    for t in (1.0, 3.0):
        assert jnp.isclose(d1(t), 0.0, atol=1e-12)
        assert jnp.isclose(d2(t), 0.0, atol=1e-12)


def test_batch_and_jit() -> None:
    ts = u.Q(jnp.asarray([0.0, 2.0, 4.0]), "Gyr")
    out = jax.jit(lambda t: S(t, ustrip=u.unit("")))(ts)
    assert jnp.allclose(out, jnp.asarray([0.0, 0.5, 1.0]))


def test_other_time_units() -> None:
    assert jnp.isclose(S(u.Q(2000, "Myr"), ustrip=u.unit("")), 0.5)


@pytest.mark.parametrize(("t_start", "t_end"), [(3.0, 1.0), (1.0, 1.0)])
def test_end_not_after_start_is_an_error(t_start: float, t_end: float) -> None:
    with pytest.raises(Exception, match="t_end"):
        gpp.SmoothSwitch(t_start=u.Q(t_start, "Gyr"), t_end=u.Q(t_end, "Gyr"))


@pytest.mark.parametrize(("t_start", "t_end"), [(3.0, 1.0), (1.0, 1.0)])
def test_end_not_after_start_is_an_error_under_jit(
    t_start: float, t_end: float
) -> None:
    def mk(start: float, end: float) -> float:
        s = gpp.SmoothSwitch(t_start=u.Q(start, "Gyr"), t_end=u.Q(end, "Gyr"))
        return s(u.Q(2.0, "Gyr"), ustrip=u.unit(""))

    with pytest.raises(Exception, match="t_end"):
        jax.jit(mk)(t_start, t_end)
