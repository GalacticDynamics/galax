"""Tests for `galax.potential.params.LogisticRamp`."""

import jax
import jax.numpy as jnp
import pytest

import unxt as u

import galax.potential.params as gpp


def ramp(t_mid: float = 2.0, width: float = 0.5) -> gpp.LogisticRamp:
    return gpp.LogisticRamp(t_mid=u.Q(t_mid, "Gyr"), width=u.Q(width, "Gyr"))


def f(t_gyr, t_mid=2.0, width=0.5):
    return ramp(t_mid, width)(u.Q(t_gyr, "Gyr"), ustrip=u.unit(""))


def test_half_at_t_mid_with_the_logistic_slope() -> None:
    assert jnp.isclose(f(2.0), 0.5)
    assert ramp()(u.Q(2.0, "Gyr")).unit == u.unit("")
    assert jnp.isclose(jax.grad(f)(2.0), 1 / (4 * 0.5))


def test_tends_to_zero_and_one() -> None:
    assert f(-100.0) < 1e-30
    assert f(100.0) == 1.0


def test_negative_width_mirrors_the_ramp() -> None:
    t = jnp.linspace(-1.0, 5.0, 13)
    assert jnp.allclose(f(t, width=-0.5), 1 - f(t, width=0.5))
    assert jnp.isclose(jax.grad(f)(2.0, 2.0, -0.5), -1 / (4 * 0.5))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_stable_far_from_t_mid(dtype: type) -> None:
    t = jnp.asarray([-1e4, -1e2, 0.0, 1e2, 1e4], dtype=dtype)
    out = f(t)
    assert out.dtype == dtype
    assert jnp.all(jnp.isfinite(out))
    assert jnp.all((out >= 0) & (out <= 1))
    g = jax.vmap(jax.grad(f))(t)
    assert jnp.all(jnp.isfinite(g))
    assert jnp.all(g >= 0)


def test_batch_and_jit() -> None:
    ts = u.Q(jnp.asarray([0.0, 2.0, 4.0]), "Gyr")
    out = jax.jit(lambda t: ramp()(t, ustrip=u.unit("")))(ts)
    assert out.shape == (3,)
    assert jnp.isclose(out[1], 0.5)
    assert out[0] < out[1] < out[2]


def test_zero_width_is_an_error() -> None:
    with pytest.raises(Exception, match="needs a non-zero width"):
        ramp(width=0.0)


def test_zero_width_is_an_error_under_jit() -> None:
    def mk(width: float) -> float:
        return f(2.0, width=width)

    with pytest.raises(Exception, match="needs a non-zero width"):
        jax.jit(mk)(0.0)


def test_nan_width_is_an_error() -> None:
    with pytest.raises(Exception, match="needs a non-zero width"):
        ramp(width=float("nan"))
