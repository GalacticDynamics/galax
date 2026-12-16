"""Tests for `galax.orbits.dynamical_friction`."""

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest

import galax.orbits.dynamical_friction as df

KW = {"mass": 2.0, "density": 0.7, "sigma": 0.3, "coulomb_log": 1.5, "G": 1.1}
PREF = 4 * np.pi * KW["G"] ** 2 * KW["mass"] * KW["density"] * KW["coulomb_log"]
DIRECTION = np.array([0.6, -0.48, 0.64])  # unit vector


def _reference(
    dv: np.ndarray, sigma: float = KW["sigma"]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Acceleration, its Jacobian and its sigma-derivative, from mpmath.

    a = -C g dv with g = B(X) / v^3, B(X) = erf(X) - 2X/sqrt(pi) exp(-X^2) and
    dB/dX = 4/sqrt(pi) X^2 exp(-X^2), evaluated to 40 digits.
    """
    with mp.workdps(40):
        v = mp.sqrt(mp.mpf(float(dv @ dv)))
        x = v / (mp.sqrt(2) * sigma)
        b = mp.erf(x) - 2 * x / mp.sqrt(mp.pi) * mp.exp(-x * x)
        db = 4 / mp.sqrt(mp.pi) * x**2 * mp.exp(-x * x)
        g = float(b / v**3)
        dg_dv2 = float((db / (mp.sqrt(2) * sigma * v**3) - 3 * b / v**4) / (2 * v))
        dg_dsigma = float(-db * x / (sigma * v**3))
    acc = -PREF * g * dv
    jac = -PREF * (g * np.eye(3) + 2 * dg_dv2 * np.outer(dv, dv))
    return acc, jac, -PREF * dg_dsigma * dv


def _chandrasekhar(dv: jax.Array) -> jax.Array:
    return df.chandrasekhar(dv, **KW)


# X from 1e-4 (series) across the switch at X^2 = 0.1 to the large-X tail.
X_GRID = [1e-4, 1e-2, 0.1, 0.3162, 0.3163, 1.0, 3.0, 10.0, 1e3, 1e9]


@pytest.mark.parametrize("x", X_GRID)
def test_chandrasekhar_value_and_jacobian(x: float) -> None:
    """Value and Jacobian agree with 40-digit references for all X."""
    dv = x * np.sqrt(2) * KW["sigma"] * DIRECTION
    acc, jac, _ = _reference(dv)
    np.testing.assert_allclose(_chandrasekhar(jnp.asarray(dv)), acc, rtol=1e-13)
    np.testing.assert_allclose(
        jax.jacfwd(_chandrasekhar)(jnp.asarray(dv)), jac, rtol=1e-11, atol=1e-15
    )
    np.testing.assert_allclose(
        jax.jacrev(_chandrasekhar)(jnp.asarray(dv)), jac, rtol=1e-11, atol=1e-15
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("sigma", [1e-9, 0.3, 1e9])
def test_chandrasekhar_zero_velocity(dtype, sigma: float) -> None:
    """At dv = 0 the value is 0 and the Jacobian is the series' leading term."""
    kw = {k: jnp.asarray(v, dtype) for k, v in (KW | {"sigma": sigma}).items()}
    fn = lambda dv: df.chandrasekhar(dv, **kw)
    jac0 = -PREF * 4 / (3 * np.sqrt(np.pi)) / (2 * np.sqrt(2) * sigma**3)
    dv = jnp.zeros(3, dtype)
    rtol = 1e-6 if dtype == jnp.float32 else 1e-14
    np.testing.assert_array_equal(fn(dv), 0.0)
    np.testing.assert_allclose(jax.jacfwd(fn)(dv), jac0 * np.eye(3), rtol=rtol)
    np.testing.assert_allclose(jax.jacrev(fn)(dv), jac0 * np.eye(3), rtol=rtol)
    for jacobian in (jax.jacfwd, jax.jacrev):
        grads = jacobian(lambda kw: df.chandrasekhar(dv, **kw))(kw)
        assert all(np.all(np.isfinite(g)) for g in grads.values())
        np.testing.assert_array_equal(grads["sigma"], 0.0)


@pytest.mark.parametrize("x", [1e-2, 0.3163, 3.0])
def test_chandrasekhar_parameter_gradients(x: float) -> None:
    """Gradients with respect to every parameter match the closed form."""
    dv = x * np.sqrt(2) * KW["sigma"] * DIRECTION
    acc, _, dacc_dsigma = _reference(dv)
    kw = {k: jnp.asarray(v) for k, v in KW.items()}
    # a is linear in mass, density and coulomb_log, and goes as G^2.
    expected = {k: acc / KW[k] for k in ("mass", "density", "coulomb_log")}
    expected |= {"G": 2 * acc / KW["G"], "sigma": dacc_dsigma}
    for jacobian in (jax.jacfwd, jax.jacrev):
        jac = jacobian(lambda kw: df.chandrasekhar(jnp.asarray(dv), **kw))(kw)
        for k, value in expected.items():
            np.testing.assert_allclose(jac[k], value, rtol=1e-11, err_msg=k)


def test_chandrasekhar_large_x() -> None:
    """For X >> 1 the bracket is 1, so a = -4 pi G^2 M rho lnL dv / v^3."""
    dv = 50 * np.sqrt(2) * KW["sigma"] * DIRECTION
    expected = -PREF * dv / np.linalg.norm(dv) ** 3
    np.testing.assert_allclose(_chandrasekhar(jnp.asarray(dv)), expected, rtol=1e-15)


@pytest.mark.parametrize("sigma", [1e-9, 0.3, 1e6])
@pytest.mark.parametrize("x", X_GRID)
def test_chandrasekhar_float32(x: float, sigma: float) -> None:
    """In float32 the value and derivatives are within 5e-6 of the reference.

    Over a wide range of sigma, where intermediates of the wrong size would
    overflow or underflow.
    """
    dv = x * np.sqrt(2) * sigma * DIRECTION
    kw32 = {k: jnp.float32(v) for k, v in (KW | {"sigma": sigma}).items()}
    fn = lambda dv, s=kw32["sigma"]: df.chandrasekhar(dv, **(kw32 | {"sigma": s}))
    dv32 = jnp.asarray(dv, dtype=jnp.float32)
    acc, jac, dacc_dsigma = _reference(dv, sigma)
    if np.abs(jac).max() < 1e-25:
        pytest.skip("Jacobian too close to the smallest float32 for a relative bound")
    got = fn(dv32)
    assert got.dtype == jnp.float32
    np.testing.assert_allclose(got, acc, rtol=5e-6)
    atol = 5e-6 * np.abs(jac).max()
    np.testing.assert_allclose(jax.jacfwd(fn)(dv32), jac, rtol=5e-6, atol=atol)
    np.testing.assert_allclose(jax.jacrev(fn)(dv32), jac, rtol=5e-6, atol=atol)
    # For X >> 1 the true d/dsigma ~ exp(-X^2) is what is left of terms of size
    # |a| / sigma that cancel, so the absolute error is on that scale.
    np.testing.assert_allclose(
        jax.jacfwd(fn, argnums=1)(dv32, kw32["sigma"]),
        dacc_dsigma,
        rtol=5e-6,
        atol=5e-6 * np.abs(acc).max() / sigma,
    )


def test_chandrasekhar_vmap_jit() -> None:
    """A jitted vmap over satellites matches a loop of single calls."""
    dvs = jnp.outer(jnp.array([0.0, 1e-3, 0.05, 0.4, 2.0]), jnp.asarray(DIRECTION))
    batched = jax.jit(jax.vmap(_chandrasekhar))(dvs)
    looped = jnp.stack([_chandrasekhar(dv) for dv in dvs])
    np.testing.assert_allclose(batched, looped, rtol=1e-13)


# ---------------------------------------------------------------------------
# Coulomb factors


@pytest.mark.parametrize("fn", [df.log_ratio, df.sqrt_log_ratio])
@pytest.mark.parametrize("r", [0.0, 0.5])
def test_coulomb_clamped(fn, r: float) -> None:
    """At r < b_min the factor is 0 with zero gradients, also at r = 0."""
    b_min = 2.0
    assert fn(r, b_min) == 0.0
    grads = jax.grad(fn, argnums=(0, 1))(r, b_min)
    np.testing.assert_array_equal(grads, (0.0, 0.0))


def test_coulomb_at_b_min() -> None:
    """At r = b_min, where the clamp starts, both factors are 0.

    The gradients of `log_ratio` are finite there and those of `sqrt_log_ratio`
    are 0, as its docstring says.
    """
    assert df.log_ratio(2.0, 2.0) == 0.0
    assert np.all(np.isfinite(jax.grad(df.log_ratio, argnums=(0, 1))(2.0, 2.0)))
    assert df.sqrt_log_ratio(2.0, 2.0) == 0.0
    grads = jax.grad(df.sqrt_log_ratio, argnums=(0, 1))(2.0, 2.0)
    np.testing.assert_array_equal(grads, (0.0, 0.0))


def test_log_ratio_gradient() -> None:
    """Above b_min the gradient of ln(r / b_min) reaches both arguments."""
    r, b_min = 10.0, 2.0
    np.testing.assert_allclose(
        jax.grad(df.log_ratio, argnums=(0, 1))(r, b_min), (1 / r, -1 / b_min)
    )


# ---------------------------------------------------------------------------
# Jethwa et al. (2016) b_min


def test_jethwa2016_b_min() -> None:
    """Eq. 7: 0.45 r_s below 8 kpc, 2.2 r_s - 14 above, continuous at 8 kpc."""
    r_s = jnp.array([2.0, 8.0 - 1e-12, 8.0, 12.0])
    np.testing.assert_allclose(
        jax.vmap(df.jethwa2016_b_min)(r_s), [0.9, 3.6, 3.6, 12.4], rtol=1e-11
    )


# ---------------------------------------------------------------------------
# Zentner & Bullock (2003) sigma


def _g(y: mp.mpf) -> mp.mpf:
    """NFW mass profile, M(<y r_s) up to a constant: ln(1+y) - y/(1+y)."""
    return mp.log(1 + y) - y / (1 + y)


with mp.workdps(30):
    # V_max^2 / (4 pi G rho_0 r_s^2), the maximum of g(y) / y, at y ~ 2.16.
    _Y_MAX = mp.findroot(lambda y: mp.diff(lambda z: _g(z) / z, y), 2.16)
    _VMAX2 = _g(_Y_MAX) / _Y_MAX


def _nfw_jeans_sigma_over_vmax(x: float) -> float:
    """Isotropic Jeans sigma of an NFW halo over its V_max (ZB03 Eq. 5).

    sigma^2 = 4 pi G rho_0 r_s^2 x (1+x)^2 int_x^inf g(y) / (y^3 (1+y)^2) dy
    and V_c^2 = 4 pi G rho_0 r_s^2 g(x) / x.
    """
    with mp.workdps(30):
        integrand = lambda y: _g(y) / (y**3 * (1 + y) ** 2)
        integral = mp.quad(integrand, [x, 10 * x, 100 * x, mp.inf])
        return float(mp.sqrt(x * (1 + x) ** 2 * integral / _VMAX2))


def test_zentner_bullock2003_sigma_matches_jeans() -> None:
    """Compare with a quadrature of the Jeans solution of the same NFW.

    ZB03 state 1% for x = 0.01-100. The fit is off by up to 1.61% at the ends of
    that range (x = 0.01 and 100) and within 1% for x = 0.0132-79.9, so check
    2% on the stated range and 1% on x = 0.015-75.
    """
    xs = np.geomspace(0.01, 100.0, 41)
    r_s, v_max = 15.0, 0.2
    got = jax.vmap(df.zentner_bullock2003_sigma, in_axes=(0, None, None))(
        jnp.asarray(xs * r_s), r_s, v_max
    )
    jeans = v_max * np.array([_nfw_jeans_sigma_over_vmax(x) for x in xs])
    err = np.abs(np.asarray(got) / jeans - 1)
    assert err.max() < 0.02
    assert err[(xs >= 0.015) & (xs <= 75.0)].max() < 0.01
