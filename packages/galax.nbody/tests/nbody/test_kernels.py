"""Tests for the softening kernels."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from galax.nbody._src.kernels import (
    NewtonianKernel,
    PlummerKernel,
    PlummerP1Kernel,
    PlummerP2Kernel,
    SplineKernel,
)


def test_force_is_minus_grad_potential() -> None:
    """The pair acceleration -K x equals minus the gradient of the potential."""
    k = PlummerKernel()
    x = jnp.array([0.3, -0.2, 0.5])
    h = jnp.asarray(0.1)

    def phi(x):
        return k.potential(jnp.sum(x**2), h)

    np.testing.assert_allclose(
        -jax.grad(phi)(x), -k.force_factor(jnp.sum(x**2), h) * x, rtol=1e-12
    )


def test_plummer_values() -> None:
    """Check the Plummer kernel at r^2 = 3, h = 1."""
    k = PlummerKernel()
    assert k.force_factor(jnp.array(3.0), jnp.array(1.0)) == pytest.approx(4.0**-1.5)
    assert k.potential(jnp.array(3.0), jnp.array(1.0)) == pytest.approx(-0.5)


def test_combine_is_max() -> None:
    """Pair softening is the larger of the two."""
    assert PlummerKernel().combine(jnp.array(0.1), jnp.array(0.3)) == 0.3


ALL = [
    NewtonianKernel(),
    PlummerKernel(),
    PlummerP1Kernel(),
    PlummerP2Kernel(),
    SplineKernel(),
]
# r^2 values spanning the spline's q <= 0.5, 0.5 < q < 1 and q >= 1 branches at h = 1.
R2 = jnp.array([0.01, 0.09, 0.2, 0.36, 0.64, 0.9, 1.44, 4.0])


@pytest.mark.parametrize("k", ALL, ids=lambda k: type(k).__name__)
def test_force_factor_is_2_dphi_dr2(k) -> None:
    h = jnp.ones_like(R2)
    dphi = jax.vmap(jax.grad(k.potential))(R2, h)
    np.testing.assert_allclose(k.force_factor(R2, h), 2 * dphi, rtol=1e-12)


@pytest.mark.parametrize("k", ALL[1:], ids=lambda k: type(k).__name__)
def test_newtonian_far_away(k) -> None:
    r2, h = jnp.asarray(1e6), jnp.asarray(1e-2)
    np.testing.assert_allclose(k.force_factor(r2, h), r2**-1.5, rtol=1e-6)
    np.testing.assert_allclose(k.potential(r2, h), -(r2**-0.5), rtol=1e-6)


@pytest.mark.parametrize("q", [0.5, 1.0])
def test_spline_continuous(q) -> None:
    k, h, e = SplineKernel(), jnp.asarray(1.0), 1e-9
    for fn in (k.force_factor, k.potential):
        lo, hi = fn(jnp.asarray((q - e) ** 2), h), fn(jnp.asarray((q + e) ** 2), h)
        np.testing.assert_allclose(lo, hi, rtol=1e-7)


def test_spline_center_and_zero_softening() -> None:
    k, h = SplineKernel(), jnp.asarray(2.0)
    assert k.potential(jnp.asarray(0.0), h) == pytest.approx(-2.8 / 2.0)
    assert k.force_factor(jnp.asarray(0.0), h) == pytest.approx(32 / 3 / 8.0)
    assert jnp.isfinite(jax.grad(k.force_factor)(jnp.asarray(0.0), h))
    r2 = jnp.asarray(0.25)
    assert k.force_factor(r2, jnp.asarray(0.0)) == pytest.approx(8.0)


def test_spline_derivatives_at_center() -> None:
    """dΦ/dr2, d ff/dr2 and the potential's Hessian at r = 0 (Gadget polynomial)."""
    k, h = SplineKernel(), jnp.asarray(2.0)
    zero = jnp.asarray(0.0)
    assert jax.grad(k.potential)(zero, h) == pytest.approx(16 / 3 / h**3)
    assert jax.grad(k.force_factor)(zero, h) == pytest.approx(-38.4 / h**5)
    assert jax.grad(jax.grad(k.potential))(zero, h) == pytest.approx(-19.2 / h**5)
    hess = jax.hessian(lambda x: k.potential(jnp.sum(x**2), h))(jnp.zeros(3))
    np.testing.assert_allclose(hess, 32 / 3 / h**3 * np.eye(3), rtol=1e-14)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_spline_small_q_derivatives(dtype) -> None:
    """First and second r2-derivatives stay finite and accurate as q -> 0."""
    k, h = SplineKernel(), jnp.asarray(1.0, dtype)
    tiny = jnp.finfo(dtype).tiny
    r2 = jnp.asarray([tiny, 1e-30, 1e-20, 1e-12, 1e-6], dtype)
    r2 = r2[r2 >= tiny]
    q = np.sqrt(np.asarray(r2, np.float64))
    rtol = 1e-5 if dtype == jnp.float32 else 1e-12
    d = jax.vmap(jax.grad(k.force_factor), (0, None))(r2, h)
    np.testing.assert_allclose(d, 48 * q - 38.4, rtol=rtol)
    d2 = jax.vmap(jax.grad(jax.grad(k.potential)), (0, None))(r2, h)
    np.testing.assert_allclose(d2, 24 * q - 19.2, rtol=rtol)


@pytest.mark.parametrize(
    ("k", "rho"),
    [
        (PlummerKernel(), lambda d, h: 3 * h**2 / (4 * np.pi) * d**-2.5),
        (PlummerP1Kernel(), lambda d, h: 15 * h**4 / (8 * np.pi) * d**-3.5),
        (PlummerP2Kernel(), lambda d, h: 105 * h**6 / (32 * np.pi) * d**-4.5),
    ],
    ids=["Plummer", "P1", "P2"],
)
def test_plummer_family_density(k, rho) -> None:
    """The docstring densities are the Laplacian of the potential over 4 pi."""
    h = jnp.asarray(0.3)
    phi = lambda x: k.potential(jnp.sum(x**2), h)
    for x in (jnp.zeros(3), jnp.array([0.1, -0.2, 0.25]), jnp.array([1.0, 2.0, 0.5])):
        lap = jnp.trace(jax.hessian(phi)(x))
        d = jnp.sum(x**2) + h**2
        np.testing.assert_allclose(lap / (4 * np.pi), rho(d, h), rtol=1e-10)
