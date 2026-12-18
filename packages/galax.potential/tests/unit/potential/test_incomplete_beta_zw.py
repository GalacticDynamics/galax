r"""`incomplete_beta_zw` against mpmath, for large $a$ and $b$ and as $w \to 0$.

References are mpmath at 30 digits. The point under test is $(z, w)$: for
$z \leq 1/2$ it is $t = z$, above it $t = 1 - w$ with $w$ taken as exact, which
is what the function promises (the digits of $1 - z$ that $z$ cannot hold).
"""

import functools as ft
import gc

from collections.abc import Iterator

import jax
import mpmath as mp
import numpy as np
import pytest

import quaxed.numpy as jnp

from galax.potential._src.utils import incomplete_beta_zw


@pytest.fixture(autouse=True)
def _collect_garbage() -> Iterator[None]:
    """Collect garbage after each test.

    A test can leave objects in reference cycles that Python's collector
    rarely reaches, and without this the memory grows with every test.
    """
    yield
    gc.collect()


# z <= 1/2 for the first four; the rest are given by w, down to 1 - z = 1e-12.
Z_LOW = [1e-6, 0.1, 0.3, 0.5]
W_HIGH = [0.49, 0.3, 0.1, 1e-8, 1e-12]
# All three routes, large a and b, the switch at a = 8 and b = 10, and small b > 0.
AB = [
    (0.5, 0.5),
    (0.5, 100.0),
    (15.0, 35.0),
    (40.0, 0.5),
    (40.0, 100.0),
    (8.0, 10.0),
    (8.0, 10.001),
    (8.001, 10.0),
    (1.0, 0.0),
    (2.0, -0.5),
    # a > 8 with b < 0.1, including b <= 0: the split at a / (a + 2).
    (40.0, 0.0),
    (40.0, -4.5),
    (30.0, 1e-8),
    (40.0, 0.0999),
    (40.0, 0.1),
]


def _point(z: float, w: float) -> mp.mpf:
    return mp.mpf(z) if z <= 0.5 else 1 - mp.mpf(w)


def _ref(a: float, b: float, z: float, w: float) -> float:
    return float(mp.betainc(mp.mpf(a), mp.mpf(b), 0, _point(z, w)))


# One jitted function, defined once and shared by the tests below, so each test
# compiles once for all its (a, b) cases, not once per case.
_beta_zw = jax.jit(jax.vmap(incomplete_beta_zw, in_axes=(None, None, 0, 0)))


def _zw() -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(Z_LOW + [1.0 - w for w in W_HIGH])
    w = np.asarray([1.0 - v for v in Z_LOW] + W_HIGH)
    return z, w


@pytest.mark.parametrize(("a", "b"), AB)
def test_matches_mpmath(a: float, b: float) -> None:
    r"""Large and small $a$, $b$, from $z = 10^{-6}$ to $w = 10^{-12}$.

    Asserted at 1e-12. ``a`` and ``b`` are traced and ``z``, ``w`` batched, in one jit.
    """
    z, w = _zw()
    got = _beta_zw(jnp.asarray(a), jnp.asarray(b), z, w)
    ref = np.asarray([_ref(a, b, zi, wi) for zi, wi in zip(z, w, strict=True)])
    np.testing.assert_allclose(got, ref, rtol=1e-12)


@pytest.mark.parametrize(("a", "b"), [(200.0, -3.0), (200.0, 0.5), (1000.0, 0.5)])
def test_large_a_mid_w(a: float, b: float) -> None:
    r"""$w \approx 0.4$, with XLA CPU's `log1p` 3e-14 off (relative), times $a$.

    Asserted at 1e-12; with `log1p` it is off by several times that at
    $a = 1000$.
    """
    w = np.linspace(0.35, 0.45, 11)
    got = _beta_zw(jnp.asarray(a), jnp.asarray(b), 1.0 - w, w)
    ref = [_ref(a, b, 1.0 - wi, wi) for wi in w]
    np.testing.assert_allclose(got, ref, rtol=1e-12)


def test_batched_a_b_gradients_are_finite() -> None:
    """A batched ``a`` or ``b`` runs both routes (`lax.switch` becomes a select).

    No lane may give a NaN or infinite gradient, at $w = 0$ ($z = 1$).
    """
    a = jnp.asarray([3.0, 15.0])
    b = jnp.asarray([-0.5, 35.0])
    grad = jax.vmap(
        jax.grad(incomplete_beta_zw, argnums=(0, 1)), in_axes=(0, 0, None, None)
    )
    assert np.all(np.isfinite(np.asarray(grad(a, b, 1.0, 0.0))))


def test_derivatives_match_mpmath() -> None:
    """``jax.grad`` along $w = 1 - z$, and in $a$ and $b$, on the reflected route.

    d/dz is the integrand; d/da and d/db by `mpmath.diff`. Asserted at 1e-8.
    """
    a, b, zv = 15.0, 35.0, 0.9
    t = mp.mpf(zv)

    def f(a_, b_, z_):
        return incomplete_beta_zw(a_, b_, z_, 1.0 - z_)

    da, db, dz = jax.grad(f, argnums=(0, 1, 2))(
        jnp.asarray(a), jnp.asarray(b), jnp.asarray(zv)
    )
    aa, bb = mp.mpf(a), mp.mpf(b)
    ref_z = float(t ** (aa - 1) * (1 - t) ** (bb - 1))
    ref_a = float(mp.diff(lambda x: mp.betainc(x, bb, 0, t), aa))
    ref_b = float(mp.diff(lambda x: mp.betainc(aa, x, 0, t), bb))
    np.testing.assert_allclose([dz, da, db], [ref_z, ref_a, ref_b], rtol=1e-8)


# The first two are on the split route; the rest on the reflected one, b = 0.1
# included (float32(0.1) > 0.1, so `b < _SPLIT_B_MAX` is False).
F32_AB = [
    (12.0, 0.09),
    (20.0, 0.0),
    (8.001, 0.1),
    (12.0, 0.5),
    (20.0, 0.1),
    (15.0, 35.0),
    (50.0, 10.0),
]
F32_W = [0.7, 0.1, 1e-3, 1e-8]


@jax.jit
@ft.partial(jax.vmap, in_axes=(None, None, 0, 0))
def _value_and_ab_grad(a: jax.Array, b: jax.Array, z: jax.Array, w: jax.Array) -> tuple:
    value, (da, db) = jax.value_and_grad(incomplete_beta_zw, argnums=(0, 1))(a, b, z, w)
    return value, da, db


@pytest.mark.parametrize(("a", "b"), F32_AB)
def test_float32_value_and_derivatives(a: float, b: float) -> None:
    r"""float32 value and $a$, $b$ derivatives for $8 < a < 120$.

    The split and reflection routes, against mpmath at the float32 inputs.

    Asserted at 2e-5 for the value and 5e-5 for the derivatives on every
    (a, b) in `F32_AB` and every w in `F32_W`.
    """
    f32 = np.float32
    w32 = np.asarray(F32_W, dtype=f32)
    z32 = (1 - np.asarray(F32_W)).astype(f32)
    got = _value_and_ab_grad(
        jnp.asarray(a, dtype=jnp.float32), jnp.asarray(b, dtype=jnp.float32), z32, w32
    )
    assert all(g.dtype == jnp.float32 for g in got)
    aa, bb = mp.mpf(float(f32(a))), mp.mpf(float(f32(b)))
    ref = []
    # Forward differences, h = 1e-15 at 40 digits: truncation ~ h, far below 1e-4.
    with mp.workdps(40):
        h = mp.mpf("1e-15")
        for w in w32:
            t = 1 - mp.mpf(float(w))

            def beta(x: mp.mpf, y: mp.mpf, t: mp.mpf = t) -> mp.mpf:
                return mp.betainc(x, y, 0, t, regularized=False)

            b0 = beta(aa, bb)
            ref.append(
                [
                    float(b0),
                    float((beta(aa + h, bb) - b0) / h),
                    float((beta(aa, bb + h) - b0) / h),
                ]
            )
    ref = np.asarray(ref).T
    np.testing.assert_allclose(got[0], ref[0], rtol=2e-5)
    np.testing.assert_allclose(got[1:], ref[1:], rtol=5e-5)


NEAR_POLE_W = [0.45, 0.3, 0.1, 1e-3, 1e-8, 1e-16]


@jax.jit
@ft.partial(jax.vmap, in_axes=(None, None, 0))
def _value_and_bw_grad(a: jax.Array, b: jax.Array, w: jax.Array) -> tuple:
    def f(b_: jax.Array, w_: jax.Array) -> jax.Array:
        return incomplete_beta_zw(a, b_, 1.0 - w_, w_)

    return f(b, w), *jax.grad(f, argnums=(0, 1))(b, w)


@pytest.mark.parametrize("a", [0.75, 2.0, 20.0])
@pytest.mark.parametrize("b", [0.0, 2e-3, -2e-3, 0.05, 0.25, -0.3, -1.002, -2.0])
def test_near_pole_matches_mpmath(a: float, b: float) -> None:
    r"""$b + m$ near 0 (Zhao's $\beta \to 3$ or $\gamma \to 2$), $w$ down to 1e-16.

    The term $(w_0^s - w^s)/s$ cancels as $s\ln(w_0/w) \to 0$. Value,
    $b$-derivative (relative to the value, as in $d\ln B/db$) and
    $w$-derivative against mpmath, asserted at 2e-13 for all three.
    """
    aa, bb = mp.mpf(a), mp.mpf(b)

    def mp_b(b_: mp.mpf, t: mp.mpf) -> mp.mpf:  # DLMF 8.17.8
        return t**aa / aa * mp.hyp2f1(aa, 1 - b_, aa + 1, t)

    ref, ref_b, ref_w = [], [], []
    # The b-derivative by a forward difference, h = 1e-20 at 50 digits.
    with mp.workdps(50):
        h = mp.mpf("1e-20")
        for w in NEAR_POLE_W:
            t = 1 - mp.mpf(w)
            ref.append(float(mp_b(bb, t)))
            ref_b.append(float((mp_b(bb + h, t) - mp_b(bb, t)) / h))
            ref_w.append(float(-(t ** (aa - 1)) * mp.mpf(w) ** (bb - 1)))
    val, db, dw = _value_and_bw_grad(
        jnp.asarray(a), jnp.asarray(b), jnp.asarray(NEAR_POLE_W)
    )
    ref = np.asarray(ref)
    np.testing.assert_allclose(val, ref, rtol=2e-13)
    np.testing.assert_allclose((np.asarray(db) - ref_b) / ref, 0.0, atol=2e-13)
    np.testing.assert_allclose(dw, ref_w, rtol=2e-13)
