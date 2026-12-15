"""Tests for the spherical and solid harmonics."""

import math

import jax
import pytest

import quaxed.numpy as jnp

from galax.potential._src.harmonic.ylm import iter_solid_harmonics, iter_Ylm

_a1 = math.sqrt(3 / (4 * math.pi))
_b1 = math.sqrt(3 / (8 * math.pi))
_a2 = math.sqrt(5 / (16 * math.pi))
_b2 = math.sqrt(15 / (8 * math.pi))
_c2 = math.sqrt(15 / (32 * math.pi))


def _term(l: int, m: int, part: str):
    def f(x):
        terms = {(a, b): (re, im) for a, b, re, im in iter_solid_harmonics(2, x)}
        return terms[l, m][part == "im"]

    return f


def test_solid_harmonics_equal_rl_ylm() -> None:
    """``R_l^m(x) = r^l Y_l^m(x / r)`` away from the origin, every term."""
    xyz = jnp.asarray([[0.3, -1.2, 0.7], [2.0, 0.5, -1.5], [0.0, 0.0, 1.3]])
    r = jnp.linalg.norm(xyz, axis=-1)
    solid = iter_solid_harmonics(6, xyz)
    plain = iter_Ylm(6, xyz / r[:, None])
    assert len(solid) == len(plain)
    for (l, m, sr, si), (l2, m2, yr, yi) in zip(solid, plain, strict=True):
        assert (l, m) == (l2, m2)
        assert jnp.allclose(sr, r**l * yr, rtol=1e-13, atol=1e-15)
        assert jnp.allclose(si, r**l * yi, rtol=1e-13, atol=1e-15)


def test_solid_harmonics_finite_where_r2_overflows() -> None:
    """The l = m + 1 step has no r**2 term, so it is finite when r**2 is inf."""
    x = jnp.asarray([0.0, 0.0, 1e160])
    _, (_, _, r10, _), (_, _, r11, i11) = iter_solid_harmonics(1, x)
    assert jnp.isclose(r10, _a1 * 1e160, rtol=1e-13)
    assert r11 == 0
    assert i11 == 0


def _sym(i: int, j: int, v: float) -> list[list[float]]:
    out = [[0.0] * 3 for _ in range(3)]
    out[i][j] = out[j][i] = v
    return out


@pytest.mark.parametrize(
    ("l", "m", "part", "expected"),
    [
        # gradients of the l = 1 terms
        (1, 0, "re", [0.0, 0.0, _a1]),
        (1, 1, "re", [-_b1, 0.0, 0.0]),
        (1, 1, "im", [0.0, -_b1, 0.0]),
        # Hessians of the l = 2 terms
        (2, 0, "re", [[-2 * _a2, 0, 0], [0, -2 * _a2, 0], [0, 0, 4 * _a2]]),
        (2, 1, "re", _sym(0, 2, -_b2)),
        (2, 1, "im", _sym(1, 2, -_b2)),
        (2, 2, "re", [[2 * _c2, 0, 0], [0, -2 * _c2, 0], [0, 0, 0]]),
        (2, 2, "im", _sym(0, 1, 2 * _c2)),
    ],
)
def test_solid_harmonic_derivatives_at_origin(
    l: int, m: int, part: str, expected: list
) -> None:
    """At ``x = 0`` the l = 1 gradients and l = 2 Hessians take their closed forms."""
    f = _term(l, m, part)
    d = jax.grad(f) if l == 1 else jax.hessian(f)
    got = d(jnp.zeros(3))
    assert jnp.allclose(got, jnp.asarray(expected), rtol=0, atol=1e-14)
