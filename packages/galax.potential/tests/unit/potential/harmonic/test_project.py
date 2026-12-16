"""Tests for the angular projection machinery."""

import functools as ft
import math

import jax
import numpy as np
import pytest
import scipy.special as sps

import quaxed.numpy as jnp

import galax.potential._src.harmonic.project as project
from galax.potential._src.harmonic.project import (
    _grid_dtype,
    angular_grid,
    default_angular_resolution,
    harmonic_coeffs,
    lm_keys,
    log_harmonic_coeffs,
    real_ylm,
)
from galax.potential._src.symmetry import SpatialSymmetry


def test_lm_keys_none_is_every_mode() -> None:
    """`SpatialSymmetry.NONE` keeps all (l, m) with -l <= m <= l."""
    assert lm_keys(2, SpatialSymmetry.NONE) == (
        (0, 0),
        (1, -1),
        (1, 0),
        (1, 1),
        (2, -2),
        (2, -1),
        (2, 0),
        (2, 1),
        (2, 2),
    )


def test_lm_keys_accepts_none_as_an_alias_for_symmetry_none() -> None:
    assert lm_keys(2, None) == lm_keys(2, SpatialSymmetry.NONE)


def test_lm_keys_spherical_is_monopole_only() -> None:
    assert lm_keys(8, SpatialSymmetry.SPHERICAL) == ((0, 0),)


def test_lm_keys_zrotation_is_every_l_with_m_zero() -> None:
    """Rotation about z kills m != 0 and nothing else -- odd l is kept."""
    assert lm_keys(5, SpatialSymmetry.ZROTATION) == (
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 0),
        (4, 0),
        (5, 0),
    )


def test_lm_keys_zrotation_zreflection_is_even_l_with_m_zero() -> None:
    """Adding z -> -z to the z-rotation drops the odd l."""
    assert lm_keys(5, SpatialSymmetry.ZROTATION_ZREFLECTION) == ((0, 0), (2, 0), (4, 0))


def test_zrotation_retains_odd_l_of_a_z_offset_density() -> None:
    """An exactly z-rotation-invariant density offset in z has odd-l power.

    `SpatialSymmetry.ZROTATION` constrains rotation about z, not z -> -z. Restricting
    to even l -- as `SpatialSymmetry.ZROTATION_ZREFLECTION` does, and as anything
    calling that combination simply "axisymmetric" would -- silently discards
    that power: here the (1, 0) mode is 27% of the monopole.
    """

    def rho(xyz, t):
        R2 = xyz[..., 0] ** 2 + xyz[..., 1] ** 2
        z = xyz[..., 2]
        return jnp.exp(-jnp.sqrt(R2 + 1.0)) * jnp.exp(-(((z - 2.0) / 3.0) ** 2))

    l_max = 4
    keys = lm_keys(l_max, SpatialSymmetry.ZROTATION)
    assert keys == ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0))
    # ZROTATION_ZREFLECTION would drop exactly the odd-l modes measured below.
    assert lm_keys(l_max, SpatialSymmetry.ZROTATION_ZREFLECTION) == (
        (0, 0),
        (2, 0),
        (4, 0),
    )

    # Converged quadrature, so this measures the mode set and not the rule.
    got = harmonic_coeffs(
        rho, jnp.asarray([1.0]), l_max, keys, 60, 61, jnp.asarray(0.0)
    )
    rho_lm = dict(zip(keys, got[0], strict=True))

    assert jnp.isclose(rho_lm[(0, 0)], 0.6298936286502026, rtol=1e-10)
    assert jnp.isclose(rho_lm[(1, 0)], 0.17199367509517, rtol=1e-10)
    assert jnp.isclose(rho_lm[(3, 0)], 0.015176113051951181, rtol=1e-10)
    # The dropped modes are not negligible: (1, 0) is 27% of the monopole.
    assert rho_lm[(1, 0)] / rho_lm[(0, 0)] > 0.25
    assert rho_lm[(3, 0)] / rho_lm[(0, 0)] > 0.02


def test_lm_keys_plane_reflection_is_even_l_even_nonneg_m() -> None:
    """Reflection about all three principal planes: both indices even, m >= 0."""
    assert lm_keys(4, SpatialSymmetry.PLANE_REFLECTION) == (
        (0, 0),
        (2, 0),
        (2, 2),
        (4, 0),
        (4, 2),
        (4, 4),
    )


def test_lm_keys_zreflection_is_even_l_plus_m() -> None:
    """Under z -> -z alone, every m of either sign with l + m even is kept."""
    assert lm_keys(2, SpatialSymmetry.ZREFLECTION) == (
        (0, 0),
        (1, -1),
        (1, 1),
        (2, -2),
        (2, 0),
        (2, 2),
    )


def test_zreflection_keeps_exactly_the_modes_even_in_z() -> None:
    """The kept real harmonics are even under z -> -z, the dropped ones odd."""
    l_max = 4
    every = lm_keys(l_max, SpatialSymmetry.NONE)
    kept = set(lm_keys(l_max, SpatialSymmetry.ZREFLECTION))
    uvec = jax.random.normal(jax.random.key(1), (32, 3))
    uvec = uvec / jnp.linalg.vector_norm(uvec, axis=-1, keepdims=True)
    Y = real_ylm(l_max, every, uvec)
    Y_flip = real_ylm(l_max, every, uvec * jnp.asarray([1.0, 1.0, -1.0]))
    sign = jnp.asarray([1.0 if k in kept else -1.0 for k in every])[:, None]
    assert jnp.allclose(Y_flip, sign * Y, rtol=1e-12, atol=1e-12)


def test_lm_keys_rejects_unknown_symmetry() -> None:
    with pytest.raises(ValueError, match="Unknown symmetry"):
        lm_keys(4, "octahedral")


@pytest.mark.parametrize("sym", list(SpatialSymmetry))
def test_plain_string_and_member_behave_identically(sym) -> None:
    """`SpatialSymmetry` is a `StrEnum`: the value is accepted wherever the member is."""  # noqa: E501
    assert sym == sym.value
    assert lm_keys(5, sym.value) == lm_keys(5, sym)


def test_real_ylm_is_orthonormal() -> None:
    """<Y_lm, Y_l'm'> = delta over a Gauss-Legendre x uniform-phi grid.

    Exercises the sqrt(2) real-harmonic convention: get it wrong and the
    diagonal comes out at 2 or 1/2 rather than 1.
    """
    l_max = 4
    keys = lm_keys(l_max, None)

    # Quadrature exact enough for degree-2*l_max integrands.
    n_theta, n_phi = 3 * l_max + 2, 4 * l_max + 3
    x, w = np.polynomial.legendre.leggauss(n_theta)
    cos_t = jnp.asarray(x)
    sin_t = jnp.sqrt(1.0 - cos_t**2)
    phi = jnp.arange(n_phi) * (2.0 * jnp.pi / n_phi)
    uvec = jnp.stack(
        [
            sin_t[:, None] * jnp.cos(phi)[None, :],
            sin_t[:, None] * jnp.sin(phi)[None, :],
            jnp.broadcast_to(cos_t[:, None], (n_theta, n_phi)),
        ],
        axis=-1,
    )
    weights = jnp.asarray(w)[:, None] * (2.0 * jnp.pi / n_phi)

    Y = real_ylm(l_max, keys, uvec)  # (n_modes, n_theta, n_phi)
    gram = jnp.einsum("aij,bij,ij->ab", Y, Y, weights)
    assert jnp.allclose(gram, jnp.eye(len(keys)), atol=1e-12)


def test_real_ylm_matches_the_standard_convention() -> None:
    r"""Pin the ``(-1)^m`` that orthonormality cannot see.

    The real basis is conventionally :math:`\sqrt{2}(-1)^m \Re Y_l^m` (and
    the matching :math:`\Im` for :math:`m < 0`). That sign enters the
    projection and the reconstruction alike, so it squares away and neither
    :math:`\Phi`, :math:`\rho`, nor the Gram matrix can detect it -- which
    is exactly why it needs pinning here. Left unpinned it drifts silently
    and only shows up as odd-:math:`m` disagreement with another code's
    coefficients.

    `scipy.special.sph_harm_y` is the reference; it is independent of
    `spexial`, which `iter_Ylm` wraps.
    """
    l_max = 3
    keys = lm_keys(l_max, None)
    theta, phi = 0.7, 1.1
    uvec = jnp.asarray(
        [
            [
                math.sin(theta) * math.cos(phi),
                math.sin(theta) * math.sin(phi),
                math.cos(theta),
            ]
        ]
    )
    got = np.asarray(real_ylm(l_max, keys, uvec))[:, 0]

    for i, (l, m) in enumerate(keys):
        c = sps.sph_harm_y(l, abs(m), theta, phi)
        if m == 0:
            expect = c.real
        else:
            expect = math.sqrt(2) * (-1) ** abs(m) * (c.real if m > 0 else c.imag)
        assert np.isclose(
            got[i], expect, rtol=1e-12, atol=1e-14
        ), f"(l, m) = ({l}, {m}): got {got[i]}, standard is {expect}"


def test_real_ylm_is_finite_and_differentiable_on_the_z_axis() -> None:
    """The reason `iter_Ylm` is used instead of theta/phi harmonics.

    A (theta, phi) formulation has a 0/0 gradient from `atan2` on the whole
    z-axis for every m >= 1.
    """
    keys = lm_keys(3, None)

    def f(z):
        uvec = jnp.stack([jnp.zeros_like(z), jnp.zeros_like(z), z])
        return jnp.sum(real_ylm(3, keys, uvec))

    val = f(jnp.asarray(1.0))
    grad = jax.grad(f)(jnp.asarray(1.0))
    assert jnp.isfinite(val)
    assert jnp.isfinite(grad)


def test_default_angular_resolution_oversamples() -> None:
    """`n_theta = 2 l_max + 2`, `n_phi = 4 l_max + 2` -- ~2x Nyquist.

    Deliberately above the minimal (l_max + 2, 2 l_max + 1), which is exact
    only for band-limited densities and aliases otherwise.
    """
    assert default_angular_resolution(8) == (18, 34)
    assert default_angular_resolution(0) == (2, 2)


def test_angular_grid_vectors_are_unit_and_weights_sum_to_4pi() -> None:
    uvec, w = angular_grid(10, 17)
    assert uvec.shape == (10, 17, 3)
    assert w.shape == (10, 17)
    assert jnp.allclose(jnp.linalg.norm(uvec, axis=-1), 1.0, atol=1e-14)
    assert jnp.isclose(jnp.sum(w), 4.0 * jnp.pi, atol=1e-12)


def test_angular_grid_follows_the_requested_dtype() -> None:
    uvec, w = angular_grid(10, 17, jnp.float32)
    assert uvec.dtype == w.dtype == jnp.float32


def test_grid_dtype_is_a_float_of_at_least_float32() -> None:
    """Half precision is promoted to float32, an integer radius to a float."""
    half, t = jnp.asarray([1.0, 2.0], dtype=jnp.float16), jnp.asarray(0.0)
    assert _grid_dtype(half, half[0]) == jnp.float32
    assert _grid_dtype(jnp.asarray([1, 2]), t) == t.dtype
    assert _grid_dtype(jnp.asarray([1.0], dtype=jnp.float32), half[0]) == jnp.float32


def test_harmonic_coeffs_monopole_of_a_spherical_profile() -> None:
    """For spherical rho, rho_00(r) = sqrt(4 pi) rho(r), since Y_00 = 1/sqrt(4 pi)."""

    def rho(xyz, t):  # a spherical NFW, alpha/beta/gamma = 1/3/1
        rt = jnp.linalg.norm(xyz, axis=-1)
        return rt**-1.0 * (1.0 + rt) ** -2.0

    r = jnp.asarray([0.1, 1.0, 10.0])
    got = harmonic_coeffs(rho, r, 0, ((0, 0),), 2, 1, jnp.asarray(0.0))
    xyz = jnp.stack([r, jnp.zeros_like(r), jnp.zeros_like(r)], axis=-1)
    expect = jnp.sqrt(4.0 * jnp.pi) * rho(xyz, jnp.asarray(0.0))
    assert jnp.allclose(got[:, 0], expect, rtol=1e-12)


# Real orthonormal harmonics written out by hand, so that the recovery test
# below does not construct its density from `real_ylm` -- the function whose
# output it is checking. Orthonormality of `real_ylm` itself is pinned
# separately by `test_real_ylm_is_orthonormal`.
CLOSED_FORM_YLM = {
    (0, 0): lambda u: 0.5 / math.sqrt(math.pi) * jnp.ones_like(u[..., 2]),
    (1, 0): lambda u: 0.5 * math.sqrt(3.0 / math.pi) * u[..., 2],
    (2, 0): lambda u: 0.25 * math.sqrt(5.0 / math.pi) * (3.0 * u[..., 2] ** 2 - 1.0),
    (2, 2): lambda u: (
        0.25 * math.sqrt(15.0 / math.pi) * (u[..., 0] ** 2 - u[..., 1] ** 2)
    ),
    (2, -2): lambda u: 0.5 * math.sqrt(15.0 / math.pi) * u[..., 0] * u[..., 1],
    # Odd m, where the basis's (-1)^m factor is -1 rather than +1. These are
    # the familiar p_x / f-orbital forms -- the (-1)^m is already absorbed
    # into them -- and without an odd-m entry nothing here would bite on it.
    (1, 1): lambda u: 0.5 * math.sqrt(3.0 / math.pi) * u[..., 0],
    (3, -1): lambda u: (
        0.25
        * math.sqrt(21.0 / (2.0 * math.pi))
        * u[..., 1]
        * (5.0 * u[..., 2] ** 2 - 1.0)
    ),
}


@pytest.mark.parametrize("target", list(CLOSED_FORM_YLM))
def test_harmonic_coeffs_recovers_a_single_mode(target: tuple[int, int]) -> None:
    r"""Projecting :math:`f(r) Y_{LM}` must return :math:`f` on ``(L, M)``.

    ...and zero on every other mode. That is the defining property of the
    projection, and it exercises the parts `test_real_ylm_is_orthonormal`
    does not: the Gauss-Legendre x uniform-phi grid, the weights, the mode
    ordering, and the mode-major layout `real_ylm` returns against the
    mode-minor one the coefficients are stored in. An off-by-one in any of
    those leaks power into a neighbouring mode.

    The ``m < 0`` entries pin the sqrt(2) convention and the sign of the
    sine terms: theirs are the closed forms odd under ``y -> -y``.
    """
    l_max = 4
    keys = lm_keys(l_max, None)
    n_theta, n_phi = default_angular_resolution(l_max)
    j = keys.index(target)
    ylm = CLOSED_FORM_YLM[target]

    def rho(xyz, t):
        r = jnp.linalg.norm(xyz, axis=-1)
        return r**-1.5 * ylm(xyz / r[..., None])

    r = jnp.asarray([0.1, 1.0, 10.0])
    got = harmonic_coeffs(rho, r, l_max, keys, n_theta, n_phi, jnp.asarray(0.0))

    assert jnp.allclose(got[:, j], r**-1.5, rtol=1e-12)
    others = jnp.delete(got, j, axis=1)
    assert jnp.max(jnp.abs(others)) < 1e-12 * jnp.max(jnp.abs(r**-1.5))


def test_harmonic_coeffs_gradient_is_finite_where_the_density_overflows() -> None:
    """A gradient through radii that overflow in float32 is finite, and exact.

    REGRESSION: ``A * r**-2.9`` is ``inf`` below about ``5e-14`` in float32, and
    the caller drops those rows. The cotangent for them is zero, but it met the
    infinite derivative inside the density (``0 * inf``), so the gradient with
    respect to ``A`` was `nan` however the result was masked afterwards.
    """
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    n_theta, n_phi = default_angular_resolution(0)

    def kept(A, r):
        def rho(xyz, t):
            return A * jnp.linalg.norm(xyz, axis=-1) ** -2.9

        c = harmonic_coeffs(rho, r, 0, keys, n_theta, n_phi, jnp.asarray(0.0))
        return jnp.sum(jnp.where(jnp.isfinite(c), c, 0.0))

    with jax.enable_x64(False):  # noqa: FBT003
        A = jnp.asarray(1.0)
        r = jnp.asarray([1e-20, 1e-16, 1e-14, 1e-6, 1e-2, 1.0, 1e3])
        kept = ft.partial(kept, r=r)
        value, grad = kept(A), jax.grad(kept)(A)
        assert value.dtype == jnp.float32
        assert jnp.isfinite(grad), grad
        # Linear in A, so the gradient is the value.
        assert jnp.allclose(grad, value, rtol=1e-5), (grad, value)


def test_harmonic_coeffs_amplitude_gradient_survives_an_all_zero_density() -> None:
    """The gradient at an amplitude of exactly zero is not masked off.

    REGRESSION: a row whose density is zero is treated as discarded, which must
    not apply when *every* row is zero -- ``d(A f)/dA = f`` there.
    """
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    n_theta, n_phi = default_angular_resolution(0)
    r = jnp.asarray([1e-2, 1.0, 1e3])

    def total(A):
        def rho(xyz, t):
            return A * jnp.exp(-jnp.linalg.norm(xyz, axis=-1))

        c = harmonic_coeffs(rho, r, 0, keys, n_theta, n_phi, jnp.asarray(0.0))
        return jnp.sum(c)

    expected = total(jnp.asarray(1.0))  # linear in A
    assert jnp.allclose(jax.grad(total)(jnp.asarray(0.0)), expected, rtol=1e-6)


def test_harmonic_coeffs_grad_with_a_traced_integer_closure() -> None:
    """A traced integer closed over by the density does not break ``jit(grad)``.

    REGRESSION: `jax.closure_convert` leaves it closed over, and the custom
    rule could not capture the tracer.
    """
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    n_theta, n_phi = default_angular_resolution(0)
    r = jnp.asarray([0.5, 1.0, 2.0])

    def total(A, n):
        def rho(xyz, t):
            return A * jnp.linalg.norm(xyz, axis=-1) ** n * (1 + xyz[..., 2])

        c = harmonic_coeffs(rho, r, 0, keys, n_theta, n_phi, jnp.asarray(0.0))
        return jnp.sum(c)

    A = jnp.asarray(1.0)
    grad = jax.jit(jax.grad(total))(A, jnp.asarray(2))
    assert jnp.allclose(grad, total(A, jnp.asarray(2)), rtol=1e-6)  # linear in A


def test_harmonic_coeffs_jacfwd_with_integer_radii() -> None:
    """Integer radii (a ``float0`` tangent) are accepted."""
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    n_theta, n_phi = default_angular_resolution(0)
    r = jnp.asarray([1, 2, 3])

    def coeffs(A):
        def rho(xyz, t):
            return A * jnp.exp(-jnp.linalg.norm(xyz, axis=-1))

        return harmonic_coeffs(rho, r, 0, keys, n_theta, n_phi, jnp.asarray(0.0))

    assert jnp.allclose(jax.jacfwd(coeffs)(jnp.asarray(1.0)), coeffs(1.0), rtol=1e-6)


def test_harmonic_coeffs_gradient_survives_a_zero_row_with_disjoint_support() -> None:
    """A zero-amplitude component keeps its gradient where others are non-zero.

    ``d/dA`` of ``A * [r < 3] + B * [r > 3]`` at ``A = 0`` is the coefficient of
    ``[r < 3]``.
    """
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    n_theta, n_phi = default_angular_resolution(0)
    r = jnp.asarray([0.5, 1.0, 2.0, 4.0, 8.0, 16.0])

    def total(A):
        def rho(xyz, t):
            m = jnp.linalg.norm(xyz, axis=-1)
            return A * jnp.where(m < 3, 1.0, 0.0) + jnp.where(m > 3, 1.0, 0.0)

        c = harmonic_coeffs(rho, r, 0, keys, n_theta, n_phi, jnp.asarray(0.0))
        return jnp.sum(c)

    expected = total(jnp.asarray(1.0)) - total(jnp.asarray(0.0))  # linear in A
    assert expected > 0
    assert jnp.allclose(jax.grad(total)(jnp.asarray(0.0)), expected, rtol=1e-6)


def test_harmonic_coeffs_hessian_is_finite_where_the_density_overflows() -> None:
    """``jax.hessian`` through radii that overflow in float32 is finite and exact.

    A guard for the projection alone: the end-to-end regression (a build whose
    pad overflows) is in ``multipole_profile/test_build.py``.
    """
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    n_theta, n_phi = default_angular_resolution(0)
    radii = [1e-20, 1e-16, 1e-14, 1e-6, 1e-2, 1.0, 1e3]
    keep = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]  # the rows float32 can represent

    def kept(p, r, mask):
        def rho(xyz, t):
            m = jnp.linalg.norm(xyz, axis=-1)
            return p[0] * m ** -p[1] * jnp.exp(-m)

        c = harmonic_coeffs(rho, r, 0, keys, n_theta, n_phi, jnp.asarray(0.0))
        return jnp.sum(jnp.where(mask[:, None] > 0, c, 0.0))

    ref = jax.hessian(kept)(
        jnp.asarray([1.0, 2.9]), jnp.asarray(radii), jnp.asarray(keep)
    )
    assert ref.dtype == jnp.float64, "the reference needs x64; see the pytest env"
    with jax.enable_x64(False):  # noqa: FBT003
        hess = jax.hessian(kept)(
            jnp.asarray([1.0, 2.9]), jnp.asarray(radii), jnp.asarray(keep)
        )
        assert hess.dtype == jnp.float32
        assert jnp.all(jnp.isfinite(hess)), hess
        got = jnp.asarray(hess, dtype=float)

    assert jnp.allclose(got, ref, rtol=1e-3, atol=1e-3 * jnp.max(jnp.abs(ref))), (
        got,
        ref,
    )


def test_harmonic_coeffs_float32_hessian_at_a_zero_amplitude_is_symmetric() -> None:
    """The mixed derivative at ``A = 0`` is repaired in either derivative axis.

    REGRESSION: only the last axis was checked for a zero parameter, so
    ``d2/dA ds`` (the zero one first) was zeroed where the shape's derivative
    overflows, while ``d2/ds dA`` was right.
    """
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    n_theta, n_phi = default_angular_resolution(0)

    def total(p):
        r = jnp.geomspace(1e-10, 1e2, 16, dtype=p.dtype)  # built under p's x64 mode

        def rho(xyz, t):
            x = jnp.sqrt(jnp.sum(xyz**2, axis=-1)) / p[1]
            return p[0] / (x**2.6 * (1.0 + x) ** 1.4)

        c = harmonic_coeffs(rho, r, 0, keys, n_theta, n_phi, jnp.asarray(0.0))
        return jnp.sum(c)

    ref = jax.hessian(total)(jnp.asarray([0.0, 1.0]))
    assert ref.dtype == jnp.float64, "the reference needs x64; see the pytest env"
    with jax.enable_x64(False):  # noqa: FBT003
        hess = jax.hessian(total)(jnp.asarray([0.0, 1.0]))
        assert hess.dtype == jnp.float32
        got = jnp.asarray(hess, dtype=float)

    assert jnp.allclose(got[0, 1], ref[0, 1], rtol=1e-3), (got, ref)
    assert jnp.allclose(got[1, 0], ref[1, 0], rtol=1e-3), (got, ref)
    jax.clear_caches()


def test_harmonic_coeffs_replaces_a_spurious_overflow_with_a_difference() -> None:
    """The scale-radius gradient of a quotient density is finite and matches float64.

    ``A / x**g`` differentiates through ``1 / x**(2 g)``, which overflows before
    the density; the gradient at such a sample is a central difference.
    """
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    n_theta, n_phi = default_angular_resolution(0)
    radii = [1e-12, 1e-10, 1e-8, 1e-4, 1e-2, 1.0]

    def total(p, r):
        def rho(xyz, t):
            x = jnp.linalg.norm(xyz, axis=-1) / p[1]
            return p[0] / (x**2.9 * (1.0 + x) ** 1.1)

        c = harmonic_coeffs(rho, r, 0, keys, n_theta, n_phi, jnp.asarray(0.0))
        return jnp.sum(c)

    ref = jax.grad(total)(jnp.asarray([1.0, 1.0]), jnp.asarray(radii))
    assert ref.dtype == jnp.float64, "the reference needs x64; see the pytest env"
    with jax.enable_x64(False):  # noqa: FBT003
        got = jax.grad(total)(jnp.asarray([1.0, 1.0]), jnp.asarray(radii))
        assert got.dtype == jnp.float32
        assert jnp.all(jnp.isfinite(got)), got
        got = jnp.asarray(got, dtype=float)

    assert jnp.allclose(got, ref, rtol=1e-4), (got, ref)


@pytest.mark.parametrize("n", [3, 40])
def test_harmonic_coeffs_gradient_wrt_an_array_closure(n) -> None:
    """A density closing over an array has its gradient."""
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    n_theta, n_phi = default_angular_resolution(0)
    r = jnp.asarray([0.5, 1.0, 2.0])
    k = jnp.arange(1, n + 1.0)

    def total(c):
        def rho(xyz, t):
            m = jnp.linalg.norm(xyz, axis=-1)
            return jnp.sum(c * jnp.exp(-k * m[..., None]), axis=-1)

        out = harmonic_coeffs(rho, r, 0, keys, n_theta, n_phi, jnp.asarray(0.0))
        return jnp.sum(out)

    got = jax.grad(total)(jnp.ones(n))
    expected = jax.vmap(total)(jnp.eye(n))  # linear in c
    assert jnp.allclose(got, expected, rtol=1e-6), (got, expected)


def test_harmonic_coeffs_gradient_wrt_an_array_closure_past_the_column_cap(
    monkeypatch,
) -> None:
    """Past ``_MAX_PARAMS`` the density is differentiated as written, correctly."""
    monkeypatch.setattr(project, "_MAX_PARAMS", 2)
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    n_theta, n_phi = default_angular_resolution(0)
    r = jnp.asarray([0.5, 1.0, 2.0])
    k = jnp.arange(1, 5.0)

    def total(c):
        def rho(xyz, t):
            m = jnp.linalg.norm(xyz, axis=-1)
            return jnp.sum(c * jnp.exp(-k * m[..., None]), axis=-1)

        out = harmonic_coeffs(rho, r, 0, keys, n_theta, n_phi, jnp.asarray(0.0))
        return jnp.sum(out)

    got = jax.grad(total)(jnp.ones(4))
    assert jnp.allclose(got, jax.vmap(total)(jnp.eye(4)), rtol=1e-6)


def test_harmonic_coeffs_float32_gradient_with_many_closed_over_scalars() -> None:
    """A 40-element closure keeps the float32 overflow protection."""
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    n_theta, n_phi = default_angular_resolution(0)

    def total(p, r):
        def rho(xyz, t):
            m = jnp.linalg.norm(xyz, axis=-1)
            return p[0] * m**-2.9 * jnp.exp(-m) + 1e-3 * jnp.sum(p[1:]) * jnp.exp(-m)

        c = harmonic_coeffs(rho, r, 0, keys, n_theta, n_phi, jnp.asarray(0.0))
        return jnp.sum(jnp.where(jnp.isfinite(c), c, 0.0))

    radii = [1e-20, 1e-16, 1e-6, 1e-2, 1.0]
    with jax.enable_x64(False):  # noqa: FBT003
        grad = jax.grad(total)(jnp.ones(40), jnp.asarray(radii))
        assert grad.dtype == jnp.float32
        assert jnp.all(jnp.isfinite(grad)), grad


def test_harmonic_coeffs_gradient_with_an_empty_array_closure() -> None:
    """A density closing over a traced zero-size float array differentiates."""
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    n_theta, n_phi = default_angular_resolution(0)
    r = jnp.asarray([0.3, 1.0, 2.5])

    def total(s):
        empty = s * jnp.zeros((0,))  # traced, so it gets a (zero-width) column

        def rho(xyz, t):
            return s * jnp.exp(-jnp.linalg.norm(xyz, axis=-1)) + jnp.sum(empty)

        out = harmonic_coeffs(rho, r, 0, keys, n_theta, n_phi, jnp.asarray(0.0))
        return jnp.sum(out)

    assert jnp.allclose(jax.grad(total)(2.0), total(1.0), rtol=1e-6)


def test_harmonic_coeffs_does_not_differentiate_a_concrete_table(monkeypatch) -> None:
    """A closed-over lookup table gets no derivative columns.

    It does not count towards ``_MAX_PARAMS``, so the float32 overflow
    protection holds.
    """
    monkeypatch.setattr(project, "_MAX_PARAMS", 4)
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    n_theta, n_phi = default_angular_resolution(0)

    def kept(A, r):
        def rho(xyz, t):
            m = jnp.linalg.norm(xyz, axis=-1)
            return A * m**-2.9 * jnp.exp(-m) * jnp.mean(table)

        c = harmonic_coeffs(rho, r, 0, keys, n_theta, n_phi, jnp.asarray(0.0))
        return jnp.sum(jnp.where(jnp.isfinite(c), c, 0.0))

    with jax.enable_x64(False):  # noqa: FBT003
        table = jnp.linspace(1.0, 2.0, 50)
        A = jnp.asarray(1.0)
        r = jnp.asarray([1e-20, 1e-16, 1e-6, 1e-2, 1.0])
        grad = jax.grad(kept)(A, r)
        assert jnp.isfinite(grad), grad
        assert jnp.allclose(grad, kept(A, r), rtol=1e-5)


def test_harmonic_coeffs_repair_step_follows_the_parameter_precision() -> None:
    """With x64 on, float32 parameters repair with a float32-sized step.

    A float64 ``t`` promotes the columns but must not set the step.
    """
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    n_theta, n_phi = default_angular_resolution(0)
    radii = np.array([1e-12, 1e-10, 1e-8, 1e-4, 1e-2, 1.0])

    def total(p, r):
        def rho(xyz, t):
            x = jnp.linalg.norm(xyz.astype(jnp.float32), axis=-1) / p[1]
            return p[0] / (x**2.9 * (1.0 + x) ** 1.1)

        t = jnp.asarray(0.0, dtype=jnp.float64)
        return harmonic_coeffs(rho, r, 0, keys, n_theta, n_phi, t)[:, 0]

    ref = jax.jacfwd(total)(jnp.ones(2), jnp.asarray(radii))
    got = jax.jacfwd(total)(
        jnp.ones(2, dtype=jnp.float32), jnp.asarray(radii, dtype=jnp.float32)
    )
    assert got.dtype == jnp.float64  # promoted by `t`
    err = jnp.max(jnp.abs(got[:3, :2] / ref[:3, :2] - 1))
    assert err < 1e-4, err


def test_harmonic_coeffs_with_all_integer_inputs() -> None:
    """Integer radii and time, with nothing traced, evaluate."""
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    n_theta, n_phi = default_angular_resolution(0)

    def rho(xyz, t):
        return jnp.exp(-jnp.linalg.norm(xyz, axis=-1))

    got = harmonic_coeffs(
        rho, jnp.asarray([1, 2, 3]), 0, keys, n_theta, n_phi, jnp.asarray(0)
    )
    assert jnp.all(jnp.isfinite(got))


def test_harmonic_coeffs_with_python_and_numpy_scalar_closures() -> None:
    """Python and NumPy scalars in the density closure are held fixed."""
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    n_theta, n_phi = default_angular_resolution(0)
    r = jnp.asarray([0.3, 1.0, 2.5])
    k = 2.0 * 3 * True * np.float32(1.5) * np.int64(2)

    def total(s):
        def rho(xyz, t):
            return s * k * jnp.exp(-jnp.linalg.norm(xyz, axis=-1))

        out = harmonic_coeffs(rho, r, 0, keys, n_theta, n_phi, jnp.asarray(0.0))
        return jnp.sum(out)

    assert jnp.allclose(jax.grad(total)(2.0), total(1.0), rtol=1e-6)


def _flattened_log_density(A, s, q):
    """``log`` of a flattened Dehnen-like cusp, as a sum of logs."""

    def log_rho(xyz, t):
        m = jnp.sqrt(xyz[..., 0] ** 2 + xyz[..., 1] ** 2 + (xyz[..., 2] / q) ** 2)
        return jnp.log(A) - 1.5 * (jnp.log(m) - jnp.log(s)) - 2.5 * jnp.log1p(m / s)

    return log_rho


def test_log_harmonic_coeffs_matches_the_linear_projection() -> None:
    """Projecting ``log(rho)`` gives the coefficients projecting ``rho`` does."""
    l_max = 4
    keys = lm_keys(l_max, SpatialSymmetry.ZROTATION_ZREFLECTION)
    n_theta, n_phi = default_angular_resolution(l_max)
    r = jnp.geomspace(1e-3, 1e3, 12)
    t = jnp.asarray(0.0)

    log_rho = _flattened_log_density(2.0, 1.5, 0.7)
    want = harmonic_coeffs(
        lambda xyz, t: jnp.exp(log_rho(xyz, t)), r, l_max, keys, n_theta, n_phi, t
    )
    got = log_harmonic_coeffs(log_rho, r, l_max, keys, n_theta, n_phi, t)
    assert jnp.allclose(got, want, rtol=1e-10, atol=0.0 * want.max())


def test_log_harmonic_coeffs_marks_unrepresentable_rows_without_a_gradient() -> None:
    """Over- and underflow give ``inf`` and ``0``, and a finite gradient.

    The cotangent of a dropped row is typically ``nan`` or ``inf`` (the build
    discards the row), which must not reach the density's own derivative.
    """
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)

    def coeffs(A):
        r = jnp.asarray([1e-30, 1e-2, 1.0, 1e30], dtype=A.dtype)
        t = jnp.asarray(0.0, dtype=A.dtype)

        def log_rho(xyz, t):
            return jnp.log(A) - 3.0 * jnp.log(jnp.sqrt(jnp.sum(xyz**2, axis=-1)))

        return log_harmonic_coeffs(log_rho, r, 0, keys, 2, 1, t)[:, 0]

    with jax.enable_x64(False):  # noqa: FBT003
        A = jnp.asarray(1.0)
        got = coeffs(A)
        assert jnp.isinf(got[0]), got  # r**-3 at 1e-30 overflows float32
        assert got[3] == 0.0, got  # and at 1e30 underflows
        assert jnp.all(jnp.isfinite(got[1:3])), got

        cot = jnp.asarray([jnp.inf, 1.0, 1.0, jnp.nan])  # what a discard sends back
        _, vjp = jax.vjp(coeffs, A)
        (g,) = vjp(cot)
        assert jnp.isfinite(g), g
        assert jnp.allclose(g, got[1] + got[2], rtol=1e-5), (g, got)


def test_log_harmonic_coeffs_differentiates_to_any_order_without_repair() -> None:
    """Hessian and forward mode of a float32 projection near the maximum.

    ``rho`` at the innermost radius is ``~1e37`` with ``A = 1e-3``: the
    derivative in ``A`` is ``rho / A``, beyond the float32 maximum, yet the
    reverse-mode gradient, Hessian and forward mode all match float64 here.
    """
    keys = lm_keys(2, SpatialSymmetry.ZROTATION_ZREFLECTION)
    n_theta, n_phi = default_angular_resolution(2)

    def total(p):
        r = jnp.asarray([4e-13, 1e-8, 1.0], dtype=p.dtype)
        t = jnp.asarray(0.0, dtype=p.dtype)
        log_rho = _flattened_log_density(p[0], p[1], 0.7)
        out = log_harmonic_coeffs(log_rho, r, 2, keys, n_theta, n_phi, t)
        return jnp.sum(out[1:] * jnp.asarray([[1.0, 0.5]]))  # not the first row

    p64 = jnp.asarray([1e-3, 1.0])
    ref_g, ref_h = jax.grad(total)(p64), jax.hessian(total)(p64)
    with jax.enable_x64(False):  # noqa: FBT003
        p32 = jnp.asarray([1e-3, 1.0])
        g, h = jax.grad(total)(p32), jax.hessian(total)(p32)
        fwd = jax.jacfwd(total)(p32)
        assert g.dtype == jnp.float32
    assert jnp.allclose(g, ref_g, rtol=1e-4), (g, ref_g)
    assert jnp.allclose(fwd, ref_g, rtol=1e-4), (fwd, ref_g)
    # Normwise: the amplitude is linear, so its own entry is ~0.
    assert jnp.max(jnp.abs(h - ref_h)) < 1e-3 * jnp.max(jnp.abs(ref_h)), (h, ref_h)


def test_log_harmonic_coeffs_gives_a_nan_row_for_a_nan_sample() -> None:
    """One ``nan`` on a ring makes its row ``nan``, as in the linear projection."""
    keys = lm_keys(0, SpatialSymmetry.SPHERICAL)
    r = jnp.asarray([0.5, 1.0, 2.0])

    def nan_at_one(xyz, t):
        radius = jnp.sqrt(jnp.sum(xyz**2, axis=-1))
        out = -(radius**2)
        return jnp.where(
            (jnp.abs(radius - 1.0) < 1e-6) & (xyz[..., 2] > 0), jnp.nan, out
        )

    got = log_harmonic_coeffs(nan_at_one, r, 0, keys, 2, 2, jnp.asarray(0.0))[:, 0]
    assert jnp.isnan(got[1]), got
    assert jnp.all(jnp.isfinite(got[jnp.asarray([0, 2])])), got
