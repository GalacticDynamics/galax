"""Tests for `galax.potential.papers.doi_10_1093_mnras_stad551`."""

from typing import Any

import jax
import pytest
from jax.test_util import check_grads

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from galax.potential._src.builtin.flattened_gnfw import log_density

koposov2023 = gp.papers.doi_10_1093_mnras_stad551

R_S = u.Q(16.1, "kpc")

# Koposov et al.'s oblate fit (Table 2), with a tilted axis.
M_NFW = u.Q(11.22e11, "Msun")
KOPOSOV = {"q": 0.55, "gamma": 1.27, "beta": 2.97}
AXIS = jnp.asarray([0.25, 0.45, 0.85])
N = AXIS / jnp.linalg.norm(AXIS)

X = jnp.asarray(
    [
        [8.0, 1.0, 0.5],
        [20.0, -5.0, 10.0],
        [50.0, 30.0, -40.0],
        [0.3, 0.2, 0.1],
        [150.0, -80.0, 60.0],
    ]
)


def _koposov(l_max: int = 8, **kw: Any) -> gp.TransformedPotential:
    return koposov2023(
        M_NFW, R_S, l_max=l_max, units="galactic", **(KOPOSOV | {"axis": AXIS} | kw)
    )


def _in_frame(x: jax.Array) -> jax.Array:
    """Positions in the halo's frame, up to a rotation about its axis."""
    along = x @ N
    across = jnp.sqrt(jnp.sum(x**2, axis=-1) - along**2)
    return jnp.stack([across, jnp.zeros_like(along), along], axis=-1)


# Regression against `reference/doi_10_1093_mnras_stad551/` at `l_max=8`; see
# `reference/README.md`. The arrays are in the halo's galactic units. The
# tolerance is the rounded-up bound on the text format's 6 significant
# figures (5e-6 relative).
_REF = {
    "file_format": "text",
    "reference_dir": "reference/doi_10_1093_mnras_stad551",
    "rtol": 1e-5,
    "atol": 0,
}


@pytest.mark.array_compare(**_REF)
def test_koposov_potential_reference() -> jax.Array:
    """The tilted oblate halo's potential at ``X``, in kpc2 / Myr2."""
    return _koposov().potential(X, 0)


@pytest.mark.array_compare(**_REF)
def test_koposov_gradient_reference() -> jax.Array:
    """The tilted oblate halo's gradient at ``X``, in kpc / Myr2."""
    return _koposov().gradient(X, 0)


@pytest.mark.array_compare(**_REF)
def test_koposov_density_reference() -> jax.Array:
    """The tilted oblate halo's density at ``X``, in Msun / kpc3."""
    return _koposov().density(X, 0)


def test_koposov_axis() -> None:
    """The halo is the z-aligned one, with ``axis`` as its z-axis.

    An axisymmetric halo's potential depends only on the distance along its
    axis and the distance from it.
    """
    aligned = _koposov(axis=[0.0, 0.0, 1.0])
    got, exp = _koposov().potential(X, 0), aligned.potential(_in_frame(X), 0)
    assert jnp.allclose(got, exp, rtol=1e-12, atol=0)


def test_koposov_float32_stays_float32() -> None:
    """A float32 axis gives a float32 rotation, so a float32 halo stays float32."""
    f32 = jnp.float32
    halo = koposov2023(
        u.Q(jnp.asarray(11.22e11, dtype=f32), "Msun"),
        u.Q(jnp.asarray(16.1, dtype=f32), "kpc"),
        axis=AXIS.astype(f32),
        l_max=8,
        units="galactic",
        **KOPOSOV,
    )
    assert halo.xop.rotation.dtype == f32
    x = X.astype(f32)
    pot = halo.potential(x, 0)
    assert pot.dtype == f32
    assert jnp.allclose(pot, _koposov().potential(X, 0), rtol=1e-4, atol=0)


@pytest.mark.parametrize("axis", [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
def test_koposov_along_z_is_unrotated(axis: list[float]) -> None:
    """Along +-z, where the axis's azimuth is undefined, nothing is rotated."""
    halo = _koposov(axis=axis)
    base = halo.base_potential
    assert jnp.allclose(halo.potential(X, 0), base.potential(X, 0), rtol=1e-14)


def test_koposov_force_on_axis() -> None:
    """On the axis the force points along it, as the z-aligned halo's does on z."""
    s = jnp.asarray([0.5, 10.0, 100.0])[:, None]
    got = _koposov().gradient(s * N, 0)
    on_z = _koposov(axis=[0.0, 0.0, 1.0]).gradient(s * jnp.asarray([0, 0, 1.0]), 0)
    exp = on_z[:, 2:] * N
    assert jnp.allclose(got, exp, rtol=1e-10, atol=1e-12 * jnp.max(jnp.abs(exp)))


def test_koposov_poisson() -> None:
    r"""Tilting keeps $\nabla^2\Phi = 4\pi G\rho$ as good as the z-aligned halo's.

    The Laplacian through the rotation equals the z-aligned halo's at the same
    halo-frame positions, and both match the closed-form density.
    """
    halo = _koposov(12)
    lap = jnp.trace(halo.hessian(X, 0), axis1=-2, axis2=-1)
    aligned = _koposov(12, axis=[0.0, 0.0, 1.0])
    lap_z = jnp.trace(aligned.hessian(_in_frame(X), 0), axis1=-2, axis2=-1)
    assert jnp.allclose(lap, lap_z, rtol=1e-10, atol=0)
    # The closed-form density, with c_NFW = 15 and r_cut = 500 kpc.
    p = {
        "gamma": KOPOSOV["gamma"],
        "beta": KOPOSOV["beta"],
        "m": M_NFW.ustrip("Msun") / (jnp.log(16.0) - 15 / 16),
        "r_s": R_S.ustrip("kpc"),
        "q_in": KOPOSOV["q"],
        "q_out": KOPOSOV["q"],
        "r_q": 30.0,
        "r_cut": 500.0,
    }
    rho = jnp.exp(log_density(p, _in_frame(X), 0.0))
    G = halo.constants["G"].ustrip("kpc3 / (Msun Myr2)")
    assert jnp.allclose(lap, 4 * jnp.pi * G * rho, rtol=1e-3, atol=0)


@pytest.mark.parametrize(
    "axis",
    [
        [0.5, 0.9, 1.7],
        [-0.25, -0.45, -0.85],
        [2.5e199, 4.5e199, 8.5e199],
        [2.5e-201, 4.5e-201, 8.5e-201],
    ],
)
def test_koposov_axis_scale_and_sign(axis: list[float]) -> None:
    """``axis`` may have any scale, however large or small, and any sign."""
    got, exp = _koposov(axis=axis).potential(X, 0), _koposov().potential(X, 0)
    assert jnp.allclose(got, exp, rtol=1e-12, atol=0)


def test_koposov_defaults_are_the_oblate_fit() -> None:
    """``q``, ``gamma`` and ``beta`` default to Table 2's oblate fit."""
    got = koposov2023(M_NFW, R_S, units="galactic").potential(X, 0)
    exp = koposov2023(M_NFW, R_S, units="galactic", **KOPOSOV).potential(X, 0)
    assert jnp.allclose(got, exp, rtol=1e-12, atol=0)


def test_koposov_mass() -> None:
    """``m_nfw`` is M_NFW at c_NFW = 15: NFW with ``m = M_NFW / 1.8351``, cut off."""
    halo = koposov2023(M_NFW, R_S, q=1.0, gamma=1.0, beta=3.0, units="galactic")
    nfw = gp.NFWPotential(m=M_NFW / 1.8351, r_s=R_S, units="galactic")
    cutoff = jnp.exp(-jnp.sum(X**2, axis=-1) / 500.0**2)
    # 3e-5: the rounding of 1.8351 alone is 6e-6, the expansion adds the rest.
    assert jnp.allclose(halo.density(X, 0), nfw.density(X, 0) * cutoff, rtol=3e-5)


def test_koposov_jit_grad() -> None:
    """Jit and grad through the build in the physical parameters and the axis."""
    theta0 = jnp.asarray([1e12, 16.0, 0.6, 1.2, 0.25])

    @jax.jit
    def phi(f: jax.Array) -> jax.Array:
        m, r_s, q, gamma, ax = theta0 * f
        halo = koposov2023(
            u.Q(m, "Msun"),
            u.Q(r_s, "kpc"),
            q=q,
            gamma=gamma,
            axis=AXIS.at[0].set(ax),
            l_max=4,
            n_r=64,
            units="galactic",
        )
        return halo.potential(X[1], 0)

    ones = jnp.ones(theta0.shape)
    assert jnp.all(jax.grad(phi)(ones) != 0)
    check_grads(phi, (ones,), order=1, modes=["rev"], eps=1e-5, rtol=1e-6)


@pytest.mark.parametrize("axis", [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
def test_koposov_axis_grad_at_poles(axis: list[float]) -> None:
    """The derivative with respect to ``axis`` is finite at +-z."""
    check_grads(
        lambda ax: _koposov(4, axis=ax, n_r=64).potential(X[1], 0),
        (jnp.asarray(axis),),
        order=1,
        modes=["rev"],
        eps=1e-6,
        atol=1e-10,
        rtol=1e-5,
    )


def test_koposov_no_torque_about_axis() -> None:
    """The force has no torque about ``axis``, so L along it is conserved."""
    g = _koposov().gradient(X, 0)
    torque = jnp.cross(X, g) @ N
    scale = jnp.linalg.norm(X, axis=-1) * jnp.linalg.norm(g, axis=-1)
    assert jnp.all(jnp.abs(torque) < 1e-12 * scale)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_koposov_axis_gradient_of_any_magnitude(scale: float) -> None:
    """The gradient with respect to ``axis`` is finite and falls as 1 / |axis|."""

    def phi(a: jax.Array) -> jax.Array:
        return _koposov(axis=a).potential(X[1], 0)

    got = jax.grad(phi)(scale * AXIS) * scale
    assert jnp.all(jnp.isfinite(got))
    assert jnp.allclose(got, jax.grad(phi)(AXIS), rtol=1e-8, atol=0)


@pytest.mark.parametrize(
    ("axis", "exc", "match"),
    [
        ([0.0, 0.0, 0.0], Exception, "finite and nonzero"),
        ([jnp.nan, 0.0, 1.0], Exception, "finite and nonzero"),
        ([jnp.inf, 0.0, 1.0], Exception, "finite and nonzero"),
        ([0.0, 1.0], ValueError, "axis must be a 3-vector"),
        ([[0.0, 0.0, 1.0]], ValueError, "axis must be a 3-vector"),
        (1.0, ValueError, "axis must be a 3-vector"),
    ],
)
def test_koposov_bad_axis_raises(axis: Any, exc: type[Exception], match: str) -> None:
    """A zero, non-finite or wrongly shaped ``axis`` raises, also under jit."""
    with pytest.raises(exc, match=match):
        _koposov(axis=axis)
    with pytest.raises(exc, match=match):
        jax.jit(lambda a: _koposov(axis=a).potential(X, 0))(jnp.asarray(axis))
