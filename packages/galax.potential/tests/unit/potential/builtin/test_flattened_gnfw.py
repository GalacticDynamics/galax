"""Tests for `flattened_gnfw_halo` and the Koposov et al. (2023) halo."""

from typing import Any

import jax
import pytest
from jax.test_util import check_grads

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from galax.potential._src.builtin.flattened_gnfw import log_density
from galax.potential._src.utils import ustrip_float

koposov2023 = gp.papers.doi_10_1093_mnras_stad551

M, RS = u.Q(5.4e11, "Msun"), u.Q(15.0, "kpc")

# The spherical, uncut limit. NFW's potential depends on all the mass outside
# a radius, so the grid reaches far enough out that the expansion's outer
# power-law continuation does not set the error.
SPHERICAL = {"r_cut": u.Q(1e8, "kpc"), "r_max": u.Q(1e5, "kpc"), "n_r": 192}

# Strongly flattened, with the flattening changing with radius.
FLAT = {"gamma": 1.27, "beta": 2.97, "q_in": 0.55, "q_out": 0.9}
FLAT_M, FLAT_RS = u.Q(10**12.05, "Msun"), u.Q(16.1, "kpc")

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


def _flat(l_max: int, **kw: Any) -> gp.MultipoleProfilePotential:
    return gp.flattened_gnfw_halo(
        FLAT_M, FLAT_RS, l_max=l_max, units="galactic", **(FLAT | kw)
    )


def _koposov(l_max: int = 8, **kw: Any) -> gp.TransformedPotential:
    return koposov2023(
        M_NFW, FLAT_RS, l_max=l_max, units="galactic", **(KOPOSOV | {"axis": AXIS} | kw)
    )


def _true_density(x: jax.Array = X, **kw: Any) -> jax.Array:
    """Return the closed-form density of `_flat` (or with ``kw``), in Msun / kpc3."""
    p = FLAT | {
        "m": FLAT_M.ustrip("Msun"),
        "r_s": FLAT_RS.ustrip("kpc"),
        "r_q": 30.0,
        "r_cut": 500.0,
    }
    return jnp.exp(log_density(p | kw, x, 0.0))


# ==============================================================================
# flattened_gnfw_halo


def test_spherical_limit_is_nfw() -> None:
    """Gamma 1, beta 3, q 1 and a far cutoff is NFW at the same ``m``."""
    halo = gp.flattened_gnfw_halo(M, RS, units="galactic", **SPHERICAL)
    nfw = gp.NFWPotential(m=M, r_s=RS, units="galactic")
    assert halo.symmetry == gp.Symmetry.ZROTATION_ZREFLECTION
    for f, rtol in (("potential", 2e-6), ("gradient", 2e-6), ("density", 1e-5)):
        got, exp = getattr(halo, f)(X, 0), getattr(nfw, f)(X, 0)
        assert jnp.allclose(got, exp, atol=0, rtol=rtol), f
    assert jnp.allclose(halo.hessian(X, 0), nfw.hessian(X, 0), atol=1e-12, rtol=1e-5)


@pytest.mark.parametrize(("l_max", "rtol"), [(4, 5e-2), (8, 2e-3), (12, 3e-4)])
def test_poisson(l_max: int, rtol: float) -> None:
    r"""$\nabla^2\Phi = 4\pi G\rho$ against the closed-form density."""
    halo = _flat(l_max)
    lap = jnp.trace(halo.hessian(X, 0), axis1=-2, axis2=-1)
    G = halo.constants["G"].ustrip("kpc3 / (Msun Myr2)")
    assert jnp.allclose(lap, 4 * jnp.pi * G * _true_density(), rtol=rtol, atol=0)


def test_density_is_the_model() -> None:
    """The expansion's reconstructed density matches the closed form."""
    assert jnp.allclose(_flat(12).density(X, 0), _true_density(), rtol=1e-3, atol=0)


@pytest.mark.parametrize(
    ("r_q", "q"), [(u.Q(1e-8, "kpc"), "q_out"), (u.Q(1e8, "kpc"), "q_in")]
)
def test_q_of_r_limits(r_q: u.Q, q: str) -> None:
    """A tiny ``r_q`` leaves ``q_out`` everywhere and a huge one ``q_in``."""
    varying = _flat(8, r_q=r_q)
    constant = _flat(8, q_in=FLAT[q], q_out=FLAT[q])
    assert jnp.allclose(varying.potential(X, 0), constant.potential(X, 0), rtol=1e-8)


# ==============================================================================
# doi_10_1093_mnras_stad551


def _in_frame(x: jax.Array) -> jax.Array:
    """Positions in the halo's frame, up to a rotation about its axis."""
    along = x @ N
    across = jnp.sqrt(jnp.sum(x**2, axis=-1) - along**2)
    return jnp.stack([across, jnp.zeros_like(along), along], axis=-1)


def test_koposov_axis() -> None:
    """The halo is the z-aligned one, with ``axis`` as its z-axis.

    An axisymmetric halo's potential depends only on the distance along its
    axis and the distance from it.
    """
    aligned = _koposov(axis=[0.0, 0.0, 1.0])
    got, exp = _koposov().potential(X, 0), aligned.potential(_in_frame(X), 0)
    assert jnp.allclose(got, exp, rtol=1e-12, atol=0)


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
    rho = _true_density(
        _in_frame(X),
        m=M_NFW.ustrip("Msun") / (jnp.log(16.0) - 15 / 16),
        q_in=KOPOSOV["q"],
        q_out=KOPOSOV["q"],
    )
    G = halo.constants["G"].ustrip("kpc3 / (Msun Myr2)")
    assert jnp.allclose(lap, 4 * jnp.pi * G * rho, rtol=1e-3, atol=0)


@pytest.mark.parametrize("axis", [[0.5, 0.9, 1.7], [-0.25, -0.45, -0.85]])
def test_koposov_axis_scale_and_sign(axis: list[float]) -> None:
    """``axis`` need not be normalized, and its sign does not matter."""
    got, exp = _koposov(axis=axis).potential(X, 0), _koposov().potential(X, 0)
    assert jnp.allclose(got, exp, rtol=1e-12, atol=0)


def test_koposov_mass() -> None:
    """``m_nfw`` is M_NFW at c_NFW = 15: NFW with ``m = M_NFW / 1.8351``, cut off."""
    halo = koposov2023(M_NFW, RS, units="galactic")
    nfw = gp.NFWPotential(m=M_NFW / 1.8351, r_s=RS, units="galactic")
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


def test_ustrip_float_keeps_the_input_precision() -> None:
    """A float32 input stays float32 and a Python scalar stays weakly typed."""
    usys = u.unitsystem("galactic")
    x32 = u.Q(jnp.asarray(1000.0, dtype=jnp.float32), "pc")
    assert ustrip_float(usys, "length", x32).dtype == jnp.float32
    assert ustrip_float(usys, "length", u.Q(1000.0, "pc")).weak_type
    assert ustrip_float(usys, "dimensionless", 2).dtype == jnp.result_type(float)


@pytest.mark.parametrize(
    "axis", [[0.0, 0.0, 0.0], [jnp.nan, 0.0, 1.0], [jnp.inf, 0.0, 1.0]]
)
def test_koposov_axis_must_be_finite_and_nonzero(axis: list[float]) -> None:
    """A zero or non-finite ``axis`` raises instead of giving NaNs."""
    with pytest.raises(Exception, match="finite and nonzero"):
        _koposov(axis=axis)
    with pytest.raises(Exception, match="finite and nonzero"):
        jax.jit(lambda a: _koposov(axis=a).potential(X, 0))(jnp.asarray(axis))
