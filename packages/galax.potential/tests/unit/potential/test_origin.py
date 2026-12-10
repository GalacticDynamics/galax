"""Tests for potential derivatives at exactly r=0.

`jnp.sqrt` has an infinite derivative at zero, so a radius built as
``sqrt(x**2 + y**2 + z**2)`` made `gradient` and `hessian` NaN at the origin for
every potential defined in terms of ``r``. See `galax.potential._src.utils.safe_sqrt`.
"""

from collections.abc import Callable
from typing import Any

import jax
import mpmath as mp
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from galax.potential._src.utils import safe_sqrt, safe_vector_norm

# Potentials that are regular at the origin, with the analytic value of
# d^2Phi/dx^2 there (the Hessian is isotropic, so the diagonal suffices).
M_TOT = u.Quantity(1e12, "Msun")
R_S = u.Quantity(5.0, "kpc")

REGULAR = [
    # Plummer: Phi = -GM / sqrt(r^2 + b^2)  =>  d2Phi/dx2(0) = GM / b^3
    (gp.PlummerPotential(m_tot=M_TOT, r_s=R_S, units="galactic"), 3),
    # Isochrone: Phi = -GM / (b + sqrt(r^2 + b^2))  =>  d2Phi/dx2(0) = GM / (4 b^3)
    (gp.IsochronePotential(m_tot=M_TOT, r_s=R_S, units="galactic"), 12),
]

# Cuspy but still expected to be non-NaN: the net force at the exact centre of a
# spherically symmetric system is zero by symmetry.
CUSPY = [
    gp.HernquistPotential(m_tot=M_TOT, r_s=R_S, units="galactic"),
    gp.TriaxialHernquistPotential(
        m_tot=M_TOT, r_s=R_S, q1=1.0, q2=0.9, units="galactic"
    ),
    gp.LogarithmicPotential(v_c=u.Quantity(220, "km/s"), r_s=R_S, units="galactic"),
    gp.StoneOstriker15Potential(
        m_tot=M_TOT, r_h=u.Quantity(10.0, "kpc"), r_c=R_S, units="galactic"
    ),
    # Naive autodiff of their r-derivative would be 0/0 here (e.g. NFW's
    # d/dr[log1p(x)/x]); `radial_derivatives` gives it as G M(r) / r^2.
    gp.NFWPotential(m=M_TOT, r_s=R_S, units="galactic"),
    gp.BurkertPotential(m=M_TOT, r_s=R_S, units="galactic"),
]

ORIGIN = jnp.zeros(3)
MP_DPS = 50  # read by the autouse fixture in conftest.py


def test_safe_sqrt_value_is_exact() -> None:
    """`safe_sqrt` must not perturb the value of `jnp.sqrt`."""
    x = jnp.asarray([1e-30, 1e-6, 1.0, 4.0, 1e30])
    assert jnp.array_equal(safe_sqrt(x), jnp.sqrt(x))


def test_safe_sqrt_derivative_is_finite_at_zero() -> None:
    """...but its derivative at zero must be finite, unlike `jnp.sqrt`."""
    assert jnp.isinf(jax.grad(jnp.sqrt)(jnp.asarray(0.0)))
    assert jnp.isfinite(jax.grad(safe_sqrt)(jnp.asarray(0.0)))


def test_safe_vector_norm_matches_vector_norm_to_1ulp() -> None:
    """`safe_vector_norm` must agree with `jnp.linalg.vector_norm`.

    Agreement is to within a rounding ulp rather than bitwise: the offset
    itself is a no-op at these magnitudes, but XLA fuses ``sum(square(x))``
    differently from `vector_norm`'s scaled algorithm.
    """
    rng = np.random.default_rng(0)
    n = 20_000
    xyz = jnp.asarray(rng.normal(size=(n, 3)) * 10 ** rng.uniform(-6, 6, size=(n, 1)))
    expect = jnp.linalg.vector_norm(xyz, axis=-1)
    assert jnp.allclose(safe_vector_norm(xyz), expect, rtol=4e-16, atol=0.0)


def test_safe_vector_norm_gradient_at_origin() -> None:
    """Its gradient at the origin is zero, where `vector_norm` gives NaN."""
    assert jnp.all(jnp.isnan(jax.grad(jnp.linalg.vector_norm)(ORIGIN)))
    assert jnp.array_equal(jax.grad(safe_vector_norm)(ORIGIN), jnp.zeros(3))


@pytest.mark.parametrize(("pot", "denom"), REGULAR, ids=lambda p: type(p).__name__)
def test_regular_potential_hessian_at_origin(
    pot: gp.AbstractPotential, denom: int
) -> None:
    """Cored potentials have the exact analytic gradient & Hessian at r=0."""
    G = pot.constants["G"].value
    m_tot = pot.m_tot(0.0, ustrip=pot.units["mass"])
    r_s = pot.r_s(0.0, ustrip=pot.units["length"])

    assert jnp.allclose(pot.gradient(ORIGIN, 0.0), jnp.zeros(3), atol=1e-12)
    expected = G * m_tot / (denom / 3 * r_s**3)
    assert jnp.allclose(pot.hessian(ORIGIN, 0.0), expected * jnp.eye(3), rtol=1e-8)


@pytest.mark.parametrize("pot", CUSPY, ids=lambda p: type(p).__name__)
def test_cuspy_potential_gradient_at_origin(pot: gp.AbstractPotential) -> None:
    """Cuspy potentials give zero net force at the centre, not NaN."""
    assert jnp.all(jnp.isfinite(pot.gradient(ORIGIN, 0.0)))
    assert jnp.allclose(pot.gradient(ORIGIN, 0.0), jnp.zeros(3), atol=1e-12)


def test_potential_value_matches_limit_at_origin() -> None:
    """NFW's Phi = -G m log1p(r/r_s) / r has a removable singularity at r=0."""
    pot = gp.NFWPotential(m=M_TOT, r_s=R_S, units="galactic")
    G = pot.constants["G"].value
    expected = -G * 1e12 / 5.0
    assert jnp.allclose(pot.potential(ORIGIN, 0.0), expected, rtol=1e-8)


@pytest.mark.parametrize(
    "pot", [p for p, _ in REGULAR] + CUSPY, ids=lambda p: type(p).__name__
)
def test_gradient_is_continuous_into_the_origin(pot: gp.AbstractPotential) -> None:
    """The value just off the origin stays finite, i.e. no NaN boundary layer."""
    near = jnp.asarray([1e-12, 0.0, 0.0])
    assert jnp.all(jnp.isfinite(pot.gradient(near, 0.0)))
    assert jnp.isfinite(pot.potential(near, 0.0))


# ---------------------------------------------------------------------------
# Potentials analytic at the origin

V_C = u.Quantity(220, "km/s")


def _so15(r_c: float, r_h: float) -> gp.StoneOstriker15Potential:
    return gp.StoneOstriker15Potential(
        m_tot=M_TOT,
        r_c=u.Quantity(r_c, "kpc"),
        r_h=u.Quantity(r_h, "kpc"),
        units="galactic",
    )


def _mp_so15(GM: mp.mpf, rc: mp.mpf, rh: mp.mpf) -> Callable[[mp.mpf], mp.mpf]:
    A = -2 * GM / (mp.pi * (rh - rc))

    def phi(r: mp.mpf) -> mp.mpf:
        log = mp.log((r**2 + rh**2) / (r**2 + rc**2)) / 2
        return A * (rh / r * mp.atan(r / rh) - rc / r * mp.atan(r / rc) + log)

    return phi


def _mp_potentials() -> dict[str, tuple[gp.AbstractPotential, Callable[..., Any]]]:
    """Each analytic-core potential with its Phi(r) transcribed into mpmath.

    Stone-Ostriker is taken both ways round, since either of its radii can be
    the smaller, with nearly equal radii, and with r_c = 10 r_h.
    """
    galactic = {"m_tot": M_TOT, "r_s": R_S, "units": "galactic"}
    plummer = gp.PlummerPotential(**galactic)
    with mp.workdps(MP_DPS):
        G = mp.mpf(float(plummer.constants["G"].value))
        GM, b = G * mp.mpf(1e12), mp.mpf(5)
        v = mp.mpf(float(u.ustrip("kpc/Myr", V_C)))
        return {
            "Plummer": (
                plummer,
                lambda r: -GM / mp.sqrt(r**2 + b**2),
            ),
            "Isochrone": (
                gp.IsochronePotential(**galactic),
                lambda r: -GM / (b + mp.sqrt(r**2 + b**2)),
            ),
            "Logarithmic": (
                gp.LogarithmicPotential(v_c=V_C, r_s=R_S, units="galactic"),
                lambda r: v**2 / 2 * mp.log(b**2 + r**2),
            ),
            "Gaussian": (
                gp.GaussianPotential(**galactic),
                lambda r: -GM / r * mp.erf(r / (mp.sqrt(2) * b)),
            ),
            "StoneOstriker15": (_so15(5.0, 10.0), _mp_so15(GM, b, 2 * b)),
            "StoneOstriker15-rc>rh": (_so15(10.0, 5.0), _mp_so15(GM, 2 * b, b)),
            "StoneOstriker15-rc~rh": (
                _so15(5.0, 5.05),
                _mp_so15(GM, b, b * mp.mpf("1.01")),
            ),
            "StoneOstriker15-rc>>rh": (_so15(50.0, 5.0), _mp_so15(GM, 10 * b, b)),
        }


MP_POTENTIALS = _mp_potentials()


def _mp_r(x: np.ndarray) -> mp.mpf:
    return mp.sqrt(mp.fsum(mp.mpf(c) ** 2 for c in x))


@pytest.mark.parametrize("name", MP_POTENTIALS)
@pytest.mark.parametrize(("dtype", "rtol"), [(jnp.float64, 1e-13), (jnp.float32, 2e-5)])
def test_analytic_core_derivatives_at_origin(
    name: str, dtype: object, rtol: float
) -> None:
    r"""Derivatives of order 1-4 at exactly r=0 match the Taylor series.

    With $\Phi(r) = \Phi(0) + c_1 r^2 + c_2 r^4 + \dots$, the odd derivatives
    vanish, the second is $2 c_1 \delta_{ij}$ and the fourth is $8 c_2$ times
    the sum of the three pairings of $\delta$s. The $c_n$ are mpmath's Taylor
    coefficients of $\Phi(r)$, taken at $r = 10^{-30}$ to avoid the $0/0$ of
    the Gaussian and Stone-Ostriker forms.
    """
    pot, phi = MP_POTENTIALS[name]
    # Parameters in `dtype` too, so float32 runs the kernel's arithmetic in it.
    pot = jax.tree.map(
        lambda a: a.astype(dtype) if jnp.issubdtype(a.dtype, jnp.floating) else a, pot
    )
    taylor = mp.taylor(phi, mp.mpf("1e-30"), 4)
    c1, c2 = float(taylor[2]), float(taylor[4])

    t = jnp.zeros((), dtype=dtype)
    d1 = jax.jacfwd(lambda x: pot.potential(x, t))
    d2 = jax.jacfwd(d1)
    d3 = jax.jacfwd(d2)
    d4 = jax.jacfwd(d3)
    x0 = jnp.zeros(3, dtype=dtype)

    eye = np.eye(3)
    pairings = (
        np.einsum("ij,kl->ijkl", eye, eye)
        + np.einsum("ik,jl->ijkl", eye, eye)
        + np.einsum("il,jk->ijkl", eye, eye)
    )
    for d, want in ((d1, 0.0), (d2, 2 * c1 * eye), (d3, 0.0), (d4, 8 * c2 * pairings)):
        got = d(x0)
        assert got.dtype == dtype
        scale = float(np.max(np.abs(want))) or 1.0
        np.testing.assert_allclose(
            got, np.broadcast_to(want, got.shape), rtol=0, atol=rtol * scale
        )


R_MAX = {
    "StoneOstriker15-rc>rh": 1.5,
    "StoneOstriker15-rc~rh": 1.5,
    "StoneOstriker15-rc>>rh": 1.5,
}
"""Radii to test up to, in kpc: just inside the series switch of these
cases. Beyond it they use the closed form of `potential`, unchanged here,
which loses up to ~100 ulp to cancellation near r = r_c and for nearly equal
radii."""


@pytest.mark.parametrize("name", MP_POTENTIALS)
def test_analytic_core_values_to_a_few_ulp(name: str) -> None:
    """Off the origin the potential is within 4 ulp of a 50-digit reference.

    The radii span the Gaussian and Stone-Ostriker series switches, at
    r = r_s and r = 0.1**0.5 min(r_c, r_h), except for the cases in `R_MAX`.
    """
    pot, phi = MP_POTENTIALS[name]
    scales = np.concatenate([10.0 ** np.arange(-8, 9), np.linspace(0.05, 3, 60)])
    scales = scales[5.0 * scales <= R_MAX.get(name, np.inf)]
    xyz = 5.0 * scales[:, None] * np.asarray([0.48, -0.6, 0.64])
    want = np.asarray([float(phi(_mp_r(x))) for x in xyz])
    got = np.asarray(pot.potential(jnp.asarray(xyz), 0.0))
    eps = float(np.finfo(np.float64).eps)
    np.testing.assert_array_less(np.abs(got - want), 4 * eps * np.abs(want))


@pytest.mark.parametrize("name", MP_POTENTIALS)
def test_analytic_core_gradient_to_a_few_ulp(name: str) -> None:
    """The radial gradient is within 8 ulp of a 50-digit reference.

    The radii run from deep inside the series regions to well outside them,
    except for the cases in `R_MAX`.
    """
    pot, phi = MP_POTENTIALS[name]
    rhat = np.asarray([0.48, -0.6, 0.64])
    xyz = np.geomspace(1e-6, R_MAX.get(name, 15.0), 60)[:, None] * rhat
    want = np.asarray([float(mp.diff(phi, _mp_r(x))) for x in xyz])
    grad = jax.vmap(jax.grad(lambda x: pot.potential(x, 0.0)))
    got = np.asarray(grad(jnp.asarray(xyz))) @ rhat
    eps = float(np.finfo(np.float64).eps)
    np.testing.assert_array_less(np.abs(got - want), 8 * eps * np.abs(want))
