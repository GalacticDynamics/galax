"""Tests for `flattened_gnfw_halo`."""

from typing import Any

import jax
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from galax.potential._src.builtin.flattened_gnfw import log_density
from galax.potential._src.utils import ustrip_float

M, RS = u.Q(5.4e11, "Msun"), u.Q(15.0, "kpc")

# The spherical, uncut limit. NFW's potential depends on all the mass outside
# a radius, so the grid reaches far enough out that the expansion's outer
# power-law continuation does not set the error.
SPHERICAL = {"r_cut": u.Q(1e8, "kpc"), "r_max": u.Q(1e5, "kpc"), "n_r": 192}

# Strongly flattened, with the flattening changing with radius.
FLAT = {"gamma": 1.27, "beta": 2.97, "q_in": 0.55, "q_out": 0.9}
FLAT_M, FLAT_RS = u.Q(10**12.05, "Msun"), u.Q(16.1, "kpc")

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


def _true_density() -> jax.Array:
    """Return the closed-form density of `_flat` at ``X``, in Msun / kpc3."""
    p = FLAT | {
        "m": FLAT_M.ustrip("Msun"),
        "r_s": FLAT_RS.ustrip("kpc"),
        "r_q": 30.0,
        "r_cut": 500.0,
    }
    return jnp.exp(log_density(p, X, 0.0))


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


# Regression against `reference/flattened_gnfw_halo/` at `l_max=8`; see
# `reference/README.md`. The arrays are in the halo's galactic units. The
# tolerance is the rounded-up bound on the text format's 6 significant
# figures (5e-6 relative).
_REF = {
    "file_format": "text",
    "reference_dir": "reference/flattened_gnfw_halo",
    "rtol": 1e-5,
    "atol": 0,
}


@pytest.mark.array_compare(**_REF)
def test_potential_reference() -> jax.Array:
    """The flattened halo's potential at ``X``, in kpc2 / Myr2."""
    return _flat(8).potential(X, 0)


@pytest.mark.array_compare(**_REF)
def test_gradient_reference() -> jax.Array:
    """The flattened halo's gradient at ``X``, in kpc / Myr2."""
    return _flat(8).gradient(X, 0)


@pytest.mark.array_compare(**_REF)
def test_density_reference() -> jax.Array:
    """The flattened halo's density at ``X``, in Msun / kpc3."""
    return _flat(8).density(X, 0)


@pytest.mark.parametrize(
    ("r_q", "q"), [(u.Q(1e-8, "kpc"), "q_out"), (u.Q(1e8, "kpc"), "q_in")]
)
def test_q_of_r_limits(r_q: u.Q, q: str) -> None:
    """A tiny ``r_q`` leaves ``q_out`` everywhere and a huge one ``q_in``."""
    varying = _flat(8, r_q=r_q)
    constant = _flat(8, q_in=FLAT[q], q_out=FLAT[q])
    assert jnp.allclose(varying.potential(X, 0), constant.potential(X, 0), rtol=1e-8)


def test_ustrip_float_keeps_the_input_precision() -> None:
    """A float32 input stays float32 and a Python scalar stays weakly typed."""
    usys = u.unitsystem("galactic")
    x32 = u.Q(jnp.asarray(1000.0, dtype=jnp.float32), "pc")
    assert ustrip_float(usys, "length", x32).dtype == jnp.float32
    assert ustrip_float(usys, "length", u.Q(1000.0, "pc")).weak_type


def test_float32_halo_stays_float32() -> None:
    """A float32 halo is built and evaluated in float32 under x64.

    The radial bracket is the default one, and the halo matches the NFW limit to
    float32 accuracy.
    """
    f32 = jnp.float32
    halo = gp.flattened_gnfw_halo(
        u.Q(jnp.asarray(5.4e11, dtype=f32), "Msun"),
        u.Q(jnp.asarray(15.0, dtype=f32), "kpc"),
        r_cut=u.Q(jnp.asarray(1e8, dtype=f32), "kpc"),
        units="galactic",
    )
    assert halo.r_knots.value.dtype == f32
    assert halo.phi_lm.value.dtype == f32

    nfw = gp.NFWPotential(m=u.Q(5.4e11, "Msun"), r_s=u.Q(15.0, "kpc"), units="galactic")
    x = u.Q(jnp.asarray([[8.0, 0.0, 1.0], [100.0, 50.0, 20.0]], dtype=f32), "kpc")
    pot = halo.potential(x, 0)
    assert pot.value.dtype == f32
    assert jnp.allclose(pot.value, nfw.potential(x, 0).value, rtol=1e-4, atol=0)
