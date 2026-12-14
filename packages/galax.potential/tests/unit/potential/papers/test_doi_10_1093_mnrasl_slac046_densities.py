"""Tests for the density kernels of the Sormani et al. (2022) bar."""

from typing import Any

import jax
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

from galax.potential._src.base import default_constants
from galax.potential.papers._doi_10_1093_mnrasl_slac046 import (
    _cut_bar_log_density,
    _expand,
    _x_shaped_log_density,
)

G = 4.498502151469554e-12  # kpc^3 / (Msun Myr^2)
T = u.Q(0.0, "Gyr")

KPC = "kpc"
# Two small bars, in kpc and Msun / kpc3.
X_SHAPED = {
    "rho0": 1e9,
    "x0": 0.5,
    "y0": 0.4,
    "z0": 0.25,
    "c_par": 2.0,
    "c_perp": 2.0,
    "m_sech": 1.0,
    "r_cut": 4.0,
    "alpha": 0.5,
    "c": 1.3,
    "n": 2.0,
    "x_c": 0.75,
    "y_c": 0.5,
}
CUT = {
    "rho0": 1e9,
    "x0": 2.0,
    "y0": 0.5,
    "z0": 0.3,
    "c_perp": 2.0,
    "n": 2.0,
    "r_out": 4.0,
    "n_out": 8.0,
    "r_in": 0.5,
    "n_in": 2.0,
}
LENGTHS = {"x0", "y0", "z0", "r_cut", "x_c", "y_c", "r_out", "r_in"}


def _q(p: dict[str, float]) -> dict[str, Any]:
    """Attach units to a parameter dict."""
    unit = {"rho0": "Msun/kpc3"} | dict.fromkeys(LENGTHS, KPC)
    return {k: u.Q(v, unit[k]) if k in unit else v for k, v in p.items()}


# Moderate resolution: enough for the checks below, quick to build.
RES = {"l_max": 8, "n_r": 64, "n_theta": 48, "n_phi": 48, "units": "galactic"}
COARSE = {"l_max": 4, "n_r": 32, "n_theta": 24, "n_phi": 24, "units": "galactic"}

CASES = [(_x_shaped_log_density, X_SHAPED), (_cut_bar_log_density, CUT)]
IDS = ["x_shaped", "cut"]


def _bar(log_density: Any, values: dict[str, Any], **kw: Any) -> Any:
    """Expand a density with ``values`` (Quantities) at the resolution ``kw``."""
    return _expand(log_density, values, constants=default_constants, **kw)


@pytest.fixture(scope="module", params=CASES, ids=IDS)
def case(request: pytest.FixtureRequest) -> tuple[Any, dict[str, float], Any]:
    """Return ``(bar, parameters, log_density)``, built once per bar."""
    log_density, p = request.param
    return _bar(log_density, _q(p), **RES), p, log_density


def _mass(log_density: Any, p: dict[str, float]) -> float:
    """Return the mass by the midpoint rule, 0.05 kpc cells."""
    h = 0.05
    g = np.arange(h / 2, 10, h)
    x, y = np.meshgrid(g, g, indexing="ij")
    f = jax.jit(lambda xyz: jnp.exp(log_density(p, xyz, None)))
    total = 0.0
    for z in np.arange(h / 2, 4, h):
        total += 8 * h**3 * float(f(jnp.stack([x, y, jnp.full_like(x, z)], -1)).sum())
    return total


@pytest.mark.parametrize(("log_density", "p"), CASES, ids=IDS)
def test_density_symmetry(log_density: Any, p: dict[str, float]) -> None:
    """The density is symmetric under each reflection, as the docstrings say."""
    xyz = jax.random.normal(jax.random.key(0), (64, 3)) * jnp.asarray([3.0, 2.0, 0.5])
    rho = log_density(p, xyz, None)
    for flip in ([-1, 1, 1], [1, -1, 1], [1, 1, -1]):
        assert jnp.array_equal(log_density(p, xyz * jnp.asarray(flip), None), rho)


def test_total_mass(case: Any) -> None:
    """The monopole far away carries the bar's mass, which is also the integral."""
    bar, p, log_density = case
    r = 1e3
    phi = bar.potential(u.Q([r, 0.0, 0.0], KPC), T).ustrip("kpc2/Myr2")
    assert jnp.isclose(-phi * r / G, _mass(log_density, p), rtol=2e-3)


def test_poisson(case: Any) -> None:
    """The Laplacian of the potential is 4 pi G rho, inside the bar.

    The bars are thin, so at ``l_max = 8`` the series rings and the bound is
    loose.
    """
    bar, p, log_density = case
    q = jnp.asarray([[0.3, 0.2, 0.1], [1.0, 0.3, 0.2], [0.6, 0.5, 0.3]])
    lap = bar.laplacian(u.Q(q, KPC), T).ustrip("1/Myr2")
    rho = jnp.exp(log_density(p, q, None))
    assert jnp.allclose(lap, 4 * jnp.pi * G * rho, rtol=1e-1)


@pytest.mark.parametrize(("log_density", "p"), CASES, ids=IDS)
def test_units(log_density: Any, p: dict[str, float]) -> None:
    """The same bar in pc and Msun / pc3 is the same potential."""
    q = {k: (v.uconvert("pc") if k in LENGTHS else v) for k, v in _q(p).items()}
    q["rho0"] = q["rho0"].uconvert("Msun/pc3")
    a, b = _bar(log_density, _q(p), **COARSE), _bar(log_density, q, **COARSE)
    x = u.Q([[2.0, 0.5, 0.3]], KPC)
    assert jnp.allclose(
        a.potential(x, T).ustrip("kpc2/Myr2"),
        b.potential(x, T).ustrip("kpc2/Myr2"),
        rtol=1e-10,
        atol=0,
    )


@pytest.mark.parametrize(("log_density", "p"), CASES, ids=IDS)
def test_jit_and_grad(log_density: Any, p: dict[str, float]) -> None:
    """``rho0`` can be a traced argument, and the potential is linear in it."""
    xyz = jnp.asarray([2.0, 0.5, 0.3])
    kw = _q({k: v for k, v in p.items() if k != "rho0"})

    @jax.jit
    def phi(rho0: jax.Array) -> jax.Array:
        pot = _bar(log_density, {"rho0": u.Q(rho0, "Msun/kpc3"), **kw}, **COARSE)
        return pot.potential(u.Q(xyz, KPC), T).ustrip("kpc2/Myr2")

    rho0 = p["rho0"]
    assert jnp.isclose(jax.grad(phi)(rho0), phi(rho0) / rho0, rtol=1e-8, atol=0)


def test_gradient_through_a_power_below_one() -> None:
    """The log density has a finite gradient on the axes, for ``c_perp < 1``."""

    def log_rho(y0: jax.Array) -> jax.Array:
        p = CUT | {"c_perp": 0.97, "y0": y0}
        return _cut_bar_log_density(p, jnp.asarray([1.0, 0.0, 0.2]), None)

    assert jnp.isfinite(jax.grad(log_rho)(0.5))


def test_gradient_of_a_negative_power_in_float32() -> None:
    """A large negative ``n_out`` overflows float32; the gradient is finite."""
    p = {k: jnp.float32(v) for k, v in CUT.items()} | {"n_out": jnp.float32(-27.0)}
    xyz = jnp.asarray([0.01, 0.0, 0.1], dtype=jnp.float32)

    def log_rho(n_out: jax.Array, r_out: jax.Array) -> jax.Array:
        return _cut_bar_log_density(p | {"n_out": n_out, "r_out": r_out}, xyz, None)

    grads = jax.grad(log_rho, argnums=(0, 1))(p["n_out"], p["r_out"])
    assert all(jnp.isfinite(g) for g in grads)
