"""Tests for `galax.potential.ops.FarField`."""

import equinox as eqx
import jax
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from galax.potential._src.base import default_constants

UNITS = "galactic"
G = float(u.ustrip("kpc3 / (Msun Myr2)", default_constants["G"]))
T0 = jnp.asarray(0.0)
M = 1e10  # Msun
ABC = (3.0, 2.0, 1.0)  # kpc, the ellipsoid's semi-axes


class Ellipsoid(gp.AbstractDensity):
    """Mass ``M`` with density (1 - q)^4 inside q = sum (x_i / a_i)^2 < 1.

    Smooth at its edge, which a sharp edge would not be: a uniform ellipsoid
    limits a grid quadrature to about 1e-4. Its second moments are
    int rho x_i^2 = M a_i^2 / 13.
    """

    units: u.AbstractUnitSystem = eqx.field(
        default=u.unitsystem(UNITS), converter=u.unitsystem, static=True
    )

    def _density(self, xyz, t, /):
        a, b, c = ABC
        q = (xyz[..., 0] / a) ** 2 + (xyz[..., 1] / b) ** 2 + (xyz[..., 2] / c) ** 2
        rho0 = M / (4 * np.pi * a * b * c * 128 / 3465)
        return jnp.where(q < 1, rho0 * (1 - q) ** 4, 0.0)


def _quadrupole(x: np.ndarray, Q: np.ndarray) -> float:
    """Return -G Q_ij x_i x_j / (2 r^5).

    Q_ij = int rho (3 x_i x_j - r^2 d_ij) is the traceless quadrupole.
    """
    r = np.linalg.norm(x)
    return -G * (x @ Q @ x) / (2 * r**5)


POINTS = [[0.0, 0.0, 30.0], [20.0, -15.0, 10.0], [-8.0, 25.0, -12.0]]


@pytest.mark.parametrize("x", POINTS)
def test_two_point_masses(x: list[float]) -> None:
    """Masses m at +-a on z: monopole plus quadrupole, to round-off at l_max=2."""
    a, m = 2.0, 1e9
    far = gp.ops.FarField.from_particles(
        u.Q([[0, 0, a], [0, 0, -a]], "kpc"), u.Q([m, m], "Msun"), l_max=2, units=UNITS
    )
    xv = np.asarray(x)
    r = np.linalg.norm(xv)
    p2 = (3 * (xv[2] / r) ** 2 - 1) / 2
    want = -2 * G * m / r - 2 * G * m * a**2 * p2 / r**3
    got = float(far.potential(jnp.asarray(xv), T0))
    assert got == pytest.approx(want, rel=1e-13)


def test_particles_off_center() -> None:
    """Moments about a centre: one mass there is a pure monopole."""
    c = u.Q([5.0, -3.0, 2.0], "kpc")
    far = gp.ops.FarField.from_particles(
        c[None], u.Q([M], "Msun"), l_max=3, units=UNITS, center=c
    )
    S = far.base_potential.Slm(T0)
    T = far.base_potential.Tlm(T0)
    assert float(S[0, 0]) == pytest.approx(-np.sqrt(4 * np.pi) * M, rel=1e-14)
    np.testing.assert_array_equal(np.asarray(S).ravel()[1:], 0.0)
    np.testing.assert_array_equal(np.asarray(T), 0.0)
    x = jnp.asarray([5.0, -3.0, 12.0])
    assert float(far.potential(x, T0)) == pytest.approx(-G * M / 10, rel=1e-14)


@pytest.mark.parametrize("x", POINTS)
def test_ellipsoid(x: list[float]) -> None:
    """Monopole plus the quadrupole Q = (M/13) diag(2a^2 - b^2 - c^2, ...)."""
    a, b, c = ABC
    Q = M / 13 * np.diag([2 * a**2 - b**2 - c**2, 2 * b**2 - a**2 - c**2,
                         2 * c**2 - a**2 - b**2])  # fmt: skip
    far = gp.ops.FarField(Ellipsoid(), l_max=3, r_max=u.Q(a, "kpc"))
    xv = np.asarray(x)
    want = -G * M / np.linalg.norm(xv) + _quadrupole(xv, Q)
    got = float(far.potential(jnp.asarray(xv), T0))
    # l = 4 is left out: about (a / r)^4 / 13 of the monopole, < 1e-5 here
    assert got == pytest.approx(want, rel=2e-5)


def test_spherical_source_is_monopole() -> None:
    """NFW inside r_max: only l=0, with the enclosed mass."""
    m, rs, rmax = 1e12, 20.0, 200.0
    nfw = gp.NFWPotential(m=u.Q(m, "Msun"), r_s=u.Q(rs, "kpc"), units=UNITS)
    far = gp.ops.FarField(nfw, l_max=4, r_max=u.Q(rmax, "kpc"))
    c = rmax / rs
    m_enc = m * (np.log1p(c) - c / (1 + c))
    S = np.asarray(far.expansion.base_potential.Slm(T0))
    T = np.asarray(far.expansion.base_potential.Tlm(T0))
    assert S[0, 0] == pytest.approx(-np.sqrt(4 * np.pi) * m_enc, rel=1e-10)
    # each A_lm sums terms of size m_enc r_max^l that cancel
    scale = m_enc * rmax ** np.arange(5)[:, None]
    np.testing.assert_allclose((S / scale).ravel()[1:], 0.0, atol=1e-14)
    np.testing.assert_allclose(T / scale, 0.0, atol=1e-14)


def test_matches_profile_expansion_outside() -> None:
    """Agree with MultipoleProfilePotential.from_density outside r_max."""
    a = ABC[0]
    ell = Ellipsoid()
    far = gp.ops.FarField(ell, l_max=4, r_max=u.Q(a, "kpc"))
    prof = gp.MultipoleProfilePotential.from_density(
        ell._density, r_min=u.Q(1e-3, "kpc"), r_max=u.Q(100, "kpc"), l_max=4,
        n_theta=64, n_phi=64, units=UNITS,
    )  # fmt: skip
    x = jnp.asarray(POINTS)
    np.testing.assert_allclose(
        np.asarray(far.potential(x, T0)), np.asarray(prof.potential(x, T0)), rtol=1e-4
    )


def test_center_and_time() -> None:
    """A source translated by c and expanded about c gives the same moments."""
    nfw = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20.0, "kpc"), units=UNITS)
    c = u.Q([30.0, -10.0, 5.0], "kpc")
    moved = gp.TranslatedPotential(nfw, translation=c)
    kw = {"l_max": 2, "r_max": u.Q(200, "kpc")}
    far0 = gp.ops.FarField(nfw, **kw)
    far = gp.ops.FarField(moved, center=c, t=u.Q(100, "Myr"), **kw)
    x = jnp.asarray([300.0, 0.0, 0.0])
    assert float(far.potential(x + c.value, T0)) == pytest.approx(
        float(far0.potential(x, T0)), rel=1e-12
    )


def test_under_jax() -> None:
    """Jit and grad through the source's mass and the centre."""
    rmax = u.Q(200, "kpc")
    x = jnp.asarray([300.0, 50.0, 0.0])

    def phi(m, c):
        nfw = gp.NFWPotential(m=u.Q(m, "Msun"), r_s=u.Q(20.0, "kpc"), units=UNITS)
        src = gp.TranslatedPotential(nfw, translation=u.Q(c, "kpc"))
        far = gp.ops.FarField(src, l_max=2, r_max=rmax, center=u.Q(c, "kpc"))
        return far.potential(x, T0)

    m, c = 1e12, jnp.asarray([1.0, 2.0, 3.0])
    assert float(jax.jit(phi)(m, c)) == pytest.approx(float(phi(m, c)), rel=1e-13)
    # the potential is linear in the mass
    assert float(jax.grad(phi)(m, c)) == pytest.approx(float(phi(m, c)) / m, rel=1e-10)
    # moving the source and the centre together is the monopole's pull
    d = x - c
    r = jnp.linalg.norm(d)
    want = float(phi(m, c)) * d / r**2
    np.testing.assert_allclose(jax.grad(phi, argnums=1)(m, c), want, rtol=1e-8)
