r"""Tests for the three quadrature potentials.

The potential of `AxisymmetricGaussianPotential`, `TriaxialGaussianPotential`
and `TriaxialNFWPotential` is Chandrasekhar's integral, which the kernels
evaluate by Gauss-Legendre quadrature. The references here are `mpmath.quad`
of the same integral in its original form, the one over :math:`\tau \in
[0, \infty)`, at 30 or 40 digits.
"""

import dataclasses
import functools as ft
import inspect
import subprocess
import sys
import textwrap

import jax
import mpmath as mp
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from galax.potential._src.utils import _graded_nodes, _nodes_for_dtype

G = "galactic"
M = u.Q(1e12, "Msun")
RS = u.Q(5, "kpc")
# q1 != q2, so that a swap of the two shows.
CASES = {
    "axisymmetricgaussian": gp.AxisymmetricGaussianPotential(
        m_tot=M, r_s=RS, q2=0.7, units=G
    ),
    "triaxialgaussian": gp.TriaxialGaussianPotential(
        m_tot=M, r_s=RS, q1=0.9, q2=0.6, units=G
    ),
    "triaxialnfw": gp.TriaxialNFWPotential(m=M, r_s=RS, q1=0.9, q2=0.6, units=G),
}
# A direction with all three components different, as a fraction of the radius.
DIRECTION = (2.0 / 7, 3.0 / 7, 6.0 / 7)
# Inside, near and far: 0.1, 1 and 30 r_s.
RADII_IN_RS = (0.1, 1.0, 30.0)


def mp_rho0(name, p):
    """Return rho0 from the mass parameter (scale density for NFW)."""
    with mp.workdps(30):
        rs = mp.mpf(float(p["r_s"]))
        if name == "triaxialnfw":
            return mp.mpf(float(p["m"])) / (4 * mp.pi * rs**3)
        q1 = mp.mpf(float(p["q1"])) if "q1" in p else mp.mpf(1)
        q2 = mp.mpf(float(p["q2"]))
        return mp.mpf(float(p["m_tot"])) / (q1 * q2 * (2 * mp.pi) ** 1.5 * rs**3)


def mp_integral(name, p, xyz, *, derivatives=False):  # noqa: C901
    """Chandrasekhar's integral over tau in [0, inf) at 40 digits.

    At 30 digits it loses 6e-14 at 1e4 r_s for the flattened Gaussian.

    Returns the potential, and with derivatives also its gradient and Hessian,
    which are the integrals of the derivatives of the integrand.
    """
    with mp.workdps(40):
        G_, rs = mp.mpf(float(p["G"])), mp.mpf(float(p["r_s"]))
        q1 = mp.mpf(float(p["q1"])) if "q1" in p else mp.mpf(1)
        q2 = mp.mpf(float(p["q2"]))
        c = [mp.mpf(1), q1**2, q2**2]
        v = [mp.mpf(float(x)) for x in xyz]
        nfw = name == "triaxialnfw"
        rho0 = mp_rho0(name, p)
        pref = -mp.pi * G_ * q1 * q2 * rho0 * rs**2

        def F(X):  # Delta psi / (rho0 r_s^2)
            return 2 / (1 + mp.sqrt(X)) if nfw else 2 * mp.exp(-X / 2)

        def dF(X):  # its first two derivatives in X (singular at X = 0 for the NFW)
            if nfw:
                s = mp.sqrt(X)
                return -1 / (s * (1 + s) ** 2), (1 + 3 * s) / (2 * s**3 * (1 + s) ** 3)
            e = mp.exp(-X / 2)
            return -e, e / 2

        def a(i, t):
            return 1 / (rs**2 * (c[i] + t))

        def X(t):
            return sum(a(i, t) * v[i] ** 2 for i in range(3))

        def D(t):
            return mp.sqrt((1 + t) * (c[1] + t) * (c[2] + t))

        r = max(mp.sqrt(sum(w * w for w in v)) / rs, mp.mpf("1e-3"))
        edges = sorted({0, *(r**2 * mp.mpf(10) ** k for k in range(-6, 7, 2)), mp.inf})

        def integral(fun):
            return pref * mp.quad(fun, edges)

        phi = integral(lambda t: F(X(t)) / D(t))
        if not derivatives:
            return float(phi)
        grad = [
            integral(lambda t, i=i: dF(X(t))[0] * 2 * a(i, t) * v[i] / D(t))
            for i in range(3)
        ]
        hess = [[None] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(i, 3):

                def fun(t, i=i, j=j):
                    f1, f2 = dF(X(t))
                    diag = f1 * 2 * a(i, t) if i == j else 0
                    return (f2 * 4 * a(i, t) * a(j, t) * v[i] * v[j] + diag) / D(t)

                hess[i][j] = hess[j][i] = integral(fun)
        return (
            float(phi),
            [float(g) for g in grad],
            [[float(h) for h in row] for row in hess],
        )


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("r_in_rs", RADII_IN_RS)
def test_potential_matches_mpmath(name, r_in_rs):
    """The default kernel equals `mp.quad` of the integral, inside, near and far."""
    pot = CASES[name]
    module = getattr(gp, name)
    p = pot.params(0.0)
    xyz = jnp.asarray(DIRECTION) * r_in_rs * 5.0  # kpc
    got = float(module.potential(p, xyz))
    want = mp_integral(name, p, xyz)
    # Measured: <= 3e-14 at these radii for the Gaussians (see their class
    # docstrings) and <= 1e-15 for the NFW.
    np.testing.assert_allclose(got, want, rtol=1e-12)


@pytest.mark.parametrize(
    ("name", "q1", "q2", "axis"),
    [("axisymmetricgaussian", 1.0, 3.0, 2), ("triaxialgaussian", 3.0, 1.0, 1)],
)
def test_prolate_gaussian_cut_follows_the_long_axis(name, q1, q2, axis):
    """The cut of a prolate Gaussian starts at 10 r_s times its largest axis ratio.

    At 12 r_s on the long axis a cut at 10 r_s alone is off by about 2e-4.
    """
    p = with_q(name, q1, q2).params(0.0)
    xyz = np.zeros(3)
    xyz[axis] = 12 * float(p["r_s"])
    got = float(getattr(gp, name).potential(p, xyz))
    np.testing.assert_allclose(got, mp_integral(name, p, xyz), rtol=1e-12)


# Below every default (50, and 16 per panel for the NFW), so that each changes
# the result.
@pytest.mark.parametrize("order", [6, 10])
@pytest.mark.parametrize("name", CASES)
def test_integration_order_is_used_and_static(name, order):
    """``integration_order`` reaches the quadrature, in the class and the module."""
    pot = CASES[name]
    module = getattr(gp, name)
    p = pot.params(0.0)
    xyz = jnp.asarray(DIRECTION) * 20.0 * 5.0  # 20 r_s

    low = module.potential(p, xyz, integration_order=order)
    high = module.potential(p, xyz)
    assert module.potential(p, xyz, integration_order=pot.integration_order) == high
    assert low != high

    pot_low = dataclasses.replace(pot, integration_order=order)
    np.testing.assert_allclose(pot_low.potential(u.Q(xyz, "kpc"), 0.0).value, low)
    # The class gradient and the module gradient agree at the same order.
    np.testing.assert_allclose(
        pot_low.gradient(xyz, 0.0),
        module.gradient(p, xyz, integration_order=order),
        rtol=1e-10,
    )
    # `hessian` and `gradient` take the keyword, and the order changes them.
    for fn in (module.gradient, module.hessian):
        assert not np.array_equal(fn(p, xyz, integration_order=order), fn(p, xyz))

    # The order is static: a new value compiles again, a repeated one does not.
    module.potential.clear_cache()
    module.potential(p, xyz, integration_order=7)
    size = module.potential._cache_size()
    module.potential(p, xyz, integration_order=7)
    assert module.potential._cache_size() == size
    module.potential(p, xyz, integration_order=9)
    assert module.potential._cache_size() == size + 1


def test_spherical_limits():
    """For q1 = q2 = 1 the three are the spherical Gaussian and NFW."""
    xyz = jnp.array([1.0, 2.0, 3.0])
    gaussian = gp.GaussianPotential(m_tot=M, r_s=RS, units=G)
    nfw = gp.NFWPotential(m=M, r_s=RS, units=G)
    for name, sph in (
        ("axisymmetricgaussian", gaussian),
        ("triaxialgaussian", gaussian),
        ("triaxialnfw", nfw),
    ):
        pot = with_q(name, 1.0, 1.0)
        np.testing.assert_allclose(
            pot.potential(xyz, 0.0), sph.potential(xyz, 0.0), rtol=1e-12
        )
        np.testing.assert_allclose(
            pot.density(xyz, 0.0), sph.density(xyz, 0.0), rtol=1e-12
        )


@pytest.mark.parametrize("q2", [0.7, 1.5])
def test_axisymmetric_central_potential(q2):
    """``Phi(0) = -sqrt(2/pi) G m / r_s * f(q2)``: arcsin for q2 < 1, arcsinh above."""
    pot = gp.AxisymmetricGaussianPotential(m_tot=M, r_s=RS, q2=q2, units=G)
    p = pot.params(0.0)
    if q2 < 1:
        e = np.sqrt(1 - q2**2)
        f = np.arcsin(e) / e
    else:
        e = np.sqrt(q2**2 - 1)
        f = np.arcsinh(e) / e
    want = -np.sqrt(2 / np.pi) * p["G"] * p["m_tot"] / p["r_s"] * f
    got = gp.axisymmetricgaussian.potential(p, jnp.zeros(3))
    np.testing.assert_allclose(got, want, rtol=1e-12)


@pytest.mark.parametrize("name", ["axisymmetricgaussian", "triaxialgaussian"])
def test_gaussian_density_integrates_to_the_mass(name):
    """The sum of the density over a fine box equals ``m_tot``, for any axis ratio.

    The trapezoid rule is spectrally accurate for a Gaussian that is negligible at
    the edge of the box (9 widths along the widest axis, 4 nodes per width).
    """
    p = CASES[name].params(0.0)
    h = float(p["r_s"]) / 4
    n = 9 * 4 * 2 + 1
    x = (np.arange(n) - n // 2) * h
    xyz = jnp.asarray(np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1))
    mass = float(jnp.sum(getattr(gp, name).density(p, xyz))) * h**3
    np.testing.assert_allclose(mass, float(p["m_tot"]), rtol=1e-8)


# ---------------------------------------------------------------------------
# Asymptotic limits, the centre and strong flattening, against analytic values.
#
# The error at each point is bounded by 1.5 times the error that the classes
# of the commit before the kernels (f5b3911e) had at the same point, plus one
# unit of round-off of the dtype (its machine epsilon: 2.2e-16 in float64,
# 1.2e-7 in float32), in float64 and in float32, except where a note below
# says otherwise. So the bounds say that the round-off did not get worse than
# in the old code (a kernel under jax.vmap can differ from the class by a few
# ulp, from XLA). The unit of round-off is larger than some old float32
# errors, so a bound can let through an error that is about 1.5 to 81 times
# the old one (the most where the old error is far below one unit, as for the
# flattened NFW potential at 1 r_s). The float32 values stored further down
# catch part of that, at a few points. The flattened bounds of the Gaussians
# are large (1e-7 at the centre of a q = 0.1 model): that is the order-50
# quadrature of an integrand that narrows at small q, and the old code had it
# too. The graded rule of the triaxial NFW resolves it, so the flattened
# float64 bounds of the NFW are its own errors plus two to four units of
# round-off. Its gradient and Hessian at 1e-3 r_s of the flattened model,
# which the old code did not resolve, are bounded by their own errors plus two
# units of round-off. Where these rules leave less than one unit of round-off
# above the error of the current code in the potential, gradient or Hessian,
# the bound is that error plus one unit, so that a change in the order XLA
# sums the nodes on another platform still passes. Each bound is the largest
# error of the Gaussians, or of the NFW, over the points below, with the
# centre apart.

FLAT = {  # strongly flattened axis ratios (q1, q2)
    "axisymmetricgaussian": (1.0, 0.1),
    "triaxialgaussian": (0.2, 0.1),
    "triaxialnfw": (0.2, 0.1),
}
GAUSSIANS = ("axisymmetricgaussian", "triaxialgaussian")
# (r in r_s, direction): near the centre, on the z axis, and far out.
POINTS = ((1e-3, "gen"), (1.0, "z"), (30.0, "gen"))
UNIT = {"z": (0, 0, 1), "x": (1, 0, 0), "gen": DIRECTION}

# (quantity, "sph" or "flat", dtype) -> the bound at each of POINTS (the centre:
# one number), for the Gaussians and for the NFW.
BOUND = {
    "gauss": {
        ("centre", "sph", "f64"): 4.5e-16,
        ("potential", "sph", "f64"): (4.5e-16, 4.9e-16, 4.2e-14),
        ("density", "sph", "f64"): (4.0e-16, 5.1e-16, None),
        ("gradient", "sph", "f64"): (2.5e-15, 1.1e-15, 6.5e-15),
        ("hessian", "sph", "f64"): (2.4e-15, 2.6e-15, 1.6e-14),
        ("centre", "flat", "f64"): 1.3e-7,
        ("potential", "flat", "f64"): (1.3e-7, 1.1e-10, 4.2e-14),
        ("density", "flat", "f64"): (5.0e-16, 2.4e-15, None),
        ("gradient", "flat", "f64"): (None, 2.8e-9, 4.0e-15),
        ("hessian", "flat", "f64"): (None, 4.3e-8, 2.4e-14),
        ("centre", "sph", "f32"): 2.0e-7,
        ("potential", "sph", "f32"): (3.3e-7, 2.7e-7, 4.6e-7),
        ("density", "sph", "f32"): (1.2e-7, 1.5e-7, None),
        ("gradient", "sph", "f32"): (1.7e-7, 3.7e-7, 3.1e-7),
        ("hessian", "sph", "f32"): (2.5e-7, 3.3e-7, 2.9e-7),
        ("centre", "flat", "f32"): 3.6e-7,
        ("potential", "flat", "f32"): (3.8e-7, 2.4e-7, 2.8e-7),
        ("density", "flat", "f32"): (2.5e-7, 5.8e-6, None),
        ("gradient", "flat", "f32"): (None, 3.5e-7, 2.6e-7),
        ("hessian", "flat", "f32"): (None, 9.0e-7, 6.2e-7),
    },
    "nfw": {
        ("centre", "sph", "f64"): 9.4e-16,
        ("potential", "sph", "f64"): (4.1e-16, 9.8e-16, 1.4e-14),
        ("density", "sph", "f64"): (8.0e-16, 2.2e-16, 1.2e-15),
        ("gradient", "sph", "f64"): (9.9e-16, 1.7e-15, 6.2e-15),
        ("hessian", "sph", "f64"): (6.6e-16, 1.9e-15, 9.5e-14),
        ("centre", "flat", "f64"): 1.8e-15,
        ("potential", "flat", "f64"): (1.6e-15, 6.7e-16, 6.7e-16),
        ("density", "flat", "f64"): (5.4e-16, 1.2e-15, 2.2e-16),
        ("gradient", "flat", "f64"): (8.6e-15, 6.7e-16, 6.7e-16),
        # At 1e-3 r_s the error is 9.8e-16 on Linux and 6.5e-16 on macOS. At
        # 30 r_s it is 6.0e-16 on macOS; the bound there leaves four units
        # above it, as its Linux error with this Hessian rule is not measured.
        ("hessian", "flat", "f64"): (1.5e-15, 8.9e-16, 1.5e-15),
        ("centre", "sph", "f32"): 2.2e-7,
        ("potential", "sph", "f32"): (2.9e-7, 2.9e-7, 3.0e-7),
        ("density", "sph", "f32"): (2.5e-7, 2.6e-7, 1.4e-7),
        ("gradient", "sph", "f32"): (3.4e-7, 3.0e-7, 2.9e-7),
        ("hessian", "sph", "f32"): (4.0e-7, 3.6e-7, 4.3e-7),
        ("centre", "flat", "f32"): 3.0e-7,
        ("potential", "flat", "f32"): (2.7e-7, 1.3e-7, 1.8e-7),
        ("density", "flat", "f32"): (2.9e-7, 3.5e-7, 5.7e-7),
        ("gradient", "flat", "f32"): (2.7e-7, 1.7e-7, 2.2e-7),
        ("hessian", "flat", "f32"): (3.2e-7, 5.3e-7, 5.5e-7),
    },
}  # fmt: skip


def with_q(name, q1, q2):
    """``CASES[name]`` with the axis ratios replaced (the axisymmetric has no q1)."""
    pot = CASES[name]
    new = {"q1": q1, "q2": q2} if hasattr(pot, "q1") else {"q2": q2}
    return dataclasses.replace(pot, **new)


def mp_density(name, p, xyz):
    with mp.workdps(30):
        rs, q2 = mp.mpf(float(p["r_s"])), mp.mpf(float(p["q2"]))
        q1 = mp.mpf(float(p["q1"])) if "q1" in p else mp.mpf(1)
        x, y, z = (mp.mpf(float(c)) for c in xyz)
        xi2 = (x**2 + y**2 / q1**2 + z**2 / q2**2) / rs**2
        if name == "triaxialnfw":
            xi = mp.sqrt(xi2)
            return mp_rho0(name, p) / (xi * (1 + xi) ** 2)
        return mp_rho0(name, p) * mp.exp(-xi2 / 2)


def mp_spherical(name, p, xyz):
    """Closed-form potential, gradient and Hessian of the spherical (q = 1) model."""
    with mp.workdps(30):
        G_, rs = mp.mpf(float(p["G"])), mp.mpf(float(p["r_s"]))
        m = mp.mpf(float(p["m"] if name == "triaxialnfw" else p["m_tot"]))
        v = [mp.mpf(float(c)) for c in xyz]
        r = mp.sqrt(sum(c * c for c in v))
        x = r / rs
        if not r:  # the centre: only the potential
            if name == "triaxialnfw":
                return float(-G_ * m / rs), None, None
            return float(-G_ * m * mp.sqrt(2 / mp.pi) / rs), None, None
        if name == "triaxialnfw":
            phi = -G_ * m * (mp.log(1 + x) / r)
            mass = m * (mp.log(1 + x) - x / (1 + x))
            rho = m / (4 * mp.pi * rs**3) / (x * (1 + x) ** 2)
        else:
            e = mp.exp(-(x**2) / 2)
            phi = -G_ * m * (mp.erf(x / mp.sqrt(2)) / r)
            mass = m * (mp.erf(x / mp.sqrt(2)) - mp.sqrt(2 / mp.pi) * x * e)
            rho = m / ((2 * mp.pi) ** 1.5 * rs**3) * e
        d1 = G_ * mass / r**2
        d2 = 4 * mp.pi * G_ * rho - 2 * d1 / r
        grad = [d1 * c / r for c in v]
        hess = [
            [d1 / r * (i == j) + (d2 - d1 / r) * v[i] * v[j] / r**2 for j in range(3)]
            for i in range(3)
        ]
        return (
            float(phi),
            [float(g) for g in grad],
            [[float(h) for h in row] for row in hess],
        )


@ft.cache
def reference(name, group, r, d):
    """Return (xyz, potential, density, gradient, Hessian) at r r_s along d.

    In closed form for the spherical case, by an mpmath integral otherwise.
    """
    q1, q2 = (1.0, 1.0) if group == "sph" else FLAT[name]
    p = with_q(name, q1, q2).params(0.0)
    direction = np.asarray(UNIT[d], float)
    xyz = direction / np.linalg.norm(direction) * r * float(p["r_s"])
    rho = float(mp_density(name, p, xyz))
    if group == "sph":
        phi, grad, hess = mp_spherical(name, p, xyz)
    elif name in GAUSSIANS and (r, d) == POINTS[0]:
        # The flattened Gaussians' gradient near the centre is limited by the
        # quadrature (6e-6 to 1e-5 at 1e-3 r_s), so it is not tested there.
        phi, grad, hess = mp_integral(name, p, xyz), None, None
    else:
        phi, grad, hess = mp_integral(name, p, xyz, derivatives=True)
    return xyz, phi, rho, grad, hess


def as_dtype(tree, dtype):
    return jax.tree.map(lambda a: np.asarray(a, dtype), tree)


def worst(got, want):
    """Largest error relative to the largest entry of want."""
    got, want = np.asarray(got, float), np.asarray(want, float)
    return float(np.abs(got - want).max() / np.abs(want).max())


@pytest.mark.parametrize("dtype", ["f64", "f32"])
@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("group", ["sph", "flat"])
def test_errors_do_not_exceed_the_old_code(name, group, dtype):
    """Against analytic values the error stays within the bounds in BOUND."""
    q1, q2 = (1.0, 1.0) if group == "sph" else FLAT[name]
    kind = "gauss" if name in GAUSSIANS else "nfw"
    module = getattr(gp, name)
    np_dtype = np.float64 if dtype == "f64" else np.float32
    p = as_dtype(with_q(name, q1, q2).params(0.0), np_dtype)

    def bound(quantity, i=None):
        b = BOUND[kind][(quantity, group, dtype)]
        return b if i is None else b[i]

    # The references and the parameters are built in the default precision.
    p64 = with_q(name, q1, q2).params(0.0)
    centre = (
        mp_spherical(name, p64, np.zeros(3))[0]
        if group == "sph"
        else mp_integral(name, p64, np.zeros(3))
    )
    refs = {pt: reference(name, group, *pt) for pt in POINTS}

    with jax.enable_x64(dtype == "f64"):
        got = float(module.potential(p, np.zeros(3, np_dtype)))
        assert abs(got - centre) / abs(centre) <= bound("centre"), "centre"

        for i, (r, d) in enumerate(POINTS):
            xyz64, phi, rho, grad, hess = refs[r, d]
            xyz = np.asarray(xyz64, np_dtype)
            out = module.potential(p, xyz)
            assert out.dtype == np_dtype
            err = abs(float(out) - phi) / abs(phi)
            assert err <= bound("potential", i), (r, d, "potential", err)
            if rho > 1e-30:
                err = abs(float(module.density(p, xyz)) - rho) / rho
                assert err <= bound("density", i), (r, d, "density", err)
            if grad is not None:
                err = worst(module.gradient(p, xyz), grad)
                assert err <= bound("gradient", i), (r, d, "gradient", err)
                err = worst(module.hessian(p, xyz), hess)
                assert err <= bound("hessian", i), (r, d, "hessian", err)


@pytest.mark.parametrize("name", CASES)
def test_rho0(name):
    """rho0_of_m and the class rho0 are rho0 (scale density for NFW)."""
    pot = CASES[name]
    p = pot.params(0.0)
    want = float(mp_rho0(name, p))
    np.testing.assert_allclose(getattr(gp, name).rho0_of_m(p), want, rtol=1e-14)
    np.testing.assert_allclose(pot.rho0(0.0, ustrip=True), want, rtol=1e-14)
    assert str(pot.rho0(0.0).unit) == "solMass / kpc3"


# float32 outputs of the kernels for the flattened models: [potential,
# gradient_z, hessian_xx, hessian_zz] at 1 r_s on the z axis and at 30 r_s in
# the generic direction. The bounds above can hide a much larger float32 error,
# because they allow one unit of float32 round-off; these values are a second
# line of defence at six points, against a change in how float32 rounds. They
# were recorded when the triaxial NFW moved to its graded rule and the Gaussians
# to the form q^2 + (1 - q^2)(1 - s^2) of f_i and to the cut beyond 10 r_s
# (which applies at 30 r_s), which moved some entries by up to 6 ulp from the
# classes of f5b3911e. The triaxial NFW entries were recorded again when its
# integral got its own gradient and Hessian: against mpmath their largest error
# went from 3.2e-7 to 1.5e-7. The tolerance is 2.4e-7, which is 2 to 4 ulp
# depending on the entry. The triaxial NFW's Hessian now takes its derivatives
# along s^2, so that float32 doesn't overflow near the centre. That moved its
# float32 round-off, which differs between Linux and macOS: its hessian_zz at
# 30 r_s is 3 ulp below these values on Linux and 2 ulp above on macOS (2.43e-7
# and 1.62e-7), so its rows get 4e-7.
BASE_FLOAT32 = {
    ("axisymmetricgaussian", 1.0, "z"): [
        -0.591322124004364,
        0.06229864060878754,
        0.005653107538819313,
        -0.011306222528219223,
    ],
    ("axisymmetricgaussian", 30.0, "gen"): [
        -0.02997014857828617,
        0.0001711801451165229,
        1.0042966778200935e-06,
        -1.6051782267823e-06,
    ],
    ("triaxialgaussian", 1.0, "z"): [
        -0.704182505607605,
        0.09859040379524231,
        0.007974565960466862,
        -0.026454545557498932,
    ],
    ("triaxialgaussian", 30.0, "gen"): [
        -0.0299773421138525,
        0.0001712034863885492,
        1.0047156138170976e-06,
        -1.602811266820936e-06,
    ],
    ("triaxialnfw", 1.0, "z"): [
        -0.0195752140134573,
        0.0017351534916087985,
        0.00013315113028511405,
        -0.00040082650957629085,
    ],
    ("triaxialnfw", 30.0, "gen"): [
        -0.0023932859767228365,
        1.0682642823667265e-05,
        4.904637762592756e-08,
        -8.770802395474675e-08,
    ],
}


@pytest.mark.parametrize(("name", "r", "d"), list(BASE_FLOAT32))
def test_float32_outputs_are_pinned(name, r, d):
    """In float32 the functions stay within a few ulp of the recorded outputs."""
    p = as_dtype(with_q(name, *FLAT[name]).params(0.0), np.float32)
    direction = np.asarray(UNIT[d], float)
    xyz = direction / np.linalg.norm(direction) * r * float(p["r_s"])
    module = getattr(gp, name)
    with jax.enable_x64(False):  # noqa: FBT003  (x64 off: float32 arithmetic)
        x = np.asarray(xyz, np.float32)
        grad, hess = np.asarray(module.gradient(p, x)), np.asarray(module.hessian(p, x))
        got = [float(module.potential(p, x)), grad[2], hess[0, 0], hess[2, 2]]
    rtol = 4e-7 if name == "triaxialnfw" else 2.4e-7
    np.testing.assert_allclose(got, BASE_FLOAT32[name, r, d], rtol=rtol)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("function", ["potential", "density", "gradient", "hessian"])
def test_signatures_take_one_point(name, function):
    """The functions take one point ``(3,)``: no batch in the annotation of ``xyz``."""
    params = inspect.signature(getattr(getattr(gp, name), function)).parameters
    annotation = str(params["xyz"].annotation)
    assert "3" in annotation
    assert "batch" not in annotation


@pytest.mark.parametrize("name", CASES)
def test_float32_stays_float32_with_x64_on(name):
    """float32 parameters and positions give float32 results with x64 on (#1099)."""
    module = getattr(gp, name)
    p = as_dtype(CASES[name].params(0.0), np.float32)
    xyz = np.asarray(DIRECTION, np.float32) * 5.0
    for function in ("potential", "density", "gradient", "hessian"):
        assert getattr(module, function)(p, xyz).dtype == np.float32, function


@pytest.mark.parametrize("name", CASES)
def test_integer_position_matches_float(name):
    """An integer position is read as a float: ``potential`` is not rounded to 0."""
    module = getattr(gp, name)
    p = CASES[name].params(0.0)
    got = module.potential(p, jnp.asarray([8, 1, 2]))
    want = module.potential(p, jnp.asarray([8.0, 1.0, 2.0]))
    assert got != 0
    np.testing.assert_allclose(got, want, rtol=1e-14)


@pytest.mark.parametrize("name", CASES)
def test_rho0_passes_runtime_type_checking(name):
    """The class ``rho0``, with and without units, passes jaxtyping and beartype."""
    pytest.importorskip("beartype")
    cls = type(CASES[name]).__name__
    code = textwrap.dedent(f"""
        from jaxtyping import install_import_hook
        with install_import_hook("galax", "beartype.beartype"):
            import galax.potential as gp
        import unxt as u
        pot = gp.{cls}({"m" if name == "triaxialnfw" else "m_tot"}=u.Q(1e12, "Msun"),
                       r_s=u.Q(5, "kpc"), units="galactic")
        t = u.Q(0.0, "Gyr")
        assert str(pot.rho0(t).unit) == "solMass / kpc3"
        assert float(pot.rho0(t, ustrip=True)) > 0
    """)
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr[-3000:]


# ---------------------------------------------------------------------------
# The far field.
#
# At r = a r_s the integrand changes on s ~ 1 / a, which a plain rule on
# [0, 1] does not resolve. The Gaussians stop the integral where their density
# is negligible, at 10 r_s on the ellipsoid, and the triaxial NFW uses a graded
# rule whose panels shrink towards s = 0 and s = 1. The tolerances (for the
# potential, the gradient and the Hessian) are rounded up from the largest
# error over the points below. The order-50 plain rule of earlier versions
# fails them, except for the triaxial NFW in float32 at 100 r_s in the generic
# direction.

FAR_RADII = (100.0, 1e3, 1e4)


@pytest.mark.parametrize("dtype", ["f64", "f32"])
@pytest.mark.parametrize(
    ("group", "d"), [("sph", "gen"), ("flat", "gen"), ("flat", "x")]
)
@pytest.mark.parametrize("r", FAR_RADII)
@pytest.mark.parametrize("name", CASES)
def test_far_field(name, r, group, d, dtype):
    """The far field matches the reference values."""
    module = getattr(gp, name)
    q1, q2 = (1.0, 1.0) if group == "sph" else FLAT[name]
    np_dtype = np.float64 if dtype == "f64" else np.float32
    p = as_dtype(with_q(name, q1, q2).params(0.0), np_dtype)
    tol = 3e-14 if dtype == "f64" else 1e-6
    xyz64, phi, _, grad, hess = reference(name, group, r, d)
    with jax.enable_x64(dtype == "f64"):
        xyz = np.asarray(xyz64, np_dtype)
        out = module.potential(p, xyz)
        assert out.dtype == np_dtype
        assert abs(float(out) - phi) / abs(phi) <= tol, "potential"
        assert worst(module.gradient(p, xyz), grad) <= tol, "gradient"
        assert worst(module.hessian(p, xyz), hess) <= tol, "hessian"


@pytest.mark.parametrize("name", CASES)
def test_class_takes_a_batch_far_out(name):
    """The class evaluates a batch of positions, near and far, at once."""
    module, pot = getattr(gp, name), CASES[name]
    p = pot.params(0.0)
    xyz = jnp.asarray(DIRECTION) * 1e3 * float(p["r_s"])  # 1e3 r_s
    batch = jnp.stack([xyz, 2 * xyz, xyz / 300])
    got = pot.gradient(batch, 0.0)
    for x, g in zip(batch, got, strict=True):
        np.testing.assert_allclose(g, module.gradient(p, x), rtol=1e-12)


@pytest.mark.parametrize("name", CASES)
def test_class_takes_axis_ratios_that_vary_with_time(name):
    """A batch of times gives each point its own axis ratios."""
    q2 = gp.params.Linear(
        slope=u.Q(-1e-4, "1/Myr"), point_time=u.Q(0, "Myr"), point_value=u.Q(0.6, "")
    )
    pot = with_q(name, 0.9, q2)
    rs = float(CASES[name].params(0.0)["r_s"])
    xyz = jnp.asarray(DIRECTION) * rs * jnp.asarray([[0.3], [3.0], [30.0]])
    t = jnp.asarray([0.0, 1000.0, 2000.0])
    for method in ("potential", "gradient", "hessian"):
        got = getattr(pot, method)(xyz, t)
        for i in range(3):
            np.testing.assert_allclose(
                got[i], getattr(pot, method)(xyz[i], t[i]), rtol=1e-14, atol=0
            )


@pytest.mark.parametrize("name", CASES)
def test_hessian_of_a_batch_of_positions(name):
    """The Hessian of a batch of positions is that of each position."""
    module, p = getattr(gp, name), CASES[name].params(0.0)
    xyz = jnp.asarray(DIRECTION) * float(p["r_s"]) * jnp.asarray([[0.3], [3.0], [30.0]])
    got = jax.hessian(lambda x: jnp.sum(module.potential(p, x)))(xyz)
    for i in range(3):
        np.testing.assert_allclose(
            got[i, :, i], module.hessian(p, xyz[i]), rtol=1e-14, atol=0
        )


# The error columns of the tables of `integration_order` in the notes of
# TriaxialNFWPotential and TriaxialGaussianPotential: order -> the bound for the
# spherical model and axis ratios (0.5, 0.3), and the bound for (0.2, 0.1).
# Linux CI measured 3.1e-14 for the Gaussian at order 40, (0.5, 0.3), 0.1 r_s.
ORDER_TABLE = {
    "triaxialnfw": {
        4: (4e-4, 4e-4), 6: (8e-6, 8e-6), 8: (2e-7, 2e-7), 10: (3e-9, 3e-9),
        12: (6e-11, 6e-11), 14: (2e-12, 2e-12), 16: (3e-14, 3e-14),
        20: (2e-15, 2e-15),
    },
    "triaxialgaussian": {
        10: (6e-3, 0.3), 20: (7e-7, 4e-2), 30: (1e-10, 4e-3), 40: (4e-14, 3e-4),
        50: (4e-14, 2e-5), 64: (4e-14, 3e-7), 80: (4e-14, 3e-9),
        100: (1e-13, 2e-11),
    },
}  # fmt: skip


@ft.cache
def table_reference(name, q, r):
    """Return (params, xyz, potential, gradient, Hessian) at r r_s along DIRECTION."""
    p = with_q(name, *q).params(0.0)
    xyz = np.asarray(DIRECTION) * r * float(p["r_s"])
    if q == (1.0, 1.0):
        return p, xyz, *mp_spherical(name, p, xyz)
    return p, xyz, *mp_integral(name, p, xyz, derivatives=True)


@pytest.mark.parametrize(
    ("name", "order"), [(n, k) for n, rows in ORDER_TABLE.items() for k in rows]
)
def test_errors_in_the_table_of_integration_orders(name, order):
    """The errors stay within the table in the notes of the class."""
    module = getattr(gp, name)
    kw = {"integration_order": order}
    for q in ((1.0, 1.0), (0.5, 0.3), (0.2, 0.1)):
        bound = ORDER_TABLE[name][order][q == (0.2, 0.1)]
        for r in (1e-3, 0.1, 1e4):
            p, xyz, phi, grad, hess = table_reference(name, q, r)
            err = max(
                abs(float(module.potential(p, xyz, **kw)) - phi) / abs(phi),
                worst(module.gradient(p, xyz, **kw), grad),
                worst(module.hessian(p, xyz, **kw), hess),
            )
            assert err <= bound, (q, r, err)


# The number of nodes of the default rule of each class.
NODES = {"axisymmetricgaussian": 50, "triaxialgaussian": 50, "triaxialnfw": 13 * 16}


@pytest.mark.parametrize("many", ["three", "nodes"])
@pytest.mark.parametrize("name", CASES)
def test_one_position_at_many_times(name, many):
    """One position at a batch of times, with axis ratios that vary in time.

    With as many times as nodes, a batch that missed the position would pair
    each node with one time and give wrong values rather than an error.
    """
    q2 = gp.params.Linear(
        slope=u.Q(-1e-4, "1/Myr"), point_time=u.Q(0, "Myr"), point_value=u.Q(0.6, "")
    )
    pot = with_q(name, 0.9, q2)
    xyz = jnp.asarray(DIRECTION) * 3 * float(CASES[name].params(0.0)["r_s"])
    t = jnp.linspace(0.0, 2000.0, 3 if many == "three" else NODES[name])
    for method in ("potential", "gradient", "hessian"):
        got = getattr(pot, method)(xyz, t)
        for i in (0, len(t) // 2, len(t) - 1):
            np.testing.assert_allclose(
                got[i], getattr(pot, method)(xyz, t[i]), rtol=1e-14, atol=0
            )


@pytest.mark.parametrize("q", [(1.0, 1.0), FLAT["triaxialnfw"]])
def test_triaxialnfw_hessian_near_the_centre(q):
    """In float64 the Hessian near the centre matches the closed form or mpmath.

    The check is to 2e-15 at 1e-8, 1e-6 and 1e-4 r_s along DIRECTION.
    """
    for r in (1e-8, 1e-6, 1e-4):
        p, xyz, _, _, hess = table_reference("triaxialnfw", q, r)
        assert worst(gp.triaxialnfw.hessian(p, xyz), hess) <= 2e-15, r


# The integral of the triaxial NFW carries its own gradient and Hessian in the
# position, and differentiates its parameters by autodiff; the Gaussians use
# autodiff throughout. These check the parameter path, which the tests above do
# not reach, against finite differences, near the centre and far out.


@pytest.mark.parametrize("r_in_rs", [0.3, 30.0])
@pytest.mark.parametrize("name", CASES)
def test_parameter_derivatives(name, r_in_rs):
    """Derivatives in r_s and the axis ratios match finite differences."""
    module = getattr(gp, name)
    p = with_q(name, *FLAT[name]).params(0.0)
    p = {k: jnp.asarray(v, dtype=float) for k, v in p.items()}
    xyz = np.asarray(DIRECTION) * r_in_rs * float(p["r_s"])

    def fd(fun, k):  # fourth order, so that truncation stays far below 1e-9
        h = 1e-3 * float(p[k])
        f = lambda d: np.asarray(fun({**p, k: p[k] + d}, xyz))
        return (-f(2 * h) + 8 * f(h) - 8 * f(-h) + f(-2 * h)) / (12 * h)

    dphi = jax.grad(lambda p: module.potential(p, xyz))(p)
    dgrad = jax.jacfwd(lambda p: module.gradient(p, xyz))(p)
    phi, grad = float(module.potential(p, xyz)), module.gradient(p, xyz)
    for k in ("r_s", "q1", "q2"):
        if k not in p:
            continue
        # Relative to |phi| / p_k: the far field barely depends on r_s.
        scale = float(p[k])
        assert abs(dphi[k] - fd(module.potential, k)) * scale <= 1e-9 * abs(phi), k
        err = np.abs(dgrad[k] - fd(module.gradient, k)).max() * scale
        assert err <= 1e-9 * np.abs(grad).max(), k


@pytest.mark.parametrize("name", CASES)
def test_hessian_is_the_same_in_every_autodiff_order(name):
    """All four orders of forward and reverse autodiff give the same Hessian."""
    module = getattr(gp, name)
    p = with_q(name, *FLAT[name]).params(0.0)
    xyz = np.asarray(DIRECTION) * 30 * float(p["r_s"])
    f = ft.partial(module.potential, p)
    want = module.hessian(p, xyz)
    orders = (
        jax.jacrev(jax.jacrev(f)),
        jax.jacfwd(jax.jacfwd(f)),
        jax.jacrev(jax.jacfwd(f)),
    )
    for order in orders:
        np.testing.assert_allclose(order(xyz), want, rtol=1e-14, atol=0)


def plain_sum(name, p, xyz):
    """Return the quadrature sum of the kernels without their derivative rules."""
    module = getattr(gp, name)
    r_s, q2 = p["r_s"], p["q2"]
    q1 = p.get("q1", 1.0)
    if name == "triaxialnfw":
        s2, one_minus_s2, w = _graded_nodes(16, np.dtype(float))
        f = lambda w: 2.0 / (1.0 + jnp.sqrt(w) / r_s)
    else:
        r = jnp.sqrt(jnp.sum(xyz**2))
        smax = jax.lax.stop_gradient(jnp.minimum(1.0, 10 * r_s * max(1.0, q1, q2) / r))
        u_, w = _nodes_for_dtype(50, (0.0, 1.0), np.dtype(float))
        s2, one_minus_s2, w = (u_ * smax) ** 2, 1 - (u_ * smax) ** 2, w * smax
        f = lambda w: 2.0 * jnp.exp(-(w / r_s**2) / 2)
    f1 = q1**2 + (1 - q1**2) * one_minus_s2
    f2 = q2**2 + (1 - q2**2) * one_minus_s2
    x2, y2, z2 = xyz[0] ** 2, xyz[1] ** 2, xyz[2] ** 2
    integral = jnp.sum(w * f(s2 * (x2 + y2 / f1 + z2 / f2)) / jnp.sqrt(f1 * f2))
    return -2.0 * jnp.pi * p["G"] * module.rho0_of_m(p) * r_s**2 * q1 * q2 * integral


@pytest.mark.parametrize("group", ["sph", "flat"])
@pytest.mark.parametrize("name", CASES)
def test_derivative_rules_match_autodiff_of_the_plain_sum(name, group):
    """The gradient and Hessian are those of the quadrature sum.

    Autodiff of the sum without the derivative rules of the triaxial NFW gives
    them up to round-off, from near the centre to far out. The differences
    are up to 2e-15; the tolerance of 1e-14 leaves room for another platform
    and is far below what a wrong term would give.
    """
    module = getattr(gp, name)
    q1, q2 = (1.0, 1.0) if group == "sph" else FLAT[name]
    p = with_q(name, q1, q2).params(0.0)
    for r in (1e-3, 0.7, 30.0, 1e3):
        xyz = jnp.asarray(DIRECTION) * r * float(p["r_s"])
        f = ft.partial(plain_sum, name, p)
        np.testing.assert_allclose(module.potential(p, xyz), f(xyz), rtol=1e-14)
        g, h = jax.grad(f)(xyz), jax.hessian(f)(xyz)
        assert worst(module.gradient(p, xyz), g) <= 1e-14, (r, "gradient")
        assert worst(module.hessian(p, xyz), h) <= 1e-14, (r, "hessian")


# Positions out to a few hundred kpc, inside and far outside r_s.
_SIGN_XYZ = u.Q(
    np.concat(
        [np.random.default_rng(0).normal(size=(200, 3)) * s for s in (1, 5, 20, 80)]
    ),
    "kpc",
)
# Ratios below and above 1: with one above 1 the Gaussians' cut-off follows
# the longest axis, which must be read from |q|.
_SIGN_RATIOS = [(0.8, 0.6), (0.8, 1.5), (1.5, 0.6), (1.5, 1.3)]
_SIGN_CASES = [
    (name, q1, q2, s1, s2)
    for name in CASES
    for q1, q2 in _SIGN_RATIOS
    for s1, s2 in [(-1, 1), (1, -1), (-1, -1)]
    if name != "axisymmetricgaussian" or s1 == 1  # it has no q1
]


@pytest.mark.parametrize(("name", "q1", "q2", "s1", "s2"), _SIGN_CASES)
def test_negative_axis_ratios_are_the_positive_ones(name, q1, q2, s1, s2):
    """A negative axis ratio gives the same model as its magnitude.

    The kernels see the ratios only as q^2 and |q|, which have the same bits for
    q and -q, so the potential, gradient, Hessian and density are equal exactly.
    """
    pos, neg = with_q(name, q1, q2), with_q(name, s1 * q1, s2 * q2)
    t = u.Q(0.0, "Gyr")
    for f in ("potential", "gradient", "hessian", "density"):
        np.testing.assert_array_equal(
            getattr(neg, f)(_SIGN_XYZ, t).value, getattr(pos, f)(_SIGN_XYZ, t).value
        )


@pytest.mark.parametrize("name", CASES)
def test_hessian_trace_is_4_pi_g_rho(name):
    """The trace of the Hessian is 4 pi G rho, here with a negative q2."""
    pot = with_q(name, 0.8, -1.5)
    t = u.Q(0.0, "Gyr")
    trace = jnp.trace(pot.hessian(_SIGN_XYZ, t), axis1=-2, axis2=-1)
    rho = 4 * jnp.pi * pot.constants["G"] * pot.density(_SIGN_XYZ, t)
    trace, rho = u.ustrip("1/Myr2", trace), u.ustrip("1/Myr2", rho)
    # The bound is 4x or more over the largest difference at these points.
    assert worst(trace, rho) <= 2e-14
