"""`galax.df.AxisymmetricTracer`, and the functions that take one."""

import functools as ft

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from plum import NotFoundLookupError

import coordinax as cx
import unxt as u

import galax.df as gdf
import galax.potential as gp

M, A = 1e11, 3.0
BS = (3.0, 0.3, 0.03)  # from thick to thin


def disc(b, m=M):
    return gp.MiyamotoNagaiPotential(m_tot=m, a=A, b=b, units="galactic")


DISC = disc(0.3)
HALO = gp.NFWPotential(m=1e12, r_s=20.0, units="galactic")
BULGE = gp.HernquistDensity(m_tot=5e10, r_s=3.0, units="galactic")
SPEED = HALO.units["speed"]
G = float(HALO.constants["G"].ustrip("kpc3 / (Msun Myr2)"))
DISC_PC, DISC_SI = (  # DISC in other unit systems
    gp.MiyamotoNagaiPotential(
        m_tot=u.Q(M, "Msun"), a=u.Q(A, "kpc"), b=u.Q(0.3, "kpc"), units=units
    )
    for units in (u.unitsystem("pc", "yr", "Msun", "rad"), "si")
)


def closed(b, R, z, beta_z, m=M):
    r"""Return the moments of a disc in its own potential, in closed form.

    $\rho$, $\rho \langle v_z^2 \rangle$ and
    $\rho (\langle v_\phi^2 \rangle - \langle v_R^2 \rangle) / R$, from De Deo,
    Ciotti & Pellegrini (2024), eq 27.
    """
    zeta, s, r = np.sqrt(1 + (z / b) ** 2), A / b, R / b
    x2, B = r * r + (s + zeta) ** 2, 1 / (1 - beta_z)
    rho = m / b**3 * (s * x2 + 3 * zeta * (s + zeta) ** 2)
    rho = rho / (4 * np.pi * zeta**3 * x2**2.5)
    rho_vz2 = G * m**2 / b**4 * (s + zeta) ** 2 / (8 * np.pi * zeta**2 * x2**3)
    commutator = G * m**2 / b**5 * s * r / (4 * np.pi * zeta**3 * x2**3)
    dphi_dR = G * m / b**2 * r / x2**1.5
    return rho, rho_vz2, B * commutator + (1 - B) * rho * dphi_dR


# ===================================================================
# The tracer


def test_tracer_fields() -> None:
    stars = gdf.AxisymmetricTracer(DISC, beta_z=0.2, kappa=-1.0)
    assert (stars.density, stars.beta_z, stars.kappa) == (DISC, 0.2, -1.0)
    own = gdf.AxisymmetricTracer()
    assert (own.density, own.beta_z, own.kappa) == (None, 0.0, 0.0)


def test_tracer_fields_can_be_traced() -> None:
    beta_z = jax.vmap(lambda b: gdf.AxisymmetricTracer(beta_z=b).beta_z)(jnp.ones(2))
    assert beta_z.shape == (2,)


def test_beta_z_range() -> None:
    with pytest.raises(ValueError, match="beta_z < 1"):
        gdf.AxisymmetricTracer(beta_z=1.0)


@pytest.mark.parametrize("name", ["beta_z", "kappa"])
def test_parameters_are_numbers(name) -> None:
    with pytest.raises(ValueError, match="needs numbers"):
        gdf.AxisymmetricTracer(**{name: jnp.array([0.0, 0.1, 0.2])})


def test_beta_z_in_place_of_the_density() -> None:
    with pytest.raises(TypeError, match="density"):
        gdf.AxisymmetricTracer(0.2)


# ===================================================================
# At a point

PHI = 0.7
R_, Z_ = (x.ravel() for x in np.meshgrid([0.01, 1, 8, 40], [0, 0.1, 1, -10]))
E_R = np.array([np.cos(PHI), np.sin(PHI), 0])
E_PHI = np.array([-np.sin(PHI), np.cos(PHI), 0])
E_Z = np.array([0.0, 0, 1])
Q = np.outer(R_, E_R) + np.outer(Z_, E_Z)


def cylindrical(tensor):
    """Return the components of a Cartesian tensor along R, phi and z."""
    e = np.stack([E_R, E_PHI, E_Z])
    return np.einsum("ia,...ab,jb->...ij", e, tensor, e)


def exact(b, R, z, beta_z):
    """Return <v_z^2> and D = <v_phi^2> - <v_R^2>."""
    rho, rho_vz2, rho_D_over_R = closed(b, R, z, beta_z)
    return rho_vz2 / rho, rho_D_over_R * R / rho


@pytest.mark.parametrize("beta_z", [-0.3, 0.0, 0.2])
@pytest.mark.parametrize("b", BS)
def test_tensor_of_a_miyamoto_nagai_disc(b, beta_z) -> None:
    stars = gdf.AxisymmetricTracer(beta_z=beta_z)
    got = cylindrical(gdf.velocity_dispersion_tensor(disc(b), stars, Q, 0.0))
    vz2, D = exact(b, R_, Z_, beta_z)
    vR2 = vz2 / (1 - beta_z)
    want = np.zeros((len(Q), 3, 3))
    want[:, 0, 0], want[:, 1, 1], want[:, 2, 2] = vR2, vR2 + D, vz2
    scale = np.maximum(vz2, vR2 + D)[:, None, None]
    np.testing.assert_allclose(got / scale, want / scale, atol=1e-5)


@pytest.mark.parametrize("kappa", [1.0, -0.5])
@pytest.mark.parametrize("b", BS)
def test_mean_velocity_of_a_miyamoto_nagai_disc(b, kappa) -> None:
    got = gdf.mean_velocity(disc(b), gdf.AxisymmetricTracer(kappa=kappa), Q, 0.0)
    _, D = exact(b, R_, Z_, 0.0)
    want = np.outer(kappa * np.sqrt(D), E_PHI)
    np.testing.assert_allclose(got, want, rtol=1e-5)


def test_rotation_moves_spread_into_the_mean() -> None:
    stars = [gdf.AxisymmetricTracer(beta_z=0.2, kappa=k) for k in (0.0, 0.8)]
    still, moving = (gdf.velocity_dispersion_tensor(DISC, s, Q, 0.0) for s in stars)
    v = gdf.mean_velocity(DISC, stars[1], Q, 0.0)
    assert jnp.any(v != 0)
    # Some components are 0, so compare against the size of the tensor
    scale = jnp.trace(still, axis1=-2, axis2=-1)[:, None, None]
    total = moving + v[:, :, None] * v[:, None, :]
    np.testing.assert_allclose(total / scale, still / scale, atol=1e-12)


def test_negative_moments() -> None:
    """What a point shows where the model is unphysical."""
    beta_z = 0.5
    R, z = (x.ravel() for x in np.meshgrid(np.geomspace(0.1, 100, 13), [0.1, 3, 30]))
    q = np.outer(R, E_R) + np.outer(z, E_Z)
    vz2, D = exact(3.0, R, z, beta_z)
    vphi2 = vz2 / (1 - beta_z) + D
    assert (D < 0).any()
    assert (D > 0).any()
    assert (vphi2 < 0).any()

    stars = gdf.AxisymmetricTracer(beta_z=beta_z, kappa=1.0)
    v = np.asarray(gdf.mean_velocity(disc(3.0), stars, q, 0.0))
    assert (v[D < 0] == 0).all()
    assert (v[D > 0] != 0).any(axis=-1).all()

    def negative(stars):
        tensor = gdf.velocity_dispersion_tensor(disc(3.0), stars, q, 0.0)
        return np.asarray(jnp.linalg.eigvalsh(tensor)[:, 0] < 0)

    np.testing.assert_array_equal(negative(stars), vphi2 < 0)
    stars = gdf.AxisymmetricTracer(beta_z=0.0, kappa=1.5)
    vz2, D = exact(3.0, R, z, 0.0)
    assert (vz2 + (1 - 1.5**2) * D < 0).any()
    np.testing.assert_array_equal(negative(stars), vz2 + (1 - 1.5**2) * D < 0)


def test_a_small_bulge_in_a_disc_needs_a_negative_beta_z() -> None:
    bulge = gp.HernquistPotential(m_tot=1e10, r_s=1.0, units="galactic")
    pot = gp.CompositePotential(disc=DISC, halo=HALO, bulge=bulge)
    q = np.outer(np.linspace(0.1, 15, 30), E_R)

    def smallest(beta_z):
        stars = gdf.AxisymmetricTracer(bulge, beta_z=beta_z)
        tensor = gdf.velocity_dispersion_tensor(pot, stars, q, 0.0)
        return jnp.linalg.eigvalsh(tensor).min()

    assert smallest(0.0) < 0
    assert smallest(-0.5) > 0


def test_z_axis() -> None:
    """The mean velocity is 0 on the axis, and nothing is NaN."""
    q = jnp.asarray([0.0, 0.0, 1.0])
    stars = gdf.AxisymmetricTracer(beta_z=0.2, kappa=0.8)
    assert (gdf.mean_velocity(DISC, stars, q, 0.0) == 0).all()

    def tensor(q):
        return gdf.velocity_dispersion_tensor(DISC, stars, q, 0.0)

    got = tensor(q)
    vz2, _ = exact(0.3, 0.0, 1.0, 0.2)
    want = vz2 * np.diag([1.25, 1.25, 1])
    np.testing.assert_allclose(got, want, rtol=1e-5)
    assert got[0, 0] == got[1, 1]
    # By symmetry only the derivative of the tensor along the axis is not 0
    jac = jax.jacfwd(tensor)(q)
    assert jnp.isfinite(jac).all()
    np.testing.assert_allclose(jac, jax.jacrev(tensor)(q), rtol=1e-10)
    np.testing.assert_allclose(jac[..., :2], 0, atol=1e-12 * abs(jac[2, 2, 2]))

    # The mean velocity turns with the angular speed found just beside the axis
    jac, beside = (
        jax.jacfwd(lambda q: gdf.mean_velocity(DISC, stars, q, 0.0))(p)
        for p in (q, q + jnp.asarray([1e-6, 0, 0]))
    )
    assert jac[1, 0] > 0
    np.testing.assert_allclose(jac, beside, atol=1e-5 * jac[1, 0])


@pytest.mark.parametrize("func", [gdf.mean_velocity, gdf.velocity_dispersion_tensor])
def test_centre(func) -> None:
    """At the centre the result is NaN, and its neighbours in a batch are not."""
    got = func(DISC, gdf.AxisymmetricTracer(), jnp.asarray([[0.0, 0, 0], [1, 2, 3]]), 0)
    assert jnp.isnan(got[0]).all()
    assert jnp.isfinite(got[1]).all()


def test_spherical_points() -> None:
    q = jnp.asarray([[0.1, 0.2, 0.0], [0, 0, 3.0], [5, -4, 3], [30, 0, 40]])
    got = gdf.velocity_dispersion_tensor(HALO, gdf.AxisymmetricTracer(BULGE), q, 0.0)
    r = jnp.linalg.vector_norm(q, axis=-1)
    sigma = gdf.radial_velocity_dispersion(HALO, gdf.SphericalTracer(BULGE), r, 0.0)
    want = sigma[:, None, None] ** 2 * jnp.eye(3)
    scale = sigma[:, None, None] ** 2
    np.testing.assert_allclose(got / scale, want / scale, atol=1e-10)


@pytest.mark.parametrize(
    ("func", "unit"),
    [(gdf.mean_velocity, SPEED), (gdf.velocity_dispersion_tensor, SPEED**2)],
    ids=["mean", "tensor"],
)
def test_inputs_at_a_point(func, unit) -> None:
    stars = gdf.AxisymmetricTracer(DISC, beta_z=0.1, kappa=0.7)
    pot = gp.CompositePotential(disc=DISC, halo=HALO)
    q, t = jnp.asarray([[1.0, 2, 0.5], [4, -5, 0.1]]), u.Q(0.0, "Gyr")
    want = func(pot, stars, q, 0.0)
    assert not u.quantity.is_any_quantity(want)

    q_ = u.Q(q, "kpc").uconvert("pc")
    vec = cx.CartesianPos3D.from_(q_)
    for x in (q_, vec, vec.vconvert(cx.SphericalPos)):
        got = func(pot, stars, x, t)
        assert got.unit == unit
        np.testing.assert_allclose(got.ustrip(unit), want, rtol=1e-11, atol=1e-13)

    # The tracer in another unit system
    for density in (DISC_PC, DISC_SI):
        other = gdf.AxisymmetricTracer(density, beta_z=0.1, kappa=0.7)
        got = func(pot, other, q, 0.0)
        np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-13)

    # A batch of times broadcasts against the points
    got = func(pot, stars, q, jnp.zeros((3, 1)))
    np.testing.assert_allclose(got, jnp.broadcast_to(want, (3, *want.shape)))
    assert func(pot, stars, q[0], 0.0).shape == want.shape[1:]

    with pytest.raises(ValueError, match="q must have shape"):
        func(pot, stars, jnp.ones(2), 0.0)


@pytest.mark.parametrize("m_tracer", [M, 1e-23])
def test_points_in_float32(m_tracer) -> None:
    q = jnp.asarray(Q)
    stars = gdf.AxisymmetricTracer(disc(0.3, m_tracer), beta_z=-0.2, kappa=0.7)
    pot = gp.CompositePotential(disc=DISC, halo=HALO)
    want = gdf.velocity_dispersion_tensor(pot, stars, q, 0.0)
    zero = jnp.float32(0)
    got = gdf.velocity_dispersion_tensor(pot, stars, q.astype(jnp.float32), zero)
    assert got.dtype == jnp.float32
    scale = jnp.trace(want, axis1=-2, axis2=-1)[:, None, None]
    np.testing.assert_allclose(got / scale, want / scale, atol=1e-5)


# ===================================================================
# On the sky

XY = np.array(
    [[0.1, 0.05], [2, 0], [0, 1], [5, 1], [8, 6], [30, 3], [0.01, 0]], dtype=float
)
# Just short of 90 degrees a line can cross the disc very far out
INC = np.deg2rad([5.0, 60, 85, 89.8, 89.999, 90])
_T, _W = np.polynomial.legendre.leggauss(400)
_T, _W = (_T + 1) / 2, _W / 2


def line_integral(b, x, y, i, beta_z, kappa, m=M):
    """Integrate the closed forms along one line of sight.

    Returns V_rms, sigma and V. The line is split at the plane z = 0, at the point
    nearest to the centre, at geometric steps, and wherever the rotation switches
    on or off.
    """
    c, s, B, d = np.cos(i), np.sin(i), 1 / (1 - beta_z), np.hypot(x, y)

    def moments(l):
        Y, z = -c * y + s * l, s * y + c * l
        R = np.hypot(x, Y)
        return R, Y, *closed(b, R, z, beta_z, m)

    end = 1e5 * (d + A)
    grid = d * np.sinh(np.linspace(-1, 1, 20001) * np.arcsinh(end / d))
    sign = np.sign(moments(grid)[4])
    j = np.nonzero(sign[1:] * sign[:-1] < 0)[0]
    lo, hi, sign = grid[j], grid[j + 1], sign[j]
    for _ in range(60):
        mid = (lo + hi) / 2
        left = np.sign(moments(mid)[4]) == sign
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    steps = d * np.geomspace(0.1, end / d, 24)
    plane = [-y * s / c] if abs(c) > 1e-9 and abs(y * s / c) < end else []
    edges = np.unique(np.concat([lo, plane, [0.0], steps, -steps]))

    # Nodes that gather at both ends of a piece, where a square root starts
    lo, width = edges[:-1, None], np.diff(edges)[:, None]
    l = lo + width * _T**2 * (3 - 2 * _T)
    w = width * 6 * _T * (1 - _T) * _W
    R, Y, rho, rho_vz2, rho_D_over_R = moments(l)
    v2 = rho_vz2 * c**2 + (B * rho_vz2 + x**2 * rho_D_over_R / R) * s**2
    v = kappa * x * s * np.sqrt(np.clip(rho * rho_D_over_R / R, 0, None))
    light = np.sum(w * rho)
    v2, v = np.sum(w * v2) / light, np.sum(w * v) / light
    return np.array([np.sqrt(v2), np.sqrt(v2 - v**2), v])


def on_the_sky(pot, density, xy, i, beta_z=0.0, kappa=0.0, t=0.0):
    """Return sigma and V."""
    stars = gdf.AxisymmetricTracer(density, beta_z=beta_z, kappa=kappa)
    return tuple(
        f(pot, stars, xy, t, inclination=i)
        for f in (gdf.projected_velocity_dispersion, gdf.projected_mean_velocity)
    )


@pytest.mark.parametrize("beta_z", [-0.3, 0.0, 0.2])
@pytest.mark.parametrize("b", BS)
def test_projected_miyamoto_nagai_disc(b, beta_z) -> None:
    want = np.array([[line_integral(b, *q, i, beta_z, 1.0) for q in XY] for i in INC])
    Vrms, sigma, V = np.moveaxis(want, -1, 0)
    i = INC[:, None]
    still, zero = on_the_sky(disc(b), None, XY, i, beta_z)
    assert (zero == 0).all()
    np.testing.assert_allclose(still, Vrms, rtol=1e-5)
    got_sigma, got_V = on_the_sky(disc(b), None, XY, i, beta_z, kappa=1.0)
    np.testing.assert_allclose(jnp.hypot(got_sigma, got_V), Vrms, rtol=1e-5)
    # With beta_z > 0 the rotation switches off somewhere on most lines
    atol = 1e-3 if beta_z > 0 else 1e-5
    np.testing.assert_allclose(got_sigma / Vrms, sigma / Vrms, atol=atol)
    np.testing.assert_allclose(got_V / Vrms, V / Vrms, atol=atol)


def test_projected_spherical_limit() -> None:
    i = np.deg2rad([0.0, 37, 90])[:, None]
    got, _ = on_the_sky(HALO, BULGE, XY, i)
    R = np.hypot(*XY.T)
    want = gdf.projected_velocity_dispersion(HALO, gdf.SphericalTracer(BULGE), R, 0.0)
    np.testing.assert_allclose(got, np.broadcast_to(want, got.shape), rtol=1e-10)


def test_gaussian_stars_in_a_gaussian_mass() -> None:
    """Cappellari (2008), eq 28, for one Gaussian of each."""
    sk, qk, sj, qj = 2.0, 0.3, 5.0, 0.6
    stars = gp.AxisymmetricGaussianPotential(m_tot=1.0, r_s=sk, q2=qk, units="galactic")
    mass = gp.AxisymmetricGaussianPotential(m_tot=M, r_s=sj, q2=qj, units="galactic")
    nu_0 = 1 / ((2 * np.pi) ** 1.5 * sk**3 * qk)
    rho_0 = M / ((2 * np.pi) ** 1.5 * sj**3 * qj)
    u_, w = np.polynomial.legendre.leggauss(200)
    u2, w = ((u_ + 1) / 2) ** 2, w / 2

    def eq28(x, y, i, beta_z):
        """Return <v_los^2>, with the surface density from eq 12."""
        b, c2, s2 = 1 / (1 - beta_z), np.cos(i) ** 2, np.sin(i) ** 2
        ej2, z2 = 1 - qj**2, sk**2 * qk**2
        C = 1 - qj**2 - z2 / sj**2
        D = 1 - b * qk**2 - ((1 - b) * C + ej2 * b) * u2
        a = (u2 / sj**2 + 1 / sk**2) / 2
        e = ((1 - qk**2) / z2 + ej2 * u2**2 / (sj**2 * (1 - ej2 * u2))) / 2
        f = nu_0 * qj * rho_0 * u2 * (z2 * (c2 + b * s2) + D * x**2 * s2)
        f = f / ((1 - C * u2) * np.sqrt((a + e * c2) * (1 - ej2 * u2)))
        f = f * np.exp(-a * (x**2 + (a + e) * y**2 / (a + e * c2)))
        q = np.sqrt(qk**2 * s2 + c2)
        light = np.exp(-(x**2 + (y / q) ** 2) / (2 * sk**2)) / (2 * np.pi * sk**2 * q)
        return 4 * np.pi**1.5 * G * np.sum(w * f) / light

    xy = np.array([[0.1, 0.05], [2, 0], [0, 0.5], [3, 1]])
    for beta_z in (0.0, 0.3):
        want = [[np.sqrt(eq28(*q, i, beta_z)) for q in xy] for i in INC]
        got, _ = on_the_sky(mass, stars, xy, INC[:, None], beta_z)
        np.testing.assert_allclose(got, want, rtol=1e-5)

    # The density is exactly 0 at the outer nodes here
    got = on_the_sky(mass, stars, np.array([30.0, 0.0]), 1.0, 0.3, 1.0)
    assert np.isfinite(got).all()


def test_symmetries_on_the_sky() -> None:
    pot, i = gp.CompositePotential(disc=DISC, halo=HALO), INC[:, None]

    def close(got, want):
        for a, b in zip(got, want, strict=True):
            np.testing.assert_allclose(a / Vrms, b / Vrms, atol=1e-10)

    sigma, V = on_the_sky(pot, DISC, XY, i, 0.1, 0.8)
    Vrms = jnp.hypot(sigma, V)
    assert (V[1:, 0] > 0).all()  # a positive kappa recedes at positive x
    close(on_the_sky(pot, DISC, XY * [-1, 1], i, 0.1, 0.8), (sigma, -V))
    close(on_the_sky(pot, DISC, XY, i, 0.1, -0.8), (sigma, -V))
    close(on_the_sky(pot, DISC, XY * [1, -1], i, 0.1, 0.8), (sigma, V))
    close(on_the_sky(pot, DISC, XY, np.pi - i, 0.1, 0.8), (sigma, V))
    assert (on_the_sky(pot, DISC, XY, 0.0, 0.1, 0.8)[1] == 0).all()


def test_axes_of_the_sky() -> None:
    """Nothing is NaN on an axis, seen exactly face-on or edge-on."""
    i = np.deg2rad([0.0, 90])[:, None]
    xy = np.array([[2.0, 0], [0, 2], [0, 0]])
    for got in on_the_sky(DISC, None, xy, i, 0.1, 1.0):
        assert np.isfinite(got[:, :2]).all()
        assert np.isnan(got[:, 2]).all()


@pytest.mark.parametrize(
    ("b", "beta_z", "i"), [(3.0, -0.3, 1.0), (0.3, 0.2, 1.0), (0.3, 0.2, np.pi / 2)]
)
def test_gradients_on_the_sky(b, beta_z, i) -> None:
    """In beta_z, the inclination, ln(mass) and kappa."""
    xy, kappa = XY[[0, 1, 3, 4]], 0.9

    def got(th):
        args = disc(b, M * jnp.exp(th[2])), disc(b), xy, th[1], th[0]
        still, _ = on_the_sky(*args)
        return jnp.stack([still, *on_the_sky(*args, kappa=th[3])])

    def reference(th):
        beta_z, i, ln_m, kappa = th
        rows = [line_integral(b, *q, i, beta_z, kappa, M * np.exp(ln_m)) for q in xy]
        return np.array(rows).T

    th, h = np.array([beta_z, i, 0.0, kappa]), 1e-4
    want = np.stack(
        [
            8 * (reference(th + e) - reference(th - e))
            - (reference(th + 2 * e) - reference(th - 2 * e))
            for e in h * np.eye(4)
        ],
        axis=-1,
    ) / (12 * h)
    scale = np.abs(want).max(axis=(1, 2), keepdims=True)
    th = jnp.asarray(th)
    fwd, rev = jax.jacfwd(got)(th), jax.jacrev(got)(th)
    np.testing.assert_allclose(fwd / scale, rev / scale, atol=1e-10)
    error = np.abs(fwd - want) / scale
    assert error[0].max() < 1e-6  # V_rms
    if beta_z <= 0:
        assert error.max() < 1e-6
    else:  # the others can be wrong, as the docstrings say
        assert error[2, :, 3].max() < 1e-3  # dV/dkappa


def test_position_gradients_on_the_sky() -> None:
    def got(xy):
        return jnp.stack(on_the_sky(DISC, None, xy, 1.0, kappa=0.9))

    xy, h = jnp.asarray(XY[1:5]), 1e-4
    for e in jnp.eye(2):
        _, grad = jax.jvp(got, (xy,), (jnp.broadcast_to(e, xy.shape),))
        want = (got(xy + h * e) - got(xy - h * e)) / (2 * h)
        np.testing.assert_allclose(grad, want, atol=1e-6 * abs(want).max())


def test_negative_projected_variance() -> None:
    sigma, V = on_the_sky(DISC, None, np.array([5.0, 1.0]), np.pi / 2, kappa=3.0)
    assert np.isnan(sigma)
    assert np.isfinite(V)


@pytest.mark.parametrize("m_tracer", [M, 1e-3])
@pytest.mark.parametrize("length", ["kpc", "pc"])
def test_float32_on_the_sky(length, m_tracer) -> None:
    """Far nodes don't overflow, and a light tracer doesn't underflow."""
    usys = u.unitsystem(length, "Myr", "Msun", "rad")
    k = 1.0 if length == "kpc" else 1e3
    mn, density = (
        gp.MiyamotoNagaiPotential(m_tot=m, a=A * k, b=0.3 * k, units=usys)
        for m in (M, m_tracer)
    )
    halo = gp.NFWPotential(m=1e12, r_s=20.0 * k, units=usys)
    pot = gp.CompositePotential(disc=mn, halo=halo)
    xy = np.geomspace(0.01, 10, 7)[:, None] * [0.8, 0.6] * k

    def run(dtype):
        args = (jnp.asarray(a, dtype) for a in (1.0, -0.2, 0.9, 0.0))
        return on_the_sky(pot, density, jnp.asarray(xy, dtype), *args)

    want, got = run(jnp.float64), run(jnp.float32)
    Vrms = jnp.hypot(*want)
    for a, b in zip(got, want, strict=True):
        assert a.dtype == jnp.float32
        np.testing.assert_allclose(a / Vrms, b / Vrms, atol=1e-5)


@pytest.mark.parametrize("jac", [jax.jacfwd, jax.jacrev])
@pytest.mark.parametrize("density", [DISC, BULGE], ids=["disc", "bulge"])
def test_float32_gradients_on_the_sky(density, jac) -> None:
    """Of V_rms, in the position, the inclination and beta_z."""
    pot = gp.CompositePotential(disc=DISC, halo=HALO)

    def V_rms(th):
        return on_the_sky(pot, density, th[:2], th[2], th[3], t=th[0] * 0)[0]

    for xy in ([5.0, 1.0], [0.1, 0.05]):
        th = np.array([*xy, 1.0, -0.1])
        got = jac(V_rms)(jnp.asarray(th, jnp.float32))
        want = jac(V_rms)(jnp.asarray(th))
        np.testing.assert_allclose(got, want, atol=1e-4 * abs(want).max())


class _Float64Density(gp.HernquistDensity):
    """A density of a user's own, float64 whatever the dtype of the position."""

    def _density(self, q, t, /):
        return jnp.asarray(super()._density(q, t), jnp.float64)


def test_float64_density_at_float32_positions() -> None:
    density = _Float64Density(m_tot=5e10, r_s=3.0, units="galactic")
    xy, zero = jnp.asarray(XY[3], jnp.float32), jnp.float32(0)
    got, _ = on_the_sky(HALO, density, xy, jnp.float32(1), t=zero)
    want, _ = on_the_sky(HALO, BULGE, XY[3], 1.0)
    np.testing.assert_allclose(got, want, rtol=1e-5)


@pytest.mark.parametrize(
    "func", [gdf.projected_velocity_dispersion, gdf.projected_mean_velocity]
)
def test_inputs_on_the_sky(func) -> None:
    stars = gdf.AxisymmetricTracer(DISC, beta_z=-0.1, kappa=0.7)
    pot = gp.CompositePotential(disc=DISC, halo=HALO)
    xy, i = jnp.asarray(XY[1:4]), jnp.deg2rad(60.0)
    want = func(pot, stars, xy, 0.0, inclination=i)
    assert want.shape == (3,)
    assert not u.quantity.is_any_quantity(want)
    assert func(pot, stars, xy[0], 0.0, inclination=i).shape == ()

    xy_, t_ = u.Q(xy, "kpc").uconvert("pc"), u.Q(0.0, "Gyr")
    got = func(pot, stars, xy_, t_, inclination=u.Q(60, "deg"))
    assert got.unit == SPEED
    np.testing.assert_allclose(got.ustrip(SPEED), want, rtol=1e-12, atol=1e-15)

    # The tracer in another unit system
    for density in (DISC_PC, DISC_SI):
        other = gdf.AxisymmetricTracer(density, beta_z=-0.1, kappa=0.7)
        got = func(pot, other, xy, 0.0, inclination=i)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)

    # An array is in the angle unit of the potential
    degrees = u.unitsystem("kpc", "Myr", "Msun", "deg")
    pot_deg = gp.MiyamotoNagaiPotential(m_tot=M, a=A, b=0.3, units=degrees)
    want = func(DISC, stars, xy, 0.0, inclination=i)
    for inc in (60.0, u.Q(60, "deg"), u.Q(i, "rad")):
        got = func(pot_deg, stars, xy, 0.0, inclination=inc)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)

    # A Quantity needs no angle unit in the potential
    no_angle = u.unitsystem("kpc", "Myr", "Msun")
    pot_no_angle = gp.MiyamotoNagaiPotential(m_tot=M, a=A, b=0.3, units=no_angle)
    got = func(pot_no_angle, stars, xy, 0.0, inclination=u.Q(60, "deg"))
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)

    # Batches of positions, times and inclinations broadcast with each other
    inc = jnp.asarray([0.3, 0.8, 1.3])
    got = func(pot, stars, xy[:, None], jnp.zeros(4), inclination=inc[:, None])
    assert got.shape == (3, 4)
    for n in range(3):
        one = func(pot, stars, xy[n], 0.0, inclination=inc[n])
        np.testing.assert_allclose(got[n], one, rtol=1e-12, atol=1e-15)

    with pytest.raises(ValueError, match="xy must have shape"):
        func(pot, stars, jnp.ones(3), 0.0, inclination=i)
    with pytest.raises(TypeError, match="inclination"):
        func(pot, stars, xy, 0.0)


# ===================================================================
# Dispatch and compilation


def test_spherical_tracer_takes_no_inclination() -> None:
    with pytest.raises(TypeError, match="inclination"):
        gdf.projected_velocity_dispersion(
            HALO, gdf.SphericalTracer(BULGE), 1.0, 0.0, inclination=1.0
        )
    with pytest.raises(NotFoundLookupError):
        gdf.projected_mean_velocity(
            HALO, gdf.SphericalTracer(BULGE), jnp.ones(2), 0.0, inclination=1.0
        )


@pytest.mark.parametrize("func", [gdf.mean_velocity, gdf.velocity_dispersion_tensor])
def test_point_functions_need_an_axisymmetric_tracer(func) -> None:
    with pytest.raises(NotFoundLookupError):
        func(HALO, gdf.SphericalTracer(BULGE), jnp.ones(3), 0.0)


@pytest.mark.parametrize(
    "func",
    [
        gdf.radial_velocity_dispersion,
        gdf.tangential_velocity_dispersion,
        gdf.aperture_velocity_dispersion,
    ],
    ids=lambda f: f.__name__,
)
def test_spherical_functions_need_a_spherical_tracer(func) -> None:
    with pytest.raises(NotFoundLookupError):
        func(HALO, gdf.AxisymmetricTracer(BULGE), 1.0, 0.0)


FUNCS = [
    (gdf.mean_velocity, jnp.ones(3), {}),
    (gdf.velocity_dispersion_tensor, jnp.ones(3), {}),
    (gdf.projected_mean_velocity, jnp.ones(2), {"inclination": 0.3}),
    (gdf.projected_velocity_dispersion, jnp.ones(2), {"inclination": 0.3}),
]
FUNC_IDS = [f.__name__ for f, *_ in FUNCS]


@pytest.mark.parametrize(("func", "q", "kw"), FUNCS, ids=FUNC_IDS)
def test_new_values_do_not_recompile(func, q, kw) -> None:
    def run(m: float, beta_z: float, kappa: float, k: float) -> int:
        stars = gdf.AxisymmetricTracer(beta_z=beta_z, kappa=kappa)
        args = (disc(0.3, m), stars, k * q, k)
        func(*args, **{name: k * x for name, x in kw.items()})
        return func.resolve_method(args)[0]._cache_size()

    assert run(1e11, 0.1, 0.5, 1.0) == run(2e11, 0.2, 1.0, 2.0) > 0


@pytest.mark.parametrize(("func", "q", "kw"), FUNCS, ids=FUNC_IDS)
def test_order(func, q, kw) -> None:
    """A low order is less accurate, and the default is 96."""
    f = ft.partial(func, DISC, gdf.AxisymmetricTracer(kappa=0.7), q, 0.0, **kw)
    want = f(order=96)
    assert (f() == want).all()
    assert 1e-6 < abs(f(order=8) - want).max() / abs(want).max() < 0.1


@pytest.mark.parametrize(("func", "q", "kw"), FUNCS, ids=FUNC_IDS)
def test_time_dependent_models(func, q, kw) -> None:
    """A batch of times matches models frozen at each time."""

    def models(m, a):
        halo = gp.NFWPotential(m=m, r_s=20.0, units="galactic")
        density = gp.MiyamotoNagaiPotential(m_tot=M, a=a, b=0.3, units="galactic")
        stars = gdf.AxisymmetricTracer(density, kappa=0.7)
        return gp.CompositePotential(disc=DISC, halo=halo), stars

    times = jnp.asarray([0.0, 1000.0, 3000.0])
    m, a = 1e12 + 1e9 * times, 3 + 1e-3 * times
    moving = models(
        gp.params.Linear(u.Q(1e9, "Msun/Myr"), point_value=u.Q(1e12, "Msun")),
        gp.params.Linear(u.Q(1e-3, "kpc/Myr"), point_value=u.Q(3.0, "kpc")),
    )
    got = func(*moving, q, times, **kw)
    want = jnp.stack([func(*models(*p), q, 0.0, **kw) for p in zip(m, a, strict=True)])
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)
    assert (want[0] != want[1]).any()


# ===================================================================
# What the how-to says about densities


def test_a_density_with_a_jump_is_wrong() -> None:
    """Compare with the pressure form, which includes what the edge adds."""
    stars = gp.HardCutoffNFWDensity(m=5e10, r_s=3.0, r_t=10.0, units="galactic")
    pot = gp.CompositePotential(disc=disc(0.3, 5e10), halo=HALO)
    x, w = np.polynomial.legendre.leggauss(100)

    def pressure(R):
        edge = jnp.sqrt(10.0**2 - R**2)
        z = edge * (x + 1) / 2
        q = jnp.stack([R + 0 * z, 0 * z, z], -1)
        integrand = gp.density(stars, q, 0.0) * gp.gradient(pot, q, 0.0)[:, 2]
        return edge / 2 * jnp.sum(w * integrand)

    R, q = 8.0, jnp.asarray([8.0, 0.0, 0.0])
    P, dP_dR = jax.value_and_grad(pressure)(R)
    nu, force = gp.density(stars, q, 0.0), gp.gradient(pot, q, 0.0)[0]
    want = (P + R * dP_dR) / nu + R * force
    got = gdf.velocity_dispersion_tensor(pot, gdf.AxisymmetricTracer(stars), q, 0.0)
    np.testing.assert_allclose(got[2, 2], P / nu, rtol=0.05)
    assert 0 < 2 * want < got[1, 1]


def test_the_stars_of_a_kuzmin_disc_are_left_out() -> None:
    thin = gp.KuzminPotential(m_tot=M, r_s=A, units="galactic")
    both = gdf.AxisymmetricTracer(gp.CompositePotential(disc=thin, bulge=BULGE))
    args = (jnp.asarray([2.0, 0.5]), 0.0)
    got = gdf.projected_velocity_dispersion(HALO, both, *args, inclination=1.0)
    bulge = gdf.AxisymmetricTracer(BULGE)
    want = gdf.projected_velocity_dispersion(HALO, bulge, *args, inclination=1.0)
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_stars_with_no_density_give_nan() -> None:
    stars = gdf.AxisymmetricTracer(gp.KeplerPotential(m_tot=M, units="galactic"))
    q = jnp.asarray([2.0, 0.0, 0.5])
    assert jnp.isnan(gdf.mean_velocity(HALO, stars, q, 0.0)).all()
    got = gdf.projected_velocity_dispersion(HALO, stars, q[:2], 0.0, inclination=1.0)
    assert jnp.isnan(got)


class Sech2Disc(gp.AbstractDensity):
    sech2: Callable = eqx.field(static=True)
    units: u.AbstractUnitSystem = eqx.field(converter=u.unitsystem, static=True)

    def _density(self, xyz, t, /):
        R = jnp.hypot(xyz[..., 0], xyz[..., 1])
        return jnp.exp(-R / 3) * self.sech2(xyz[..., 2] / 0.3)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_a_sech2_disc_needs_sigmoids(dtype) -> None:
    def v_rms(sech2):
        stars = gdf.AxisymmetricTracer(Sech2Disc(sech2, "galactic"))
        args = (jnp.asarray([8.0, 1.0], dtype), dtype(0))
        return gdf.projected_velocity_dispersion(
            HALO, stars, *args, inclination=dtype(1)
        )

    good = v_rms(lambda z: 4 * jax.nn.sigmoid(2 * z) * jax.nn.sigmoid(-2 * z))
    assert jnp.isfinite(good)
    assert jnp.isnan(v_rms(lambda z: 1 / jnp.cosh(z) ** 2))
