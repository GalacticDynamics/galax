"""`galax.df.AxisymmetricTracer`, and the functions that take one."""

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
_KEPLER = gp.KeplerPotential(m_tot=1.0, units="galactic")
G = float(gp.gradient(_KEPLER, jnp.asarray([1.0, 0, 0]), 0.0)[0])


def disc(b, m=M):
    return gp.MiyamotoNagaiPotential(m_tot=m, a=A, b=b, units="galactic")


DISC = disc(0.3)
HALO = gp.NFWPotential(m=1e12, r_s=20.0, units="galactic")
BULGE = gp.HernquistDensity(m_tot=5e10, r_s=3.0, units="galactic")
SPEED = HALO.units["speed"]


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


@pytest.mark.parametrize("beta_z", [1.0, 1.5])
def test_beta_z_range(beta_z) -> None:
    with pytest.raises(ValueError, match="beta_z < 1"):
        gdf.AxisymmetricTracer(beta_z=beta_z)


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
    # E_z v_z is 0, so compare against the size of the tensor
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
    # By symmetry only the derivative along the axis is not 0
    jac = jax.jacfwd(tensor)(q)
    assert jnp.isfinite(jac).all()
    np.testing.assert_allclose(jac, jax.jacrev(tensor)(q), rtol=1e-10)
    np.testing.assert_allclose(jac[..., :2], 0, atol=1e-12 * abs(jac[2, 2, 2]))
    assert jnp.isfinite(
        jax.jacfwd(lambda q: gdf.mean_velocity(DISC, stars, q, 0.0))(q)
    ).all()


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
    usys = u.unitsystem("pc", "yr", "Msun", "rad")
    other = gp.MiyamotoNagaiPotential(
        m_tot=u.Q(M, "Msun"), a=u.Q(A, "kpc"), b=u.Q(0.3, "kpc"), units=usys
    )
    got = func(pot, gdf.AxisymmetricTracer(other, beta_z=0.1, kappa=0.7), q, 0.0)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-13)

    # A batch of times broadcasts against the points
    got = func(pot, stars, q, jnp.zeros((3, 1)))
    np.testing.assert_allclose(got, jnp.broadcast_to(want, (3, *want.shape)))
    assert func(pot, stars, q[0], 0.0).shape == want.shape[1:]

    with pytest.raises(ValueError, match="q must have shape"):
        func(pot, stars, jnp.ones(2), 0.0)


def test_points_in_float32() -> None:
    q = jnp.asarray(Q)
    stars = gdf.AxisymmetricTracer(DISC, beta_z=-0.2, kappa=0.7)
    pot = gp.CompositePotential(disc=DISC, halo=HALO)
    want = gdf.velocity_dispersion_tensor(pot, stars, q, 0.0)
    zero = jnp.float32(0)
    got = gdf.velocity_dispersion_tensor(pot, stars, q.astype(jnp.float32), zero)
    assert got.dtype == jnp.float32
    scale = jnp.trace(want, axis1=-2, axis2=-1)[:, None, None]
    np.testing.assert_allclose(got / scale, want / scale, atol=1e-5)


# ===================================================================
# Dispatch and compilation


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


@pytest.mark.parametrize("func", [gdf.mean_velocity, gdf.velocity_dispersion_tensor])
def test_new_values_do_not_recompile(func) -> None:
    def run(m: float, beta_z: float, kappa: float, t: float) -> int:
        stars = gdf.AxisymmetricTracer(beta_z=beta_z, kappa=kappa)
        args = (disc(0.3, m), stars, jnp.ones(3), t)
        func(*args)
        return func.resolve_method(args)[0]._cache_size()

    assert run(1e11, 0.1, 0.5, 0.0) == run(2e11, 0.2, 1.0, 1.0) > 0
