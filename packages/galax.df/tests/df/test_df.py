"""The functions of `galax.df` that use a distribution function.

The moments are compared with the density that went into the inversion, with the
Jeans equation, and with a direct integral of `distribution_function` over
velocity.
"""

import functools as ft

import jax
import numpy as np
import pytest

import coordinax as cx
import quaxed.numpy as jnp
import unxt as u

import galax.coordinates as gc
import galax.df as gdf
import galax.potential as gp

an = gdf.anisotropy

HALO = gp.NFWPotential(m=1e12, r_s=20.0, units="galactic")
STARS = gp.HernquistDensity(m_tot=5e10, r_s=3.0, units="galactic")
CUSP = gp.JaffeDensity(m_tot=5e10, r_s=3.0, units="galactic")
BETAS = {
    "isotropic": 0.0,
    "-0.5": -0.5,
    "0.3": 0.3,
    "OsipkovMerritt": an.OsipkovMerritt(5.0),
    "Cuddeford": an.Cuddeford(-0.3, 5.0),
    "0.7": 0.7,
}


def density(beta: str) -> gp.AbstractDensity:
    """Return a density that can have `beta`: 0.7 needs a cusp above 1.4."""
    return CUSP if beta == "0.7" else STARS


# At the first radius, round-off in Psi is magnified up to 2000 times in sigma_r,
# hence rtol=1e-10 where two calls must agree.
R = jnp.asarray([0.01, 0.1, 1.0, 5.0, 30.0])


def tracer(beta: str) -> gdf.SphericalTracer:
    return gdf.SphericalTracer(density(beta), beta=BETAS[beta])


@ft.cache
def model(beta: str) -> gdf.SphericalDF:
    problem = gdf.CuddefordProblem(HALO, tracer(beta), 0.0)
    df = gdf.solve(problem, gdf.Eddington(r_min=3e-3, r_max=1e4))
    assert df.is_physical
    return df


def on_axis(r: object) -> jax.Array:
    r = jnp.asarray(r)
    return jnp.stack([jnp.zeros_like(r), r, jnp.zeros_like(r)], axis=-1)


betas = pytest.mark.parametrize("beta", list(BETAS))


@betas
def test_density_is_the_tracer(beta) -> None:
    got = gdf.density(HALO, model(beta), on_axis(R), 0.0)
    np.testing.assert_allclose(
        got, gp.density(density(beta), on_axis(R), 0.0), rtol=5e-5
    )


@betas
@pytest.mark.parametrize(
    "func",
    [gdf.radial_velocity_dispersion, gdf.tangential_velocity_dispersion],
    ids=["radial", "tangential"],
)
def test_dispersions_are_the_jeans_ones(func, beta) -> None:
    got, want = func(HALO, model(beta), R, 0.0), func(HALO, tracer(beta), R, 0.0)
    np.testing.assert_allclose(got, want, rtol=5e-5)


@betas
def test_moments_by_direct_integration(beta) -> None:
    r"""$\nu$, $\sigma_r$ and $\sigma_\theta$ from f(q, p) on a grid of velocities.

    $\theta = \pi y^4 / 2$ removes the singularity of $L^{-2\beta_0}$ at
    $\theta = 0$.
    """
    df, r = model(beta), 2.0
    x, w = np.polynomial.legendre.leggauss(100)
    x, w = (x + 1) / 2, w / 2
    v_max = np.sqrt(2 * np.interp(np.log(r), np.log(df.r), df.psi))
    v, dv = v_max * x[:, None], v_max * w[:, None]
    theta, dtheta = np.pi / 2 * x[None] ** 4, 2 * np.pi * x[None] ** 3 * w[None]
    sin, cos = np.sin(theta), np.cos(theta)
    p = np.stack([v * sin, v * cos, 0 * v * sin], axis=-1)
    f = np.asarray(gdf.distribution_function(HALO, df, on_axis(r), p, 0.0))
    dn = f * 4 * np.pi * v**2 * sin * dv * dtheta
    nu = dn.sum()
    got = [
        nu,
        np.sqrt(np.sum(dn * (v * cos) ** 2) / nu),
        np.sqrt(np.sum(dn * (v * sin) ** 2) / 2 / nu),
    ]
    want = [
        gdf.density(HALO, df, on_axis(r), 0.0),
        gdf.radial_velocity_dispersion(HALO, df, r, 0.0),
        gdf.tangential_velocity_dispersion(HALO, df, r, 0.0),
    ]
    np.testing.assert_allclose(got, want, rtol=1e-3)


def test_between_and_beyond_the_nodes() -> None:
    r"""The Hernquist table against the closed form between its nodes.

    Far out $f \propto Q^{5/2}$, which the extrapolation continues.
    """
    pot = gp.HernquistPotential(m_tot=1e12, r_s=10.0, units="galactic")
    problem = gdf.CuddefordProblem(pot, gdf.SphericalTracer(), 0.0)
    df = gdf.solve(problem, gdf.Eddington(r_min=1e-2, r_max=1e4))
    fine = gdf.solve(problem, gdf.Eddington(r_min=1.3e-2, r_max=1e7, n_grid=1000))
    # f_Q(Q) = f(r, v = 0)
    got = gdf.distribution_function(pot, df, on_axis(fine.r), jnp.zeros(3), 0.0)
    inside = np.asarray(fine.r) < 1e4
    np.testing.assert_allclose(got[inside], fine.f[inside], rtol=1e-6)
    np.testing.assert_allclose(got[~inside], fine.f[~inside], rtol=1e-2)


def test_inside_the_first_node() -> None:
    """$f_Q$ continues as a power law in $Q$, with the slope of the first node."""
    problem = gdf.CuddefordProblem(HALO, gdf.SphericalTracer(STARS), 0.0)
    df = gdf.solve(problem, gdf.Eddington(r_min=5.0, r_max=1e4))
    r = 3.0
    got = gdf.distribution_function(HALO, df, on_axis(r), jnp.zeros(3), 0.0)
    # Psi at r, from a table that starts there
    psi = gdf.solve(problem, gdf.Eddington(r_min=r, r_max=1e4)).psi[0]
    want = df.f[0] * (psi / df.psi[0]) ** df.dlnf_dlnpsi[0]
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_time_dependence() -> None:
    """Every function uses its time: the mass is right only at 2 Gyr."""
    m = gp.params.Linear(slope=u.Q(1e11, "Msun/Gyr"), point_value=u.Q(8e11, "Msun"))
    pot = gp.NFWPotential(m=m, r_s=20.0, units="galactic")
    df, t = model("OsipkovMerritt"), u.Q(2.0, "Gyr").ustrip("Myr")
    q, p = on_axis(5.0), jnp.asarray([0.1, 0.1, 0.0])
    for func, args in (
        (gdf.distribution_function, (q, p)),
        (gdf.density, (q,)),
        (gdf.radial_velocity_dispersion, (5.0,)),
        (gdf.tangential_velocity_dispersion, (5.0,)),
    ):
        want = func(HALO, df, *args, 0.0)
        np.testing.assert_allclose(func(pot, df, *args, t), want, rtol=1e-12)
        assert abs(func(pot, df, *args, 0.0) / want - 1) > 1e-3
    w = gc.PhaseSpaceCoordinate(q=u.Q(q, "kpc"), p=u.Q(p, "kpc/Myr"), t=u.Q(2.0, "Gyr"))
    f = ft.partial(gdf.distribution_function, pot, df)
    unit = pot.units["mass density"] / pot.units["speed"] ** 3
    np.testing.assert_allclose(f(w).ustrip(unit), f(q, p, t), rtol=1e-12)
    want = f(q, p, t, order=4)
    np.testing.assert_allclose(f(w, order=4).ustrip(unit), want, rtol=1e-12)
    gdf.check_potential(pot, df, t)
    with pytest.raises(ValueError, match="another potential"):
        gdf.check_potential(pot, df, 0.0)


def test_order() -> None:
    """A very low order changes every result."""
    df = model("OsipkovMerritt")
    q, p = on_axis(5.0), jnp.asarray([0.1, 0.1, 0.0])
    for func, args in (
        (gdf.distribution_function, (q, p)),
        (gdf.density, (q,)),
        (gdf.radial_velocity_dispersion, (5.0,)),
        (gdf.tangential_velocity_dispersion, (5.0,)),
    ):
        f = ft.partial(func, HALO, df, *args, 0.0)
        assert abs(f(order=4) / f() - 1) > 1e-6

    # The default is enough from 1e-3 scale radii of the halo
    f = ft.partial(gdf.distribution_function, HALO, model("isotropic"))
    x = on_axis(0.02), jnp.zeros(3), 0.0
    np.testing.assert_allclose(f(*x), f(*x, order=400), rtol=5e-5)


@pytest.mark.parametrize("beta", ["isotropic", "OsipkovMerritt"])
def test_gradient_on_a_radial_orbit(beta) -> None:
    """F is smooth at L = 0, where the norm of q x p isn't."""
    f = ft.partial(gdf.distribution_function, HALO, model(beta))
    q = jnp.asarray([8.0, 0.0, 0.0])
    grad = jax.grad(f, argnums=1)
    got = grad(q, jnp.asarray([0.2, 0.0, 0.0]), 0.0)
    want = grad(q, jnp.asarray([0.2, 1e-9, 0.0]), 0.0)
    np.testing.assert_allclose(got[0], want[0], rtol=1e-10)
    np.testing.assert_array_equal(got[1:], 0)


def test_unbound_stars_and_the_center() -> None:
    df = model("isotropic")
    v = jnp.asarray([0.1, 5.0])  # below and above the escape speed at 5 kpc
    f = gdf.distribution_function(HALO, df, on_axis(5.0), on_axis(v), 0.0)
    assert f[0] > 0
    assert f[1] == 0

    def total(r_s: jax.Array) -> jax.Array:
        pot = gp.HernquistPotential(m_tot=1e12, r_s=r_s, units="galactic")
        method = gdf.Eddington(r_min=1e-2, r_max=1e4, n_grid=65)
        problem = gdf.CuddefordProblem(pot, gdf.SphericalTracer(), 0.0)
        df = gdf.solve(problem, method)
        q, p = on_axis(8.0), on_axis(jnp.asarray([0.2, 0.9]))
        return gdf.distribution_function(pot, df, q, p, 0.0).sum()

    # An unbound star doesn't spoil the gradient of a sum
    fd = (total(10.0 + 1e-4) - total(10.0 - 1e-4)) / 2e-4
    np.testing.assert_allclose(jax.grad(total)(10.0), fd, rtol=1e-6)

    zero = jnp.zeros(3)
    assert jnp.isnan(gdf.distribution_function(HALO, df, zero, zero, 0.0))
    assert jnp.isnan(gdf.density(HALO, df, zero, 0.0))
    assert jnp.isnan(gdf.radial_velocity_dispersion(HALO, df, 0.0, 0.0))


def test_input_forms_agree() -> None:
    """Arrays, Quantities, coordinax vectors and phase-space coordinates."""
    df = model("Cuddeford")
    q, p = jnp.asarray([[1.0, 2, 3], [4, 5, 6]]), jnp.asarray([0.05, 0.1, -0.1])
    t = jnp.zeros((3, 1))
    f = ft.partial(gdf.distribution_function, HALO, df)
    want = f(q, p, 0.0)
    assert not u.quantity.is_any_quantity(want)
    np.testing.assert_allclose(f(q, p, t), jnp.broadcast_to(want, (3, 2)), rtol=1e-12)

    q_, p_ = u.Q(q, "kpc").uconvert("pc"), u.Q(p, "kpc/Myr").uconvert("km/s")
    unit = HALO.units["mass density"] / HALO.units["speed"] ** 3
    t_ = u.Q(0.0, "Gyr")
    np.testing.assert_allclose(f(q_, p_, t_).ustrip(unit), want, rtol=1e-12)
    w = gc.PhaseSpaceCoordinate(q=q_, p=jnp.broadcast_to(p_, (2, 3)), t=t_)
    np.testing.assert_allclose(f(w).ustrip(unit), want, rtol=1e-12)

    # Vectors in non-Cartesian components
    x, v = w.q, w.p
    sph = x.vconvert(cx.SphericalPos), v.vconvert(cx.SphericalVel, x)
    np.testing.assert_allclose(f(*sph, t_).ustrip(unit), want, rtol=1e-12)
    # A coordinate in another frame, with its origin 1 kpc away
    shift = cx.ops.GalileanSpatialTranslation.from_([1, 0, 0], "kpc")
    frame = cx.frames.TransformedReferenceFrame(gc.frames.SimulationFrame(), shift)
    np.testing.assert_allclose(f(w.to_frame(frame)).ustrip(unit), want, rtol=1e-12)

    want = gdf.density(HALO, df, q, 0.0)
    for x in (q_, sph[0]):
        nu = gdf.density(HALO, df, x, t_)
        np.testing.assert_allclose(nu.ustrip("Msun / kpc3"), want, rtol=1e-12)

    for func in (gdf.radial_velocity_dispersion, gdf.tangential_velocity_dispersion):
        want = func(HALO, df, R, 0.0)
        got = func(HALO, df, u.Q(R * 1e3, "pc"), t_)
        np.testing.assert_allclose(got.ustrip(HALO.units["speed"]), want, rtol=1e-10)

    # A batch of times broadcasts against the points
    for func, x in (
        (gdf.density, q),
        (gdf.radial_velocity_dispersion, R[:2]),
        (gdf.tangential_velocity_dispersion, R[:2]),
    ):
        want = jnp.broadcast_to(func(HALO, df, x, 0.0), (3, 2))
        np.testing.assert_allclose(func(HALO, df, x, t), want, rtol=1e-10)


def test_jit_vmap_and_grad() -> None:
    df = model("OsipkovMerritt")
    f = ft.partial(gdf.radial_velocity_dispersion, HALO, df)
    want = f(R, 0.0)
    np.testing.assert_allclose(jax.jit(f)(R, 0.0), want, rtol=1e-10)
    np.testing.assert_allclose(jax.vmap(f, (0, None))(R, 0.0), want, rtol=1e-10)
    fd = (f(2.0 + 1e-4, 0.0) - f(2.0 - 1e-4, 0.0)) / 2e-4
    np.testing.assert_allclose(jax.grad(f)(2.0, 0.0), fd, rtol=1e-6)


def test_functions_are_separate_from_the_potential_ones() -> None:
    """Plum's shared dispatcher would merge `density` into `gp.density`."""
    assert gdf.density is not gp.density


def test_unit_systems_must_match() -> None:
    si = gp.NFWPotential(m=1e42, r_s=1e20, units="si")
    df = model("isotropic")
    for func, args in (
        (gdf.distribution_function, (jnp.ones(3), jnp.ones(3), 0.0)),
        (gdf.density, (jnp.ones(3), 0.0)),
        (gdf.radial_velocity_dispersion, (1.0, 0.0)),
        (gdf.tangential_velocity_dispersion, (1.0, 0.0)),
    ):
        with pytest.raises(ValueError, match="units"):
            func(si, df, *args)


def test_density_needs_positions() -> None:
    """An array of radii is not a position."""
    with pytest.raises(ValueError, match="shape"):
        gdf.density(HALO, model("isotropic"), u.Q(R, "kpc"), 0.0)
