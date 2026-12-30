r"""`galax.df.radial_velocity_dispersion` of a tracer against closed forms.

The references are evaluated with mpmath at 50 digits. In units of $G M / a$,
with $x = r/a$:

- isotropic Hernquist (Hernquist 1990, Eq. 10),
  $\sigma_r^2 = x(1+x)^3 \ln\frac{1+x}{x}
  - \frac{x}{12(1+x)}(25 + 52x + 42x^2 + 12x^3)$;
- Plummer with constant $\beta$: substituting $y = x'^2$, then
  $z = y / (1+y)$, in the Jeans integral gives
  $\sigma_r^2 = \frac{(1+x^2)^{5/2}}{2 x^{2\beta}}
  B_{z_0}^{1}(1+\beta, 3-\beta)$, an incomplete beta function from
  $z_0 = x^2/(1+x^2)$ to 1;
- Plummer with an anisotropy model: the Jeans integral
  $\sigma_r^2 = (1+x^2)^{5/2} \int_x^\infty \frac{g(x')}{g(x)}
  \frac{x'}{(1+x'^2)^4} \, dx'$ by mpmath quadrature, with $\ln g$ written
  out in mpmath.
"""

import functools as ft

import jax
import mpmath as mp
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.df as gdf
import galax.potential as gp

RTOL = 1e-10
"""Bound on the relative error of the default order over ``X``."""

X = np.logspace(-3, 3, 25)
M, A = 1e11, 3.0  # [Msun], [kpc]
T = u.Q(0.0, "Gyr")


@mp.workdps(50)
def hernquist_ref(x: float) -> float:
    x = mp.mpf(x)
    s2 = x * (1 + x) ** 3 * mp.log((1 + x) / x) - x / (12 * (1 + x)) * (
        25 + 52 * x + 42 * x**2 + 12 * x**3
    )
    return float(mp.sqrt(s2))


@mp.workdps(50)
def plummer_ref(x: float, beta: float) -> float:
    x, beta = mp.mpf(x), mp.mpf(beta)
    z0 = x**2 / (1 + x**2)
    integral = mp.betainc(1 + beta, 3 - beta, z0, 1)
    return float(mp.sqrt((1 + x**2) ** mp.mpf(2.5) / (2 * x ** (2 * beta)) * integral))


@mp.workdps(50)
def plummer_model_ref(x: float, lng) -> float:
    """Return the Plummer Jeans integral for ``lng``, ln g of x' in units of a."""
    x = mp.mpf(x)

    def f(y: mp.mpf) -> mp.mpf:
        return mp.exp(lng(y) - lng(x)) * y / (1 + y**2) ** 4

    return float(mp.sqrt((1 + x**2) ** mp.mpf(2.5) * mp.quad(f, [x, x + 1, mp.inf])))


an = gdf.anisotropy
ANISOTROPIC = {
    "OsipkovMerritt": (an.OsipkovMerritt(A), lambda y: mp.log(y**2 + 1)),
    "Cuddeford": (
        an.Cuddeford(beta_0=-0.5, r_a=2 * A),
        lambda y: -mp.log(y) + mp.mpf(1.5) * mp.log(y**2 + 4),
    ),
    "BaesVanHese": (
        an.BaesVanHese(beta_0=-0.3, beta_inf=0.5, r_a=A, delta=0.75),
        lambda y: mp.mpf(-0.6) * mp.log(y)
        + mp.mpf(0.8) / mp.mpf(0.75) * mp.log(1 + y ** mp.mpf(1.5)),
    ),
}


def unit_speed(pot: gp.AbstractPotential) -> float:
    r"""$\sqrt{G M / a}$ in the velocity unit of ``pot``."""
    gm_a = pot.constants["G"] * u.Q(M, "Msun") / u.Q(A, "kpc")
    return float(u.ustrip(pot.units["velocity"], jnp.sqrt(gm_a)))


def test_hernquist_isotropic() -> None:
    pot = gp.HernquistPotential(m_tot=M, r_s=A, units="galactic")
    got = gdf.radial_velocity_dispersion(
        pot, gdf.SphericalTracer(), jnp.asarray(X * A), 0.0
    )
    want = unit_speed(pot) * np.array([hernquist_ref(x) for x in X])
    np.testing.assert_allclose(got, want, rtol=RTOL)


@pytest.mark.parametrize("beta", [-0.5, 0.0, 0.5, 0.9, 1.0])
def test_plummer_anisotropic(beta: float) -> None:
    pot = gp.PlummerPotential(m_tot=M, r_s=A, units="galactic")
    got = gdf.radial_velocity_dispersion(
        pot, gdf.SphericalTracer(beta=beta), jnp.asarray(X * A), 0.0
    )
    want = unit_speed(pot) * np.array([plummer_ref(x, beta) for x in X])
    np.testing.assert_allclose(got, want, rtol=RTOL)


@pytest.mark.parametrize("name", ANISOTROPIC)
def test_plummer_anisotropy_models(name: str) -> None:
    model, lng = ANISOTROPIC[name]
    pot = gp.PlummerPotential(m_tot=M, r_s=A, units="galactic")
    got = gdf.radial_velocity_dispersion(
        pot, gdf.SphericalTracer(beta=model), jnp.asarray(X * A), 0.0
    )
    want = unit_speed(pot) * np.array([plummer_model_ref(x, lng) for x in X])
    np.testing.assert_allclose(got, want, rtol=RTOL)


def test_model_radii_in_any_unit() -> None:
    """An anisotropy radius and beta given as Quantities."""
    pot = gp.PlummerPotential(m_tot=M, r_s=A, units="galactic")
    f = ft.partial(gdf.radial_velocity_dispersion, pot)
    r = jnp.asarray(X * A)
    np.testing.assert_allclose(
        f(gdf.SphericalTracer(beta=an.OsipkovMerritt(u.Q(A * 1000, "pc"))), r, 0.0),
        f(gdf.SphericalTracer(beta=an.OsipkovMerritt(A)), r, 0.0),
        rtol=1e-14,
    )
    got = f(gdf.SphericalTracer(beta=u.Q(0.3, "")), u.Q(X * A, "kpc"), T)
    np.testing.assert_allclose(
        u.ustrip(pot.units["velocity"], got),
        f(gdf.SphericalTracer(beta=0.3), r, 0.0),
        rtol=1e-14,
    )


def test_potential_in_other_length_unit() -> None:
    """Model radii in kpc on a potential in pc, in float64 and float32."""
    usys = u.unitsystem("pc", "Myr", "Msun", "rad")
    pot_pc = gp.PlummerPotential(m_tot=u.Q(M, "Msun"), r_s=u.Q(A, "kpc"), units=usys)
    pot = gp.PlummerPotential(m_tot=M, r_s=A, units="galactic")
    om = an.OsipkovMerritt(u.Q(A, "kpc"))
    r = u.Q(X * A, "kpc")
    f, stars = gdf.radial_velocity_dispersion, gdf.SphericalTracer(beta=om)
    want = u.ustrip("km/s", f(pot, stars, r, T))
    np.testing.assert_allclose(
        u.ustrip("km/s", f(pot_pc, stars, r, T)), want, rtol=1e-12
    )
    # a tracer density in pc, on the galactic potential
    tracer_pc = gp.PlummerPotential(m_tot=u.Q(M, "Msun"), r_s=u.Q(A, "kpc"), units=usys)
    np.testing.assert_allclose(
        u.ustrip("km/s", f(pot, gdf.SphericalTracer(tracer_pc, beta=om), r, T)),
        want,
        rtol=1e-12,
    )
    r32 = u.Q(jnp.asarray(X * A * 1000, dtype=jnp.float32), "pc")
    got32 = f(pot_pc, stars, r32, u.Q(jnp.float32(0), "Myr"))
    np.testing.assert_allclose(u.ustrip("km/s", got32), want, rtol=2e-6)


def test_order() -> None:
    """Far inside the scale radius the default order misses RTOL; 256 meets it."""
    pot = gp.PlummerPotential(m_tot=M, r_s=A, units="galactic")
    x = 1e-5
    want = unit_speed(pot) * plummer_ref(x, 0.0)
    f = ft.partial(gdf.radial_velocity_dispersion, pot, gdf.SphericalTracer())
    assert abs(f(jnp.asarray(x * A), 0.0) / want - 1) > RTOL
    np.testing.assert_allclose(f(jnp.asarray(x * A), 0.0, order=256), want, rtol=RTOL)


def test_order_sharp_transition() -> None:
    """A sharp BaesVanHese transition far outside r needs order 256 for RTOL."""
    model = an.BaesVanHese(beta_0=-0.3, beta_inf=0.5, r_a=A, delta=5.0)
    lng = lambda y: mp.mpf(-0.6) * mp.log(y) + mp.mpf(0.16) * mp.log(1 + y**10)
    pot = gp.PlummerPotential(m_tot=M, r_s=A, units="galactic")
    want = unit_speed(pot) * np.array([plummer_model_ref(x, lng) for x in X])
    f = ft.partial(
        gdf.radial_velocity_dispersion,
        pot,
        gdf.SphericalTracer(beta=model),
        jnp.asarray(X * A),
        0.0,
    )
    err = abs(f()[0] / want[0] - 1)  # X[0] = 1e-3
    assert RTOL < err < 1e-4
    np.testing.assert_allclose(f(order=256), want, rtol=RTOL)


def test_plummer_beta_one_elementary() -> None:
    """The incomplete-beta reference at beta = 1, against its elementary form."""
    for x in (1e-3, 1.0, 1e3):
        want = np.sqrt((1 + 3 * x**2) / (12 * x**2 * np.sqrt(1 + x**2)))
        assert plummer_ref(x, 1.0) == pytest.approx(want, rel=1e-14)


def test_time_dependent_models() -> None:
    """A time-dependent potential and tracer, the tracer in another unit system."""
    t = u.Q(2.0, "Gyr")
    m = gp.params.Linear(slope=u.Q(M / 10, "Msun/Gyr"), point_value=u.Q(M, "Msun"))
    r_s = gp.params.Linear(slope=u.Q(1.0, "kpc/Gyr"), point_value=u.Q(2.0, "kpc"))
    usys = u.unitsystem("pc", "yr", "Msun", "rad")
    pot = gp.HernquistPotential(m_tot=m, r_s=A, units="galactic")
    tracer = gp.PlummerDensity(m_tot=u.Q(M, "Msun"), r_s=r_s, units=usys)
    r = u.Q(X * A, "kpc")
    got = gdf.radial_velocity_dispersion(
        pot, gdf.SphericalTracer(tracer, beta=0.5), r, t
    )
    # The same models frozen at t: m = 1.2 M and r_s = 4 kpc.
    pot_t = gp.HernquistPotential(m_tot=1.2 * M, r_s=A, units="galactic")
    tracer_t = gp.PlummerDensity(m_tot=M, r_s=4.0, units="galactic")
    want = gdf.radial_velocity_dispersion(
        pot_t, gdf.SphericalTracer(tracer_t, beta=0.5), r, T
    )
    np.testing.assert_allclose(
        u.ustrip("km/s", got), u.ustrip("km/s", want), rtol=1e-12
    )
    # The tracer is used: its own model gives a different answer.
    own = gdf.radial_velocity_dispersion(pot, gdf.SphericalTracer(beta=0.5), r, t)
    assert not np.allclose(u.ustrip("km/s", got), u.ustrip("km/s", own))


def test_quantity_in_and_out() -> None:
    pot = gp.HernquistPotential(m_tot=M, r_s=A, units="galactic")
    got = gdf.radial_velocity_dispersion(
        pot, gdf.SphericalTracer(), u.Q(A * 1000, "pc"), T
    )
    assert got.unit == pot.units["velocity"]
    want = gdf.radial_velocity_dispersion(
        pot, gdf.SphericalTracer(), jnp.asarray(A), 0.0
    )
    assert jnp.shape(got) == ()
    np.testing.assert_allclose(u.ustrip(pot.units["velocity"], got), want, rtol=1e-14)
    # Only r decides: a bare r with a Quantity t gives a bare array.
    bare = gdf.radial_velocity_dispersion(pot, gdf.SphericalTracer(), jnp.asarray(A), T)
    assert not u.quantity.is_any_quantity(bare)


def test_jit_and_vmap() -> None:
    pot = gp.HernquistPotential(m_tot=M, r_s=A, units="galactic")
    r = jnp.asarray(X * A)
    f = ft.partial(gdf.radial_velocity_dispersion, pot, gdf.SphericalTracer(beta=0.3))
    eager = f(r, 0.0)
    np.testing.assert_allclose(jax.jit(f)(r, 0.0), eager, rtol=1e-14)
    np.testing.assert_allclose(
        jax.vmap(f, in_axes=(0, None))(r, 0.0), eager, rtol=1e-14
    )


def _sigma_of_mass(m: jax.Array) -> jax.Array:
    pot = gp.HernquistPotential(m_tot=m, r_s=A, units="galactic")
    return gdf.radial_velocity_dispersion(
        pot, gdf.SphericalTracer(beta=0.5), jnp.asarray(A), 0.0
    )


def test_grad_wrt_potential_parameter() -> None:
    """sigma_r is proportional to sqrt(G M), so d sigma / d M = sigma / (2 M)."""
    m = jnp.asarray(M)
    np.testing.assert_allclose(
        jax.grad(_sigma_of_mass)(m), _sigma_of_mass(m) / (2 * M), rtol=1e-12
    )


def _sigma_of_params(p: jax.Array) -> jax.Array:
    """sigma_r for the potential's and tracer's scale radii, beta and r."""
    pot = gp.HernquistPotential(m_tot=M, r_s=p[0], units="galactic")
    nu = gp.PlummerPotential(m_tot=M, r_s=p[1], units="galactic")
    return gdf.radial_velocity_dispersion(
        pot, gdf.SphericalTracer(nu, beta=p[2]), p[3], 0.0
    )


def test_grad_matches_finite_differences() -> None:
    """jax.grad against central differences in the potential, tracer, beta and r."""
    p = jnp.asarray([A, 2.0, 0.3, 4.0])
    h = 1e-5 * jnp.abs(p)
    fd = jnp.asarray(
        [
            (_sigma_of_params(p.at[i].add(h[i])) - _sigma_of_params(p.at[i].add(-h[i])))
            / (2 * h[i])
            for i in range(4)
        ]
    )
    np.testing.assert_allclose(jax.grad(_sigma_of_params)(p), fd, rtol=1e-8)


def _sigma_of_bvh(p: jax.Array) -> jax.Array:
    pot = gp.PlummerPotential(m_tot=M, r_s=A, units="galactic")
    model = an.BaesVanHese(beta_0=p[0], beta_inf=p[1], r_a=p[2], delta=p[3])
    return gdf.radial_velocity_dispersion(
        pot, gdf.SphericalTracer(beta=model), jnp.asarray(A), 0.0
    )


def test_grad_wrt_anisotropy_parameters() -> None:
    """jax.grad against central differences in each BaesVanHese parameter."""
    p = jnp.asarray([-0.3, 0.5, A, 0.75])
    h = 1e-5 * jnp.abs(p)
    fd = jnp.asarray(
        [
            (_sigma_of_bvh(p.at[i].add(h[i])) - _sigma_of_bvh(p.at[i].add(-h[i])))
            / (2 * h[i])
            for i in range(4)
        ]
    )
    np.testing.assert_allclose(jax.grad(_sigma_of_bvh)(p), fd, rtol=1e-8)


def test_vmap_over_models() -> None:
    pot = gp.PlummerPotential(m_tot=M, r_s=A, units="galactic")
    r_a = jnp.asarray([0.5, 1.0, 2.0]) * A

    def f(ra: jax.Array) -> jax.Array:
        stars = gdf.SphericalTracer(beta=an.OsipkovMerritt(ra))
        return gdf.radial_velocity_dispersion(pot, stars, jnp.asarray(A), 0.0)

    got = jax.vmap(f)(r_a)
    want = jnp.asarray([f(ra) for ra in r_a])
    np.testing.assert_allclose(got, want, rtol=1e-14)


def test_float32_gradients() -> None:
    """The documented float32 gradient limit: NFW is finite, Hernquist is NaN.

    The Hernquist density's derivative is NaN at the last node in float32. If
    this test fails because it became finite, update the docstring.
    """
    r32 = jnp.asarray(A, dtype=jnp.float32)
    grad_r = jax.grad(gdf.radial_velocity_dispersion, argnums=2)
    own = gdf.SphericalTracer()
    nfw = gp.NFWPotential(m=M, r_s=A, units="galactic")
    np.testing.assert_allclose(
        grad_r(nfw, own, r32, jnp.float32(0)),
        grad_r(nfw, own, jnp.asarray(A), 0.0),
        rtol=1e-4,
    )
    hernquist = gp.HernquistPotential(m_tot=M, r_s=A, units="galactic")
    assert jnp.isnan(grad_r(hernquist, own, r32, jnp.float32(0)))


@pytest.mark.parametrize(
    "pot",
    [
        gp.HernquistPotential(m_tot=M, r_s=A, units="galactic"),
        gp.PlummerPotential(m_tot=M, r_s=A, units="galactic"),
        gp.NFWPotential(m=M, r_s=A, units="galactic"),
    ],
)
@pytest.mark.parametrize(
    "beta",
    [
        -0.5,
        0.0,
        1.0,
        ANISOTROPIC["OsipkovMerritt"][0],
        ANISOTROPIC["BaesVanHese"][0],
        an.BaesVanHese(beta_0=-0.3, beta_inf=0.5, r_a=A, delta=2.0),
        an.BaesVanHese(beta_0=-0.3, beta_inf=0.5, r_a=A, delta=0.001),
    ],
    ids=["-0.5", "0", "1", "OM", "BvH", "BvH-sharp", "BvH-gentle"],
)
def test_float32(pot: gp.AbstractPotential, beta: object) -> None:
    """Float32 inputs give a float32 result, to float32 precision."""
    r = jnp.asarray(X * A)
    got = gdf.radial_velocity_dispersion(
        pot, gdf.SphericalTracer(beta=beta), r.astype(jnp.float32), 0.0
    )
    assert got.dtype == jnp.float32
    want = gdf.radial_velocity_dispersion(pot, gdf.SphericalTracer(beta=beta), r, 0.0)
    np.testing.assert_allclose(got, want, rtol=2e-6)


@pytest.mark.parametrize(
    ("r_dtype", "t_dtype"), [(jnp.float32, jnp.float64), (jnp.float64, jnp.float32)]
)
def test_mixed_precision(r_dtype: type, t_dtype: type) -> None:
    """A float64 r or t makes the whole computation float64.

    The tracer is in pc/yr and its scale radius grows with time, so both its
    radii and its times are scaled from the potential's.
    """
    pot = gp.HernquistPotential(m_tot=M, r_s=A, units="galactic")
    usys = u.unitsystem("pc", "yr", "Msun", "rad")
    r_s = gp.params.Linear(slope=u.Q(1.0, "kpc/Gyr"), point_value=u.Q(2.0, "kpc"))
    tracer = gp.PlummerDensity(m_tot=u.Q(M, "Msun"), r_s=r_s, units=usys)
    r = jnp.asarray(X * A, dtype=r_dtype)
    t = jnp.asarray(1234.567, dtype=t_dtype)  # [Myr]
    got = gdf.radial_velocity_dispersion(pot, gdf.SphericalTracer(tracer), r, t)
    assert got.dtype == jnp.float64
    want = gdf.radial_velocity_dispersion(
        pot, gdf.SphericalTracer(tracer), r.astype(jnp.float64), t.astype(jnp.float64)
    )
    np.testing.assert_allclose(got, want, rtol=1e-14)


def test_time_broadcasts_against_r() -> None:
    pot = gp.HernquistPotential(m_tot=M, r_s=A, units="galactic")
    r = jnp.asarray([1.0, 2.0, 4.0])
    got = gdf.radial_velocity_dispersion(
        pot, gdf.SphericalTracer(beta=an.OsipkovMerritt(A)), r[:, None], jnp.zeros(4)
    )
    want = gdf.radial_velocity_dispersion(
        pot, gdf.SphericalTracer(beta=an.OsipkovMerritt(A)), r, 0.0
    )
    assert got.shape == (3, 4)
    np.testing.assert_allclose(got, jnp.broadcast_to(want[:, None], (3, 4)), rtol=1e-14)


def test_tangential() -> None:
    r"""$\sigma_\theta = \sigma_r / \sqrt{1 + r^2/r_a^2}$ for Osipkov-Merritt."""
    pot = gp.PlummerPotential(m_tot=M, r_s=A, units="galactic")
    stars = gdf.SphericalTracer(beta=an.OsipkovMerritt(u.Q(A * 1000, "pc")))
    r, t = u.Q(X[:, None] * A, "kpc"), u.Q(np.zeros(2), "Gyr")
    got = gdf.tangential_velocity_dispersion(pot, stars, r, t)
    want = gdf.radial_velocity_dispersion(pot, stars, r, t) / np.sqrt(
        1 + X[:, None] ** 2
    )
    assert got.shape == (len(X), 2)
    # 1 - beta loses digits as beta nears 1: it is 1e-6 at x = 1e3
    np.testing.assert_allclose(u.ustrip("km/s", got), u.ustrip("km/s", want), rtol=1e-9)
    f = ft.partial(gdf.tangential_velocity_dispersion, pot, stars, 1e-3 * A, 0.0)
    assert f(order=4) != f()
