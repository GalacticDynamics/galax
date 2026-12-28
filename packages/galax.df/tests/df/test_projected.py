r"""The projected dispersions of a `galax.df.SphericalTracer`.

In units of $G M / a$, with $x = R/a$, the references for a Plummer model are:

- isotropic orbits, in closed form: $\sigma_{\rm los}^2 = \frac{3 \pi}{64}
  (1 + x^2)^{-1/2}$ with $\Sigma \propto (1 + x^2)^{-2}$, so
  $\sigma_{\rm ap}^2 = \frac{\pi}{32} (1 + x^2) (1 - (1 + x^2)^{-3/2}) / x^2$;
- constant $\beta$ and Osipkov-Merritt: Eqs. A15 and A16 of Mamon & Lokas
  (2005), by mpmath quadrature at 20 digits;
- any $\beta$, in an aperture that holds the whole model: the virial value,
  $\sigma_{\rm ap}^2 = \pi / 32$.

For other models the results are checked against their defining integrals over
$\sigma_r$ and $\sigma_{\rm los}$.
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
from .test_spherical_jeans import ANISOTROPIC, A, M, X, unit_speed

RTOL = 1e-10
an = gdf.anisotropy
PLUMMER = gp.PlummerPotential(m_tot=M, r_s=A, units="galactic")
FUNCS = [gdf.line_of_sight_velocity_dispersion, gdf.aperture_velocity_dispersion]
# A Gauss-Legendre rule on [0, 1], for the defining integrals.
NODES, WEIGHTS = np.polynomial.legendre.leggauss(200)
NODES, WEIGHTS = (NODES + 1) / 2, WEIGHTS / 2
both = pytest.mark.parametrize("func", FUNCS, ids=["los", "aperture"])


def test_plummer_isotropic() -> None:
    v = unit_speed(PLUMMER)
    los = v * np.sqrt(3 * np.pi / 64 / np.sqrt(1 + X**2))
    # expm1 and log1p keep 1 - (1 + x^2)^(-3/2) accurate at small x
    ratio = -np.expm1(-1.5 * np.log1p(X**2)) * (1 + X**2) / X**2
    ap = v * np.sqrt(np.pi / 32 * ratio)
    for func, want in zip(FUNCS, (los, ap), strict=True):
        np.testing.assert_allclose(
            func(PLUMMER, gdf.SphericalTracer(), jnp.asarray(X * A), 0.0),
            want,
            rtol=RTOL,
        )


def kernel_constant(z: mp.mpf, beta: float) -> mp.mpf:
    """Mamon & Lokas (2005), Eq. A16, constant beta, with z = r/R."""
    b, half = mp.mpf(beta), mp.mpf(1) / 2
    inc = lambda a: mp.betainc(a, half, 0, 1 / z**2)
    first = (3 * half - b) * mp.sqrt(mp.pi) * mp.gamma(b - half) / mp.gamma(b)
    return z ** (2 * b - 1) / 2 * (first + b * inc(b + half) - inc(b - half))


def kernel_osipkov_merritt(z: mp.mpf, z_a: mp.mpf) -> mp.mpf:
    """Mamon & Lokas (2005), Eq. A16, Osipkov-Merritt, with z = r/R, z_a = r_a/R."""
    half, k = mp.mpf(1) / 2, z_a**2 + 1
    angle = mp.atan(mp.sqrt((z**2 - 1) / k))
    return (z_a**2 + half) / k**1.5 * (z**2 + z_a**2) / z * angle - half / k * mp.sqrt(
        1 - 1 / z**2
    )


@mp.workdps(20)
def mamon_lokas_ref(x: float, kernel) -> float:
    """Eq. A15 for a Plummer tracer in its own potential."""
    x = mp.mpf(x)

    def f(w: mp.mpf) -> mp.mpf:
        # nu M / r dr at r = x cosh w, without the 3 / 4 pi of nu
        r = x * mp.cosh(w)
        mass_nu = r**3 * (1 + r**2) ** -4
        return kernel(mp.cosh(w), x) * mass_nu * mp.tanh(w)

    w_a = mp.asinh(1 / x)
    integral = mp.quad(f, [0, w_a, w_a + 2, w_a + 8, w_a + 20])
    # Sigma = (1 + x^2)^-2 / pi, and 2 * 3 / (4 pi) * pi = 3 / 2
    return float(mp.sqrt(mp.mpf(3) / 2 * (1 + x**2) ** 2 * integral))


@pytest.mark.parametrize("beta", [-0.4, 0.3, 0.9, 1.0, "OsipkovMerritt"])
def test_line_of_sight_mamon_lokas(beta: float | str) -> None:
    if beta == "OsipkovMerritt":
        model = an.OsipkovMerritt(A)
        kernel = lambda z, x: kernel_osipkov_merritt(z, 1 / x)
    else:
        model = beta
        kernel = lambda z, _: kernel_constant(z, beta)
    x = np.array([1e-2, 1.0, 30.0])
    got = gdf.line_of_sight_velocity_dispersion(
        PLUMMER, gdf.SphericalTracer(beta=model), jnp.asarray(x * A), 0.0
    )
    want = unit_speed(PLUMMER) * np.array([mamon_lokas_ref(y, kernel) for y in x])
    np.testing.assert_allclose(got, want, rtol=RTOL)


HALO = gp.NFWPotential(m=M, r_s=2 * A, units="galactic")
TRACER = gp.HernquistDensity(m_tot=M, r_s=A, units="galactic")
MODELS = {
    "0.5": 0.5,
    "-100": -100.0,  # an inner rule of 64 nodes in place of 96 misses RTOL here
    **{name: model for name, (model, _) in ANISOTROPIC.items()},
}
# At beta = -200 an inner rule left at 96 nodes misses RTOL. `test_order` checks that
# the outer rules follow `order`.
models = pytest.mark.parametrize(
    ("beta", "order"),
    [*((beta, 96) for beta in MODELS.values()), (-200.0, 256)],
    ids=[*MODELS, "-200"],
)


def surface_density(R: np.ndarray) -> np.ndarray:
    """Integrate nu dy over y = R sinh w >= 0, which is half of Sigma."""
    s, wt = NODES, WEIGHTS
    w = -4 * np.log1p(-s)
    nu = lambda r: gp.density(TRACER, jnp.stack([r, 0 * r, 0 * r], axis=-1), 0.0)
    return R * (4 * wt / (1 - s) * np.cosh(w) * nu(R[..., None] * np.cosh(w))).sum(-1)


@models
def test_line_of_sight_definition(beta: object, order: int) -> None:
    """sigma_los against its defining integral over sigma_r."""
    R = np.array([0.03, 1.0, 40.0])
    s, wt = NODES, WEIGHTS
    w = -4 * np.log1p(-s)
    r = R[:, None] * np.cosh(w)
    model = beta if isinstance(beta, an.AbstractAnisotropy) else an.Constant(beta)
    nu = gp.density(TRACER, jnp.stack([r, 0 * r, 0 * r], axis=-1), 0.0)
    sigma_r = gdf.radial_velocity_dispersion(
        HALO, gdf.SphericalTracer(TRACER, beta=beta), jnp.asarray(r), 0.0, order=order
    )
    projected = 1 - an.beta(model, jnp.asarray(r)) / np.cosh(w) ** 2
    integrand = 4 * wt / (1 - s) * r * nu * projected * sigma_r**2
    want = np.sqrt(integrand.sum(-1) / surface_density(R))
    got = gdf.line_of_sight_velocity_dispersion(
        HALO, gdf.SphericalTracer(TRACER, beta=beta), jnp.asarray(R), 0.0, order=order
    )
    np.testing.assert_allclose(got, want, rtol=RTOL)


@models
def test_aperture_definition(beta: object, order: int) -> None:
    """sigma_ap against its defining integral over sigma_los."""
    R_ap = np.array([0.03, 1.0, 40.0])
    s, wt = NODES, WEIGHTS
    R = R_ap[:, None] * s**4
    light = wt * s**3 * R * surface_density(R)
    los = gdf.line_of_sight_velocity_dispersion(
        HALO, gdf.SphericalTracer(TRACER, beta=beta), jnp.asarray(R), 0.0, order=order
    )
    want = np.sqrt((light * los**2).sum(-1) / light.sum(-1))
    got = gdf.aperture_velocity_dispersion(
        HALO,
        gdf.SphericalTracer(TRACER, beta=beta),
        jnp.asarray(R_ap),
        0.0,
        order=order,
    )
    np.testing.assert_allclose(got, want, rtol=RTOL)


@pytest.mark.parametrize("beta", [*MODELS.values(), 1.0], ids=[*MODELS, "1"])
def test_aperture_virial(beta: object) -> None:
    """An aperture around the whole model gives the virial value for any beta."""
    x = 1e3
    got = gdf.aperture_velocity_dispersion(
        PLUMMER, gdf.SphericalTracer(beta=beta), jnp.asarray(x * A), 0.0
    )
    # All of nu sigma_los^2 up to O(x^-3), over the light inside, x^2 / (1 + x^2).
    want = unit_speed(PLUMMER) * np.sqrt(np.pi / 32 * (1 + 1 / x**2))
    np.testing.assert_allclose(got, want, rtol=1e-8)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_aperture_larger_than_tracer(dtype: type) -> None:
    """An aperture where the tracer's density is zero gives the virial value."""
    tracer = gp.GaussianDensity(m_tot=M, r_s=A, units="galactic")
    R_ap = jnp.asarray(100 * A, dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)
    assert gp.density(tracer, jnp.stack([R_ap, zero, zero]), zero) == 0
    got = gdf.aperture_velocity_dispersion(
        HALO, gdf.SphericalTracer(tracer, beta=0.5), R_ap, zero
    )
    r = 10 * A * NODES
    xyz = jnp.stack([r, 0 * r, 0 * r], axis=-1)
    light = WEIGHTS * r**2 * gp.density(tracer, xyz, 0.0)
    want = np.sqrt((light * r * gp.gradient(HALO, xyz, 0.0)[:, 0]).sum() / light.sum())
    np.testing.assert_allclose(got, want / np.sqrt(3), rtol=2e-6)


@pytest.mark.parametrize(
    ("func", "x", "want2", "error"),
    [
        (FUNCS[0], 1e-5, 3 * np.pi / 64, 1e-5),
        (FUNCS[1], 1e4, np.pi / 32 * (1 + 1e-8), 1e-6),
    ],
    ids=["los", "aperture"],
)
def test_order(func, x: float, want2: float, error: float) -> None:
    """Far from the scale radius the default order misses RTOL; 256 meets it."""
    want = unit_speed(PLUMMER) * np.sqrt(want2)
    f = ft.partial(func, PLUMMER, gdf.SphericalTracer(), jnp.asarray(x * A), 0.0)
    assert RTOL < abs(f() / want - 1) < error
    np.testing.assert_allclose(f(order=256), want, rtol=RTOL)


@both
def test_units_and_time(func) -> None:
    """Quantities, a tracer in another unit system, and time dependence."""
    usys = u.unitsystem("pc", "yr", "Msun", "rad")
    r_s = gp.params.Linear(slope=u.Q(1.0, "kpc/Gyr"), point_value=u.Q(2.0, "kpc"))
    tracer = gp.PlummerDensity(m_tot=u.Q(M, "Msun"), r_s=r_s, units=usys)
    om = an.OsipkovMerritt(u.Q(A, "kpc"))
    got = func(
        PLUMMER,
        gdf.SphericalTracer(tracer, beta=om),
        u.Q([1000.0, 5000.0], "pc"),
        u.Q(2, "Gyr"),
    )
    assert got.unit == PLUMMER.units["velocity"]
    frozen = gp.PlummerDensity(m_tot=M, r_s=4.0, units="galactic")
    want = func(
        PLUMMER,
        gdf.SphericalTracer(frozen, beta=an.OsipkovMerritt(A)),
        jnp.asarray([1.0, 5.0]),
        0.0,
    )
    assert not u.quantity.is_any_quantity(want)
    np.testing.assert_allclose(u.ustrip(got.unit, got), want, rtol=1e-12)


@both
def test_jit_vmap_and_broadcasting(func) -> None:
    R = jnp.asarray([1.0, 2.0, 4.0])
    f = ft.partial(func, PLUMMER, gdf.SphericalTracer(beta=an.OsipkovMerritt(A)))
    want = f(R, 0.0)
    np.testing.assert_allclose(jax.jit(f)(R, 0.0), want, rtol=1e-14)
    np.testing.assert_allclose(jax.vmap(f, (0, None))(R, 0.0), want, rtol=1e-14)
    got = f(R[:, None], jnp.zeros(4))
    np.testing.assert_allclose(got, jnp.broadcast_to(want[:, None], (3, 4)), rtol=1e-14)


@both
def test_gradients(func) -> None:
    """jax.grad against central differences in the potential, tracer, beta and R."""

    @jax.jit
    def f(p: jax.Array) -> jax.Array:
        pot = gp.HernquistPotential(m_tot=p[0] * M, r_s=p[1], units="galactic")
        nu = gp.PlummerDensity(m_tot=M, r_s=p[2], units="galactic")
        beta = an.BaesVanHese(beta_0=p[3], beta_inf=p[4], r_a=p[5], delta=p[6])
        return func(pot, gdf.SphericalTracer(nu, beta=beta), p[7], 0.0)

    p = jnp.asarray([1.0, A, 2.0, -0.3, 0.5, A, 0.75, 4.0])
    h = 1e-5 * jnp.abs(p)
    steps = jnp.diag(h)
    fd = jnp.stack([(f(p + dp) - f(p - dp)) / (2 * dp.sum()) for dp in steps])
    np.testing.assert_allclose(jax.grad(f)(p), fd, rtol=1e-7)


@both
@pytest.mark.parametrize(
    "pot", [PLUMMER, gp.NFWPotential(m=M, r_s=A, units="galactic")], ids=["P", "NFW"]
)
@pytest.mark.parametrize(
    "beta",
    [-0.5, 1.0, MODELS["OsipkovMerritt"], MODELS["BaesVanHese"]],
    ids=["-0.5", "1", "OM", "BvH"],
)
def test_float32(func, pot, beta: object) -> None:
    """Float32 inputs give a float32 result, to float32 precision."""
    R = jnp.asarray(X * A)
    got = func(
        pot, gdf.SphericalTracer(beta=beta), R.astype(jnp.float32), jnp.float32(0)
    )
    assert got.dtype == jnp.float32
    np.testing.assert_allclose(
        got, func(pot, gdf.SphericalTracer(beta=beta), R, 0.0), rtol=2e-6
    )


def test_float32_aperture_in_a_cusp() -> None:
    """The nodes near the centre of a steep cusp don't overflow in float32."""
    pot = gp.JaffePotential(m_tot=1e10, r_s=2.0, units="galactic")
    R_ap = jnp.asarray([1e-3, 0.03])
    got = gdf.aperture_velocity_dispersion(
        pot, gdf.SphericalTracer(), R_ap.astype(jnp.float32), jnp.float32(0)
    )
    want = gdf.aperture_velocity_dispersion(pot, gdf.SphericalTracer(), R_ap, 0.0)
    np.testing.assert_allclose(got, want, rtol=2e-6)


@both
def test_float32_light_tracer(func) -> None:
    """A small density times a small force doesn't underflow in float32."""
    usys = u.unitsystem("pc", "yr", "Msun", "rad")
    pot = gp.HernquistPotential(m_tot=1e11, r_s=3e3, units=usys)
    tracer = gp.HernquistDensity(m_tot=1.0, r_s=3e3, units=usys)
    R = jnp.asarray([3e3, 3e5, 3e6])
    got = func(pot, gdf.SphericalTracer(tracer), R.astype(jnp.float32), jnp.float32(0))
    np.testing.assert_allclose(
        got, func(pot, gdf.SphericalTracer(tracer), R, 0.0), rtol=2e-6
    )
