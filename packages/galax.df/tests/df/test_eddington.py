r"""`galax.df.solve` with `Eddington` against closed forms and the Abel integral.

In units with $G M = a = 1$, and $\nu$ of unit mass:

- isotropic Hernquist (Hernquist 1990), with $q = \sqrt{Q}$,
  $f = \frac{3 \sin^{-1} q + q \sqrt{1 - q^2} (1 - 2q^2)(8q^4 - 8q^2 - 3)}
  {8 \sqrt{2} \pi^3 (1 - q^2)^{5/2}}$;
- isotropic Plummer, a polytrope, $f = \frac{24 \sqrt{2}}{7 \pi^3} Q^{7/2}$;
- anything else: $C \, \Gamma(\mu) f_Q = \int_0^Q (Q - \Psi)^{\mu - 1}
  \tilde\nu''(\Psi) \, d\Psi + \tilde\nu'(0) Q^{\mu - 1}$ by mpmath, from
  $r(\Psi)$ and $\nu(r)$ in closed form, with $\mu = 1/2 + \beta_0$ and
  $\tilde\nu = \nu r^{2\beta_0} (1 + r^2/r_a^2)^{1 - \beta_0}$.
"""

import functools as ft

from typing import Any

import equinox as eqx
import jax
import mpmath as mp
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.df as gdf
import galax.potential as gp
from galax.df._src.eddington import _invert

an = gdf.anisotropy

GALACTIC = u.unitsystem("galactic")
G = float(
    gp.PlummerPotential(m_tot=1.0, r_s=1.0, units=GALACTIC)
    .constants["G"]
    .ustrip("kpc3 / (Msun Myr2)")
)
HERNQUIST = gp.HernquistPotential(m_tot=1 / G, r_s=1.0, units=GALACTIC)
PLUMMER = gp.PlummerPotential(m_tot=1 / G, r_s=1.0, units=GALACTIC)
ISOCHRONE = gp.IsochronePotential(m_tot=1 / G, r_s=1.0, units=GALACTIC)
RANGE = {"r_min": 1e-3, "r_max": 1e3}


def invert(
    pot: gp.AbstractPotential,
    t: Any,
    /,
    *,
    density: Any = None,
    beta: Any = 0.0,
    **kw: Any,
) -> gdf.SphericalDF:
    """`gdf.solve` for `Eddington(**kw)`."""
    stars = gdf.SphericalTracer(density, beta=beta)
    return gdf.solve(gdf.CuddefordProblem(pot, stars, t), gdf.Eddington(**kw))


def f_unit(df: gdf.SphericalDF) -> np.ndarray:
    """Return the table of `df` for a tracer of unit mass."""
    return np.asarray(df.f) * G


# ===================================================================
# References


@mp.workdps(50)
def hernquist_f(x: float) -> float:
    q2 = 1 / (1 + mp.mpf(x))
    q, p = mp.sqrt(q2), mp.sqrt(1 - q2)
    num = 3 * mp.asin(q) + q * p * (1 - 2 * q2) * (8 * q2**2 - 8 * q2 - 3)
    return float(num / (8 * mp.sqrt(2) * mp.pi**3 * p**5))


@mp.workdps(50)
def plummer_f(x: float) -> float:
    psi = 1 / mp.sqrt(1 + mp.mpf(x) ** 2)
    return float(24 * mp.sqrt(2) / (7 * mp.pi**3) * psi ** mp.mpf(3.5))


def _isochrone_nu(r: mp.mpf) -> mp.mpf:
    a = mp.sqrt(1 + r**2)
    return (3 * (1 + a) * a**2 - r**2 * (1 + 3 * a)) / (4 * mp.pi * (1 + a) ** 3 * a**3)


MODELS = {  # the potential, r(Psi) and nu(r)
    "hernquist": (
        HERNQUIST,
        lambda P: 1 / P - 1,
        lambda r: 1 / (2 * mp.pi * r * (1 + r) ** 3),
    ),
    "isochrone": (ISOCHRONE, lambda P: mp.sqrt((1 / P - 1) ** 2 - 1), _isochrone_nu),
}


@mp.workdps(30)
def abel_f(model: str, psi: float, beta_0: float, r_a: float) -> float:
    """$f_Q$ at $Q = $ `psi` by mpmath quadrature."""
    _, r_of, nu = MODELS[model]
    Q, b = mp.mpf(psi), mp.mpf(beta_0)
    mu = b + mp.mpf("0.5")

    def nu_tilde(P: mp.mpf) -> mp.mpf:
        r = r_of(P)
        return nu(r) * r ** (2 * b) * (1 + (r / r_a) ** 2) ** (1 - b)

    def d2(P: mp.mpf) -> mp.mpf:
        return mp.diff(nu_tilde, P, 2, h=P * mp.mpf("1e-8"))

    c = (2 * mp.pi) ** 1.5 * 2**-b * mp.gamma(1 - b)
    if mu == 0:
        return float(d2(Q) / c)
    # w = (Q - Psi)^mu removes the singularity at Psi = Q
    eps = Q * mp.mpf("1e-10")
    slope = mp.diff(nu_tilde, eps, 1, h=eps * mp.mpf("1e-8"))
    w_max = Q**mu
    integral = mp.quad(
        lambda w: d2(Q - w ** (1 / mu)),
        [0, w_max / 2, w_max * mp.mpf("0.99"), (Q - eps) ** mu],
    )
    return float((integral / mu + slope * Q ** (mu - 1)) / (c * mp.gamma(mu)))


# ===================================================================
# Accuracy


@pytest.mark.parametrize(
    ("pot", "ref"), [(HERNQUIST, hernquist_f), (PLUMMER, plummer_f)], ids=["H", "P"]
)
def test_isotropic_closed_forms(pot, ref) -> None:
    df = invert(pot, 0.0, **RANGE, n_grid=25)
    assert df.is_physical
    want = [ref(x) for x in np.asarray(df.r)]
    np.testing.assert_allclose(f_unit(df), want, rtol=1e-10)


@pytest.mark.parametrize(
    ("model", "beta_0", "r_a"),
    [
        ("isochrone", 0.0, np.inf),
        ("hernquist", 0.0, 1.0),
        ("hernquist", -0.5, np.inf),
        ("hernquist", -0.3, 2.0),
        ("hernquist", 0.3, np.inf),
        ("isochrone", -0.4, 3.0),
    ],
)
def test_abel_integral(model, beta_0, r_a) -> None:
    """Every kind of anisotropy, from inside to outside the scale radius."""
    beta = an.Constant(beta_0) if r_a == np.inf else an.Cuddeford(beta_0, r_a)
    df = invert(MODELS[model][0], 0.0, beta=beta, r_min=0.03, r_max=30.0, n_grid=3)
    want = [abel_f(model, psi, beta_0, r_a) for psi in np.asarray(df.psi)]
    np.testing.assert_allclose(f_unit(df), want, rtol=1e-8)


def test_steep_cusp_allows_radial_center() -> None:
    r"""$\beta_0 > 1/2$: $\nu \propto r^{-2}$ at the centre allows it.

    A Jaffe tracer in its own potential has $\Psi = \ln(1 + 1/r)$, and for
    $\beta_0 = 1/2$ the inversion is a plain derivative.
    """
    pot = gp.JaffePotential(m_tot=1 / G, r_s=1.0, units=GALACTIC)
    df = invert(pot, 0.0, beta=0.5, **RANGE, n_grid=9)
    # nu r = 1 / (4 pi r (1 + r)^2) and dPsi/dr = -1 / (r (1 + r))
    r = np.asarray(df.r)
    dnu_dpsi = (1 + 3 * r) / (4 * np.pi * r * (1 + r) ** 2)
    want = dnu_dpsi / (2 * np.pi**2)
    np.testing.assert_allclose(f_unit(df), want, rtol=1e-10)
    assert invert(pot, 0.0, beta=0.7, **RANGE).is_physical


@pytest.mark.parametrize("beta_0", [-0.5, 0.0, 0.3])
@pytest.mark.parametrize("name", ["Hernquist", "Jaffe", "NFW", "Plummer"])
def test_order(name, beta_0) -> None:
    r"""The default order against 400.

    $\nu \propto r^{-3}$ far out makes the NFW halo with a finite $r_a$ hard:
    $d\tilde\nu / d\Psi$ falls only as $1 / \ln r$.
    """
    mass = {"m" if name == "NFW" else "m_tot": 1 / G}
    pot = getattr(gp, f"{name}Potential")(**mass, r_s=1.0, units=GALACTIC)
    f = ft.partial(invert, pot, 0.0, beta=an.Cuddeford(beta_0, 1.0), **RANGE, n_grid=9)
    np.testing.assert_allclose(f().f, f(order=400).f, rtol=1e-5)


def test_order_shallow_tracer() -> None:
    r"""The default order against 400, for $\nu \propto r^{-2.7}$ far out.

    This needs the two integrands to cancel to third order in $1 - s$.
    """
    nu = gp.ZhaoDensity(
        m=1 / G, r_s=1.0, alpha=1.0, beta=2.7, gamma=1.0, units=GALACTIC
    )
    beta = an.Cuddeford(-0.4, 1.0)
    f = ft.partial(invert, HERNQUIST, 0.0, density=nu, beta=beta, **RANGE, n_grid=9)
    np.testing.assert_allclose(f().f, f(order=400).f, rtol=1e-6)
    assert not np.allclose(f(order=32).f, f().f, rtol=1e-2)  # `order` is used


@pytest.mark.parametrize("n", [3.0, 2.7, 2.6])
def test_shallow_outer_slope(n) -> None:
    r"""$f_Q$ far out for $\nu \propto r^{-n}$ with a finite $r_a$.

    There $\Psi \to 1/r$ and $\tilde\nu \to K \Psi^{n-2}$, whose
    fractional derivative of order 3/2 gives
    $f_Q = K \, \Gamma(n - 1) / \Gamma(n - 5/2) \, Q^{n - 7/2} / C$.
    """
    nu = gp.ZhaoDensity(m=1 / G, r_s=1.0, alpha=1.0, beta=n, gamma=1.0, units=GALACTIC)
    r_a = 1.0
    df = invert(
        HERNQUIST,
        0.0,
        density=nu,
        beta=an.OsipkovMerritt(r_a),
        r_min=1e6,
        r_max=1e7,
        n_grid=2,
    )
    r = float(df.r[-1])
    q = jnp.asarray([r, 0.0, 0.0])
    K = float(gp.density(nu, q, 0.0)) * G * r**n / r_a**2
    slope = n - 2
    want = K * float(mp.gamma(slope + 1) / mp.gamma(slope - 0.5)) / (2 * np.pi) ** 1.5
    want *= np.asarray(df.psi)[-1] ** (slope - 1.5)
    np.testing.assert_allclose(f_unit(df)[-1], want, rtol=2e-2)


def test_tracer_with_an_exponential_cutoff() -> None:
    """The density underflows far out, where f is then 0 and not NaN."""
    nu = gp.PowerLawCutoffDensity(m_tot=1.0, alpha=1.0, r_c=1.0, units=GALACTIC)
    df = invert(PLUMMER, 0.0, density=nu, **RANGE)
    assert df.f[-1] == 0
    assert df.is_physical
    q = jnp.asarray([[0.1, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    got = gdf.density(PLUMMER, df, q, 0.0)
    np.testing.assert_allclose(got, gp.density(nu, q, 0.0), rtol=1e-4)

    # In SI units f is so small that its square underflows
    kpc, usys = 3e19, u.unitsystem("si")
    pot = gp.PlummerPotential(m_tot=2e41, r_s=kpc, units=usys)

    @jax.jit
    def f(x: jax.Array) -> jax.Array:
        nu = gp.PowerLawCutoffDensity(m_tot=1.0, alpha=1.0, r_c=x * kpc, units=usys)
        df = invert(pot, 0.0, density=nu, r_min=1e-3 * kpc, r_max=1e3 * kpc)
        return gdf.density(pot, df, q[2] * kpc, 0.0)

    fd = (f(1.0 + 1e-5) - f(1.0 - 1e-5)) / 2e-5
    np.testing.assert_allclose(jax.grad(f)(1.0), fd, rtol=1e-6)


# ===================================================================
# Inputs


def test_not_physical() -> None:
    """The cusp slope 1 is below 2 beta_0, so f_Q < 0 at the centre."""
    df = invert(HERNQUIST, 0.0, beta=0.7, **RANGE)
    assert not df.is_physical
    q, p = jnp.asarray([[0.01, 0, 0], [50.0, 0, 0]]), jnp.asarray([0, 0.01, 0])
    f = gdf.distribution_function(HERNQUIST, df, q, p, 0.0)
    np.testing.assert_array_equal(np.isnan(f), [True, False])


def test_nan_nodes() -> None:
    """NaN at the first nodes makes `is_physical` false, but stays local."""
    df = invert(HERNQUIST, 0.0, r_min=1e-8, r_max=1e3)
    assert jnp.isnan(df.f[0])
    assert not df.is_physical
    q = jnp.asarray([1.0, 0.0, 0.0])
    want = gp.density(HERNQUIST, q, 0.0)
    np.testing.assert_allclose(gdf.density(HERNQUIST, df, q, 0.0), want, rtol=1e-5)


def test_numbers_and_models_agree() -> None:
    f = ft.partial(invert, HERNQUIST, 0.0, **RANGE, n_grid=9)
    want = f(beta=an.Constant(0.0)).f
    np.testing.assert_array_equal(f().f, want)
    np.testing.assert_allclose(f(beta=0).f, want, rtol=1e-12)
    want = f(beta=an.OsipkovMerritt(2.0)).f
    np.testing.assert_allclose(f(beta=an.Cuddeford(0.0, 2.0)).f, want, rtol=1e-12)


def test_units_and_time() -> None:
    """Quantities, a tracer in another unit system, and time dependence."""
    usys = u.unitsystem("pc", "yr", "Msun", "rad")
    m = gp.params.Linear(slope=u.Q(1e10, "Msun/Gyr"), point_value=u.Q(1e11, "Msun"))
    pot = gp.HernquistPotential(m_tot=m, r_s=u.Q(3, "kpc"), units="galactic")
    tracer = gp.PlummerDensity(m_tot=u.Q(1e9, "Msun"), r_s=u.Q(2, "kpc"), units=usys)
    got = invert(
        pot,
        u.Q(2, "Gyr"),
        density=tracer,
        beta=an.OsipkovMerritt(u.Q(5e3, "pc")),
        r_min=u.Q(10, "pc"),
        r_max=u.Q(1, "Mpc"),
        n_grid=9,
    )
    frozen = gp.HernquistPotential(m_tot=1.2e11, r_s=3.0, units="galactic")
    want = invert(
        frozen,
        0.0,
        density=gp.PlummerDensity(m_tot=1e9, r_s=2.0, units="galactic"),
        beta=an.OsipkovMerritt(5.0),
        r_min=1e-2,
        r_max=1e3,
        n_grid=9,
    )
    for name in ("r", "psi", "f", "dlnf_dlnpsi"):
        np.testing.assert_allclose(
            getattr(got, name), getattr(want, name), rtol=1e-10, err_msg=name
        )
    assert got.units == pot.units


def test_problem_errors() -> None:
    """The problem checks its own data, before there is a method."""
    baes = gdf.SphericalTracer(beta=an.BaesVanHese(0.0, 0.5, 1.0, 1.0))
    with pytest.raises(TypeError, match="BaesVanHese"):
        gdf.CuddefordProblem(HERNQUIST, baes, 0.0)
    with pytest.raises(ValueError, match="beta_0 < 1"):
        gdf.CuddefordProblem(HERNQUIST, gdf.SphericalTracer(beta=1.0), 0.0)
    stars = gdf.SphericalTracer()
    with pytest.raises(TypeError, match="must be a potential"):
        gdf.CuddefordProblem(stars, HERNQUIST, 0.0)
    with pytest.raises(TypeError, match="must be a SphericalTracer"):
        gdf.CuddefordProblem(HERNQUIST, HERNQUIST, 0.0)


def test_method_errors() -> None:
    f = ft.partial(invert, HERNQUIST, 0.0)
    for beta in (-0.51, an.Cuddeford(-0.6, 1.0)):
        with pytest.raises(ValueError, match="-1/2 <= beta_0"):
            f(beta=beta, **RANGE)

    # A problem from `jax.jit` has not checked its own beta_0
    @jax.jit
    def make(beta: jax.Array) -> gdf.CuddefordProblem:
        return gdf.CuddefordProblem(HERNQUIST, gdf.SphericalTracer(beta=beta), 0.0)

    with pytest.raises(ValueError, match="beta_0 < 1"):
        gdf.solve(make(1.0), gdf.Eddington(**RANGE))
    # Nor has one whose anisotropy was replaced
    baes = an.BaesVanHese(0.0, 0.5, 1.0, 1.0)
    problem = eqx.tree_at(lambda p: p.tracer.beta, make(0.0), baes)
    with pytest.raises(TypeError, match="BaesVanHese"):
        gdf.solve(problem, gdf.Eddington(**RANGE))
    for r_min, r_max in ((0.0, 1.0), (1.0, 1.0), (2.0, 1.0)):
        with pytest.raises(ValueError, match="r_min"):
            f(r_min=r_min, r_max=r_max)
    with pytest.raises(ValueError, match="float64"):
        f(r_min=jnp.float32(1e-3), r_max=jnp.float32(1e3))


def test_check_potential() -> None:
    # A cluster of 1e5 Msun and 5 pc, whose Psi is small in these units
    pot, other = (
        gp.HernquistPotential(m_tot=m, r_s=5e-3, units=GALACTIC)
        for m in (1e5, 1.000003e5)
    )
    df = invert(pot, 0.0, r_min=1e-5, r_max=1.0)
    gdf.check_potential(pot, df, 0.0)
    with pytest.raises(ValueError, match="another potential"):
        gdf.check_potential(other, df, 0.0)
    si = gp.HernquistPotential(m_tot=1.0, r_s=1.0, units="si")
    with pytest.raises(ValueError, match="units"):
        gdf.check_potential(si, df, 0.0)


# ===================================================================
# Transformations


def test_transform_a_problem() -> None:
    """A problem goes through jit, vmap and grad as their argument."""
    method = gdf.Eddington(**RANGE, n_grid=9)

    @jax.jit
    def f(problem: gdf.CuddefordProblem) -> jax.Array:
        return gdf.solve(problem, method).f[4] * G

    @jax.jit
    def make(x: jax.Array) -> gdf.CuddefordProblem:
        pot = gp.HernquistPotential(m_tot=1 / G, r_s=x[0], units=GALACTIC)
        density = gp.HernquistDensity(m_tot=1 / G, r_s=x[1], units=GALACTIC)
        beta = an.Cuddeford(beta_0=x[2], r_a=x[3])
        return gdf.CuddefordProblem(pot, gdf.SphericalTracer(density, beta=beta), x[4])

    x = jnp.asarray([[1.0, 2.0, -0.2, 3.0, 0.0], [1.5, 2.5, -0.1, 2.0, 1.0]])
    want = [gdf.solve(make(x[0]), method).f[4] * G]
    compiled = _invert._cache_size()
    want.append(gdf.solve(make(x[1]), method).f[4] * G)
    assert _invert._cache_size() == compiled  # new values do not recompile
    np.testing.assert_allclose([f(make(xi)) for xi in x], want, rtol=1e-12)
    assert f._cache_size() == 1
    np.testing.assert_allclose(jax.vmap(f)(jax.vmap(make)(x)), want, rtol=1e-12)

    # The gradient with respect to the problem is a problem too
    grad = jax.grad(f)(make(x[0]))
    got = [
        grad.potential.r_s.value.ustrip("kpc"),
        grad.tracer.density.r_s.value.ustrip("kpc"),
        grad.tracer.beta.beta_0,
        grad.tracer.beta.r_a,
    ]
    steps = jnp.diag(1e-5 * jnp.abs(x[0]))
    fd = [(f(make(x[0] + d)) - f(make(x[0] - d))) / (2 * d.sum()) for d in steps[:4]]
    np.testing.assert_allclose(got, fd, rtol=1e-6)


@pytest.mark.parametrize("name", ["Isochrone", "Jaffe"])
def test_gradient_in_si_units(name) -> None:
    """Four derivatives of the density at the outer nodes, with r in metres."""
    a, m = 3e20, 2e41  # about 10 kpc and 1e11 Msun
    q = jnp.asarray([2.0 * a, 0.0, 0.0])
    cls = getattr(gp, f"{name}Potential")

    @jax.jit
    def f(x: jax.Array) -> jax.Array:
        pot = cls(m_tot=m, r_s=x * a, units="si")
        df = invert(pot, 0.0, r_min=1e-2 * a, r_max=1e4 * a, n_grid=49, order=400)
        return gdf.density(pot, df, q, 0.0) * a**3 / m

    want = gp.density(cls(m_tot=m, r_s=a, units="si"), q, 0.0) * a**3 / m
    np.testing.assert_allclose(f(1.0), want, rtol=1e-3)

    fd = (f(1.0 + 1e-5) - f(1.0 - 1e-5)) / 2e-5
    np.testing.assert_allclose(jax.grad(f)(1.0), fd, rtol=1e-6)


def test_gradients() -> None:
    """jax.grad of f(q, p) through the inversion, against central differences."""

    @jax.jit
    def f(x: jax.Array) -> jax.Array:
        pot = gp.HernquistPotential(m_tot=x[0] / G, r_s=x[1], units=GALACTIC)
        nu = gp.PlummerDensity(m_tot=1.0, r_s=x[2], units=GALACTIC)
        beta = an.Cuddeford(beta_0=x[3], r_a=x[4])
        df = invert(pot, 0.0, density=nu, beta=beta, r_min=1e-2, r_max=1e2, n_grid=65)
        q, p = jnp.asarray([0.5, 0.2, 0.0]), jnp.asarray([0.1, 0.4, 0.3])
        return gdf.distribution_function(pot, df, q, p, 0.0)

    x = jnp.asarray([1.0, 1.0, 2.0, -0.2, 3.0])
    steps = jnp.diag(1e-5 * jnp.abs(x))
    fd = jnp.stack([(f(x + dx) - f(x - dx)) / (2 * dx.sum()) for dx in steps])
    assert np.all(np.isfinite(fd))
    np.testing.assert_allclose(jax.grad(f)(x), fd, rtol=1e-7)


def test_gradient_of_a_steep_tracer() -> None:
    """Reverse mode does not overflow at the outer nodes of a Plummer tracer."""

    @jax.jit
    def f(r_s: jax.Array) -> jax.Array:
        nu = gp.PlummerDensity(m_tot=1.0, r_s=r_s, units=GALACTIC)
        df = invert(HERNQUIST, 0.0, density=nu, **RANGE, n_grid=65)
        return gdf.density(HERNQUIST, df, jnp.asarray([1.0, 0.0, 0.0]), 0.0)

    fd = (f(1.0 + 1e-5) - f(1.0 - 1e-5)) / 2e-5
    np.testing.assert_allclose(jax.grad(f)(1.0), fd, rtol=1e-6)
