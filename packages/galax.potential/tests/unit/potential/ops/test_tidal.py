"""Tests for `galax.potential.ops.TidalExpansion`."""

import math

import jax
import numpy as np
import pytest
import scipy.special as sps

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from galax.potential._src.base import default_constants

M = 1e11  # Msun
D = 50.0  # kpc
UNITS = "galactic"
T0 = jnp.asarray(0.0)


def _kepler_at(xyz: list[float], m: float = M) -> gp.AbstractPotential:
    return gp.TranslatedPotential(
        gp.KeplerPotential(m_tot=u.Q(m, "Msun"), units=UNITS),
        translation=u.Q(xyz, "kpc"),
    )


def _nfw() -> gp.NFWPotential:
    return gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20.0, "kpc"), units=UNITS)


G = float(u.ustrip("kpc3 / (Msun Myr2)", default_constants["G"]))
SOURCES = pytest.mark.parametrize(
    ("source", "center"),
    [(_kepler_at([0.0, 0.0, D]), [0.0, 0.0, 0.0]), (_nfw(), [20.0, 0.0, 0.0])],
    ids=["kepler", "nfw"],
)


def _moving_center(n: int, t_end: float, v: float):
    """Return a centre moving along x at ``v`` kpc/Myr, tabulated on ``n`` times."""
    ts = u.Q(jnp.linspace(0.0, t_end, n), "Myr")
    path = u.Q(jnp.stack([v * ts.ustrip("Myr"), jnp.zeros(n), jnp.zeros(n)], -1), "kpc")
    return ts, gp.params.TimeDependentTranslationParameter.from_(
        ts, path, units=u.unitsystem(UNITS)
    )


def _expansion(source, center, *, l_max, l_min):
    return gp.ops.TidalExpansion(
        source, center=u.Q(center, "kpc"), l_max=l_max, l_min=l_min
    )


def _legendre_series(x: np.ndarray, l_max: int) -> float:
    """-G M sum_{l <= l_max} r^l P_l(cos g) / D^{l+1}, mass on the +z axis at D."""
    r = float(np.linalg.norm(x))
    cosg = float(x[2]) / r if r > 0 else 1.0
    return (
        -G
        * M
        * sum(
            r**l * sps.eval_legendre(l, cosg) / D ** (l + 1) for l in range(l_max + 1)
        )
    )


POINTS = [[1.0, 2.0, -1.5], [3.0, -4.0, 2.0], [0.0, 0.0, 0.0]]


@pytest.mark.parametrize("l_max", [2, 4, 6])
@pytest.mark.parametrize("x", POINTS)
def test_point_mass_legendre_series(x: list[float], l_max: int) -> None:
    """The expansion of a distant point mass is its Legendre series."""
    src = _kepler_at([0.0, 0.0, D])
    pot = _expansion(src, [0.0, 0.0, 0.0], l_max=l_max, l_min=0)
    xa = jnp.asarray(x)
    got = float(pot._potential(xa, T0))
    want = _legendre_series(np.asarray(x), l_max)
    assert got == pytest.approx(want, rel=1e-12)


@SOURCES
@pytest.mark.parametrize("offset", [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
def test_hessian_equals_source_hessian(source, center, offset) -> None:
    """The degree-2 term's Hessian is the source's full Hessian at the centre."""
    pot = _expansion(source, center, l_max=2, l_min=2)
    c = jnp.asarray(center)
    want = jax.hessian(source._potential)(c, T0)
    got = jax.hessian(pot._potential)(c + jnp.asarray(offset), T0)
    assert jnp.allclose(got, want, rtol=1e-10, atol=0)


def _plummer() -> gp.PlummerPotential:
    return gp.PlummerPotential(
        m_tot=u.Q(1e10, "Msun"), r_s=u.Q(1.0, "kpc"), units=UNITS
    )


def test_plummer_converges_only_inside_radius() -> None:
    """About R from a Plummer centre the series converges within sqrt(R^2 + b^2)."""
    src = _plummer()
    center = [1.0, 0.0, 0.0]
    radius = math.sqrt(2.0)  # R = b = 1 kpc
    c = jnp.asarray(center)

    def err(l_max: int, frac: float) -> float:
        pot = _expansion(src, center, l_max=l_max, l_min=0)
        x = c + frac * radius * jnp.asarray([0.0, 0.6, 0.8])
        return abs(float(pot._potential(x, T0) - src._potential(x, T0)))

    assert err(8, 0.5) < 0.05 * err(2, 0.5)
    assert err(8, 1.3) > err(2, 1.3)


@pytest.mark.parametrize(
    "source",
    [
        _plummer(),
        gp.IsochronePotential(
            m_tot=u.Q(1e10, "Msun"), r_s=u.Q(1.0, "kpc"), units=UNITS
        ),
    ],
    ids=["plummer", "isochrone"],
)
def test_r_squared_kernel_exact_at_origin(source) -> None:
    """A centre at the origin of an r^2 kernel gives finite terms and its Hessian."""
    pot = _expansion(source, [0.0, 0.0, 0.0], l_max=6, l_min=0)
    x = jnp.asarray([0.05, -0.1, 0.08])
    assert float(pot._potential(x, T0)) == pytest.approx(
        float(source._potential(x, T0)),
        rel=1e-6,  # truncation at l_max = 6
    )
    o = jnp.zeros(3)
    want = jax.hessian(source._potential)(o, T0)
    assert jnp.allclose(jax.hessian(pot._potential)(o, T0), want, rtol=1e-10, atol=0)


def test_density_vanishes_in_vacuum() -> None:
    """Where the source has no mass the expansion has no density."""
    vac = _expansion(_kepler_at([0.0, 0.0, D]), [0.0, 0.0, 0.0], l_max=4, l_min=0)
    rho = float(vac._density(jnp.asarray([1.0, 2.0, 3.0]), T0))
    assert abs(rho) < 1e-12 * M / D**3


def test_composite_source() -> None:
    """A composite source expands to the sum of its parts' expansions."""
    a, b = _kepler_at([0.0, 0.0, D]), _kepler_at([-60.0, 10.0, 0.0])
    x = jnp.asarray([1.0, -2.0, 0.5])
    both = _expansion(
        gp.CompositePotential(a=a, b=b), [0, 0, 0], l_max=3, l_min=1
    )._potential(x, T0)
    parts = _expansion(a, [0, 0, 0], l_max=3, l_min=1)._potential(x, T0) + _expansion(
        b, [0, 0, 0], l_max=3, l_min=1
    )._potential(x, T0)
    assert both == pytest.approx(float(parts), rel=1e-12)


def test_moving_center_and_batched_times() -> None:
    """A moving centre gives the fixed-centre expansion at each time, batched too."""
    src = _kepler_at([0.0, 0.0, D])
    _, center = _moving_center(32, 100.0, 0.05)
    pot = gp.ops.TidalExpansion(src, center=center, l_max=3, l_min=1)

    t_eval = jnp.asarray([10.0, 25.0, 50.0, 75.0, 90.0])
    xyz = jnp.asarray(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 2.0], [3, 1, 1], [0, 0, 1], [2, 2, 2]]
    )
    batched = pot._potential(xyz, t_eval)
    for i, t in enumerate(t_eval):
        c = [0.05 * float(t), 0.0, 0.0]
        fixed = _expansion(src, c, l_max=3, l_min=1)._potential(xyz[i], t)
        assert batched[i] == pytest.approx(float(fixed), rel=1e-9)


@pytest.mark.parametrize(("l_max", "l_min"), [(2, 3), (2, -1)])
def test_check_init(l_max: int, l_min: int) -> None:
    """l_min must satisfy 0 <= l_min <= l_max."""
    with pytest.raises(ValueError, match="l_min"):
        _expansion(_nfw(), [20.0, 0.0, 0.0], l_max=l_max, l_min=l_min)


def test_grads_match_finite_differences() -> None:
    """Grads through the source and the centre match finite differences."""
    x = jnp.asarray([1.0, 2.0, -1.5])

    def f(m: float, cz: float) -> jax.Array:
        p = gp.ops.TidalExpansion(
            _kepler_at([0.0, 0.0, D], m=m),
            center=u.Q(jnp.asarray([0.0, 0.0, 0.0]).at[2].set(cz), "kpc"),
            l_max=3,
            l_min=1,
        )
        return p._potential(x, T0)

    gm, gc = jax.grad(f, argnums=(0, 1))(M, 0.0)
    h_m, h_c = 1e-3 * M, 1e-4
    fd_m = (f(M + h_m, 0.0) - f(M - h_m, 0.0)) / (2 * h_m)
    fd_c = (f(M, h_c) - f(M, -h_c)) / (2 * h_c)
    assert float(gm) == pytest.approx(float(fd_m), rel=1e-6)
    assert float(gc) == pytest.approx(float(fd_c), rel=1e-6)


def test_float32_input() -> None:
    """float32 positions give float32 values close to float64 (public API).

    The source and centre are given as integers: a float vector parameter is a
    strong float64 array and promotes, in `TranslatedPotential` as here.
    """
    src = _kepler_at([0, 0, 50])
    pot = _expansion(src, [0, 0, 0], l_max=2, l_min=1)
    x64 = jnp.asarray([1.0, 2.0, -1.5])
    v32 = gp.potential(
        pot, x64.astype(jnp.float32), jnp.asarray(0.0, dtype=jnp.float32)
    )
    v64 = gp.potential(pot, x64, T0)
    assert v32.dtype == jnp.float32
    assert jnp.isfinite(v32)
    assert float(v32) == pytest.approx(float(v64), rel=1e-5)


def test_position_at_center() -> None:
    """At d = 0 the value is 0 for l_min >= 1 and the derivatives are finite."""
    pot = _expansion(_nfw(), [20.0, 0.0, 0.0], l_max=3, l_min=1)
    c = jnp.asarray([20.0, 0.0, 0.0])
    assert float(pot._potential(c, T0)) == 0.0
    assert jnp.all(jnp.isfinite(jax.grad(pot._potential)(c, T0)))
    assert jnp.all(jnp.isfinite(jax.hessian(pot._potential)(c, T0)))


# ---------------------------------------------------------------------------
# to_multipole


@pytest.mark.parametrize("l_max", [2, 4])
@pytest.mark.parametrize("l_min", [0, 1, 2])
def test_to_multipole_matches_lazy_in_vacuum(l_max: int, l_min: int) -> None:
    """Where the region is empty the coefficients reproduce the lazy operator."""
    src = _kepler_at([0.0, 0.0, D])
    pot = _expansion(src, [1.0, -2.0, 0.5], l_max=l_max, l_min=l_min)
    mp = pot.to_multipole(T0)
    # the source is off the centre's z-axis, so m > 0 and T terms are used
    assert jnp.any(mp.base_potential.Tlm(T0).ustrip("") != 0)
    xs = jnp.asarray(np.random.default_rng(0).uniform(-3, 3, size=(20, 3)))
    assert jnp.allclose(
        mp._potential(xs, T0), pot._potential(xs, T0), rtol=1e-12, atol=0
    )


@SOURCES
def test_to_multipole_hessian_is_tidal_tensor(source, center) -> None:
    """At degree 2 the projection's Hessian at the centre is the tidal tensor."""
    pot = _expansion(source, center, l_max=2, l_min=2)
    mp = pot.to_multipole(T0)
    c = jnp.asarray(center)
    got = jax.hessian(mp._potential)(c, T0)
    want = gp.tidal_tensor(source, c, T0)
    assert jnp.allclose(got, want, rtol=1e-10, atol=1e-12 * jnp.abs(want).max())


def test_to_multipole_point_mass_coefficients() -> None:
    """A mass on the z-axis gives only m = 0 terms.

    They are S_l0 = -M sqrt(4 pi / (2l + 1)) / D^(l + 1).
    """
    pot = _expansion(_kepler_at([0.0, 0.0, D]), [0, 0, 0], l_max=4, l_min=0)
    inner = pot.to_multipole(T0).base_potential
    S = inner.Slm(T0).ustrip("")
    T = inner.Tlm(T0).ustrip("")
    for l in range(5):
        want = -M * math.sqrt(4 * math.pi / (2 * l + 1)) / D ** (l + 1)
        assert float(S[l, 0]) == pytest.approx(want, rel=1e-12)
    assert jnp.allclose(S[:, 1:], 0.0, atol=1e-12 * abs(float(S[0, 0])))
    assert jnp.allclose(T, 0.0, atol=1e-12 * abs(float(S[0, 0])))


def _tabulated():
    src = _kepler_at([0.0, 0.0, D])
    ts, center = _moving_center(64, 1000.0, 0.01)
    pot = gp.ops.TidalExpansion(src, center=center, l_max=2, l_min=2)
    return pot, pot.to_multipole(ts), jnp.asarray([1.0, 2.0, -0.5])


def test_to_multipole_tabulated() -> None:
    """Coefficients tabulated in time interpolate to the direct ones."""
    pot, table, x = _tabulated()
    for t in (123.4, 500.0, 987.6):
        direct = pot.to_multipole(jnp.asarray(t))._potential(x, t)
        assert float(table._potential(x, t)) == pytest.approx(float(direct), rel=1e-6)


def test_to_multipole_tabulated_batched_times() -> None:
    """A batch of times gives the same values as a loop over them."""
    _, table, x = _tabulated()
    t_eval = jnp.asarray([123.4, 500.0, 987.6])
    xs = jnp.broadcast_to(x, (3, 3))
    batched = table._potential(xs, t_eval)
    loop = jnp.stack([table._potential(x, t) for t in t_eval])
    assert jnp.allclose(batched, loop, rtol=1e-12, atol=0)
