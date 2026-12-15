"""Tests for `galax.potential.papers.doi_10_1111_j_1365_2966_2007_12746_x`."""

import jax
import mpmath as mp
import numpy as np
import pytest
from jax.test_util import check_grads

import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp

vogelsberger2008 = gp.papers.doi_10_1111_j_1365_2966_2007_12746_x

M = u.Q(1e12, "Msun")
R_S = u.Q(10.0, "kpc")
T = u.Q(0.0, "Gyr")
# Their Sec. 6 example (rounded, so a^2 + b^2 + c^2 = 2.96 rather than 3), r_a = r_s.
ABC = (1.18, 0.92, 0.85)

_RNG = np.random.default_rng(0)
# 0.01 r_s to 100 r_s, random directions, plus the three axes.
X = np.concatenate(
    [
        _RNG.normal(size=(12, 3)) * 10 ** _RNG.uniform(-1, 3, size=(12, 1)) / 1.7,
        np.diag([3.0, 30.0, 300.0]),
        np.diag([0.2, 2.0, 200.0])[:, ::-1],
    ]
)
X_OFF = X[:12]  # off the axes


def _pot(abc=ABC, r_a=None, **kw):
    a, b, c = abc
    return vogelsberger2008(M, R_S, a=a, b=b, c=c, r_a=r_a, units="galactic", **kw)


def _phi(x, abc=ABC, r_a=10.0):
    """Φ_NFW(r~) written out, in galactic units; the paper's Eqs. 35-36."""
    a, b, c = (jnp.asarray(v) for v in abc)
    k = jnp.sqrt(3 / (a**2 + b**2 + c**2))
    a, b, c = a * k, b * k, c * k
    r_e = jnp.sqrt((x[0] / a) ** 2 + (x[1] / b) ** 2 + (x[2] / c) ** 2)
    r = jnp.sqrt(jnp.sum(x**2))
    r_tilde = (r_a + r) * r_e / (r_a + r_e)
    p = gp.NFWPotential(M, R_S, units="galactic").params(T)
    return gp.nfw.potential(p, r_tilde)


def test_potential_matches_closed_form() -> None:
    got = _pot().potential(u.Q(X, "kpc"), T).ustrip("kpc2/Myr2")
    want = jax.vmap(_phi)(jnp.asarray(X))
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=0)


def test_gradient_and_hessian_match_autodiff_of_closed_form() -> None:
    pot, q = _pot(), u.Q(X_OFF, "kpc")
    x = jnp.asarray(X_OFF)
    np.testing.assert_allclose(
        pot.gradient(q, T).ustrip("kpc/Myr2"),
        jax.vmap(jax.grad(_phi))(x),
        rtol=1e-9,
        atol=0,
    )
    np.testing.assert_allclose(
        pot.hessian(q, T).ustrip("1/Myr2"),
        jax.vmap(jax.hessian(_phi))(x),
        rtol=1e-9,
        atol=1e-18,
    )


def test_density_matches_laplacian_of_closed_form() -> None:
    p = gp.NFWPotential(M, R_S, units="galactic").params(T)
    x = jnp.asarray(X_OFF)
    lap = jax.vmap(lambda y: jnp.trace(jax.hessian(_phi)(y)))(x)
    want = lap / (4 * jnp.pi * p["G"])
    got = _pot().density(u.Q(X_OFF, "kpc"), T).ustrip("Msun/kpc3")
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=0)


def test_origin_matches_the_deleted_class() -> None:
    """Values the deleted `Vogelsberger08TriaxialNFWPotential` gave at x = 0."""
    pot, q = _pot(), u.Q([0.0, 0.0, 0.0], "kpc")
    np.testing.assert_allclose(
        pot.potential(q, T).ustrip("kpc2/Myr2"), -0.44985022, rtol=1e-7
    )
    assert np.all(np.asarray(pot.gradient(q, T).ustrip("kpc/Myr2")) == 0)
    assert np.all(np.asarray(pot.hessian(q, T).ustrip("1/Myr2")) == 0)
    assert pot.density(q, T).ustrip("Msun/kpc3") == 0


def test_a_hair_off_the_origin_matches_closed_form() -> None:
    x = jnp.asarray([1e-6, 0.0, 0.0])
    pot, q = _pot(), u.Q(x, "kpc")
    np.testing.assert_allclose(
        pot.gradient(q, T).ustrip("kpc/Myr2"), jax.grad(_phi)(x), rtol=1e-9
    )
    np.testing.assert_allclose(
        pot.hessian(q, T).ustrip("1/Myr2"), jax.hessian(_phi)(x), rtol=1e-9, atol=1e-10
    )


def test_operator_roundtrip() -> None:
    op = _pot().xop
    q = u.Q(X, "kpc")
    t = u.Q(jnp.zeros(len(X)), "Gyr")
    _, there = op(t, q)
    _, back = op.inverse(t, there)
    np.testing.assert_allclose(back.ustrip("kpc"), X, rtol=1e-12, atol=0)
    _, there = op.inverse(t, q)
    _, back = op(t, there)
    np.testing.assert_allclose(back.ustrip("kpc"), X, rtol=1e-12, atol=0)


def test_static() -> None:
    """The map along each ray doesn't depend on time, so the halo is static."""
    pot = _pot()
    assert pot.time_symmetry is gp.TimeSymmetry.STATIC
    q = u.Q(X_OFF, "kpc")
    assert jnp.array_equal(pot.potential(q), pot.potential(q, u.Q(1.3, "Gyr")))


def test_limits() -> None:
    nfw = gp.NFWPotential(M, R_S, units="galactic")
    x = u.Q(X_OFF, "kpc")
    sphere = _pot(r_a=u.Q(1e-9, "kpc")).potential(x, T).ustrip("kpc2/Myr2")
    r = jnp.linalg.norm(X_OFF, axis=-1)
    np.testing.assert_allclose(
        sphere,
        nfw.potential(u.Q(np.stack([r, 0 * r, 0 * r], -1), "kpc"), T).ustrip(
            "kpc2/Myr2"
        ),
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    "kw",
    [
        {"a": 0.0},
        {"a": -1.0},
        {"b": float("nan")},
        {"c": float("inf")},
        {"a": u.Q(1.18, "m")},
        {"r_a": u.Q(1.0, "deg")},
        {"r_a": u.Q(-5.0, "kpc")},
        {"r_a": u.Q(0.0, "kpc")},
        {"r_a": u.Q(float("inf"), "kpc")},
    ],
)
def test_bad_input_raises(kw: dict) -> None:
    def build(**over):
        args = {"a": 1.18, "b": 0.92, "c": 0.85, "r_a": None} | over
        return vogelsberger2008(M, R_S, units="galactic", **args)

    with pytest.raises(Exception):  # noqa: B017, PT011
        build(**kw)
    # the value checks must also hold under jit
    with pytest.raises(Exception):  # noqa: B017, PT011
        jax.jit(
            lambda v: (
                build(**{next(iter(kw)): v}).potential(u.Q([1.0, 0, 0], "kpc"), T).value
            )
        )(next(iter(kw.values())))


def test_units_and_batches() -> None:
    x = u.Q(X, "kpc")
    gal = _pot().potential(x, T).ustrip("kpc2/Myr2")
    ss = (
        vogelsberger2008(M, R_S, a=1.18, b=0.92, c=0.85, units="solarsystem")
        .potential(x, T)
        .uconvert("kpc2/Myr2")
        .value
    )
    np.testing.assert_allclose(ss, gal, rtol=1e-8)
    t = u.Q(jnp.linspace(0.0, 1.0, len(X)), "Gyr")
    assert _pot().potential(x, t).shape == (len(X),)


def test_jit_grad_float32() -> None:
    q = u.Q(np.array([8.0, 3.0, 2.0]), "kpc")

    def f(a, b, c, r_a):
        pot = vogelsberger2008(
            M, R_S, a=a, b=b, c=c, r_a=u.Q(r_a, "kpc"), units="galactic"
        )
        return pot.potential(q, T).ustrip("kpc2/Myr2")

    args = (1.18, 0.92, 0.85, 10.0)
    assert np.isfinite(jax.jit(f)(*args))
    check_grads(f, args, order=2, modes=["rev"], atol=1e-6, rtol=1e-6)

    x32 = u.Q(np.array([8.0, 3.0, 2.0], dtype=np.float32), "kpc")
    pot32 = vogelsberger2008(
        u.Q(np.float32(1e12), "Msun"),
        u.Q(np.float32(10.0), "kpc"),
        a=np.float32(1.18),
        b=np.float32(0.92),
        c=np.float32(0.85),
        units="galactic",
    )
    assert pot32.potential(x32, u.Q(np.float32(0.0), "Gyr")).value.dtype == np.float32


@pytest.mark.parametrize("r_a", [6.0, 1.6])
@pytest.mark.parametrize("xyz", [(4.0, -3.0, 5.0), (0.5, 1.0, -0.4)])
def test_potential_and_gradient_match_mpmath(r_a: float, xyz: tuple) -> None:
    """The potential and gradient agree with an independent mpmath transcription."""
    rs = 2.0
    pot = vogelsberger2008(
        M, u.Q(rs, "kpc"), a=1.18, b=0.92, c=0.85, r_a=u.Q(r_a, "kpc"), units="galactic"
    )
    p = gp.NFWPotential(M, u.Q(rs, "kpc"), units="galactic").params(T)
    gm = mp.mpf(float(p["G"])) * mp.mpf(float(p["m"]))
    norm = mp.sqrt(sum(mp.mpf(v) ** 2 for v in ABC) / 3)

    def phi(x, y, z):
        r_e = mp.sqrt(
            (x * norm / mp.mpf(ABC[0])) ** 2
            + (y * norm / mp.mpf(ABC[1])) ** 2
            + (z * norm / mp.mpf(ABC[2])) ** 2
        )
        r_tilde = (
            (mp.mpf(r_a) + mp.sqrt(x**2 + y**2 + z**2)) * r_e / (mp.mpf(r_a) + r_e)
        )
        return -gm * mp.log(1 + r_tilde / mp.mpf(rs)) / r_tilde

    x = [mp.mpf(v) for v in xyz]
    want_grad = [
        mp.diff(phi, x, tuple(int(i == k) for i in range(3))) for k in range(3)
    ]
    q = u.Q(np.array(xyz), "kpc")
    np.testing.assert_allclose(
        pot.potential(q, T).ustrip("kpc2/Myr2"), float(phi(*x)), rtol=1e-12
    )
    np.testing.assert_allclose(
        pot.gradient(q, T).ustrip("kpc/Myr2"), [float(g) for g in want_grad], rtol=1e-11
    )


@pytest.mark.parametrize(
    ("dtype", "e"),
    [
        (np.float32, 1e-15),
        (np.float32, 1e-20),
        (np.float64, 1e-200),
        (np.float64, 1e-130),
    ],
)
def test_hessian_and_density_finite_a_hair_off_the_origin(dtype, e: float) -> None:
    """The deleted class gave a finite Hessian and density here; so must this."""
    pot = vogelsberger2008(
        u.Q(dtype(1e12), "Msun"),
        u.Q(dtype(10.0), "kpc"),
        a=dtype(1.18),
        b=dtype(0.92),
        c=dtype(0.85),
        units="galactic",
    )
    q = u.Q(np.array([e, e / 2, 0.0], dtype=dtype), "kpc")
    t = u.Q(dtype(0.0), "Gyr")
    assert np.all(np.isfinite(pot.hessian(q, t).ustrip("1/Myr2")))
    assert np.isfinite(pot.density(q, t).ustrip("Msun/kpc3"))


def test_bare_numbers_are_in_the_unit_system() -> None:
    """Bare `m`, `r_s` and `r_a` mean the unit system's units, as for `NFWPotential`."""
    kw = {"a": 1.18, "b": 0.92, "c": 0.85, "units": "galactic"}
    q, t = u.Q([8.0, 1.0, 1.0], "kpc"), u.Q(0.0, "Gyr")
    want = vogelsberger2008(u.Q(1e12, "Msun"), u.Q(10.0, "kpc"), **kw).potential(q, t)
    for args, extra in [
        ((1e12, 10.0), {}),
        ((u.Q(1e12, "Msun"), u.Q(10.0, "kpc")), {"r_a": 10.0}),
    ]:
        got = vogelsberger2008(*args, **kw, **extra).potential(q, t)
        np.testing.assert_allclose(
            got.ustrip("kpc2/Myr2"), want.ustrip("kpc2/Myr2"), rtol=1e-12
        )


def test_dimensionless_quantity_axes() -> None:
    """`a`, `b` and `c` may be dimensionless Quantities, also in percent."""
    q = u.Q([8.0, 1.0, 1.0], "kpc")
    kw = {"units": "galactic"}
    want = vogelsberger2008(M, R_S, a=1.18, b=0.92, c=0.85, **kw).potential(q, T)
    got = vogelsberger2008(
        M, R_S, a=u.Q(118.0, "%"), b=u.Q(0.92, ""), c=u.Q(0.85, ""), **kw
    ).potential(q, T)
    np.testing.assert_allclose(
        got.ustrip("kpc2/Myr2"), want.ustrip("kpc2/Myr2"), rtol=1e-12
    )


@pytest.mark.parametrize("kw", [{}, {"a": 1.18, "b": 0.92, "c": 0.85, "r_a": 10.0}])
def test_float32_inputs_stay_float32_with_python_float_axes(kw: dict) -> None:
    """Float32 `m`, `r_s` and positions give float32 results for any `a, b, c`."""
    pot = vogelsberger2008(
        u.Q(np.float32(1e12), "Msun"),
        u.Q(np.float32(10.0), "kpc"),
        units="galactic",
        **kw,
    )
    q = u.Q(np.array([8.0, 3.0, 2.0], dtype=np.float32), "kpc")
    t = u.Q(np.float32(0.0), "Gyr")
    for out in (
        pot.potential(q, t),
        pot.gradient(q, t),
        pot.hessian(q, t),
        pot.density(q, t),
    ):
        assert out.value.dtype == np.float32


def test_batched_axes_match_one_potential_per_element() -> None:
    """Arrays of `a, b, c` give the same potentials as building each one."""
    a = np.array([1.18, 1.0, 0.7])
    b = np.array([0.92, 1.0, 1.3])
    c = np.array([0.85, 1.0, 1.0])
    x = np.array([[8.0, 3.0, 2.0], [1.0, 2.0, 3.0], [4.0, -1.0, 5.0]])
    batched = vogelsberger2008(M, R_S, a=a, b=b, c=c, units="galactic")
    got = batched.potential(u.Q(x, "kpc"), T).ustrip("kpc2/Myr2")
    want = [
        vogelsberger2008(M, R_S, a=a[i], b=b[i], c=c[i], units="galactic")
        .potential(u.Q(x[i], "kpc"), T)
        .ustrip("kpc2/Myr2")
        for i in range(3)
    ]
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert batched.potential(u.Q(x[0], "kpc"), T).shape == (3,)
