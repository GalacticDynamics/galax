"""Tests for the multipole classes and their private kernels.

The kernels are the functions in `galax.potential._src.builtin.multipoleinner`,
`multipoleouter` and `multipole`, which the classes call. They are not a public
module. These tests pin the multipole-specific properties: single terms against
``mpmath.spherharm``, the degree read from the coefficient shape and the shape
check of the class, the shared zero density and Laplacian, the unit conversion
and the time dependence of the class, the z axis and the origin, and batches.
"""

import inspect

import jax
import mpmath as mp
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

import galax.potential as gp
import galax.potential._src.builtin.multipole as multipole
import galax.potential._src.builtin.multipoleinner as multipoleinner
import galax.potential._src.builtin.multipoleouter as multipoleouter
from galax.potential._src.builtin.multipole_profile.interp import (
    time_interpolated_parameter,
)

M = u.Q(1e12, "Msun")
RS = u.Q(5, "kpc")
KW = {"m_tot": M, "r_s": RS, "units": "galactic"}

# A point off the axes, in kpc.
XYZ = np.array([3.0, -2.0, 4.5])
TERMS = [(0, 0), (1, 0), (1, 1), (2, 1)]
L_MAX = 3
KERNELS = {"inner": multipoleinner, "outer": multipoleouter, "": multipole}
CLASSES = {"inner": gp.MultipoleInnerPotential, "outer": gp.MultipoleOuterPotential}


def make(kind, s, t, i_s=None, i_t=None, l_max=L_MAX, units="galactic"):
    """Build the class of ``kind``: ``"inner"``, ``"outer"`` or ``""`` (combined).

    The inner and outer classes take the tables ``s`` and ``t``. The combined
    class takes ``s`` and ``t`` as its outer tables and ``i_s``, ``i_t`` as its
    inner tables.
    """
    if kind == "":
        return gp.MultipolePotential(
            l_max=l_max, ISlm=i_s, ITlm=i_t, OSlm=s, OTlm=t, **{**KW, "units": units}
        )
    return CLASSES[kind](l_max=l_max, Slm=s, Tlm=t, **{**KW, "units": units})


def tril(rng, n):
    """Return a random lower-triangular ``(n, n)`` table."""
    return np.tril(rng.normal(size=(n, n)))


def table(l: int, m: int, value: float = 1.0) -> np.ndarray:
    """Return an ``(L_MAX + 1, L_MAX + 1)`` table, zero except at ``[l, m]``."""
    out = np.zeros((L_MAX + 1, L_MAX + 1))
    out[l, m] = value
    return out


def spherharm(l: int, m: int, xyz: np.ndarray) -> tuple[float, float, float]:
    """``(r, Re Y_l^m, Im Y_l^m)`` from mpmath at the position ``xyz``."""
    r = float(np.linalg.norm(xyz))
    theta, phi = float(np.arccos(xyz[2] / r)), float(np.arctan2(xyz[1], xyz[0]))
    y = mp.spherharm(l, m, theta, phi)
    return r, float(y.real), float(y.imag)


@pytest.mark.parametrize(("l", "m"), TERMS)
@pytest.mark.parametrize("which", ["S", "T"])
@pytest.mark.parametrize("kind", ["inner", "outer"])
def test_single_term_matches_mpmath(l, m, which, kind):
    zero = np.zeros((L_MAX + 1, L_MAX + 1))
    one = table(l, m)
    slm, tlm = (one, zero) if which == "S" else (zero, one)
    pot = make(kind, slm, tlm)
    module = KERNELS[kind]
    p = pot.params(0.0)

    r, re, im = spherharm(l, m, XYZ)
    s = r / p["r_s"]
    radial = s**l if kind == "inner" else s ** (-(l + 1))
    want = p["G"] * p["m_tot"] / p["r_s"] * radial * (re if which == "S" else im)

    np.testing.assert_allclose(module.potential(p, jnp.asarray(XYZ)), want, rtol=1e-12)
    np.testing.assert_allclose(
        pot.potential(u.Q(XYZ, "kpc"), 0.0).value, want, rtol=1e-12
    )


def test_combined_term_is_the_sum_of_inner_and_outer():
    ins = (table(2, 1, 0.7), table(2, 1, -0.4))  # off-diagonal: [l, m] != [m, l]
    out = (table(2, 0, 1.3), table(3, 2, 0.2))
    both = make("", out[0], out[1], ins[0], ins[1])
    inner = make("inner", *ins)
    outer = make("outer", *out)
    x = jnp.asarray(XYZ)
    got = multipole.potential(both.params(0.0), x)
    want = multipoleinner.potential(inner.params(0.0), x) + (
        multipoleouter.potential(outer.params(0.0), x)
    )
    np.testing.assert_allclose(got, want, rtol=1e-13)


def test_l_max_comes_from_the_shape():
    """Tables padded to ``(5, 5)`` act like a class built with ``l_max = 2``."""
    rng = np.random.default_rng(3)
    slm, tlm = tril(rng, 3), tril(rng, 3)
    x = jnp.asarray(XYZ)
    # Zero rows and columns beyond l = 2 change nothing.
    small = gp.MultipoleInnerPotential(l_max=2, Slm=slm, Tlm=tlm, **KW)
    padded = {**small.params(0.0)}
    for k in ("Slm", "Tlm"):
        padded[k] = jnp.zeros((5, 5)).at[:3, :3].set(padded[k])
    np.testing.assert_allclose(
        multipoleinner.potential(padded, x),
        small.potential(u.Q(XYZ, "kpc"), 0.0).value,
        rtol=1e-13,
    )


@pytest.mark.parametrize("l_max", [0, 1, 4])
def test_class_equals_kernel_for_any_l_max(l_max):
    """A kernel given ``(l_max + 1, l_max + 1)`` tables equals the class."""
    rng = np.random.default_rng(l_max)
    slm, tlm = tril(rng, l_max + 1), tril(rng, l_max + 1)
    pot = make("inner", slm, tlm, l_max=l_max)
    p = pot.params(0.0)
    np.testing.assert_allclose(
        multipoleinner.potential(p, jnp.asarray(XYZ)),
        pot.potential(u.Q(XYZ, "kpc"), 0.0).value,
        rtol=1e-14,
    )
    if l_max > 0:
        # Dropping the highest degree from the tables changes the value.
        short = {**p, "Slm": p["Slm"][:l_max, :l_max], "Tlm": p["Tlm"][:l_max, :l_max]}
        assert multipoleinner.potential(short, jnp.asarray(XYZ)) != (
            multipoleinner.potential(p, jnp.asarray(XYZ))
        )


@pytest.mark.parametrize(
    ("cls", "names"),
    [
        (gp.MultipoleInnerPotential, ("Slm", "Tlm")),
        (gp.MultipoleOuterPotential, ("Slm", "Tlm")),
        (gp.MultipolePotential, ("ISlm", "ITlm", "OSlm", "OTlm")),
    ],
    ids=["inner", "outer", "multipole"],
)
def test_wrong_shape_is_rejected_by_the_class(cls, names):
    """Each table is checked: one table of the wrong shape is enough."""
    for bad in names:
        tables = {n: np.zeros((5, 5) if n == bad else (4, 4)) for n in names}
        with pytest.raises(Exception, match="shape"):
            cls(l_max=3, **tables, **KW)


def test_density_is_one_shared_function():
    assert multipoleinner.density is multipole.density
    assert multipoleouter.density is multipole.density
    out = multipole.density({}, jnp.asarray(XYZ))
    assert out.shape == ()
    assert out == 0.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(3,), (4, 3), (0, 3)])
def test_density_keeps_shape_and_dtype(dtype, shape):
    xyz = jnp.zeros(shape, dtype=dtype)
    for module in (multipole, multipoleinner, multipoleouter):
        out = module.density({}, xyz)
        assert out.shape == shape[:-1]
        assert out.dtype == dtype


def _pot(kind):
    ones = table(1, 1)
    return make(kind, ones, ones, ones, ones)


@pytest.mark.parametrize("kind", ["inner", "outer", ""])
def test_class_converts_the_length_unit(kind):
    """``_potential`` strips positions in the unit system of the class.

    The public ``potential`` converts first, so call the private method, which
    is what gets a position in another length unit.
    """
    pot = _pot(kind)
    kpc = pot._potential(u.Q(XYZ, "kpc"), 0.0)
    for x in (
        u.Q(np.asarray(XYZ) * 1000, "pc"),
        u.Q(np.asarray(XYZ) * 3.0856775814913673e19, "m"),
    ):
        np.testing.assert_allclose(pot._potential(x, 0.0), kpc, rtol=1e-12)


@pytest.mark.parametrize("kind", ["inner", "outer", ""])
def test_laplacian_is_exactly_zero(kind):
    pot = _pot(kind)
    module = KERNELS[kind]
    out = module.laplacian(pot.params(0.0), jnp.asarray(XYZ))
    assert out.shape == ()
    assert out == 0.0
    assert pot.laplacian(u.Q(XYZ, "kpc"), 0.0) == 0.0


@pytest.mark.parametrize("kind", ["inner", "outer", ""])
def test_gradient_on_the_z_axis(kind):
    """On the z axis the (1, 1) terms have a closed-form gradient.

    ``Re Y_1^1 = -k sin(theta) cos(phi)`` and ``Im Y_1^1 = -k sin(theta)
    sin(phi)`` with ``k = sqrt(3/8 pi)``, so the inner term is ``-k x`` and
    ``-k y`` times ``G m / r_s^2``, uniform, and the outer term is ``-k x / r^3``
    and ``-k y / r^3`` times ``G m r_s``. Slm = 1 and Tlm = 0.5 (at ``[1, 1]``).
    """
    ones = table(1, 1)
    pot = make(kind, ones, 0.5 * ones, ones, 0.5 * ones)
    module = KERNELS[kind]
    p = pot.params(0.0)
    k = np.sqrt(3 / (8 * np.pi))
    gm = float(p["G"] * p["m_tot"])
    r_s = float(p["r_s"])
    for z in (0.5, 3.0, -4.0):
        scale = 0.0
        if kind in ("inner", ""):
            scale += gm / r_s**2
        if kind in ("outer", ""):
            scale += gm * r_s / abs(z) ** 3
        want = -k * scale * np.array([1.0, 0.5, 0.0])
        x = jnp.array([0.0, 0.0, z])
        got = module.gradient(p, x)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14 * abs(want).max())
        np.testing.assert_allclose(
            pot.gradient(x, 0.0), want, rtol=1e-12, atol=1e-14 * abs(want).max()
        )
        # The inner (1, 1) terms are linear, so their Hessian is zero. The outer
        # terms are ``-k C x / r^3`` and ``-k C y / r^3`` with ``C = G m r_s``,
        # with the mixed derivative ``3 k C z / |z|^5`` at x = y = 0.
        h = 0.0
        if kind in ("outer", ""):
            h = 3 * k * gm * r_s * z / abs(z) ** 5
        hess = np.zeros((3, 3))
        hess[0, 2] = hess[2, 0] = h
        hess[1, 2] = hess[2, 1] = 0.5 * h
        np.testing.assert_allclose(
            module.hessian(p, x), hess, rtol=1e-10, atol=1e-10 * gm / r_s**3
        )


def test_inner_dipole_gradient_is_the_closed_form():
    """``Re Y_1^0 = sqrt(3/4 pi) cos(theta)`` makes the (1, 0) term ``∝ z``."""
    pot = gp.MultipoleInnerPotential(
        l_max=L_MAX, Slm=table(1, 0), Tlm=table(0, 0, 0), **KW
    )
    p = pot.params(0.0)
    want = p["G"] * p["m_tot"] / p["r_s"] ** 2 * np.sqrt(3 / (4 * np.pi))
    for xyz in ([0.0, 0.0, 2.0], [1.0, -2.0, 3.0]):
        got = multipoleinner.gradient(p, jnp.array(xyz))
        np.testing.assert_allclose(got, [0.0, 0.0, want], rtol=1e-12, atol=1e-14 * want)


@pytest.mark.parametrize("kind", ["inner", "outer", ""])
def test_batch_equals_per_point(kind):
    rng = np.random.default_rng(7)
    c = [tril(rng, L_MAX + 1) for _ in range(4)]
    pot = make(kind, c[0], c[1], c[2], c[3])
    module = KERNELS[kind]
    p = pot.params(0.0)

    xyz = jnp.asarray(rng.normal(size=(7, 3)) * 4.0)
    batch = module.potential(p, xyz)
    assert batch.shape == (7,)
    each = jnp.stack([module.potential(p, x) for x in xyz])
    np.testing.assert_allclose(batch, each, rtol=1e-13)
    np.testing.assert_allclose(
        jax.vmap(module.potential, (None, 0))(p, xyz), each, rtol=1e-13
    )

    deep = xyz.reshape(7, 1, 3)[:, [0, 0]]
    assert module.potential(p, deep).shape == (7, 2)
    assert module.potential(p, jnp.zeros((0, 3))).shape == (0,)


@pytest.mark.parametrize("kind", ["inner", "outer", ""])
def test_class_follows_a_time_dependent_table(kind):
    """The class passes the parameters at ``t``, not at 0, to the kernel."""
    slope = u.Q(table(2, 1, 0.1), "1 / Myr")
    start = u.Q(table(2, 1), "")
    lin = gp.params.Linear(slope=slope, point_time=u.Q(0, "Myr"), point_value=start)
    ones = table(1, 1)
    pot = make(kind, lin, ones, lin, ones)
    module = KERNELS[kind]
    x, t = u.Q(XYZ, "kpc"), u.Q(5.0, "Myr")

    p0, p5 = pot.params(0.0), pot.params(t)
    assert not np.allclose(
        module.potential(p0, jnp.asarray(XYZ)), module.potential(p5, jnp.asarray(XYZ))
    )
    np.testing.assert_allclose(
        pot.potential(x, t).value, module.potential(p5, jnp.asarray(XYZ)), rtol=1e-13
    )


def test_inner_value_at_the_origin_is_the_monopole():
    """At r = 0 the value is the l = 0 term."""
    for l_max in (0, 2):
        slm = np.zeros((l_max + 1, l_max + 1))
        slm[0, 0] = 1.0
        if l_max:
            slm[2, 1] = 0.7
        pot = make("inner", slm, np.zeros_like(slm), l_max=l_max)
        p, x0 = pot.params(0.0), jnp.zeros(3)
        want = float(p["G"] * p["m_tot"] / p["r_s"]) / np.sqrt(4 * np.pi)
        np.testing.assert_allclose(multipoleinner.potential(p, x0), want, rtol=1e-12)


# The closed forms of the inner terms with a coefficient of one, in units of
# G m_tot / r_s**2 for the gradient and G m_tot / r_s**3 for the Hessian. They
# are Re Y_l^m times s**l, with the Condon-Shortley phase.
C10, C11 = np.sqrt(3 / (4 * np.pi)), np.sqrt(3 / (8 * np.pi))
C20, C21 = np.sqrt(5 / (16 * np.pi)), np.sqrt(15 / (8 * np.pi))
C22 = np.sqrt(15 / (2 * np.pi)) / 4
GRADIENT = {(1, 0): [0, 0, C10], (1, 1): [-C11, 0, 0]}
HESSIAN = {
    (2, 0): C20 * np.diag([-2.0, -2.0, 4.0]),
    (2, 1): -C21
    * (np.eye(3)[[0]].T @ np.eye(3)[[2]] + np.eye(3)[[2]].T @ np.eye(3)[[0]]),
    (2, 2): 2 * C22 * np.diag([1.0, -1.0, 0.0]),
}


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize(("l", "m"), [(1, 0), (1, 1), (2, 0), (2, 1), (2, 2)])
def test_inner_derivatives_at_the_exact_origin_are_the_closed_forms(l, m, dtype):
    """At r = 0 the gradient and Hessian are the closed forms, in both dtypes."""
    s = np.zeros((3, 3))
    s[l, m] = 1.0
    pot = make("inner", s, np.zeros_like(s), l_max=2)
    rtol = 1e-12 if dtype == "float64" else 1e-5
    with jax.enable_x64(dtype == "float64"):
        p = jax.tree.map(lambda a: jnp.asarray(a, dtype=dtype), pot.params(0.0))
        x0 = jnp.zeros(3, dtype)
        scale = float(p["G"] * p["m_tot"] / p["r_s"] ** 3)
        r_s = float(p["r_s"])
        assert multipoleinner.potential(p, x0) == 0
        if l == 1:
            got, want = (
                multipoleinner.gradient(p, x0),
                np.array(GRADIENT[l, m]) * scale * r_s,
            )
            np.testing.assert_allclose(got, want, rtol=rtol, atol=rtol * scale * r_s)
            np.testing.assert_array_equal(multipoleinner.hessian(p, x0), 0)
        else:
            np.testing.assert_array_equal(multipoleinner.gradient(p, x0), 0)
            got, want = multipoleinner.hessian(p, x0), HESSIAN[l, m] * scale
            np.testing.assert_allclose(got, want, rtol=rtol, atol=rtol * scale)
        assert got.dtype == dtype


@pytest.mark.parametrize("kind", ["inner", "outer", ""])
def test_class_batch_of_times_equals_per_point(kind):
    """A batch of times gives ``(B, L, L)`` tables, read as ``[..., l, m]``."""
    rng = np.random.default_rng(11)
    knots = u.Q(np.linspace(0.0, 10.0, 5), "Myr")
    tab = time_interpolated_parameter(
        knots, u.Q(np.stack([tril(rng, L_MAX + 1) for _ in knots]), "")
    )
    ones = table(1, 1)
    pot = make(kind, tab, ones, tab, ones)
    xyz = u.Q(rng.normal(size=(4, 3)) * 4.0, "kpc")
    t = u.Q(np.array([0.0, 1.0, 2.5, 7.0]), "Myr")
    unit = pot.units["specific energy"]
    batch = u.ustrip(AllowValue, unit, pot.potential(xyz, t))
    each = [
        u.ustrip(AllowValue, unit, pot.potential(x, ti))
        for x, ti in zip(xyz, t, strict=True)
    ]
    np.testing.assert_allclose(batch, each, rtol=1e-13)


# 1.5e20 is 5 kpc in metres; r_s = 0.5 with m_tot = 10 has G m_tot / r_s = 20.
@pytest.mark.parametrize(("r_s", "m_tot"), [(5.0, 1.0), (1.5e20, 1.0), (0.5, 10.0)])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_zero_outer_tables_add_nothing_near_the_origin(dtype, r_s, m_tot):
    """Near r = 0 zero outer tables still give the inner expansion, not NaN.

    This holds for position derivatives of every order; the third is checked.

    The tables have a batch of two times, and the points are at the origin and
    at 1e-9 r_s, where the derivatives of s**-(l+1) overflow float32.
    """
    rng = np.random.default_rng(13)
    tables = np.stack([tril(rng, 4) for _ in range(2)])
    with jax.enable_x64(dtype == "float64"):
        inner = jnp.asarray(tables, dtype=dtype)
        zero = jnp.zeros_like(inner)
        one = jnp.asarray(1.0, dtype=dtype)
        r_s = jnp.asarray(r_s, dtype=dtype)
        m_tot = jnp.asarray(m_tot, dtype=dtype)
        p_in = {"G": one, "m_tot": m_tot, "r_s": r_s, "Slm": inner, "Tlm": inner}
        p = {**p_in, "ISlm": inner, "ITlm": inner, "OSlm": zero, "OTlm": zero}
        xyz = jnp.asarray([[0.0, 0.0, 0.0], [1e-9, 0.0, 0.0]], dtype=dtype) * p["r_s"]
        rtol = 1e-12 if dtype == "float64" else 1e-5
        # Without vmap, on (2, L, L) tables whose second time has an outer term:
        # the zero mask is per time, so the first time is still the inner sum
        # and the second keeps its s**-1 = 1e9 monopole.
        mixed = {**p, "OSlm": zero.at[1, 0, 0].set(1)}
        got = multipole.potential(mixed, xyz)
        want = multipoleinner.potential(p_in, xyz)
        np.testing.assert_allclose(got[0], want[0], rtol=rtol)
        assert got[1] > 1e8 / r_s
        axes = {k: 0 if k.endswith("lm") else None for k in p}
        in_axes = {k: axes[k] for k in p_in}
        for name in ("potential", "gradient", "hessian", "third"):
            fn = {
                m: jax.jacfwd(m.hessian, argnums=1)
                if name == "third"
                else getattr(m, name)
                for m in (multipole, multipoleinner)
            }
            got = jax.vmap(fn[multipole], (axes, 0))(p, xyz)
            want = jax.vmap(fn[multipoleinner], (in_axes, 0))(p_in, xyz)
            assert jnp.all(jnp.isfinite(got)), name
            atol = rtol * float(jnp.abs(want).max())
            np.testing.assert_allclose(got, want, rtol=rtol, atol=atol, err_msg=name)


@pytest.mark.parametrize("scale", [1.0, 1e-30])
def test_gradient_wrt_zero_outer_tables(scale):
    """The gradient wrt zero outer tables is s**-(l+1) Y_l^m, near r = 0 too."""
    z = np.zeros((L_MAX + 1, L_MAX + 1))
    p = make("", z, z, table(1, 1), z).params(0.0)
    xyz = XYZ * scale
    grad = jax.grad(lambda o: multipole.potential({**p, "OSlm": o}, xyz))(p["OSlm"])
    for l, m in TERMS:
        r, re, _ = spherharm(l, m, xyz)
        want = p["G"] * p["m_tot"] / p["r_s"] * (r / p["r_s"]) ** (-l - 1) * re
        np.testing.assert_allclose(grad[l, m], want, rtol=1e-12)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_second_derivatives_wrt_zero_outer_tables_near_the_origin(dtype):
    """Mixed second derivatives wrt zero outer tables are right near r = 0.

    The potential is linear in the outer tables, so these derivatives at zero
    tables equal those at non-zero tables, here at s = 1e-4.
    """
    with jax.enable_x64(dtype == "float64"):
        z = jnp.zeros((L_MAX + 1, L_MAX + 1), dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        p = {
            "G": one,
            "m_tot": one,
            "r_s": one,
            "ISlm": z.at[0, 0].set(1),
            "ITlm": z,
            "OTlm": z,
        }
        xyz = jnp.asarray(XYZ, dtype=dtype) * 1e-4 / np.linalg.norm(XYZ)

        def mixed(o):
            by_x = jax.jacrev(lambda o: multipole.gradient({**p, "OSlm": o}, xyz))(o)
            by_r_s = jax.jacfwd(
                lambda r_s: jax.grad(
                    lambda o: multipole.potential({**p, "OSlm": o, "r_s": r_s}, xyz)
                )(o)
            )(one)
            return by_x, by_r_s

        for got, want in zip(mixed(z), mixed(jnp.tril(z + 1)), strict=True):
            np.testing.assert_allclose(
                got, want, rtol=1e-5, atol=1e-5 * jnp.abs(want).max()
            )


def test_nonzero_outer_tables_near_the_origin_match_float64():
    """Non-zero outer tables near r = 0 give a finite float32 gradient.

    At s = 3.3e-8 the gradient is large but finite in float32 and matches
    float64. The Hessian there, up to about 8e38, overflows float32, so only the
    gradient is checked.
    """
    rng = np.random.default_rng(2)
    outer = np.tril(rng.normal(size=(3, 3))) * 100
    unit = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])

    def grad(dtype):
        with jax.enable_x64(dtype == "float64"):
            z = jnp.zeros((3, 3), dtype=dtype)
            one = jnp.asarray(1.0, dtype=dtype)
            p = {
                "G": one,
                "m_tot": one,
                "r_s": 2 * one,
                "ISlm": z,
                "ITlm": z,
                "OSlm": jnp.asarray(outer, dtype=dtype),
                "OTlm": z,
            }
            xyz = jnp.asarray(6.56e-8 * unit, dtype=dtype)
            return np.asarray(multipole.gradient(p, xyz), float)

    got, want = grad("float32"), grad("float64")
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, want, rtol=1e-5)


def test_outer_table_derivative_of_the_gradient_at_large_prefactor():
    """d(gradient)/d(OSlm) in float32 is finite for G m / r_s = 1e33.

    With r_s = 1e-5 and s = 30 the true values are about 3e34. It overflows
    once G m / r_s**2 reaches about 1e38 (1e33 for G m / r_s here), a
    documented limit of the class.
    """
    unit = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])

    def jac(dtype):
        with jax.enable_x64(dtype == "float64"):
            z = jnp.zeros((3, 3), dtype=dtype)
            c = lambda v: jnp.asarray(v, dtype=dtype)
            p = {
                "G": c(1e28),
                "m_tot": c(1.0),
                "r_s": c(1e-5),
                "ISlm": z,
                "ITlm": z,
                "OSlm": z.at[0, 0].set(1),
                "OTlm": z,
            }
            xyz = c(30 * 1e-5 * unit)
            fn = lambda o: multipole.gradient({**p, "OSlm": o}, xyz)
            return np.asarray(jax.jacrev(fn)(p["OSlm"]), float)

    got, want = jac("float32"), jac("float64")
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5 * np.abs(want).max())


@pytest.mark.parametrize("name", ["gradient", "hessian"])
@pytest.mark.parametrize("kind", ["inner", "outer", ""])
def test_gradient_and_hessian_signature_is_one_point(kind, name):
    """``help()`` shows a single point, ``xyz: Real[Array, '3']``."""
    fn = getattr(KERNELS[kind], name)
    annotation = inspect.signature(fn).parameters["xyz"].annotation
    assert "batch" not in str(annotation)
    assert "'3'" in str(annotation)


@pytest.mark.parametrize("kind", ["inner", "outer", ""])
def test_class_uses_its_own_unit_system(kind):
    """In SI the class gives the kernel's value at the position in metres."""
    ones = table(1, 1)
    pot = make(kind, ones, ones, ones, ones, units="si")
    module = KERNELS[kind]
    kpc_in_m = u.Q(1.0, "kpc").uconvert("m").value
    want = module.potential(pot.params(0.0), jnp.asarray(XYZ) * kpc_in_m)
    np.testing.assert_allclose(pot._potential(u.Q(XYZ, "kpc"), 0.0), want, rtol=1e-12)


@pytest.mark.parametrize("table_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
@pytest.mark.parametrize("kind", ["inner", "outer", ""])
def test_density_and_potential_dtypes_follow_the_class(kind, dtype, table_dtype):
    """With x64 on, the module functions give the dtype of the class results."""
    ones = table(1, 1).astype(table_dtype)
    pot = make(kind, ones, ones, ones, ones)
    module = KERNELS[kind]
    p = pot.params(0.0)
    x = jnp.asarray(np.array([3, -2, 4]).astype(dtype))
    for name in ("potential", "density", "laplacian"):
        want = getattr(pot, name)(u.Q(x, "kpc"), 0.0).value.dtype
        assert getattr(module, name)(p, x).dtype == want, name


def test_density_of_integer_positions_is_float():
    """Without parameters to promote with, an integer position gives a float."""
    out = multipole.density({}, jnp.asarray([3, -2, 4]))
    assert jnp.issubdtype(out.dtype, jnp.floating)


@pytest.mark.parametrize("module", [multipoleinner, multipoleouter])
def test_a_table_with_fewer_columns_than_rows_raises(module):
    """A ``(5, 3)`` table raises, in the value and in its derivatives."""
    rng = np.random.default_rng(5)
    p = {
        "G": jnp.asarray(1.0),
        "m_tot": jnp.asarray(1.0),
        "r_s": jnp.asarray(1.0),
        "Slm": jnp.asarray(rng.normal(size=(5, 3))),
        "Tlm": jnp.asarray(rng.normal(size=(5, 3))),
    }
    x = jnp.asarray(XYZ)
    for fn in (module.potential, jax.grad(module.potential, argnums=1)):
        with pytest.raises(ValueError, match="columns"):
            fn(p, x)


@pytest.mark.parametrize("module", [multipoleinner, multipoleouter])
def test_narrow_tables_match_float64_tables(module):
    """Integer and float32 tables give float64 results, as float64 tables do."""
    S = np.zeros((3, 3), dtype=int)
    S[1, 0] = S[2, 1] = S[2, 2] = 1
    p = {
        "G": jnp.asarray(1.0),
        "m_tot": jnp.asarray(1.0),
        "r_s": jnp.asarray(0.7),
        "Slm": jnp.asarray(S),
        "Tlm": jnp.asarray(S[::-1]),
    }
    pf = {**p, "Slm": p["Slm"].astype(float), "Tlm": p["Tlm"].astype(float)}
    p32 = {
        **p,
        "Slm": p["Slm"].astype(jnp.float32),
        "Tlm": p["Tlm"].astype(jnp.float32),
    }
    x = jnp.asarray(XYZ)
    for name in ("potential", "gradient", "hessian"):
        fn = getattr(module, name)
        np.testing.assert_allclose(fn(p, x), fn(pf, x), rtol=1e-14, err_msg=name)
        np.testing.assert_allclose(fn(p32, x), fn(pf, x), rtol=1e-14, err_msg=name)
    # float32 tables and positions with a float64 r_s: d/dr_s is float64-accurate
    x32 = x.astype(jnp.float32)
    r_s = jnp.asarray(0.7, dtype=jnp.float64)  # not weakly typed
    d_rs = jax.grad(lambda r, params: module.potential({**params, "r_s": r}, x32))
    np.testing.assert_allclose(d_rs(r_s, p32), d_rs(r_s, pf), rtol=1e-14)


@pytest.mark.parametrize("l", [1, 2])
def test_outer_terms_at_negative_scale_radius(l):
    """With r_s -> -r_s a degree-l outer term picks up (-1)**l, as the formula."""
    S = np.zeros((3, 3))
    S[l, 1] = 1.0
    p = {
        "G": jnp.asarray(1.0),
        "m_tot": jnp.asarray(1.0),
        "r_s": jnp.asarray(0.7),
        "Slm": jnp.asarray(S),
        "Tlm": jnp.asarray(S),
    }
    x = jnp.asarray(XYZ)
    neg = {**p, "r_s": -p["r_s"]}
    np.testing.assert_allclose(
        multipoleouter.potential(neg, x),
        (-1) ** l * multipoleouter.potential(p, x),
        rtol=1e-14,
    )
