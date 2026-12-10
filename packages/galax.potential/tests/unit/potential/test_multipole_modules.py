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

import galax.potential as gp
import galax.potential._src.builtin.multipole as multipole
import galax.potential._src.builtin.multipoleinner as multipoleinner
import galax.potential._src.builtin.multipoleouter as multipoleouter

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
    lin = gp.params.LinearParameter(
        slope=slope, point_time=u.Q(0, "Myr"), point_value=start
    )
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


def test_inner_value_is_finite_at_the_origin():
    """At r = 0 the value is the l = 0 term and the derivatives are finite."""
    for l_max in (0, 2):
        slm = np.zeros((l_max + 1, l_max + 1))
        slm[0, 0] = 1.0
        if l_max:
            slm[2, 1] = 0.7
        pot = make("inner", slm, np.zeros_like(slm), l_max=l_max)
        p, x0 = pot.params(0.0), jnp.zeros(3)
        want = float(p["G"] * p["m_tot"] / p["r_s"]) / np.sqrt(4 * np.pi)
        np.testing.assert_allclose(multipoleinner.potential(p, x0), want, rtol=1e-12)
        grad = multipoleinner.gradient(p, x0)
        assert jnp.all(jnp.isfinite(grad))
        np.testing.assert_allclose(grad, 0.0, atol=1e-12 * want / float(p["r_s"]))
        assert jnp.all(jnp.isfinite(multipoleinner.hessian(p, x0)))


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


def origin_setup(kind, l, m, l_max=2):
    """Parameters with a coefficient of one at ``(l, m)`` and their scales."""
    s = np.zeros((l_max + 1, l_max + 1))
    s[l, m] = 1.0
    p = make(kind, s, np.zeros_like(s), l_max=l_max).params(0.0)
    scale = float(p["G"] * p["m_tot"] / p["r_s"] ** 3)
    return p, scale, float(p["r_s"])


@pytest.mark.parametrize(("l", "m"), [(1, 0), (1, 1), (2, 0), (2, 1), (2, 2)])
def test_inner_derivatives_at_a_small_offset_are_the_closed_forms(l, m):
    """At 1e-3 r_s in each coordinate the gradient and Hessian are right."""
    with jax.enable_x64(True):  # noqa: FBT003
        p, scale, r_s = origin_setup("inner", l, m)
        x = jnp.full(3, 1e-3 * r_s)
        if l == 1:
            np.testing.assert_allclose(
                multipoleinner.gradient(p, x),
                np.array(GRADIENT[l, m]) * scale * r_s,
                rtol=1e-9,
                atol=1e-9 * scale * r_s,
            )
        else:
            np.testing.assert_allclose(
                multipoleinner.hessian(p, x),
                HESSIAN[l, m] * scale,
                rtol=1e-9,
                atol=1e-9 * scale,
            )


def test_inner_hessian_at_the_exact_origin_is_wrong_for_now():
    """Document the current behaviour, which is not a contract.

    At r = 0 the direction is floored, so the inner Hessian is not the tidal
    tensor in float64 and is NaN in float32. The vacuum-multipoles fix changes
    this, and then this test changes with it.
    """
    with jax.enable_x64(True):  # noqa: FBT003
        p, scale, _ = origin_setup("inner", 2, 0)
        got = np.asarray(multipoleinner.hessian(p, jnp.zeros(3)))
        assert not np.allclose(got, HESSIAN[2, 0] * scale, rtol=1e-3, atol=0)
    with jax.enable_x64(False):  # noqa: FBT003
        p32 = jax.tree.map(lambda a: np.asarray(a, dtype="float32"), p)
        assert jnp.all(jnp.isnan(multipoleinner.hessian(p32, jnp.zeros(3, "float32"))))


def test_outer_and_combined_are_not_meaningful_at_the_exact_origin():
    """Document the current behaviour at r = 0, which is not a contract.

    The radius is floored, so the values are huge or NaN. The vacuum-multipoles
    fix changes this, and then this test changes with it.
    """
    with jax.enable_x64(True):  # noqa: FBT003
        x0 = jnp.zeros(3)
        for l_max in (0, 1, 2):
            s = np.zeros((l_max + 1, l_max + 1))
            s[0, 0] = 1.0
            z = np.zeros_like(s)
            outer = make("outer", s, z, l_max=l_max).params(0.0)
            value = multipoleouter.potential(outer, x0)
            assert jnp.isnan(value) or value > 1e100
            assert jnp.all(jnp.isnan(multipoleouter.gradient(outer, x0)))
            assert jnp.all(jnp.isnan(multipoleouter.hessian(outer, x0)))
            # Inner tables only: the zero outer tables still give NaN, except
            # for the value at l_max = 0, the l = 0 constant.
            inner = make("", z, z, s, z, l_max=l_max).params(0.0)
            value = multipole.potential(inner, x0)
            assert jnp.isnan(value) == (l_max > 0)
            assert jnp.all(jnp.isnan(multipole.gradient(inner, x0)))
            assert jnp.all(jnp.isnan(multipole.hessian(inner, x0)))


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


def test_a_table_of_the_wrong_shape_is_clamped_by_the_kernel():
    """A ``(5, 3)`` table is read as ``l_max = 4``, with columns 3 and 4 clamped."""
    rng = np.random.default_rng(5)
    slm, tlm = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
    pot = make("inner", tril(rng, 3), tril(rng, 3), l_max=2)
    p = {**pot.params(0.0), "Slm": jnp.asarray(slm), "Tlm": jnp.asarray(tlm)}
    padded = {
        **p,
        "Slm": jnp.asarray(slm[:, [0, 1, 2, 2, 2]]),
        "Tlm": jnp.asarray(tlm[:, [0, 1, 2, 2, 2]]),
    }
    x = jnp.asarray(XYZ)
    np.testing.assert_allclose(
        multipoleinner.potential(p, x),
        multipoleinner.potential(padded, x),
        rtol=1e-13,
    )
