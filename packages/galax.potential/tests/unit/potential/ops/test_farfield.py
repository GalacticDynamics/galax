"""Tests for `galax.potential.ops.FarField`."""

import copy
import dataclasses
import pickle
import sys

import equinox as eqx
import jax
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import coordinax as cx
import dataclassish
import quaxed.numpy as jnp
import unxt as u
from xmmutablemap import ImmutableMap

import galax.potential as gp
from galax.potential._src.base import default_constants

UNITS = "galactic"
G = float(u.ustrip("kpc3 / (Msun Myr2)", default_constants["G"]))
T0 = jnp.asarray(0.0)
M = 1e10  # Msun
ABC = (3.0, 2.0, 1.0)  # kpc, the ellipsoid's semi-axes


class Ellipsoid(gp.AbstractDensity):
    """Mass ``M (1 + growth t)`` with density (1 - q)^4 inside q < 1.

    ``q = sum (y_i / a_i)^2`` in the body frame ``y = (x - offset) @ rot``. It
    is smooth at its edge, which a sharp edge would not be: a uniform ellipsoid
    limits a grid quadrature to about 1e-4. Its second moments in the body
    frame are int rho y_i^2 = M a_i^2 / 13.
    """

    rot: tuple = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    offset: tuple = (0.0, 0.0, 0.0)
    growth: float = 0.0  # per Myr
    units: u.AbstractUnitSystem = eqx.field(
        default=u.unitsystem(UNITS), converter=u.unitsystem, static=True
    )

    def _density(self, xyz, t, /):
        a, b, c = ABC
        y = (xyz - jnp.asarray(self.offset)) @ jnp.asarray(self.rot)
        q = (y[..., 0] / a) ** 2 + (y[..., 1] / b) ** 2 + (y[..., 2] / c) ** 2
        rho0 = M * (1 + self.growth * t) / (4 * np.pi * a * b * c * 128 / 3465)
        return jnp.where(q < 1, rho0 * (1 - q) ** 4, 0.0)


def _mono_quad(x: np.ndarray, o: np.ndarray, rot: np.ndarray) -> float:
    """Monopole and quadrupole of the ellipsoid about its own centre ``o``.

    The traceless quadrupole is Q = (M/13) diag(2a^2 - b^2 - c^2, ...) in the
    body frame, R Q R^T in the world frame, and its potential is
    -G Q_ij d_i d_j / (2 r^5) with d = x - o.
    """
    a, b, c = ABC
    Q = M / 13 * np.diag([2 * a**2 - b**2 - c**2, 2 * b**2 - a**2 - c**2,
                          2 * c**2 - a**2 - b**2])  # fmt: skip
    Q = rot @ Q @ rot.T
    d = x - o
    r = np.linalg.norm(d)
    return -G * M / r - G * (d @ Q @ d) / (2 * r**5)


POINTS = [[0.0, 0.0, 30.0], [20.0, -15.0, 10.0], [-8.0, 25.0, -12.0]]


@pytest.mark.parametrize("x", POINTS)
def test_two_point_masses(x: list[float]) -> None:
    """Masses m at +-a on z: monopole plus quadrupole, to round-off at l_max=2."""
    a, m = 2.0, 1e9
    far = gp.ops.FarField.from_particles(
        u.Q([[0, 0, a], [0, 0, -a]], "kpc"), u.Q([m, m], "Msun"), l_max=2, units=UNITS
    )
    xv = np.asarray(x)
    r = np.linalg.norm(xv)
    p2 = (3 * (xv[2] / r) ** 2 - 1) / 2
    want = -2 * G * m / r - 2 * G * m * a**2 * p2 / r**3
    got = float(far.potential(jnp.asarray(xv), T0))
    assert got == pytest.approx(want, rel=1e-13)


def test_random_particles() -> None:
    """Every (l, m), odd l and sin(m phi) included, against direct summation."""
    rng = np.random.default_rng(0)
    c = np.array([5.0, -3.0, 2.0])
    xyz = c + rng.uniform(-3, 3, (40, 3))  # within 5.2 kpc of c
    m = rng.uniform(1e8, 1e9, 40)
    far = gp.ops.FarField.from_particles(
        u.Q(xyz, "kpc"), u.Q(m, "Msun"), l_max=6, units=UNITS, center=u.Q(c, "kpc")
    )
    T = np.asarray(far.base_potential.Tlm(T0))
    assert np.abs(T).max() > 0  # the test reaches the sin(m phi) terms
    x = c + 100 * rng.normal(size=(5, 3)) / np.sqrt(3)
    dist = np.linalg.norm(x[:, None] - xyz[None], axis=-1)
    want = -G * np.sum(m / dist, axis=-1)
    got = np.asarray(far.potential(jnp.asarray(x), T0))
    # at |x - c| > 45 kpc the l = 7 term is below (4.8 / 45)^7 of the monopole
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_particles_off_center() -> None:
    """Moments about a centre: one mass there is a pure monopole."""
    c = u.Q([5.0, -3.0, 2.0], "kpc")
    far = gp.ops.FarField.from_particles(
        c[None], u.Q([M], "Msun"), l_max=3, units=UNITS, center=c
    )
    S = far.base_potential.Slm(T0)
    T = far.base_potential.Tlm(T0)
    assert float(S[0, 0]) == pytest.approx(-np.sqrt(4 * np.pi) * M, rel=1e-14)
    np.testing.assert_array_equal(np.asarray(S).ravel()[1:], 0.0)
    np.testing.assert_array_equal(np.asarray(T), 0.0)
    x = jnp.asarray([5.0, -3.0, 12.0])
    assert float(far.potential(x, T0)) == pytest.approx(-G * M / 10, rel=1e-14)


def test_position_inputs() -> None:
    """Arrays, quantities and coordinax positions give the same expansion."""
    xyz = np.array([[1.0, 2.0, 0.5], [-1.5, 0.0, 1.0]])
    c = np.array([0.5, -0.5, 0.25])
    x = jnp.asarray([10.0, 4.0, -6.0])
    kinds = {
        "array": lambda a: jnp.asarray(a),
        "quantity": lambda a: u.Q(a * 1000, "pc"),
        "coordinate": lambda a: cx.CartesianPos3D.from_(u.Q(a, "kpc")),
    }
    m = u.Q([M, 2 * M], "Msun")
    got = {
        k: float(gp.ops.FarField.from_particles(
            f(xyz), m, l_max=3, units=UNITS, center=f(c)
        ).potential(x, T0))
        for k, f in kinds.items()
    }  # fmt: skip
    assert got["quantity"] == pytest.approx(got["array"], rel=1e-14)
    assert got["coordinate"] == pytest.approx(got["array"], rel=1e-14)
    kw = {"l_max": 2, "r_max": u.Q(ABC[0], "kpc")}
    src = Ellipsoid(offset=tuple(c))
    fars = [gp.ops.FarField(src, center=f(c), **kw) for f in kinds.values()]
    for far in fars:
        np.testing.assert_allclose(u.ustrip("kpc", far.center), c, rtol=1e-15)
    phi = [float(far.potential(x, T0)) for far in fars]
    assert phi[1] == pytest.approx(phi[0], rel=1e-14)
    assert phi[2] == pytest.approx(phi[0], rel=1e-14)


def test_particles_integer_inputs() -> None:
    """Integer positions, masses and centre give the float result."""
    kw = {"l_max": 2, "units": UNITS}
    got = gp.ops.FarField.from_particles(
        u.Q([[0, 0, 1], [0, 0, -1]], "kpc"), u.Q([1, 3], "Msun"),
        center=u.Q([0, 0, 0], "kpc"), **kw,
    )  # fmt: skip
    want = gp.ops.FarField.from_particles(
        u.Q([[0.0, 0, 1], [0, 0, -1]], "kpc"), u.Q([1.0, 3], "Msun"), **kw
    )
    x = jnp.asarray([3.0, 4.0, 12.0])
    assert float(got.potential(x, T0)) == float(want.potential(x, T0)) != 0


def test_float32_tables() -> None:
    """float32 tables stay finite and bounded where M r^l would overflow.

    sum m r^14 is about 4e49 here, far past float32's 3.4e38.
    """
    rng = np.random.default_rng(1)
    xyz = rng.uniform(-400, 400, (100, 3))
    m = np.full(100, 1e10)
    with jax.enable_x64(False):  # noqa: FBT003
        far = gp.ops.FarField.from_particles(
            jnp.asarray(xyz, dtype=jnp.float32), jnp.asarray(m, dtype=jnp.float32),
            l_max=14, units=UNITS,
        )  # fmt: skip
        S = np.asarray(far.base_potential.Slm(0.0))
        T = np.asarray(far.base_potential.Tlm(0.0))
    assert S.dtype == np.float32
    # float32 particles keep float32 tables with x64 on, too
    far32 = gp.ops.FarField.from_particles(
        jnp.asarray(xyz, dtype=jnp.float32), jnp.asarray(m, dtype=jnp.float32),
        l_max=2, units=UNITS,
    )  # fmt: skip
    assert far32.base_potential.Slm(T0).dtype == jnp.float32
    bound = 2 * np.sqrt(4 * np.pi) * m.sum()
    assert np.abs(S).max() <= bound  # NaN would fail too
    assert np.abs(T).max() <= bound


def test_grad_with_mass_at_center() -> None:
    """The gradient is finite when a mass sits at the centre."""

    def phi(c):
        far = gp.ops.FarField.from_particles(
            jnp.stack([c, c + jnp.asarray([0, 0, 1.0])]), jnp.asarray([M, M]),
            l_max=2, units=UNITS, center=c,
        )  # fmt: skip
        return far.potential(jnp.asarray([0.0, 0.0, 30.0]), T0)

    c = jnp.asarray([1.0, 2.0, 3.0])
    h = 1e-4
    want = [(phi(c + h * e) - phi(c - h * e)) / (2 * h) for e in jnp.eye(3)]
    np.testing.assert_allclose(jax.grad(phi)(c), want, rtol=1e-6)


@pytest.mark.parametrize("x", POINTS)
def test_ellipsoid(x: list[float]) -> None:
    """Monopole plus the closed-form quadrupole, about the ellipsoid's centre."""
    far = gp.ops.FarField(Ellipsoid(), l_max=6, r_max=u.Q(ABC[0], "kpc"))
    xv = np.asarray(x)
    want = _mono_quad(xv, np.zeros(3), np.eye(3))
    got = float(far.potential(jnp.asarray(xv), T0))
    # the reference leaves out l = 4, below (a / r)^4 / 13 = 1.2e-5 of the
    # monopole here
    assert got == pytest.approx(want, rel=2e-5)


def test_rotated_offset_ellipsoid() -> None:
    """A rotated ellipsoid off the centre has every (l, m), odd l included."""
    rot = Rotation.from_euler("ZYZ", [0.3, 0.7, -0.4]).as_matrix()
    o = np.array([3.0, -2.0, 1.5])
    ell = Ellipsoid(rot=tuple(map(tuple, rot)), offset=tuple(o))
    # off the centre the body spans a small solid angle: the default angular
    # grid leaves about 3e-5
    far = gp.ops.FarField(
        ell, l_max=10, r_max=u.Q(8.0, "kpc"), n_r=256, n_theta=128, n_phi=128
    )
    T = np.asarray(far.expansion.base_potential.Tlm(T0))
    assert all(T[l, m] != 0 for l in range(1, 11) for m in range(1, l + 1))
    rng = np.random.default_rng(2)
    x = 80 * rng.normal(size=(5, 3)) / np.sqrt(3)
    want = np.array([_mono_quad(xi, o, rot) for xi in x])
    got = np.asarray(far.potential(jnp.asarray(x), T0))
    # at |x - o| > 30 kpc the reference leaves out the ellipsoid's own l = 4,
    # below (3 / 30)^4 / 13 = 8e-6 of the monopole, measured 3.5e-7
    np.testing.assert_allclose(got, want, rtol=2e-6)


def test_spherical_source_is_monopole() -> None:
    """NFW inside r_max: only l=0, with the enclosed mass."""
    m, rs, rmax = 1e12, 20.0, 200.0
    nfw = gp.NFWPotential(m=u.Q(m, "Msun"), r_s=u.Q(rs, "kpc"), units=UNITS)
    far = gp.ops.FarField(nfw, l_max=4, r_max=u.Q(rmax, "kpc"))
    c = rmax / rs
    m_enc = m * (np.log1p(c) - c / (1 + c))
    outer = far.expansion.base_potential
    S, T = np.asarray(outer.Slm(T0)), np.asarray(outer.Tlm(T0))
    assert S[0, 0] == pytest.approx(-np.sqrt(4 * np.pi) * m_enc, rel=1e-10)
    # each S_lm sums terms of size m_enc (r / r_max)^l <= m_enc that cancel
    np.testing.assert_allclose(S.ravel()[1:], 0.0, atol=1e-14 * m_enc)
    np.testing.assert_allclose(T, 0.0, atol=1e-14 * m_enc)


def test_matches_profile_expansion_outside() -> None:
    """Agree with MultipoleProfilePotential.from_density outside r_max."""
    ell = Ellipsoid()
    far = gp.ops.FarField(ell, l_max=4, r_max=u.Q(ABC[0], "kpc"))
    prof = gp.MultipoleProfilePotential.from_density(
        ell._density, r_min=u.Q(1e-3, "kpc"), r_max=u.Q(100, "kpc"), l_max=4,
        n_theta=64, n_phi=64, units=UNITS,
    )  # fmt: skip
    x = jnp.asarray(POINTS)
    np.testing.assert_allclose(
        np.asarray(far.potential(x, T0)), np.asarray(prof.potential(x, T0)), rtol=1e-6
    )


def test_constants() -> None:
    """The expansion uses the source's or the given constants."""
    G2 = u.Q(2 * G, "kpc3 / (Msun Myr2)")
    constants = ImmutableMap({**default_constants, "G": G2})
    kw = {"m": u.Q(1e12, "Msun"), "r_s": u.Q(20.0, "kpc"), "units": UNITS}
    x = jnp.asarray([300.0, 0.0, 0.0])

    def source(**c):
        nfw = gp.NFWPotential(**kw, **c)
        return float(
            gp.ops.FarField(nfw, l_max=0, r_max=u.Q(200, "kpc")).potential(x, T0)
        )

    def particles(**c):
        far = gp.ops.FarField.from_particles(
            jnp.zeros((1, 3)), jnp.asarray([M]), l_max=0, units=UNITS, **c
        )
        return float(far.potential(x, T0))

    for phi in (source, particles):
        assert phi(constants=constants) == pytest.approx(2 * phi(), rel=1e-14)


def test_center_and_time() -> None:
    """The source is read at ``t``, and moments taken about ``center``."""
    c = np.array([30.0, -10.0, 5.0])
    kw = {"l_max": 2, "r_max": u.Q(ABC[0], "kpc")}
    far0 = gp.ops.FarField(Ellipsoid(growth=0.01), **kw)
    far = gp.ops.FarField(
        Ellipsoid(offset=tuple(c), growth=0.01), center=u.Q(c, "kpc"),
        t=u.Q(100, "Myr"), **kw,
    )  # fmt: skip
    x = jnp.asarray([40.0, 0.0, 0.0])
    # the mass doubles by t = 100 Myr
    assert float(far.potential(x + c, T0)) == pytest.approx(
        2 * float(far0.potential(x, T0)), rel=1e-12
    )


def test_under_jax() -> None:
    """jit, vmap and grad through the source's mass and the centre."""
    rmax = u.Q(200, "kpc")
    x = jnp.asarray([300.0, 50.0, 0.0])

    def phi(m, c):
        nfw = gp.NFWPotential(m=u.Q(m, "Msun"), r_s=u.Q(20.0, "kpc"), units=UNITS)
        src = gp.TranslatedPotential(nfw, translation=u.Q(c, "kpc"))
        far = gp.ops.FarField(src, l_max=2, r_max=rmax, center=u.Q(c, "kpc"))
        return far.potential(x, T0)

    m, c = 1e12, jnp.asarray([1.0, 2.0, 3.0])
    assert float(jax.jit(phi)(m, c)) == pytest.approx(float(phi(m, c)), rel=1e-13)
    ms, cs = jnp.asarray([1e12, 2e12]), jnp.stack([c, 2 * c])
    np.testing.assert_allclose(
        jax.vmap(phi)(ms, cs), [phi(ms[0], cs[0]), phi(ms[1], cs[1])], rtol=1e-13
    )
    # the potential is linear in the mass
    assert float(jax.grad(phi)(m, c)) == pytest.approx(float(phi(m, c)) / m, rel=1e-10)
    # moving the source and the centre together is the monopole's pull
    d = x - c
    r = jnp.linalg.norm(d)
    want = float(phi(m, c)) * d / r**2
    np.testing.assert_allclose(jax.grad(phi, argnums=1)(m, c), want, rtol=1e-8)


def _plummer(m: float = 1e10, units: str = UNITS) -> gp.PlummerPotential:
    return gp.PlummerPotential(m_tot=u.Q(m, "Msun"), r_s=u.Q(1.0, "kpc"), units=units)


def test_stored_settings() -> None:
    """The arguments are fields, with units, whatever form they came in."""
    far = gp.ops.FarField(_plummer(), l_max=2, r_max=u.Q(16000, "pc"))
    assert (far.l_max, far.n_r, far.n_theta, far.n_phi) == (2, 128, None, None)
    assert u.ustrip("kpc", far.r_max) == 16
    np.testing.assert_array_equal(u.ustrip("kpc", far.center), 0.0)
    assert u.ustrip("Myr", far.t) == 0
    # NumPy integers are stored as ints: equinox would warn, and warnings fail
    far = gp.ops.FarField(
        _plummer(), l_max=np.int64(2), r_max=16, t=u.Q(1, "Gyr"),
        n_r=np.int64(16), n_theta=np.int64(8), n_phi=np.int64(9),
    )  # fmt: skip
    assert (far.n_theta, far.n_phi) == (8, 9)
    assert u.ustrip("kpc", far.r_max) == 16
    assert u.ustrip("Myr", far.t) == 1000
    with pytest.raises(TypeError):  # not truncated
        gp.ops.FarField(_plummer(), l_max=2, r_max=16, n_r=16.5)


KW = {
    "l_max": 2,
    "r_max": u.Q(12.0, "kpc"),
    "center": u.Q([0.5, -0.5, 0.25], "kpc"),
    "t": u.Q(100.0, "Myr"),
    "n_r": 16,
}


REPLACE = [
    dataclasses.replace,
    dataclassish.replace,
    pytest.param(
        getattr(copy, "replace", None),
        id="copy.replace",
        marks=pytest.mark.skipif(
            sys.version_info < (3, 13), reason="copy.replace is new in Python 3.13"
        ),
    ),
]


@pytest.mark.parametrize("replace", REPLACE)
def test_replace(replace) -> None:
    """``replace`` builds the expansion again from the new settings."""
    far = gp.ops.FarField(Ellipsoid(growth=0.01), **KW)
    assert eqx.tree_equal(replace(far), far)
    # the old expansion is passed back and ignored
    other = gp.ops.FarField(_plummer(), l_max=1, r_max=1.0, n_r=16)
    assert eqx.tree_equal(replace(far, expansion=other.expansion), far)
    grid = gp.ops.FarField(_plummer(), n_theta=8, n_phi=9, **KW)
    assert eqx.tree_equal(replace(grid), grid)
    # the default angular grid follows the new l_max
    new = {"l_max": 9, "r_max": u.Q(20.0, "kpc")}
    src = Ellipsoid(offset=(1.0, 0.0, 0.0))
    got = replace(far, source=src, **new)
    assert got.l_max == 9
    assert eqx.tree_equal(got, gp.ops.FarField(src, **{**KW, **new}))


def test_replace_source_units() -> None:
    """The stored settings keep their meaning under a source in other units."""
    far = gp.ops.FarField(_plummer(), **KW)
    got = dataclasses.replace(far, source=_plummer(units="solarsystem"))
    x, t = u.Q([30.0, 20.0, -10.0], "kpc"), u.Q(0.0, "Myr")
    assert u.ustrip("kpc2/Myr2", got.potential(x, t)) == pytest.approx(
        u.ustrip("kpc2/Myr2", far.potential(x, t)), rel=1e-12
    )


# Built in the tests: a FarField at import fails collection under type checking.
def _density_far(s: float):
    return gp.ops.FarField(
        _plummer(s * M), l_max=2, r_max=12.0 * s, t=100.0 * s, n_r=16,
        n_theta=8, n_phi=9,
    )  # fmt: skip


def _particle_far(s: float):
    return gp.ops.FarField.from_particles(
        u.Q([[0, 0, s], [0, 0, -s]], "kpc"), u.Q([s * M, s * M], "Msun"),
        l_max=2, units=UNITS,
    )  # fmt: skip


ROUND_TRIP = pytest.mark.parametrize(
    "build", [_density_far, _particle_far], ids=["density", "particles"]
)


@ROUND_TRIP
def test_pickle_and_copy(build) -> None:
    """Pickling and deep copying keep everything."""
    far = build(1.0)
    assert eqx.tree_equal(pickle.loads(pickle.dumps(far)), far)
    assert eqx.tree_equal(copy.deepcopy(far), far)


@ROUND_TRIP
def test_serialise_leaves(build, tmp_path) -> None:
    """A saved file restores the array leaves over a template's."""
    far = build(1.0)
    path = tmp_path / "far.eqx"
    eqx.tree_serialise_leaves(path, far)
    assert eqx.tree_equal(eqx.tree_deserialise_leaves(path, build(2.0)), far)


def test_returned_from_jit() -> None:
    """A traced FarField comes out with its settings."""

    def build(r_max):
        return gp.ops.FarField(_plummer(), l_max=2, r_max=r_max, n_r=16)

    got = jax.jit(build)(12.0)
    assert u.ustrip("kpc", got.r_max) == 12
    x = jnp.asarray([30.0, 20.0, -10.0])
    assert float(got.potential(x, T0)) == pytest.approx(
        float(build(12.0).potential(x, T0)), rel=1e-13
    )


def test_float32_settings(tmp_path) -> None:
    """float32 settings stay float32 through ``replace`` and a saved file."""

    def build(r_max, t):
        return gp.ops.FarField(
            _plummer(), l_max=2, r_max=jnp.float32(r_max), t=jnp.float32(t),
            center=jnp.zeros(3, jnp.float32), n_r=16,
        )  # fmt: skip

    far = build(12, 3)
    for got in (far, dataclasses.replace(far)):
        assert {got.r_max.dtype, got.t.dtype, got.center.dtype} == {
            jnp.dtype("float32")
        }
    path = tmp_path / "far.eqx"
    eqx.tree_serialise_leaves(path, far)
    assert eqx.tree_equal(eqx.tree_deserialise_leaves(path, build(1, 0)), far)
