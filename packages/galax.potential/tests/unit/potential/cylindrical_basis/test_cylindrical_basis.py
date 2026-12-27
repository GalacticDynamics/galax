"""Tests of `CylindricalBasisPotential`.

Two oracles with closed forms: a Miyamoto-Nagai disk (axisymmetric, m = 0) and
a Plummer sphere off the origin, whose azimuthal harmonics on the grid come from
an FFT of the closed form in phi, so every m and both the cos and sin terms are
checked against an independent formula. Where a docstring names a region, its
bound is a 1-2-5 step at least 1.5 times the worst error on a dense sample of
that region; elsewhere the bounds are tolerances over the test's own points.
"""

import jax
import numpy as np
import pytest

import dataclassish
import quaxed.numpy as jnp
import unxt as u

import galax.potential as gp
from galax.potential.params import Custom, Integrated, Linear

KW = {"units": "galactic"}

# --- Miyamoto-Nagai, m = 0 ------------------------------------------------------

MN = gp.MiyamotoNagaiPotential(
    m_tot=u.Q(1e11, "Msun"), a=u.Q(3.0, "kpc"), b=u.Q(0.3, "kpc"), **KW
)


def _mn(xyz):
    return MN._potential(xyz, 0.0)


def _half_grid(n: int, r_max: float = 100.0) -> jax.Array:
    return jnp.concat([jnp.zeros(1), jnp.geomspace(0.01, r_max, n)])


def _mn_pot(
    n: int, *, derivs: bool = False, z0_junk: float = 0.0
) -> gp.CylindricalBasisPotential:
    """MN on an (n+1) x (n+1) grid with z >= 0 (mirrored), optionally with dPhi."""
    R = z = _half_grid(n)
    RR, zz = jnp.meshgrid(R, z, indexing="ij")
    xyz = jnp.stack([RR, jnp.zeros_like(RR), zz], axis=-1)
    extra = {}
    if derivs:
        g = jax.vmap(jax.vmap(jax.grad(_mn)))(xyz).at[:, 0, 2].add(z0_junk)
        extra = {
            "dPhi_dR": u.Q(g[..., 0, None, None], "kpc/Myr2"),
            "dPhi_dz": u.Q(g[..., 2, None, None], "kpc/Myr2"),
        }
    return gp.CylindricalBasisPotential.from_grid(
        u.Q(R, "kpc"),
        u.Q(z, "kpc"),
        u.Q(_mn(xyz)[..., None, None], "kpc2/Myr2"),
        jnp.ones((1, 1)),
        jnp.zeros((1, 1)),
        R_scale=u.Q(1.0, "kpc"),
        z_scale=u.Q(0.3, "kpc"),
        **extra,
        **KW,
    )


def _random_points(n: int, log_r: tuple[float, float], z_scale: float) -> jax.Array:
    k = jax.random.split(jax.random.key(3), 3)
    R = 10 ** jax.random.uniform(k[0], (n,), minval=log_r[0], maxval=log_r[1])
    z = z_scale * jax.random.normal(k[1], (n,))
    phi = jax.random.uniform(k[2], (n,), maxval=2 * np.pi)
    return jnp.stack([R * jnp.cos(phi), R * jnp.sin(phi), z], axis=-1)


MN_POINTS = _random_points(300, (-1.5, 1.9), 5.0)


def _box_points(n: int, R_max: float, z_max: float) -> jax.Array:
    """Uniform in R < R_max, |z| < z_max, at random azimuths."""
    k = jax.random.split(jax.random.key(5), 3)
    R = jax.random.uniform(k[0], (n,), maxval=R_max)
    z = jax.random.uniform(k[1], (n,), minval=-z_max, maxval=z_max)
    phi = jax.random.uniform(k[2], (n,), maxval=2 * np.pi)
    return jnp.stack([R * jnp.cos(phi), R * jnp.sin(phi), z], axis=-1)


# The regions the class docstring and the tutorial name, with the points where
# a dense sample found their worst errors, and two just below the centre, where
# the force goes to zero, so its error is held to the absolute floor FORCE_ATOL.
_NEAR_CENTRE = [[0.0, 0.0, -1e-12], [1e-9, 0.0, -2e-11]]
_DOCSTRING_WORST = [
    [80.0, 0.0, 0.0],
    [71.9, 0.0, 0.0],
    [13.0, 0.0, -10.0625],
    [72.96, 0.0, -1.1253],
    [73.0, 0.0, 0.5541],
    [43.0, 0.0, 15.0],
]
DOCSTRING_POINTS = (
    _box_points(300, 80.0, 15.0)
    .at[:8]
    .set(jnp.array([*_DOCSTRING_WORST, *_NEAR_CENTRE]))
)
TUTORIAL_POINTS = (
    _box_points(300, 60.0, 60.0)
    .at[:7]
    .set(
        jnp.array(
            [
                [0.0, 0.0, 1e-5],
                [0.0, 0.0, -1.06e-5],
                [59.43, 0.0, 59.48],
                [56.0, 0.0, 56.1],
                [56.9, 0.0, 52.2],
                *_NEAR_CENTRE,
            ]
        )
    )
)
GRID_POINTS = (
    _box_points(300, 100.0, 100.0)
    .at[:4]
    .set(jnp.array([[100.0, 0.0, 100.0], [96.0, 0.0, 96.0], *_NEAR_CENTRE]))
)


# Round-off floor of the force, in kpc/Myr^2: the docs' force bounds are
# |dF| <= FORCE_ATOL + rtol |F|. Next to the centre, where |F| goes to zero,
# round-off in the Hermite weights leaves |dF| of order 1e-13.
FORCE_ATOL = 2e-13


def _errors(pot, f, x):
    """Worst relative errors in the potential, force and hessian; median hessian.

    The force's is the smallest rtol with |dF| <= FORCE_ATOL + rtol |F|.
    """
    g = lambda q: pot._potential(q, 0.0)
    out = []
    for atol, op in ((0.0, lambda h: h), (FORCE_ATOL, jax.grad), (0.0, jax.hessian)):
        a, b = jax.vmap(op(g))(x), jax.vmap(op(f))(x)
        a, b = a.reshape(len(x), -1), b.reshape(len(x), -1)
        d = jnp.linalg.norm(a - b, axis=1)
        out.append(jnp.maximum(d - atol, 0) / jnp.linalg.norm(b, axis=1))
    return [float(jnp.max(e)) for e in out] + [float(jnp.median(out[2]))]


@pytest.fixture(scope="module")
def mn80():
    return _mn_pot(80)


def test_matches_miyamoto_nagai(mn80) -> None:
    """On ``MN_POINTS``: potential within 2e-6, force within 1e-4, hessian 1e-2."""
    pot, force, hess, _ = _errors(mn80, _mn, MN_POINTS)
    assert pot < 2e-6
    assert force < 1e-4
    assert hess < 1e-2


def test_tutorial_bounds(mn80) -> None:
    """The tutorial's grid, over the region it plots and over the whole grid.

    The bounds are the tutorial's: for R, |z| < 60 kpc the potential within
    2e-6 and the force within 1e-4; over the whole grid 5e-5 and 2e-3, worst
    at its corner.
    """
    pot, force, _, _ = _errors(mn80, _mn, TUTORIAL_POINTS)
    assert pot < 2e-6
    assert force < 1e-4
    pot, force, _, _ = _errors(mn80, _mn, GRID_POINTS)
    assert pot < 5e-5
    assert force < 2e-3


def test_tutorial_jump_at_r_max(mn80) -> None:
    """The tutorial's grid: crossing R = 100 kpc, the force jumps by under 10%.

    The points cross the grid's edge at 81 heights from z = -100 to 100 kpc.
    """
    pot = lambda q: mn80._potential(q, 0.0)
    xb = jnp.stack(
        [jnp.full(81, 100.0), jnp.zeros(81), jnp.linspace(-100.0, 100.0, 81)], -1
    )
    grad = jax.vmap(jax.grad(pot))
    df = jnp.linalg.norm(grad(xb * (1 + 1e-9)) - grad(xb * (1 - 1e-9)), axis=-1)
    assert jnp.all(df < 0.1 * jnp.linalg.norm(jax.vmap(jax.grad(_mn))(xb), axis=-1))


@pytest.fixture(scope="module")
def mn40():
    return _mn_pot(40)


@pytest.fixture(scope="module")
def mn40_quintic():
    return _mn_pot(40, derivs=True)


def test_derivative_tables_give_the_biquintic(mn40, mn40_quintic) -> None:
    """Exact dPhi/dR, dPhi/dz tables on 41 x 81 nodes, against values alone.

    The bounds are the class docstring's, for R < 80 kpc and |z| < 15 kpc:
    biquintic against bicubic, the potential within 1e-6 against 5e-5, the
    force within 1e-4 against 2e-3 and the median hessian within 5e-4
    against 1e-2. The worst hessian, near R = 73 kpc, is within 2e-2 against
    5e-2. Over the tutorial's region the potential is within 1e-5 against
    5e-5.
    """
    pot, force, worst, hess = _errors(mn40_quintic, _mn, DOCSTRING_POINTS)
    assert pot < 1e-6
    assert force < 1e-4
    assert hess < 5e-4
    assert worst < 2e-2
    pot, force, worst, hess = _errors(mn40, _mn, DOCSTRING_POINTS)
    assert pot < 5e-5
    assert force < 2e-3
    assert hess < 1e-2
    assert worst < 5e-2
    assert _errors(mn40_quintic, _mn, TUTORIAL_POINTS)[0] < 1e-5
    assert _errors(mn40, _mn, TUTORIAL_POINTS)[0] < 5e-5


def test_derivative_tables_are_matched_at_the_nodes(mn40_quintic) -> None:
    """With given derivatives the force at three off-axis nodes is the given one.

    Within 1e-10.
    """
    pot = mn40_quintic
    R, z = _half_grid(40), _half_grid(40)
    iR, iz = jnp.array([3, 10, 20]), jnp.array([5, 12, 1])
    nodes = jnp.stack([R[iR], jnp.zeros(3), z[iz]], axis=-1)
    got = jax.vmap(jax.grad(lambda q: pot._potential(q, 0.0)))(nodes)
    expect = jax.vmap(jax.grad(_mn))(nodes)
    assert jnp.allclose(got, expect, rtol=1e-10, atol=0)


# --- a Plummer sphere off the origin, every m -------------------------------------

PLUMMER = gp.PlummerPotential(m_tot=u.Q(1e10, "Msun"), r_s=u.Q(1.0, "kpc"), **KW)
OFFSET = jnp.array([1.5, 0.8, 0.4])
M_MAX = 16


def _plummer(xyz):
    return PLUMMER._potential(xyz - OFFSET, 0.0)


def _offset_plummer(
    *, derivs: bool = False, axis_junk: float = 0.0
) -> gp.CylindricalBasisPotential:
    """Its harmonics in agama's layout: cos tables at n = 0, sin at n = 1.

    ``axis_junk`` is added to the axis entries that `from_grid` replaces.
    """
    R = _half_grid(100, 200.0)
    z = jnp.concat([-R[:0:-1], R])
    n_phi = 64
    phi = 2 * np.pi * jnp.arange(n_phi) / n_phi
    RR, zz, pp = jnp.meshgrid(R, z, phi, indexing="ij")
    xyz = jnp.stack([RR * jnp.cos(pp), RR * jnp.sin(pp), zz], axis=-1)

    def harmonics(a: jax.Array) -> jax.Array:
        F = jnp.fft.rfft(a, axis=-1)[..., : M_MAX + 1] / n_phi
        return jnp.stack([(2 * F.real).at[..., 0].divide(2.0), -2 * F.imag], axis=2)

    extra = {}
    if derivs:
        g = jax.vmap(jax.grad(_plummer))(xyz.reshape(-1, 3)).reshape(xyz.shape)
        dR = g[..., 0] * jnp.cos(pp) + g[..., 1] * jnp.sin(pp)
        extra = {
            "dPhi_dR": u.Q(harmonics(dR).at[0].add(axis_junk), "kpc/Myr2"),
            "dPhi_dz": u.Q(
                harmonics(g[..., 2]).at[0, ..., 1:].add(axis_junk), "kpc/Myr2"
            ),
        }
    return gp.CylindricalBasisPotential.from_grid(
        u.Q(R, "kpc"),
        u.Q(z, "kpc"),
        u.Q(harmonics(_plummer(xyz)), "kpc2/Myr2"),
        R_scale=u.Q(1.0, "kpc"),
        z_scale=u.Q(1.0, "kpc"),
        **extra,
        **KW,
    )


@pytest.fixture(scope="module")
def offset_plummer() -> gp.CylindricalBasisPotential:
    return _offset_plummer()


@pytest.fixture(scope="module")
def offset_plummer_derivs() -> gp.CylindricalBasisPotential:
    return _offset_plummer(derivs=True)


def test_matches_offset_plummer(offset_plummer) -> None:
    """Every m <= 16, cos and sin.

    On its 300 points, potential within 2e-6, force within 2e-4 and hessian
    within 1e-2.
    """
    x = _random_points(300, (-1.5, 2.2), 20.0)
    pot, force, hess, _ = _errors(offset_plummer, _plummer, x)
    assert pot < 2e-6
    assert force < 2e-4
    assert hess < 1e-2


def test_derivative_tables_every_m(offset_plummer_derivs) -> None:
    """The biquintic, from exact dPhi/dR and dPhi/dz tables, m <= 16.

    On its 300 points, potential within 1e-6, force within 1e-4 and hessian
    within 1e-3.
    """
    x = _random_points(300, (-1.5, 2.2), 20.0)
    pot, force, hess, _ = _errors(offset_plummer_derivs, _plummer, x)
    assert pot < 1e-6
    assert force < 1e-4
    assert hess < 1e-3


def test_derivative_tables_near_the_axis_far_from_the_plane(
    offset_plummer, offset_plummer_derivs
) -> None:
    """Next to the axis far from the plane, where the u cells are short.

    At R = 1e-3 to 1 kpc and |z| = 10-200 kpc the hessian is small and set by
    the mixed derivatives. agama's average of two f_uv estimates, one from a
    cubic spline across the long z cells, made the hessian error there as
    large as the hessian; the estimate across the shorter cell does not.
    The biquintic's force and hessian are within 5e-6 and 2e-3 there, against
    5e-4 and 1e-2 from the values alone.
    """
    k = jax.random.split(jax.random.key(9), 4)
    # 300 points, as elsewhere for this fixture, reuse those compiles.
    R = 10 ** jax.random.uniform(k[0], (300,), minval=-3.0, maxval=0.0)
    z = jnp.sign(jax.random.normal(k[1], (300,)))
    z = z * 10 ** jax.random.uniform(k[2], (300,), minval=1.0, maxval=2.3)
    phi = jax.random.uniform(k[3], (300,), maxval=2 * np.pi)
    x = jnp.stack([R * jnp.cos(phi), R * jnp.sin(phi), z], axis=-1)
    _, force, hess, _ = _errors(offset_plummer_derivs, _plummer, x)
    assert force < 5e-6
    assert hess < 2e-3
    _, force, hess, _ = _errors(offset_plummer, _plummer, x)
    assert force < 5e-4
    assert hess < 1e-2


def test_derivative_tables_next_to_the_axis_at_the_z_ends(
    offset_plummer_derivs,
) -> None:
    """The biquintic's hessian next to the axis in the outermost z cells.

    There the mixed derivative f_uv of an odd m >= 3 once kept a slope on the
    axis, and the hessian grew as 1/R. For R from 2e-8 to 1e-6 kpc and
    185 <= |z| < 200 kpc it is now within 2e-3.
    """
    k = jax.random.split(jax.random.key(13), 3)
    R = 10 ** jax.random.uniform(k[0], (300,), minval=-7.7, maxval=-6.0)
    z = jnp.sign(jax.random.normal(k[1], (300,)))
    z = z * jax.random.uniform(k[2], (300,), minval=185.0, maxval=200.0)
    x = jnp.stack([0.6 * R, 0.8 * R, z], axis=-1)
    _, _, hess, _ = _errors(offset_plummer_derivs, _plummer, x)
    assert hess < 2e-3


def test_derivative_tables_held_to_the_axis_limits(offset_plummer_derivs) -> None:
    """On the axis dPhi/dR comes from the values, and only m = 0 keeps a dPhi/dz.

    So finite junk in any other axis entry changes nothing.
    """
    junk = _offset_plummer(derivs=True, axis_junk=1e-3)
    x = _random_points(300, (-1.5, 2.2), 20.0).at[0, :2].set(0.0)
    got = junk._potential(x, 0.0)
    assert jnp.array_equal(got, offset_plummer_derivs._potential(x, 0.0))


def test_derivative_tables_even_in_z(mn40_quintic) -> None:
    """A mirrored grid is even in z, so dPhi/dz given at z = 0 is set to 0."""
    junk = _mn_pot(40, derivs=True, z0_junk=1e-3)
    got = junk._potential(MN_POINTS, 0.0)
    assert jnp.array_equal(got, mn40_quintic._potential(MN_POINTS, 0.0))


def test_outside_the_grid(offset_plummer) -> None:
    """The exterior multipole: within 3e-5 of the closed form at these points.

    The points reach out to 5000 kpc. The Plummer mass beyond the grid
    (r > 200 kpc) is a fraction 4e-5 of the total, which no fit to the boundary
    can know about.
    """
    x = jnp.array(
        [
            [250.0, 0, 0],
            [0, 0, 300.0],
            [150, 150, 250],
            [1000.0, 30, 0],
            [0, 0, -5000],
            [300, -200, -100],
        ]
    )
    got = jax.vmap(lambda q: offset_plummer._potential(q, 0.0))(x)
    expect = jax.vmap(_plummer)(x)
    assert jnp.all(jnp.abs(got - expect) < 3e-5 * jnp.abs(expect))


def test_jump_at_the_grid_boundary(offset_plummer) -> None:
    """The fit is least squares, so the boundary is crossed with a small jump.

    At the two points below it is within 1e-6 of the potential and 1e-3 of
    the force.
    """
    pot = lambda q: offset_plummer._potential(q, 0.0)
    for xb in (jnp.array([200.0, 0, 10.0]), jnp.array([50.0, 0, 200.0])):
        inner, outer = xb * (1 - 1e-9), xb * (1 + 1e-9)
        assert abs(pot(outer) - pot(inner)) < 1e-6 * abs(_plummer(xb))
        df = jnp.linalg.norm(jax.grad(pot)(outer) - jax.grad(pot)(inner))
        assert df < 1e-3 * jnp.linalg.norm(jax.grad(_plummer)(xb))


def test_force_exactly_on_the_grid_edge(mn80) -> None:
    """At R = R_max or z = +-z_max the force is the grid's, not half of it.

    At three points, within 1e-2 of the disk's.
    """
    f = jax.grad(lambda q: mn80._potential(q, 0.0))
    for x in ([100.0, 0, 5.0], [5.0, 0, 100.0], [5.0, 0, -100.0]):
        got, expect = f(jnp.array(x)), jax.grad(_mn)(jnp.array(x))
        assert jnp.linalg.norm(got - expect) < 1e-2 * jnp.linalg.norm(expect)


@pytest.mark.parametrize(
    "R",
    [0.0, 1e-15, 1e-12, 1e-8, 1e-6, 1e-3],
    ids=["on", "1e-15", "1e-12", "1e-8", "1e-6", "1e-3"],
)
@pytest.mark.parametrize("z", [0.0, 0.5, -2.0], ids=["origin-plane", "z=0.5", "z=-2"])
def test_axis_and_origin(offset_plummer, R: float, z: float) -> None:
    """On and next to the axis, the force and hessian are as good as elsewhere.

    The force is within 1e-5 and the hessian within 3e-4 at these points.

    Plain autodiff through R = sqrt(x^2 + y^2) loses the m = 1 force and the
    in-plane hessian exactly on the axis, and loses digits as eps / R just off
    it; spline slopes that do not vanish as R^m make the
    hessian grow as 1/R next to it.
    """
    d = jnp.array([np.cos(1.0), np.sin(1.0), 0.0])
    x = R * d + jnp.array([0.0, 0.0, z])
    pot = lambda q: offset_plummer._potential(q, 0.0)
    for op, bound in ((jax.grad, 1e-5), (jax.hessian, 3e-4)):
        got, expect = op(pot)(x), op(_plummer)(x)
        assert jnp.all(jnp.isfinite(got))
        assert jnp.linalg.norm(got - expect) < bound * jnp.linalg.norm(expect)


# --- the basis layout and time dependence --------------------------------------


def _basis_tables() -> tuple[jax.Array, jax.Array, jax.Array]:
    """Two basis functions for m <= 2 on a small grid."""
    R = _half_grid(30)
    z = jnp.concat([-R[:0:-1], R])
    RR, zz = jnp.meshgrid(R, z, indexing="ij")
    base = _mn(jnp.stack([RR, jnp.zeros_like(RR), zz], axis=-1))
    shape = jnp.exp(-(RR**2) / 20.0 - zz**2 / 5.0)
    harm = jnp.stack([base, (RR / 3) ** 2 * base, RR / 3 * base], axis=-1)  # m = 0..2
    return R, z, jnp.stack([harm, shape[..., None] * harm], axis=2)  # (R, z, 2, 3)


S0 = jnp.array([[1.0, 0.0, 0.1], [0.2, 0.05, 0.0]])
T0 = jnp.array([[0.0, 0.1, 0.0], [0.0, -0.03, 0.02]])
POINTS = u.Q(
    [[8.0, 1.0, 2.0], [-3.0, 4.0, -0.5], [0.3, -0.2, 0.1], [0.0, 0.0, 1.0]], "kpc"
)


def _from(S, T) -> gp.CylindricalBasisPotential:
    R, z, tab = _basis_tables()
    return gp.CylindricalBasisPotential.from_grid(
        u.Q(R, "kpc"), u.Q(z, "kpc"), u.Q(tab, "kpc2/Myr2"), S, T, **KW
    )


def test_basis_is_linear_in_the_coefficients() -> None:
    """Each (n, m) term alone sums to the whole, cos and sin."""
    whole = _from(S0, T0).potential(POINTS, 0.0)
    parts = u.Q(0.0, whole.unit)
    for which in ("S", "T"):
        c = S0 if which == "S" else T0
        for n, m in zip(*np.nonzero(np.asarray(c)), strict=True):
            one = jnp.zeros_like(c).at[n, m].set(c[n, m])
            S, T = (
                (one, jnp.zeros_like(c)) if which == "S" else (jnp.zeros_like(c), one)
            )
            parts = parts + _from(S, T).potential(POINTS, 0.0)
    assert jnp.allclose(whole, parts, rtol=1e-12, atol=u.Q(1e-12, whole.unit))


def ramp(t, s0):  # linear in time: s0 at t = 0, 2 s0 at t = 1 Gyr
    return s0 * (1.0 + u.ustrip("Gyr", t))


def test_time_dependent_coefficients() -> None:
    """Coefficients from a `Custom` give the potential of those at t."""
    tdep = _from(Custom(func=ramp, args=(S0,)), T0)
    snap = _from(1.5 * S0, T0)
    t = u.Q(0.5, "Gyr")
    got, expect = tdep.potential(POINTS, t), snap.potential(POINTS, t)
    assert jnp.allclose(got, expect, rtol=1e-12, atol=u.Q(0.0, expect.unit))


def test_a_time_per_position() -> None:
    tdep = _from(Custom(func=ramp, args=(S0,)), T0)
    ts = u.Q(jnp.linspace(0.0, 1.0, POINTS.shape[0]), "Gyr")
    batched = tdep.potential(POINTS, ts)
    one_by_one = jnp.stack(
        [tdep.potential(x, ti).value for x, ti in zip(POINTS, ts, strict=True)]
    )
    assert jnp.allclose(batched.value, one_by_one, rtol=1e-12)


# --- a rotating bar, from time-dependent coefficients -----------------------------


def turned_S(t, angle, S, T):  # as in docs/how-to/rotate-a-tabulated-bar.md
    m_angle = jnp.arange(S(t).shape[-1]) * angle(t)
    return S(t) * jnp.cos(m_angle) - T(t) * jnp.sin(m_angle)


def turned_T(t, angle, S, T):
    m_angle = jnp.arange(S(t).shape[-1]) * angle(t)
    return S(t) * jnp.sin(m_angle) + T(t) * jnp.cos(m_angle)


@pytest.fixture(scope="module")
def static() -> gp.CylindricalBasisPotential:
    return _from(S0, T0)


def _turning(static, angle) -> gp.CylindricalBasisPotential:
    args = (angle, static.Snm, static.Tnm)
    return dataclassish.replace(
        static, Snm=Custom(turned_S, args=args), Tnm=Custom(turned_T, args=args)
    )


# Inside the grid, outside it, and on and next to the axis.
TURN_POINTS = jnp.concat(
    [
        u.ustrip("kpc", POINTS),
        jnp.array([[120.0, 50.0, 30.0], [20.0, -30.0, 150.0], [1e-10, 2e-10, 0.5]]),
    ]
)
OMEGA = 0.03  # rad / Myr


def test_turned_coefficients_rotate_the_potential(static) -> None:
    """Turning S and T by m alpha(t) is turning the potential, cos and sin, m <= 2.

    For a bar that slows down. On ``TURN_POINTS``, potential, force and hessian
    within 1e-10.
    """
    rate = Linear(  # OMEGA (1 - t / 1000 Myr)
        slope=u.Q(-OMEGA / 1000, "rad/Myr2"),
        point_time=u.Q(0.0, "Myr"),
        point_value=u.Q(OMEGA, "rad/Myr"),
    )
    turning = _turning(static, Integrated(rate=rate, value=u.Q(0.4, "rad")))
    alpha = 0.4 + OMEGA * (137.0 - 137.0**2 / 2000)
    c, s = np.cos(alpha), np.sin(alpha)
    Q = jnp.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    x0 = TURN_POINTS @ Q  # the same points in the frame of the bar

    got = _derivatives(lambda q: turning._potential(q, 137.0), TURN_POINTS)
    pot, grad, hess = _derivatives(lambda q: static._potential(q, 0.0), x0)
    expect = (pot, grad @ Q.T, Q @ hess @ Q.T)
    for g, e in zip(got, expect, strict=True):
        err = jnp.linalg.norm((g - e).reshape(len(e), -1), axis=-1)
        assert jnp.all(err <= 1e-10 * jnp.linalg.norm(e.reshape(len(e), -1), axis=-1))


def _derivatives(f, x):
    return tuple(jax.vmap(d)(x) for d in (f, jax.grad(f), jax.hessian(f)))


def test_turning_potential_keeps_the_jacobi_integral(static) -> None:
    """A steady turn has dPhi/dt = -Omega dPhi/dphi, so E - Omega L_z is conserved.

    The derivatives by Omega and by the starting angle follow from the same
    dPhi/dphi. On ``TURN_POINTS``, each within 1e-10 of the largest.
    """

    def pot(Omega, alpha0, t, x):
        angle = Linear(slope=u.Q(Omega, "rad/Myr"), point_value=u.Q(alpha0, "rad"))
        return _turning(static, angle)._potential(x, t)

    t = 137.0
    d_Omega, d_alpha0, d_t = jax.jacfwd(pot, (0, 1, 2))(OMEGA, 0.4, t, TURN_POINTS)
    grad = jax.grad(lambda x: jnp.sum(pot(OMEGA, 0.4, t, x)))(TURN_POINTS)
    d_phi = TURN_POINTS[:, 0] * grad[:, 1] - TURN_POINTS[:, 1] * grad[:, 0]
    tol = 1e-10 * jnp.max(jnp.abs(d_phi))
    assert jnp.allclose(d_alpha0, -d_phi, rtol=0, atol=tol)
    assert jnp.allclose(d_t, -OMEGA * d_phi, rtol=0, atol=OMEGA * tol)
    assert jnp.allclose(d_Omega, -t * d_phi, rtol=0, atol=t * tol)


# --- transformations and dtypes ---------------------------------------------------


def test_jit_through_the_potential(mn80) -> None:
    """The potential as a jit argument; vmap and grad are in every `_errors`."""
    x = MN_POINTS[:20]
    f = lambda q: mn80._potential(q, 0.0)
    assert jnp.allclose(jax.jit(gp.potential)(mn80, x, 0.0), f(x), rtol=1e-14)


def test_grad_and_vmap_through_the_tables() -> None:
    """`from_grid` traces through the tables, and the potential is linear in them."""
    R, z, tab = _basis_tables()
    x = u.ustrip("kpc", POINTS)

    def pot(s):
        p = gp.CylindricalBasisPotential.from_grid(
            u.Q(R, "kpc"), u.Q(z, "kpc"), u.Q(s * tab, "kpc2/Myr2"), S0, T0, **KW
        )
        return p._potential(x, 0.0)

    one = pot(1.0)
    assert jnp.allclose(jax.jacfwd(pot)(jnp.asarray(1.0)), one, rtol=1e-12)
    s = jnp.array([0.5, 2.0])
    assert jnp.allclose(jax.vmap(pot)(s), s[:, None] * one, rtol=1e-12)


def test_float32() -> None:
    """Tables and positions in float32: on ``MN_POINTS``, potential within 1e-5.

    The hessian is not checked: on a grid this fine, spline second derivatives
    of tables rounded to float32 are off by order one, whatever the
    evaluation does.
    """
    R = z = _half_grid(80).astype(jnp.float32)
    RR, zz = jnp.meshgrid(R, z, indexing="ij")
    xyz = jnp.stack([RR, jnp.zeros_like(RR), zz], axis=-1)
    table = _mn(xyz.astype(jnp.float64)).astype(jnp.float32)[..., None, None]
    pot = gp.CylindricalBasisPotential.from_grid(
        u.Q(R, "kpc"),
        u.Q(z, "kpc"),
        u.Q(table, "kpc2/Myr2"),
        jnp.ones((1, 1), jnp.float32),
        jnp.zeros((1, 1), jnp.float32),
        R_scale=u.Q(jnp.float32(1.0), "kpc"),
        z_scale=u.Q(jnp.float32(0.3), "kpc"),
        **KW,
    )
    x = MN_POINTS.astype(jnp.float32)
    got = pot._potential(x, 0.0)
    assert got.dtype == jnp.float32
    expect = _mn(MN_POINTS)
    assert jnp.max(jnp.abs(got - expect) / jnp.abs(expect)) < 1e-5
    g = jax.vmap(jax.grad(lambda q: pot._potential(q, 0.0)))(x[:5].at[0, :2].set(0))
    assert jnp.all(jnp.isfinite(g))


@pytest.mark.parametrize(
    ("knots", "scale"),
    [
        (jnp.float32, jnp.float32),
        (jnp.float64, jnp.float32),
        (jnp.float32, jnp.float64),
    ],
)
def test_float32_derivative_tables(knots, scale) -> None:
    """Both fits keep float32 tables in float32, with float32 knots and scales.

    float64 knots or scales promote everything to float64, without JAX's
    warnings about scattering float64 values into float32 arrays.
    """
    dt = jnp.result_type(knots, scale, jnp.float32)
    R = z = _half_grid(40).astype(knots)  # the mn40 fixtures' shape
    RR, zz = jnp.meshgrid(R, z, indexing="ij")
    xyz = jnp.stack([RR, jnp.zeros_like(RR), zz], axis=-1).astype(jnp.float64)
    g = jax.vmap(jax.vmap(jax.grad(_mn)))(xyz).astype(jnp.float32)

    def build(**derivs):
        return gp.CylindricalBasisPotential.from_grid(
            u.Q(R, "kpc"),
            u.Q(z, "kpc"),
            u.Q(_mn(xyz).astype(jnp.float32)[..., None, None], "kpc2/Myr2"),
            jnp.ones((1, 1), jnp.float32),
            jnp.zeros((1, 1), jnp.float32),
            R_scale=u.Q(jnp.asarray(1.0, dtype=scale), "kpc"),
            z_scale=u.Q(jnp.asarray(0.3, dtype=scale), "kpc"),
            **derivs,
            **KW,
        )

    assert build().Phi_nm_derivs.dtype == dt
    pot = build(
        dPhi_dR=u.Q(g[..., 0, None, None], "kpc/Myr2"),
        dPhi_dz=u.Q(g[..., 2, None, None], "kpc/Myr2"),
    )
    assert pot.Phi_nm_derivs.dtype == dt
    assert pot._potential(MN_POINTS[:5].astype(jnp.float32), 0.0).dtype == dt


# --- input checks -----------------------------------------------------------------


def test_input_checks() -> None:
    R, z, tab = _basis_tables()
    make = gp.CylindricalBasisPotential.from_grid
    with pytest.raises(ValueError, match="start at 0"):
        make(u.Q(R + 0.1, "kpc"), u.Q(z, "kpc"), u.Q(tab, "kpc2/Myr2"), S0, T0, **KW)
    with pytest.raises(ValueError, match="z_knots must be strictly increasing"):
        make(u.Q(R, "kpc"), u.Q(z[::-1], "kpc"), u.Q(tab, "kpc2/Myr2"), S0, T0, **KW)
    n = R.size
    with pytest.raises(ValueError, match="from below 0"):
        make(
            u.Q(R, "kpc"), u.Q(z[n:], "kpc"), u.Q(tab[:, n:], "kpc2/Myr2"), S0, T0, **KW
        )
    with pytest.raises(ValueError, match="Snm must have shape"):
        make(u.Q(R, "kpc"), u.Q(z, "kpc"), u.Q(tab, "kpc2/Myr2"), S0[:1], T0, **KW)
    with pytest.raises(ValueError, match="give both Snm and Tnm"):
        make(u.Q(R, "kpc"), u.Q(z, "kpc"), u.Q(tab, "kpc2/Myr2"), S0, **KW)
    with pytest.raises(ValueError, match="cos"):
        make(u.Q(R, "kpc"), u.Q(z, "kpc"), u.Q(tab[:, :, :1], "kpc2/Myr2"), **KW)
    with pytest.raises(ValueError, match="Phi_nm must have shape"):
        make(u.Q(R, "kpc"), u.Q(z, "kpc"), u.Q(tab[:, :, 0, 0], "kpc2/Myr2"), **KW)
    tz = u.Q(jnp.swapaxes(tab, 0, 1), "kpc2/Myr2")  # as from meshgrid without "ij"
    with pytest.raises(ValueError, match="Phi_nm must have shape"):
        make(u.Q(R, "kpc"), u.Q(z, "kpc"), tz, S0, T0, **KW)
    with pytest.raises(ValueError, match="must be positive"):
        make(
            u.Q(R, "kpc"),
            u.Q(z, "kpc"),
            u.Q(tab, "kpc2/Myr2"),
            S0,
            T0,
            R_scale=u.Q(-1.0, "kpc"),
            **KW,
        )
    with pytest.raises(ValueError, match="dPhi_dR and dPhi_dz"):
        make(
            u.Q(R, "kpc"),
            u.Q(z, "kpc"),
            u.Q(tab, "kpc2/Myr2"),
            S0,
            T0,
            dPhi_dR=u.Q(tab, "kpc/Myr2"),
            **KW,
        )
