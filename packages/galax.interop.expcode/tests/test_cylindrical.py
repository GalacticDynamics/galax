"""`load_cylindrical` against an EXP run written by the tests (see conftest)."""

import contextlib
import math

import h5py
import jax
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.interop.expcode as gxe
import galax.potential as gp

USYS = gxe.exp_units(length=u.Q(2, "kpc"), mass=u.Q(1e10, "Msun"))
# The spline's error on the fixture's 113 x 97 grid, relative to the largest
# value on the sample.
POT_TOL, ACC_TOL = 1e-4, 1e-3
TIMES = np.array([0.0, 10.0, 30.0])


def points() -> jax.Array:
    """Positions inside the fixture's grid, dense near the plane and the axis."""
    rng, n = np.random.default_rng(1), 1000
    R, phi = np.exp(rng.uniform(np.log(1e-2), np.log(15), n)), rng.uniform(0, 7, n)
    z = rng.normal(size=n) * 2.0
    return jnp.asarray(np.stack([R * np.cos(phi), R * np.sin(phi), z], -1))


XS = points()


def rel_err(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def check(pot, phi, x=XS, t: float = 0.0) -> None:
    assert rel_err(gp.potential(pot, x, t), jax.vmap(phi)(x)) < POT_TOL
    acc = -jax.vmap(jax.grad(phi))(x)
    assert rel_err(gp.acceleration(pot, x, t), acc) < ACC_TOL


@pytest.mark.parametrize(("same_tables", "g"), [(True, 1.0), (False, 0.5)])
def test_matches_direct_sum(make_disk, same_tables: bool, g: float) -> None:
    """The cos and sin layout, the signs and G, with equal and unequal tables."""
    units = [("length", "kpc", 1), ("mass", "Msun", 1e10), ("G", "none", g)]
    run = make_disk(mmax=3, nmax=3, units=units, same_tables=same_tables)
    pot = run.load()
    assert isinstance(pot, gp.CylindricalBasisPotential)
    # Equal tables are stored once.
    assert pot.Phi_nm(0.0).shape[2] == (3 if same_tables else 6)
    check(pot, run.direct_sum(run.values[0], g=g))


@pytest.mark.parametrize(("cmapr", "cmapz"), [(1, 1), (1, 2), (0, 1), (1, 0)])
def test_grid_maps(make_disk, cmapr: int, cmapz: int) -> None:
    """The nodes are where EXP puts them for each map: the tables are exact there."""
    run = make_disk(cache_kw={"cmapr": cmapr, "cmapz": cmapz})
    R, z = (v.ravel() for v in np.meshgrid(run.R[5:106:7], run.z[3:94:10]))
    x = jnp.asarray(np.stack([0.6 * R, 0.8 * R, z], -1))
    phi = jax.vmap(run.direct_sum(run.values[0]))(x)
    # Only cmapz = 2 leaves cells too tall for the spline; the warning says where.
    span = rf"between \|z\| = {run.z[-2]:.3g} and {run.z[-1]:.3g} "
    with (
        pytest.warns(UserWarning, match=span)
        if cmapz == 2
        else contextlib.nullcontext()
    ):
        pot = run.load(units=USYS)
    assert rel_err(gp.potential(pot, x, 0.0), phi) < 1e-10


def test_on_the_axis(make_disk) -> None:
    """The row at R = 0, in place of EXP's first one, continues the tables smoothly."""
    run = make_disk()
    # Off the axis by a hair, where the direct sum's azimuth is defined.
    x = jnp.asarray([[R, 1e-9, z] for R in (0.0, 1e-5, 1e-3) for z in (-1.0, 0.0, 2.0)])
    pot, phi = run.load(units=USYS), run.direct_sum(run.values[0])
    check(pot, phi, x)
    # A wrong m = 0 value in the added row shows in the curvature.
    got = jax.vmap(jax.hessian(lambda x: gp.potential(pot, x, 0.0)))(x)
    assert rel_err(got, jax.vmap(jax.hessian(phi))(x)) < 1e-3


@pytest.mark.parametrize(("m", "n", "tol"), [(0, 0, 0.1), (9, 0, 0.1), (8, 1, 0.8)])
def test_outside_the_grid(make_disk, m: int, n: int, tol: float) -> None:
    """Each term goes on as a multipole, also those the default degree 8 lacks.

    The term with n = 1 is odd in z, so its lowest degree is m + 1.
    """
    values = np.zeros((1, m + 1, 2), complex)
    values[0, m, n] = 1.0
    run = make_disk(mmax=m, values=values)
    x = XS / jnp.linalg.vector_norm(XS, axis=-1, keepdims=True) * 1.5 * run.R[-1]
    # A term that is lost gives 1. The closed form has some mass out here, so it is
    # a vacuum field only to a few percent, and the odd one only roughly.
    expected = jax.vmap(run.direct_sum(values[0]))(x)
    assert rel_err(gp.potential(run.load(units=USYS), x, 0.0), expected) < tol


def test_nan_table_is_not_hidden(make_disk) -> None:
    run = make_disk()
    with h5py.File(run.cache, "r+") as f:
        f["Sine/2/1/potS"][3, 3] = np.nan
    assert jnp.isnan(gp.potential(run.load(units=USYS), XS, 0.0)).any()


@pytest.mark.parametrize(
    ("config", "keep"),
    [
        ("mmax: 3\nEVEN_M: true\n", [0, 2]),
        ("{mmax: 3, EVEN_M: false, mlim: 1}", [0, 1]),
        ("mlim: 1\nEVEN_M: yes", [0]),
        ("mlim: -1", [0, 1, 2, 3]),  # the N-body code's default: no limit
        ("mlim: 0", [0]),
    ],
)
def test_config_drops_terms(make_disk, config: str, keep: list[int]) -> None:
    """EVEN_M and mlim in EXP's saved config drop the terms EXP skips."""
    run = make_disk(mmax=3, config=config)
    kept = np.where(np.isin(np.arange(4), keep)[:, None], run.values[0], 0)
    check(run.load(units=USYS), run.direct_sum(kept))


def test_truncation(make_disk) -> None:
    run = make_disk(mmax=3, nmax=3)
    pot = run.load(units=USYS, m_max=1, n_max=0)
    assert pot.Snm(0.0).shape == (2, 2)  # (cos, sin tables of n = 0; m = 0, 1)
    check(pot, run.direct_sum(run.values[0][:2, :1]))
    # The file's mlim truncates too, so the tables above it are not kept.
    run = make_disk(mmax=3, nmax=3, config="mlim: 1")
    assert run.load(units=USYS).Snm(0.0).shape[1] == 2
    assert run.load(units=USYS, m_max=0).Snm(0.0).shape[1] == 1
    for bad in ({"m_max": 4}, {"n_max": 3}, {"m_max": -1}, {"n_max": -1}):
        with pytest.raises(ValueError, match=r"m_max must be in \[0, 3\]"):
            run.load(units=USYS, **bad)


def test_imaginary_part_at_m0_is_ignored(make_disk) -> None:
    """EXP drops it (`CylCoefs::CylCoefs`): old files can hold garbage there."""
    values = np.ones((1, 3, 2), complex)
    values.imag[:, 0] = np.nan
    pot = make_disk(values=values).load(units=USYS)
    x = jnp.asarray([[1.0, 0, 0], [100.0, 0, 0]])  # it would show outside the grid
    assert jnp.isfinite(gp.potential(pot, x, 0.0)).all()


@pytest.mark.parametrize(
    ("cache_attrs", "coef_attrs", "match"),
    [
        ({"Version": None}, {}, "older layout"),
        ({"geometry": "sphere"}, {}, "not an EXP EmpCylSL cache"),
        ({"forceID": "SLGridSph"}, {}, "not an EXP EmpCylSL cache"),
        ({}, {"forceID": ""}, None),  # what pyEXP writes
        ({}, {"forceID": "FlatDisk"}, "does not hold EmpCylSL"),
        ({}, {"forceID": "CBDisk"}, "does not hold EmpCylSL"),
        ({}, {"geometry": "sphere"}, "does not hold EmpCylSL"),
        ({}, {"fieldID": "polar velocity"}, "does not hold EmpCylSL"),
        ({}, {"mmax": 1}, r"\(mmax, nmax\)"),
        ({}, {"nmax": 1}, r"\(mmax, nmax\)"),
    ],
)
def test_layouts(make_disk, cache_attrs, coef_attrs, match) -> None:
    run = make_disk(cache_kw={"attrs": cache_attrs})
    with h5py.File(run.coefs, "a") as f:
        f.attrs.update(coef_attrs)
    with pytest.raises(ValueError, match=match) if match else contextlib.nullcontext():
        run.load(units=USYS)


def test_units_must_be_the_runs(make_disk) -> None:
    run = make_disk(units=[("length", "kpc", 1), ("mass", "Msun", 1e10)])
    with pytest.raises(ValueError, match="sets the run's units to kpc"):
        run.load(units="galactic")


def test_rotation_not_implemented(make_disk) -> None:
    c, s = math.cos(0.1), math.sin(0.1)
    run = make_disk(rotations=np.array([[[c, -s, 0], [s, c, 0], [0, 0, 1]]]))
    with pytest.raises(NotImplementedError, match="Rotation"):
        run.load(units=USYS)


def test_time_series_with_a_moving_centre(make_disk) -> None:
    """Coefficients and centre are linear in time, NaN outside the run."""
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(2, 3, 2)) + 1j * rng.normal(size=(2, 3, 2))
    centers = np.array([[0.0, 0, 0], [1.0, 2.0, 0], [3.0, 2.0, -1.0]])
    run = make_disk(
        times=TIMES, values=a + b * TIMES[:, None, None] / 10, centers=centers
    )
    pot = run.load(units=USYS)
    assert isinstance(pot, gp.TransformedPotential)
    assert isinstance(pot.xop, gp.ops.Translate)
    phi, c = run.direct_sum(a + 2 * b), jnp.asarray([2.0, 2.0, -0.5])
    check(pot, lambda x: phi(x - c), XS + c, 20.0)
    assert jnp.isnan(gp.potential(pot, XS[0], 30.1))
    # One snapshot is a static potential.
    last = run.load(units=USYS, snapshots=-1)
    phi = run.direct_sum(run.values[2])
    check(last, lambda x: phi(x - centers[2]), XS + centers[2], 1e4)


def test_float32(make_disk) -> None:
    """Loaded and evaluated with x64 off, a run stays float32 and close to float64."""
    run = make_disk(times=TIMES)
    pot64, xs = run.load(units=USYS), XS[:50]
    expected = [gp.potential(pot64, xs, 12.0), gp.acceleration(pot64, xs, 12.0)]
    with jax.enable_x64(False):  # noqa: FBT003
        pot = run.load(units=USYS)
        x, t = jnp.asarray(xs, dtype=jnp.float32), jnp.asarray(12.0, dtype=jnp.float32)
        got = [gp.potential(pot, x, t), gp.acceleration(pot, x, t)]
    for g, e, tol in zip(got, expected, (1e-5, 1e-3), strict=True):
        assert g.dtype == jnp.float32
        assert rel_err(g, e) < tol
