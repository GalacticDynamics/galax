"""`load_spherical` against an EXP run written by the tests (see conftest)."""

import math

import h5py
import jax
import numpy as np
import pytest

import quaxed.numpy as jnp
import unxt as u

import galax.interop.expcode as gxe
import galax.potential as gp

USYS = gxe.exp_units(length=u.Q(1, "kpc"), mass=u.Q(1e10, "Msun"))
# The spline's error with the fixture's 400 knots, relative to the largest value
# on the sample: measured as 2.6e-6 and 9.5e-6 for 0.05 < r / scale < 20 and
# rounded up. The knots are uniform in EXP's mapped radius, so they are sparse
# in ln r towards both ends of the table, and the error grows there.
POT_TOL, ACC_TOL = 5e-6, 2e-5


def scf_reference(values: np.ndarray, lmax: int, *, scale=1.0, g=1.0):
    """SCF with EXP's coefficients mapped by hand, one (l, m, n) at a time."""
    nmax = values.shape[-1]
    S, T = np.zeros((nmax, lmax + 1, lmax + 1)), np.zeros((nmax, lmax + 1, lmax + 1))
    row = 0
    for l in range(lmax + 1):
        for m in range(l + 1):
            c = 1.0 if m == 0 else math.sqrt(2)
            S[:, l, m] = c * values[row].real
            T[:, l, m] = c * values[row].imag
            row += 1
    return gp.SCFPotential(
        m_tot=u.Q(g, USYS["mass"]),
        r_s=u.Q(scale, USYS["length"]),
        Snlm=S,
        Tnlm=T,
        units=USYS,
    )


def random_points(n: int, rmin: float, rmax: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    r = np.exp(rng.uniform(np.log(rmin), np.log(rmax), n))
    return v / np.linalg.norm(v, axis=-1, keepdims=True) * r[:, None]


# Where the tolerances above hold, in USYS (kpc).
XS = jnp.asarray(random_points(2000, 0.05, 20.0))


def rel_err(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.mark.parametrize(("scale", "g"), [(1.0, 1.0), (2.0, 0.5)])
def test_matches_scf(make_run, scale: float, g: float) -> None:
    """EXP's conventions map onto galax's: SCF from the same coefficients."""
    units = [("length", "kpc", 1), ("mass", "Msun", 1e10), ("G", "none", g)]
    run = make_run(lmax=3, nmax=4, scale=scale, units=units)
    pot = gxe.load_spherical(cache=run.cache, model=run.model, coefs=run.coefs)
    ref = scf_reference(run.values[0], 3, scale=scale, g=g)
    x, t = jnp.asarray(random_points(2000, 0.05 * scale, 20 * scale)), 0.0
    assert rel_err(gp.potential(pot, x, t), gp.potential(ref, x, t)) < POT_TOL
    assert rel_err(gp.acceleration(pot, x, t), gp.acceleration(ref, x, t)) < ACC_TOL


def test_sim_written_file_loads(make_run) -> None:
    """EXP's N-body code: units "none", identity Rotation, Center at 0."""
    none = [("length", "none", 1), ("mass", "none", 1), ("time", "none", 1)]
    run = make_run(units=[*none, ("G", "none", 1)])
    pot = gxe.load_spherical(
        cache=run.cache, model=run.model, coefs=run.coefs, units=USYS
    )
    assert isinstance(pot, gp.TabulatedRadialBasisPotential)


def test_model_range_must_cover_cache(make_run, tmp_path) -> None:
    run = make_run()
    short = tmp_path / "other" / "model.txt"  # same name: no mismatch warning
    short.parent.mkdir()
    short.write_text("2\n0.1 1 1 -1\n1.0 1 1 -0.5\n")
    with pytest.raises(ValueError, match="covers r"):
        gxe.load_spherical(cache=run.cache, model=short, coefs=run.coefs, units=USYS)


def test_model_name_mismatch_warns(make_run, tmp_path) -> None:
    run = make_run()
    other = tmp_path / "other.txt"
    other.write_text(run.model.read_text())
    with pytest.warns(UserWarning, match="model.txt"):
        gxe.load_spherical(cache=run.cache, model=other, coefs=run.coefs, units=USYS)


def test_truncation_bounds(make_run) -> None:
    run = make_run(lmax=2, nmax=3)
    kw = {"cache": run.cache, "model": run.model, "coefs": run.coefs, "units": USYS}
    pot = gxe.load_spherical(**kw, l_max=1, n_max=0)
    assert pot.Snlm(u.Q(0.0, "Myr")).shape == (1, 2, 2)
    assert (pot.l_max, pot.n_max) == (1, 0)
    for bad in ({"l_max": 3}, {"n_max": 3}, {"l_max": -1}):
        with pytest.raises(ValueError, match=r"l_max must be in \[0, 2\]"):
            gxe.load_spherical(**kw, **bad)


@pytest.mark.parametrize(
    ("cache_attrs", "coef_kw", "match"),
    [
        ({"Version": None}, {}, "older layout"),
        ({"rmapping": None, "scale": 1.0}, {}, "older layout"),
        ({"forceID": "EmpCylSL"}, {}, "not an EXP SLGridSph cache"),
        ({}, {"version": False}, "CoefficientOutputVersion"),
    ],
)
def test_old_layouts_refused(make_run, cache_attrs, coef_kw, match) -> None:
    run = make_run(cache_attrs=cache_attrs, **coef_kw)
    with pytest.raises(ValueError, match=match):
        gxe.load_spherical(
            cache=run.cache, model=run.model, coefs=run.coefs, units=USYS
        )


def test_native_binary_refused(make_run, tmp_path) -> None:
    run = make_run()
    native = tmp_path / "outcoef.halo.run0"
    native.write_bytes(b"\x00" * 64)
    with pytest.raises(ValueError, match="native binary"):
        gxe.load_spherical(cache=run.cache, model=run.model, coefs=native, units=USYS)


def test_coefs_must_match_cache(make_run, tmp_path) -> None:
    run = make_run(lmax=2, nmax=3)
    with h5py.File(run.coefs, "a") as f:
        f.attrs["lmax"] = 4
    with pytest.raises(ValueError, match=r"\(lmax, nmax\)"):
        gxe.load_spherical(
            cache=run.cache, model=run.model, coefs=run.coefs, units=USYS
        )


def test_rotation_not_implemented(make_run) -> None:
    c, s = math.cos(0.1), math.sin(0.1)
    rot = np.array([[[c, -s, 0], [s, c, 0], [0, 0, 1]]])
    run = make_run(rotations=rot)
    with pytest.raises(NotImplementedError, match="Rotation"):
        gxe.load_spherical(
            cache=run.cache, model=run.model, coefs=run.coefs, units=USYS
        )


# ---------------------------------------------------------------------------
# Time dependence


def linear_run(make_run, random_coefs, **kw):
    """Three snapshots whose coefficients are linear in time: a + b t."""
    lmax, nmax = 2, 3
    a, b = random_coefs(lmax, nmax, 2, seed=3)
    times = np.array([0.0, 10.0, 30.0])
    values = a + b * times[:, None, None]
    return make_run(lmax=lmax, nmax=nmax, times=times, values=values, **kw), a, b


def test_time_interpolation(make_run, random_coefs) -> None:
    run, a, b = linear_run(make_run, random_coefs)
    pot = gxe.load_spherical(
        cache=run.cache, model=run.model, coefs=run.coefs, units=USYS
    )
    t = 20.0  # in the run's time unit
    expected = gp.potential(scf_reference(a + b * t, 2), XS, t)
    assert rel_err(gp.potential(pot, XS, t), expected) < POT_TOL
    x = u.Q([3.0, -1.0, 2.0], "kpc")
    got = pot.potential(x, u.Q(t, USYS["time"])).ustrip("kpc2/Myr2")
    # A bare number is in the run's time unit; another unit converts.
    assert jnp.allclose(pot.potential(x, t).ustrip("kpc2/Myr2"), got, rtol=1e-12)
    t_gyr = u.Q(t, USYS["time"]).uconvert("Gyr")
    assert jnp.allclose(pot.potential(x, t_gyr).ustrip("kpc2/Myr2"), got, rtol=1e-12)
    # Finite at the first and last snapshots, NaN just outside them.
    assert np.isfinite(pot.potential(x, 0.0).ustrip("kpc2/Myr2"))
    assert np.isfinite(pot.potential(x, 30.0).ustrip("kpc2/Myr2"))
    assert np.isnan(pot.potential(x, 30.0 * (1 + 1e-6)).ustrip("kpc2/Myr2"))
    assert np.isnan(pot.potential(x, -1e-6).ustrip("kpc2/Myr2"))


def test_snapshot_selection(make_run, random_coefs) -> None:
    run, _, _ = linear_run(make_run, random_coefs)
    kw = {"cache": run.cache, "model": run.model, "coefs": run.coefs, "units": USYS}
    x = u.Q([3.0, -1.0, 2.0], "kpc")
    pot = gxe.load_spherical(**kw, snapshots=slice(1, None))
    assert np.isnan(pot.potential(x, 5.0).ustrip("kpc2/Myr2"))
    assert np.isfinite(pot.potential(x, 20.0).ustrip("kpc2/Myr2"))


@pytest.mark.parametrize("snapshots", [1, [1]])
def test_single_snapshot_is_static(make_run, random_coefs, snapshots) -> None:
    run, a, b = linear_run(make_run, random_coefs)
    pot = gxe.load_spherical(
        cache=run.cache,
        model=run.model,
        coefs=run.coefs,
        units=USYS,
        snapshots=snapshots,
    )
    expected = gp.potential(scf_reference(a + b * 10.0, 2), XS, 0.0)
    for t in (-100.0, 10.0, 1e4):
        assert rel_err(gp.potential(pot, XS, t), expected) < POT_TOL


def test_moving_centre(make_run, random_coefs) -> None:
    """At ``x + c(t)`` the moving expansion equals the static one at ``x``."""
    times = np.array([0.0, 10.0, 30.0])
    centers = np.array([[0.0, 0, 0], [1.0, 2.0, 0], [3.0, 2.0, -1.0]])
    values = np.repeat(random_coefs(2, 3, 1), 3, axis=0)
    run = make_run(times=times, values=values, centers=centers)
    pot = gxe.load_spherical(
        cache=run.cache, model=run.model, coefs=run.coefs, units=USYS
    )
    assert isinstance(pot, gp.TranslatedPotential)
    expected = gp.potential(scf_reference(values[0], 2), XS, 0.0)
    for t, c in ((5.0, [0.5, 1.0, 0]), (20.0, [2.0, 2.0, -0.5])):
        assert rel_err(gp.potential(pot, XS + jnp.asarray(c), t), expected) < POT_TOL


# ---------------------------------------------------------------------------
# JAX transforms and dtypes


@pytest.fixture
def moving(make_run):
    times = np.array([0.0, 10.0, 30.0])
    centers = np.array([[0.0, 0, 0], [1.0, 2.0, 0], [3.0, 2.0, -1.0]])
    run = make_run(times=times, centers=centers)
    return gxe.load_spherical(
        cache=run.cache, model=run.model, coefs=run.coefs, units=USYS
    )


def test_jit_vmap_grad(moving) -> None:
    x, t = jnp.asarray([3.0, -1.0, 2.0]), jnp.asarray(12.0)
    phi = gp.potential(moving, x, t)
    assert jnp.allclose(jax.jit(gp.potential)(moving, x, t), phi, rtol=1e-12)
    xs = jnp.asarray(random_points(5, 0.1, 10.0))
    vm = jax.vmap(gp.potential, in_axes=(None, 0, None))(moving, xs, t)
    assert jnp.allclose(vm, gp.potential(moving, xs, t), rtol=1e-12)
    grad = jax.grad(gp.potential, argnums=1)(moving, x, t)
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.allclose(grad, -gp.acceleration(moving, x, t), rtol=1e-10)
    # Also differentiable in time, through the interpolation.
    assert jnp.isfinite(jax.grad(gp.potential, argnums=2)(moving, x, t))


def test_float32(make_run) -> None:
    """Loaded and evaluated with x64 off, a run stays float32 and close to float64."""
    times = np.array([0.0, 10.0, 30.0])
    centers = np.array([[0.0, 0, 0], [1.0, 2.0, 0], [3.0, 2.0, -1.0]])
    run = make_run(times=times, centers=centers)
    kw = {"cache": run.cache, "model": run.model, "coefs": run.coefs, "units": USYS}
    xs = np.asarray(random_points(20, 0.1, 10.0))
    pot64 = gxe.load_spherical(**kw)
    expected = [gp.potential(pot64, xs, 12.0), gp.acceleration(pot64, xs, 12.0)]
    with jax.enable_x64(False):  # noqa: FBT003
        pot = gxe.load_spherical(**kw)
        x, t = jnp.asarray(xs, dtype=jnp.float32), jnp.asarray(12.0, dtype=jnp.float32)
        got = [gp.potential(pot, x, t), gp.acceleration(pot, x, t)]
    # Measured 1.4e-7 and 2.5e-5, rounded up.
    for g, e, tol in zip(got, expected, (1e-6, 5e-5), strict=True):
        assert g.dtype == jnp.float32
        assert rel_err(g, e) < tol
