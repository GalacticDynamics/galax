"""`load_spherical` against an EXP run written by the tests (see conftest)."""

import contextlib
import itertools
import math
import warnings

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
    pot = run.load()
    ref = scf_reference(run.values[0], 3, scale=scale, g=g)
    x, t = XS * scale, 0.0
    assert rel_err(gp.potential(pot, x, t), gp.potential(ref, x, t)) < POT_TOL
    assert rel_err(gp.acceleration(pot, x, t), gp.acceleration(ref, x, t)) < ACC_TOL


def test_sim_written_file_loads(make_run) -> None:
    """EXP's N-body code: units "none", identity Rotation, Center at 0."""
    none = [("length", "none", 1), ("mass", "none", 1), ("time", "none", 1)]
    run = make_run(units=[*none, ("G", "none", 1)])
    pot = run.load(units=USYS)
    assert isinstance(pot, gp.SphericalBasisPotential)


def test_center_and_rotation_default(make_run) -> None:
    """Without Center or Rotation (older EXP), they are 0 and identity, as in pyEXP."""
    run = make_run()
    expected = gp.potential(run.load(units=USYS), XS, 0.0)
    with h5py.File(run.coefs, "r+") as f:
        for g in f["snapshots"].values():
            del g.attrs["Center"], g.attrs["Rotation"]
    assert jnp.array_equal(gp.potential(run.load(units=USYS), XS, 0.0), expected)


def test_model_range_must_cover_cache(make_run, tmp_path) -> None:
    run = make_run()  # the cache covers 1e-3 < r < 1e3
    for lo, hi in ((0.1, 1e5), (1e-5, 100)):  # one end inside the cache's range
        short = tmp_path / f"{lo}" / "model.txt"  # same name: no mismatch warning
        short.parent.mkdir()
        short.write_text(f"2\n{lo} 1 1 -1\n{hi} 1 1 -0.5\n")
        with pytest.raises(ValueError, match="covers r"):
            run._replace(model=short).load(units=USYS)


def test_cache_range_rounding_is_allowed(make_run) -> None:
    """EXP clips the cache to the model's range, up to rounding in xi."""
    run = make_run(cache_attrs={"rmin": 1e-4 * (1 - 1e-9), "rmax": 1e4 * (1 + 1e-9)})
    run.load(units=USYS)


@pytest.mark.parametrize(
    ("cmap", "cache_attrs"),
    [
        (0, {}),
        (1, {}),
        (1, {"rmapping": 3.0}),
        (1, {"scale": 3.0, "rmapping": 1.0}),  # EXP reads scale first
        (2, {}),
    ],
)
def test_knot_radii(make_run, cmap: int, cache_attrs: dict) -> None:
    """The knots are where EXP puts them for each radial map."""
    run = make_run(lmax=2, nmax=3, cmap=cmap, cache_attrs=cache_attrs)
    pot, ref = run.load(units=USYS), scf_reference(run.values[0], 2)
    r = run.knots[(run.knots > 0.1) & (run.knots < 100)]
    x = jnp.asarray(r[:, None] * np.array([0.6, 0.0, 0.8]))
    # Not round-off: the loader interpolates the model's potential linearly
    # between its rows (measured 1.5e-5 for cmap = 0, rounded up). Knots in the
    # wrong places (another cmap or rmapping) put it above 1e-2.
    assert rel_err(gp.potential(pot, x, 0.0), gp.potential(ref, x, 0.0)) < 5e-5


@pytest.mark.parametrize(
    "config",
    [
        "Lmax: 3\nNO_L1: true\nEVEN_M: yes\nEVEN_L: false\n",
        "{Lmax: 3, nmax: 3, NO_L1: true, EVEN_M: Y, EVEN_L: false}",  # flow style
    ],
)
def test_basis_flags_drop_terms(make_run, config: str) -> None:
    """Flags in EXP's saved config drop the terms EXP skips when evaluating."""
    run = make_run(lmax=3, nmax=3, config=config)
    ls, ms = np.tril_indices(4)
    kept = run.values[0] * ((ls != 1) & (ms % 2 == 0))[:, None]
    with pytest.warns(UserWarning, match="EVEN_M"):
        pot = run.load(units=USYS)
    with pytest.warns(UserWarning, match="EVEN_M"):  # EXP's first wrong term: (2, 2)
        run.load(units=USYS, l_max=2)
    ref = scf_reference(kept, 3)
    # No warning where EXP is right: below l = 2, or with M0_ONLY.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run.load(units=USYS, l_max=1)
        make_run(lmax=3, nmax=3, config=config + "\nM0_ONLY: true").load(units=USYS)
    assert rel_err(gp.potential(pot, XS, 0.0), gp.potential(ref, XS, 0.0)) < POT_TOL


@pytest.mark.parametrize(
    ("config", "keep"),
    [
        ("NO_L0: true\nEVEN_L: True\n", lambda l, _m: l == 2),
        ("{EVEN_L: 'yes', NO_L0: \"true\"}", lambda l, _m: l == 2),  # quoted
        ("M0_ONLY: on\nMY_NO_L0: true\n", lambda _l, m: m == 0),  # not NO_L0
    ],
)
def test_other_basis_flags(make_run, config: str, keep) -> None:
    run = make_run(lmax=3, nmax=3, config=config)
    ls, ms = np.tril_indices(4)
    ref = scf_reference(run.values[0] * keep(ls, ms)[:, None], 3)
    pot = run.load(units=USYS)
    assert rel_err(gp.potential(pot, XS, 0.0), gp.potential(ref, XS, 0.0)) < POT_TOL


def test_snapshots_past_count_are_ignored(make_run) -> None:
    """As in EXP, only the first `count` groups are snapshots."""
    run = make_run(times=TIMES)
    with h5py.File(run.coefs, "r+") as f:
        f["count"][()] = 2
    pot = run.load(units=USYS)
    assert jnp.isfinite(gp.potential(pot, XS[0], TIMES[1]))
    assert jnp.isnan(gp.potential(pot, XS[0], TIMES[2]))
    # A file without `count` (not one EXP writes): every group is a snapshot.
    with h5py.File(run.coefs, "r+") as f:
        del f["count"]
    assert jnp.isfinite(gp.potential(run.load(units=USYS), XS[0], TIMES[2]))


def test_units_must_be_the_runs(make_run) -> None:
    """Units other than the ones the file records are refused, not relabelled."""
    run = make_run(units=[("length", "kpc", 1), ("mass", "Msun", 1e10)])
    with pytest.raises(ValueError, match="sets the run's units to kpc"):
        run.load(units="galactic")
    # Only the length recorded: the time then depends on the mass given.
    run = make_run(units=[("length", "kpc", 1), ("mass", "none", 1)])
    with pytest.raises(ValueError, match="sets the run's units to kpc, but"):
        run.load(units=u.unitsystem("pc", "Myr", "Msun", "rad"))
    run.load(units="galactic")
    # Only the mass recorded: with the length given, it fixes the time.
    run = make_run(units=[("length", "none", 1), ("mass", "Msun", 1e10)])
    with pytest.raises(ValueError, match=r"sets the run's units to 4\.71483 Myr"):
        run.load(units="galactic")
    run.load(units=gxe.exp_units(run.coefs, length=u.Q(1, "kpc")))
    # Only a velocity recorded: with the length given, it fixes the time.
    run = make_run(units=[("length", "none", 1), ("velocity", "km/s", 1)])
    with pytest.raises(ValueError, match=r"sets the run's units to 977\.7"):
        run.load(units="galactic")
    # A time recorded without the mass.
    run = make_run(
        units=[("length", "kpc", 1), ("mass", "none", 1), ("time", "Myr", 1)]
    )
    with pytest.raises(ValueError, match="sets the run's units to kpc, Myr"):
        run.load(units=u.unitsystem("kpc", "Gyr", "Msun", "rad"))


def test_units_define_an_unrecorded_run(make_run) -> None:
    """Without recorded scales, any units are the run's: only L and T matter."""
    run = make_run()
    usys = u.unitsystem("kpc", USYS["time"], "Msun", "rad")  # mass is not 1e10 Msun
    x = jnp.asarray([2.0, 0, 0])
    assert gp.potential(run.load(units=usys), x, 0.0) == gp.potential(
        run.load(units=USYS), x, 0.0
    )


def test_recorded_units_load(make_run) -> None:
    """Units recorded in the file are taken as they are, also when passed."""
    # A time scale rounded to 3 digits.
    units = [("length", "kpc", 1), ("mass", "Msun", 1e10), ("time", "Myr", 4.71)]
    run = make_run(units=units)
    usys = gxe.exp_units(run.coefs)
    for pot in (run.load(), run.load(units=usys)):
        assert pot.units["time"] == usys["time"]


def test_snapshot_times_ordered_and_unique(make_run) -> None:
    """As in pyEXP: sorted by time, and a later group wins at the same time."""
    run = make_run(times=[0.0, 20.0, 10.0, 20.0])
    pot = run.load(units=USYS, snapshots=-1)  # the last in time: the 4th group
    expected = gp.potential(scf_reference(run.values[3], 2), XS, 0.0)
    assert rel_err(gp.potential(pot, XS, 0.0), expected) < POT_TOL
    # A selection in any order is used in time order.
    x = jnp.asarray([3.0, -1.0, 2.0])
    p10, p01 = (run.load(units=USYS, snapshots=s) for s in ((1, 0), [0, 1]))
    for t in (0.0, 5.0, 10.0):
        a = gp.potential(p10, x, t)
        assert a == gp.potential(p01, x, t)
        assert jnp.isfinite(a)
    for empty in ([], slice(2, 2)):
        with pytest.raises(ValueError, match="no snapshots selected"):
            run.load(units=USYS, snapshots=empty)
    # Times are rounded to 8 decimals (`roundTime`) before they are compared:
    # both round to 10, where truncation would keep 9.99999999 apart.
    run = make_run(times=[0.0, 10.0 - 1e-10, 10.0 + 1e-10])
    with pytest.raises(IndexError):
        run.load(units=USYS, snapshots=2)
    expected = gp.potential(scf_reference(run.values[2], 2), XS, 0.0)
    pot = run.load(units=USYS, snapshots=1)
    assert rel_err(gp.potential(pot, XS, 0.0), expected) < POT_TOL


def test_missing_file(make_run, tmp_path) -> None:
    run = make_run()
    with pytest.raises(FileNotFoundError):
        run._replace(coefs=tmp_path / "nope.h5").load(units=USYS)


def test_model_name_mismatch_warns(make_run, tmp_path) -> None:
    run = make_run()
    other = tmp_path / "other.txt"
    other.write_text(run.model.read_text())
    with pytest.warns(UserWarning, match="model.txt"):
        run._replace(model=other).load(units=USYS)


def test_truncation_bounds(make_run) -> None:
    run = make_run(lmax=2, nmax=3)
    pot = run.load(units=USYS, l_max=1, n_max=0)
    assert (pot.l_max, pot.n_max) == (1, 0)
    assert run.load(units=USYS, l_max=0).l_max == 0  # the monopole alone
    # The kept terms are the (l <= 1, n = 0) ones: the first three rows.
    ref = scf_reference(run.values[0][:3, :1], 1)
    assert rel_err(gp.potential(pot, XS, 0.0), gp.potential(ref, XS, 0.0)) < POT_TOL
    for bad in ({"l_max": 3}, {"n_max": 3}, {"l_max": -1}, {"n_max": -1}):
        with pytest.raises(ValueError, match=r"l_max must be in \[0, 2\]"):
            run.load(units=USYS, **bad)


@pytest.mark.parametrize(
    ("cache_attrs", "coef_kw", "match"),
    [
        ({"Version": None}, {}, "older layout"),
        ({"rmapping": None}, {}, "older layout"),
        ({"rmapping": None, "scale": 1.0}, {}, None),  # EXP's old name, read
        ({"forceID": "EmpCylSL"}, {}, "not an EXP SLGridSph cache"),
        ({"geometry": "cylinder"}, {}, "not an EXP SLGridSph cache"),
        ({}, {"version": False}, "CoefficientOutputVersion"),
    ],
)
def test_layouts(make_run, cache_attrs, coef_kw, match) -> None:
    run = make_run(cache_attrs=cache_attrs, **coef_kw)
    with pytest.raises(ValueError, match=match) if match else contextlib.nullcontext():
        run.load(units=USYS)


def test_native_binary_refused(make_run, tmp_path) -> None:
    run = make_run()
    native = tmp_path / "outcoef.halo.run0"
    native.write_bytes(b"\x00" * 64)
    with pytest.raises(ValueError, match="native binary"):
        run._replace(coefs=native).load(units=USYS)


def test_coefs_must_match_cache(make_run) -> None:
    run = make_run(lmax=2, nmax=3)
    with h5py.File(run.coefs, "a") as f:
        f.attrs["lmax"] = 4
    with pytest.raises(ValueError, match=r"\(lmax, nmax\)"):
        run.load(units=USYS)
    for attrs, ok in (
        ({"forceID": ""}, True),  # what pyEXP writes
        ({"forceID": "BesselForce"}, False),
        ({"geometry": "cylinder"}, False),
        ({"fieldID": "velocity orthogonal function"}, False),
    ):
        run = make_run(lmax=2, nmax=3)
        with h5py.File(run.coefs, "a") as f:
            f.attrs.update(attrs)
        refused = pytest.raises(ValueError, match="does not hold SLGridSph")
        with contextlib.nullcontext() if ok else refused:
            run.load(units=USYS)


def test_model_potential_linear_in_r(make_run, tmp_path) -> None:
    """EXP interpolates the model's potential linearly in r (`odd2`)."""
    run = make_run()
    coarse = tmp_path / "coarse" / "model.txt"  # make_run writes tmp_path/model.txt
    coarse.parent.mkdir()
    mr = np.geomspace(1e-4, 1e4, 30)
    rows = "\n".join(f"{float(r)!r} 0 0 {-1 / (1 + float(r))!r}" for r in mr)
    coarse.write_text(f"! coarse Hernquist\n{mr.size}\n{rows}\n")
    # u_nl is the model's potential times the cache's eigenfunctions, so at the
    # knots the two loads differ by the ratio of the interpolated potentials.
    r = run.knots[(run.knots > 0.1) & (run.knots < 100)]
    x = jnp.asarray(r[:, None] * np.array([0.6, 0.0, 0.8]))
    fr = np.geomspace(1e-4, 1e4, 2000)  # conftest's write_model
    ratio = np.interp(r, mr, -1 / (1 + mr)) / np.interp(r, fr, -1 / (1 + fr))
    a = gp.potential(run._replace(model=coarse).load(units=USYS), x, 0.0)
    b = gp.potential(run.load(units=USYS), x, 0.0)
    assert rel_err(a, ratio * b) < 1e-9


def test_empty_model_refused(make_run, tmp_path) -> None:
    empty = tmp_path / "empty" / "model.txt"  # make_run writes tmp_path/model.txt
    empty.parent.mkdir()
    empty.write_text("! comments only\n# r rho M Phi\n\n")
    with pytest.raises(ValueError, match="no model rows"):
        make_run()._replace(model=empty).load(units=USYS)


def test_rotation_not_implemented(make_run) -> None:
    c, s = math.cos(0.1), math.sin(0.1)
    rot = np.array([[[c, -s, 0], [s, c, 0], [0, 0, 1]]])
    run = make_run(rotations=rot)
    with pytest.raises(NotImplementedError, match="Rotation"):
        run.load(units=USYS)


# ---------------------------------------------------------------------------
# Time dependence


TIMES = np.array([0.0, 10.0, 30.0])
CENTERS = np.array([[0.0, 0, 0], [1.0, 2.0, 0], [3.0, 2.0, -1.0]])


def linear_run(make_run, random_coefs):
    """Three snapshots whose coefficients are linear in time: a + b t."""
    a, b = random_coefs(2, 3, 2, seed=3)
    values = a + b * TIMES[:, None, None]
    return make_run(lmax=2, nmax=3, times=TIMES, values=values), a, b


def test_time_interpolation(make_run, random_coefs) -> None:
    run, a, b = linear_run(make_run, random_coefs)
    pot = run.load(units=USYS)
    t = 20.0  # in the run's time unit
    expected = gp.potential(scf_reference(a + b * t, 2), XS, t)
    assert rel_err(gp.potential(pot, XS, t), expected) < POT_TOL
    x = u.Q([3.0, -1.0, 2.0], "kpc")
    got = pot.potential(x, u.Q(t, USYS["time"])).ustrip("kpc2/Myr2")
    # A bare number is in the run's time unit; another unit converts.
    assert jnp.allclose(pot.potential(x, t).ustrip("kpc2/Myr2"), got, rtol=1e-12)
    t_gyr = u.Q(t, USYS["time"]).uconvert("Gyr")
    assert jnp.allclose(pot.potential(x, t_gyr).ustrip("kpc2/Myr2"), got, rtol=1e-12)
    # NaN just outside the first and last snapshots, at about twice the snap's
    # float32 tolerance (4 eps of 30, 1.4e-5).
    assert np.isnan(pot.potential(x, 30.0 + 3e-5).ustrip("kpc2/Myr2"))
    assert np.isnan(pot.potential(x, -3e-5).ustrip("kpc2/Myr2"))
    # The snapshot times, also converted to other units, are inside the range,
    # also when the first is not at t = 0.
    late = make_run(times=TIMES + 10.0).load(units=USYS)
    for p, ts in ((pot, TIMES), (late, TIMES + 10.0)):
        for t, unit in itertools.product(ts, (USYS["time"], "Myr", "Gyr", "yr", "s")):
            tq = u.Q(t, USYS["time"]).uconvert(unit)
            assert np.isfinite(p.potential(x, tq).ustrip("kpc2/Myr2"))


def test_snapshot_selection(make_run, random_coefs) -> None:
    run, _, _ = linear_run(make_run, random_coefs)
    x = u.Q([3.0, -1.0, 2.0], "kpc")
    pot = run.load(units=USYS, snapshots=slice(1, None))
    assert np.isnan(pot.potential(x, 5.0).ustrip("kpc2/Myr2"))
    assert np.isfinite(pot.potential(x, 20.0).ustrip("kpc2/Myr2"))


@pytest.mark.parametrize("snapshots", [1, [1]])
def test_single_snapshot_is_static(make_run, random_coefs, snapshots) -> None:
    run, a, b = linear_run(make_run, random_coefs)
    pot = run.load(units=USYS, snapshots=snapshots)
    expected = gp.potential(scf_reference(a + b * 10.0, 2), XS, 0.0)
    for t in (-100.0, 10.0, 1e4):
        assert rel_err(gp.potential(pot, XS, t), expected) < POT_TOL


def test_moving_centre(make_run, random_coefs) -> None:
    """At ``x + c(t)`` the moving expansion equals the static one at ``x``."""
    values = np.repeat(random_coefs(2, 3, 1), 3, axis=0)
    run = make_run(times=TIMES, values=values, centers=CENTERS)
    pot = run.load(units=USYS)
    assert isinstance(pot, gp.TranslatedPotential)
    expected = gp.potential(scf_reference(values[0], 2), XS, 0.0)
    for t, c in ((5.0, [0.5, 1.0, 0]), (20.0, [2.0, 2.0, -0.5])):
        assert rel_err(gp.potential(pot, XS + jnp.asarray(c), t), expected) < POT_TOL


def test_time_derivative_at_the_ends(make_run, random_coefs) -> None:
    """dPhi/dt at the first and last snapshot is the slope of its segment."""
    run, _, _ = linear_run(make_run, random_coefs)
    pot, x = run.load(units=USYS), jnp.asarray([3.0, -1.0, 2.0])
    dphi = jax.grad(gp.potential, argnums=2)
    for end, inside in ((0.0, 1e-3), (30.0, 30.0 - 1e-3)):
        assert jnp.allclose(dphi(pot, x, end), dphi(pot, x, inside), rtol=1e-10)


# ---------------------------------------------------------------------------
# JAX transforms and dtypes


def test_jit_vmap_grad(make_run) -> None:
    moving = make_run(times=TIMES, centers=CENTERS).load(units=USYS)
    x, t = jnp.asarray([3.0, -1.0, 2.0]), jnp.asarray(12.0)
    phi = gp.potential(moving, x, t)
    assert jnp.allclose(jax.jit(gp.potential)(moving, x, t), phi, rtol=1e-12)
    xs = jnp.asarray(random_points(5, 0.1, 10.0))
    vm = jax.vmap(gp.potential, in_axes=(None, 0, None))(moving, xs, t)
    assert jnp.allclose(vm, gp.potential(moving, xs, t), rtol=1e-12)
    grad = jax.grad(gp.potential, argnums=1)(moving, x, t)
    assert jnp.allclose(grad, -gp.acceleration(moving, x, t), rtol=1e-10)


def test_float32_time_at_the_ends(make_run) -> None:
    """A float32 time at an end snapshot is that snapshot, also with x64 on."""
    # In float32, 0.7 rounds down and 100.3 up: both land just outside the run.
    pot = make_run(times=[0.7, 1.1, 100.3]).load(units=USYS)
    x = jnp.asarray([3.0, -1.0, 2.0], dtype=jnp.float32)
    dphi = jax.grad(gp.potential, argnums=2)  # the segment's slope, not 0
    for end, inside in ((0.7, 0.9), (100.3, 50.0)):
        t = jnp.float32(end)
        assert jnp.allclose(gp.potential(pot, x, t), gp.potential(pot, x, end))
        assert jnp.allclose(dphi(pot, x, t), dphi(pot, x, inside), rtol=1e-5)


def test_float32(make_run) -> None:
    """Loaded and evaluated with x64 off, a run stays float32 and close to float64."""
    run = make_run(times=TIMES, centers=CENTERS)
    xs = np.asarray(random_points(20, 0.1, 10.0))
    pot64 = run.load(units=USYS)
    expected = [gp.potential(pot64, xs, 12.0), gp.acceleration(pot64, xs, 12.0)]
    with jax.enable_x64(False):  # noqa: FBT003
        pot = run.load(units=USYS)
        x, t = jnp.asarray(xs, dtype=jnp.float32), jnp.asarray(12.0, dtype=jnp.float32)
        got = [gp.potential(pot, x, t), gp.acceleration(pot, x, t)]
    # Measured 1.4e-7 and 2.5e-5, rounded up with room for other platforms.
    for g, e, tol in zip(got, expected, (1e-6, 1e-4), strict=True):
        assert g.dtype == jnp.float32
        assert rel_err(g, e) < tol
