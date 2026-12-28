"""Astropy times give the same result as `unxt` times."""

import astropy.units as apyu
import diffrax as dfx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

import unxt as u

import galax.coordinates as gc
import galax.potential as gp
import galax.streams.cluster as gsc

FIELD = gsc.CustomMassRateField(lambda _t, M, _args: -M / 1000.0, units="galactic")
M0 = u.Q(1e4, "Msun")
# A potential that changes with time.
M_TOT = gp.params.Linear(
    slope=u.Q(1e9, "Msun/Myr"),
    point_time=u.Q(0.0, "Myr"),
    point_value=u.Q(1e12, "Msun"),
)
POT = gp.KeplerPotential(m_tot=M_TOT, units="galactic")


def test_mass_solver():
    """``dM/dt = -M / Gyr`` leaves ``M0 / e`` after 1 Gyr."""
    soln = gsc.MassSolver().solve(FIELD, M0, 0.0 * apyu.Gyr, 1.0 * apyu.Gyr)
    assert jnp.allclose(soln.ys, 1e4 * np.exp(-1), rtol=1e-6)


def test_mass_solver_saveat():
    ts = np.array([0.5, 1.0])
    soln = gsc.MassSolver().solve(
        FIELD, M0, u.Q(0.0, "Gyr"), u.Q(1.0, "Gyr"), saveat=ts * apyu.Gyr
    )
    assert jnp.allclose(soln.ys, 1e4 * np.exp(-ts), rtol=1e-6)


def test_release_time_sampler():
    t0, t1 = u.Q(0.0, "Gyr"), u.Q(1.0, "Gyr")
    history = gsc.MassSolver().solve(
        FIELD, M0, t0, t1, dense=True, vectorize_interpolation=True
    )
    sampler = gsc.ReleaseTimeSampler(dm_dt=FIELD, m_of_t=history)
    kw = {"n_stars": 5, "mass_params": {}}
    got = sampler.sample(jr.key(0), 0.0 * apyu.Gyr, 1.0 * apyu.Gyr, **kw)
    exp = sampler.sample(jr.key(0), t0, t1, **kw)
    assert jnp.allclose(u.ustrip("Myr", got), u.ustrip("Myr", exp))


def test_mass_solver_run_dt0():
    solver = gsc.MassSolver(stepsize_controller=dfx.ConstantStepSize(), max_steps=2000)
    state = solver.init(FIELD, M0, u.Q(0.0, "Gyr"), None)
    out = solver.run(FIELD, state, u.Q(1.0, "Gyr"), None, dt0=1e-3 * apyu.Gyr)
    assert jnp.allclose(out.y, 1e4 * np.exp(-1), rtol=1e-6)


def test_mass_solver_init_and_step_args():
    """The decay rate is in ``args``, for a method that evaluates it at the start."""
    field = gsc.CustomMassRateField(
        lambda _t, M, args: -u.ustrip("1/Myr", args["rate"]) * M, units="galactic"
    )
    solver, t1 = gsc.MassSolver(), u.Q(0.1, "Gyr")
    exp_args = {"rate": u.Q(1.0, "1/Gyr")}
    exp_state = solver.init(field, M0, u.Q(0.0, "Gyr"), exp_args)
    exp = solver.step(field, exp_state, t1, exp_args).y

    args = {"rate": 1.0 / apyu.Gyr}
    state = solver.init(field, M0, u.Q(0.0, "Gyr"), args)
    assert jnp.allclose(solver.step(field, state, t1, exp_args).y, exp)
    assert jnp.allclose(solver.step(field, exp_state, t1, args).y, exp)


def test_tidal_radius_other_methods():
    x, r, mass = u.Q([8.0, 0, 0], "kpc"), u.Q(8.0, "kpc"), u.Q(1e4, "Msun")
    for func in (
        lambda t: gsc.tidal_radius(gsc.radius.Hoerner1957, POT, x, mass=mass, t=t),
        lambda t: gsc.tidal_radius(
            gsc.radius.King1962PointMass, POT, rperi=r, mass=mass, t=t
        ),
    ):
        got, exp = func(0.5 * apyu.Gyr), func(u.Q(0.5, "Gyr"))
        assert jnp.allclose(u.ustrip("kpc", got), u.ustrip("kpc", exp))


def test_tidal_radius_and_lagrange_points():
    """For quantity and array positions."""
    x, v, mass = u.Q([8.0, 0, 0], "kpc"), u.Q([0, 220.0, 0], "km/s"), u.Q(1e4, "Msun")
    xv_arr = (u.ustrip("kpc", x), u.ustrip("kpc/Myr", v))
    for xv in ((x, v), xv_arr):
        got = gsc.tidal_radius(POT, *xv, mass=mass, t=0.5 * apyu.Gyr)
        exp = gsc.tidal_radius(POT, *xv, mass=mass, t=u.Q(0.5, "Gyr"))
        assert jnp.allclose(
            u.ustrip(u.quantity.AllowValue, "kpc", got),
            u.ustrip(u.quantity.AllowValue, "kpc", exp),
        )

    masses = (mass, jnp.asarray(1e4))
    for xv, m in zip(((x, v), xv_arr), masses, strict=True):
        got = gsc.lagrange_points(POT, *xv, mass=m, t=0.5 * apyu.Gyr)
        exp = gsc.lagrange_points(POT, *xv, mass=m, t=u.Q(0.5, "Gyr"))
        assert jax.tree.all(jax.tree.map(jnp.allclose, got, exp))

    w = gc.PhaseSpaceCoordinate(q=x, p=v, t=u.Q(0.5, "Gyr"))
    got = gsc.lagrange_points(POT, w, mass=mass, t=0.5 * apyu.Gyr)
    exp = gsc.lagrange_points(POT, w, mass=mass)
    assert jax.tree.all(jax.tree.map(jnp.allclose, got, exp))
