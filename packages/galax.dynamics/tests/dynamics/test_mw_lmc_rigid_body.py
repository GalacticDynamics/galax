"""`galax.nbody.RigidBodyField` reproduces `gd.examples.RigidMWandLMCField`.

Lives here, not in `galax.nbody`'s tests, because it imports `galax.dynamics`,
which sits above `galax.nbody`.
"""

import diffrax as dfx
import equinox as eqx
import jax.numpy as jnp
import numpy as np

import unxt as u

import galax.dynamics as gd
import galax.nbody as gn
import galax.orbits.dynamical_friction as df
import galax.potential as gp

MW = gp.MilkyWayPotential(units="galactic")
LMC = gp.NFWPotential(m=1e11, r_s=5, units="galactic")
SIGMA = float(u.ustrip("kpc/Myr", u.Q(130, "km/s")))


def test_rigid_body_field_reproduces_the_mw_lmc_example():
    """With the same equations and solver, the trajectories agree to 1e-7."""
    old = gd.examples.RigidMWandLMCField(
        mw_pot=MW, lmc_pot=LMC, sigma_func=lambda _: SIGMA, b_coulomb_min=u.Q(1, "kpc")
    )
    fric = gn.ChandrasekharFriction(
        "lmc",
        "mw",
        mass=old.mass_lmc,
        coulomb_log=eqx.Partial(df.sqrt_log_ratio, b_min=1.0),
        velocity_dispersion=SIGMA,
    )
    new = gn.RigidBodyField({"mw": MW, "lmc": LMC}, friction=(fric,))

    q0 = jnp.array([[0.0, 0, 0], [-0.8, -41.5, -26.8]])
    p0 = jnp.array([[0.0, 0, 0], u.ustrip("kpc/Myr", u.Q([-56.0, -219, 186], "km/s"))])
    ts = jnp.linspace(0, -6000, 61)

    def solve(f, y0):
        return dfx.diffeqsolve(
            dfx.ODETerm(f),
            dfx.Dopri8(),
            t0=ts[0],
            t1=ts[-1],
            dt0=None,
            y0=y0,
            saveat=dfx.SaveAt(ts=ts),
            stepsize_controller=dfx.PIDController(rtol=1e-10, atol=1e-10),
            max_steps=None,
        ).ys

    def old_f(t, y, args):
        (vm, am), (vl, al) = old(t, ((y[0][0], y[1][0]), (y[0][1], y[1][1])), args)
        return jnp.stack([vm, vl]), jnp.stack([am, al])

    q_new = solve(new, (q0, p0))[0]
    q_old = solve(old_f, (q0, p0))[0]
    # Equal equations; only the order of floating-point operations differs.
    np.testing.assert_allclose(q_new, q_old, rtol=1e-7, atol=1e-7)
    # The LMC moves tens of kpc, so the comparison is not trivially passed.
    assert jnp.ptp(q_new[:, 1, 0]) > 10
