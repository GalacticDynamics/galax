"""N-body fields in `galax.integrate.solve`."""

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import unxt as u

import galax.integrate as gi
import galax.nbody as gn
import galax.potential as gp

HOST = gp.HernquistPotential(m_tot=1e12, r_s=5.0, units="galactic")
RNG = np.random.default_rng(0)
Q0 = jnp.asarray(RNG.normal(size=(8, 3)))
P0 = jnp.asarray(RNG.normal(size=(8, 3)) * 0.05)
FIELD = gn.NBodyField(
    masses=u.Q(np.full(8, 1e9), "Msun"), eps=u.Q(0.1, "kpc"), external_potential=HOST
)
T1 = 20.0  # Myr


@pytest.mark.parametrize("solver", [None, gi.Leapfrog(), dfx.Heun()])
def test_same_as_evolve(solver):
    want = gn.evolve(FIELD, Q0, P0, 0.0, T1 / 400, 400, save_every=100, solver=solver)
    problem = gi.IVP(FIELD, (Q0, P0), 0.0, T1)
    got = gi.solve(problem, solver, n_steps=400, saveat=jnp.linspace(0.0, T1, 5))
    assert jnp.all(got.stats["num_steps"] == 400)
    # Particles first, as for every orbit field.
    ys = [jnp.moveaxis(y, 0, 1) for y in got.ys]
    for a, b in zip(ys, want.ys, strict=True):
        assert a.shape == b.shape == (5, 8, 3)
        assert jnp.allclose(a, b, rtol=1e-11, atol=1e-12)


def test_reverse_mode_by_default():
    def field(m):
        masses = u.Q(m * jnp.ones(8), "1e9 Msun")
        return gn.NBodyField(masses=masses, eps=0.1, external_potential=HOST)

    def new(m, q0):
        soln = gi.solve(gi.IVP(field(m), (q0, P0), 0.0, T1), n_steps=400)
        return jnp.sum(soln.ys[0][:, -1] ** 2)

    def old(m, q0):
        soln = gn.evolve(field(m), q0, P0, 0.0, T1 / 400, 400)
        return jnp.sum(soln.ys[0][-1] ** 2)

    got, want = (jax.grad(f, argnums=(0, 1))(1.0, Q0) for f in (new, old))
    assert abs(want[0]) > 1e-3
    for a, b in zip(got, want, strict=True):
        assert jnp.allclose(a, b, rtol=1e-8, atol=1e-10)


def test_dense():
    problem = gi.IVP(FIELD, (Q0, P0), 0.0, T1)
    soln = gi.solve(problem, n_steps=400, dense=True, saveat=[T1 / 2])
    q, _ = soln.interpolation.evaluate(T1 / 2)
    assert jnp.allclose(q, soln.ys[0][:, 0], rtol=1e-12)


def test_needs_steps_or_a_solver():
    with pytest.raises(ValueError, match="n_steps"):
        gi.solve(gi.IVP(FIELD, (Q0, P0), 0.0, T1))


def test_needs_float64():
    problem = gi.IVP(FIELD, (Q0, P0), 0.0, T1)
    with (
        jax.enable_x64(False),  # noqa: FBT003
        pytest.raises(ValueError, match="needs float64"),
    ):
        gi.solve(problem, n_steps=10)


@pytest.mark.parametrize("solver", [dfx.Dopri8(), gi.default_solver])
def test_adaptive(solver):
    """A solver that picks its own steps needs no count."""
    problem = gi.IVP(FIELD, (Q0, P0), 0.0, T1)
    soln = gi.solve(problem, solver, saveat=[0.0, T1])
    energy = gn.total_energy(FIELD, soln)
    assert abs(energy[1] / energy[0] - 1) < 1e-6
