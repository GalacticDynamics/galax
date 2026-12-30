"""`compute_orbit(..., saveat=...)` passes a `diffrax.SaveAt` to the solver."""

import diffrax as dfx
import jax
import pytest

import diffraxtra as dfxtra
import quaxed.numpy as jnp
import unxt as u

import galax.coordinates as gc
import galax.integrate as gi
import galax.orbits as go
import galax.potential as gp

POT = gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")
Q0 = jnp.asarray([[15.0, 0.0, 10.0], [30.0, -10.0, 5.0]])  # kpc
P0 = jnp.asarray([[0.0, 0.17, -0.05], [0.05, 0.12, 0.08]])  # kpc/Myr
N, K = 120, 10  # steps, save every K steps


def _solver(dt, adjoint):
    t0, t1, stepto, n = dfxtra.fixed_steps(0.0, dt, N)
    solver = go.OrbitSolver(
        gi.Leapfrog(), stepsize_controller=stepto, adjoint=adjoint, max_steps=n
    )
    return solver, jnp.stack([t0, t1])


def _xvt(orbit):
    return (
        u.ustrip("kpc", orbit.q.x),
        u.ustrip("kpc/Myr", orbit.p.x),
        u.ustrip("Myr", orbit.t),
    )


@pytest.mark.parametrize("dt", [1.0, -1.0], ids=["forward", "backward"])
def test_steps_matches_ts(dt):
    """``SaveAt(t0=True, steps=K)`` gives the rows of ``ts`` on the same grid."""
    solver, span = _solver(dt, dfxtra.ScanAdjoint())
    grid = span[0] + dt * jnp.arange(N + 1)
    w0 = (Q0, P0)

    ref = go.compute_orbit(POT, w0, grid[::K], solver=solver)
    got = go.compute_orbit(
        POT, w0, span, solver=solver, saveat=dfx.SaveAt(t0=True, steps=K)
    )

    assert got.shape == ref.shape == (2, N // K + 1)
    for a, b in zip(_xvt(got), _xvt(ref), strict=True):
        assert jnp.allclose(a, b, rtol=1e-12, atol=1e-12)


def test_phase_space_coordinate():
    """The `PhaseSpaceCoordinate` overload passes ``saveat`` to its second leg.

    ``max_steps`` is the second leg's step count, so no save slot is left empty.
    """
    solver = go.OrbitSolver(
        gi.Leapfrog(), stepsize_controller=dfx.ConstantStepSize(), max_steps=N
    )
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q(Q0, "kpc"), p=u.Q(P0, "kpc/Myr"), t=u.Q(-20.0, "Myr")
    )
    ts = jnp.linspace(0.0, 120.0, 13)
    ref = go.compute_orbit(POT, w0, ts, solver=solver, dt0=1.0)
    got = go.compute_orbit(
        POT,
        w0,
        ts[jnp.array([0, -1])],
        solver=solver,
        dt0=1.0,
        saveat=dfx.SaveAt(t0=True, steps=K),
    )
    for a, b in zip(_xvt(got), _xvt(ref), strict=True):
        assert jnp.allclose(a, b, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "w0",
    [
        (Q0, P0),
        gc.PhaseSpaceCoordinate(
            q=u.Q(Q0, "kpc"), p=u.Q(P0, "kpc/Myr"), t=u.Q(0, "Myr")
        ),
    ],
    ids=["position", "coordinate"],
)
@pytest.mark.parametrize("ts", [jnp.array([1.0]), jnp.linspace(0.0, 1.0, 3)])
def test_saveat_needs_a_span(w0, ts):
    """With ``saveat``, ``ts`` is the span, so any other number of times raises."""
    with pytest.raises(ValueError, match="span"):
        go.compute_orbit(POT, w0, ts, saveat=dfx.SaveAt(t0=True, steps=K))


@pytest.mark.parametrize("dt", [1.0, -1.0], ids=["forward", "backward"])
def test_hessian_matches_direct_adjoint(dt):
    """`jax.hessian` through ``saveat`` with `ScanAdjoint` equals `DirectAdjoint`."""

    def loss(w, adjoint):
        solver, span = _solver(dt, adjoint)
        orbit = go.compute_orbit(
            POT, w, span, solver=solver, saveat=dfx.SaveAt(t0=True, steps=K)
        )
        return jnp.sum(u.ustrip("kpc", orbit.q.x) ** 2)

    w = jnp.concat([Q0[0], P0[0]])
    scan = jax.jit(jax.hessian(lambda w: loss(w, dfxtra.ScanAdjoint())))(w)
    direct = jax.jit(jax.hessian(lambda w: loss(w, dfx.DirectAdjoint())))(w)
    assert jnp.allclose(scan, direct, rtol=1e-9, atol=1e-9)
