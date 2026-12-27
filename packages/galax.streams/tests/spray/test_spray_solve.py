"""Tests for the experimental spray solver settings and progenitor orbit."""

import dataclasses
import re

from jaxtyping import Array

import diffrax as dfx
import jax
import jax.numpy as jnp
import jaxmore.loop_strategies as lstrat
import numpy as np
import pytest

import diffraxtra as dfxtra
import unxt as u

import galax.coordinates as gc
import galax.fields as gf
import galax.orbits as go
import galax.potential as gp
import galax.streams as gs
from .test_spray_times import TD_HOST, TD_T1
from galax.streams._src.spray.schedule import Times, Uniform
from galax.streams._src.spray.simulator import (
    _reached,
    evolve_per_particle,
    evolve_whole_stream,
)
from galax.streams._src.spray.solve import (
    _states_at,
    default_solver,
    host_terms,
    is_lattice,
    progenitor_states,
    solve_on,
)

POT = gp.MilkyWayPotential(units="galactic")
W0 = jnp.asarray([8.0, 0.0, 1.0, 0.0, 0.2, 0.05])  # kpc, kpc/Myr
SCHED = Uniform(jnp.asarray(1000.0), 5, 20, jnp.asarray(0.0))
ADAPTIVE = dfxtra.DiffEqSolver(
    dfx.Dopri8(),
    stepsize_controller=dfx.PIDController(rtol=1e-10, atol=1e-10),
    adjoint=dfx.RecursiveCheckpointAdjoint(),
    max_steps=10_000,
)


def test_default_solver_is_lattice() -> None:
    assert is_lattice(default_solver())
    assert not is_lattice(ADAPTIVE)


def test_progenitor_returns_today_leapfrog() -> None:
    """The backward then forward solve is reversible, ending at ``w_today``."""
    ws = _states_at(*progenitor_states(POT, W0, SCHED, default_solver()), ...)
    assert ws.shape == (SCHED.n_steps() + 1, 6)
    np.testing.assert_allclose(ws[-1], W0, rtol=0, atol=1e-12)


def test_progenitor_adaptive_matches_evaluate_orbit() -> None:
    ws = _states_at(*progenitor_states(POT, W0, SCHED, ADAPTIVE), ...)
    lattice = SCHED.lattice()
    w_start = ws[0]
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q(w_start[:3], "kpc"),
        p=u.Q(w_start[3:], "kpc/Myr"),
        t=u.Q(lattice[0], "Myr"),
    )
    solver = go.OrbitSolver.from_(
        dfxtra.DiffEqSolver(
            dfx.Dopri8(),
            stepsize_controller=dfx.PIDController(rtol=1e-12, atol=1e-12),
            max_steps=100_000,
        )
    )
    orbit = go.integrate.evaluate_orbit(POT, w0, t=u.Q(lattice, "Myr"), solver=solver)
    ref = jnp.concat(
        [
            u.ustrip("kpc", orbit.q.x)[:, None],
            u.ustrip("kpc", orbit.q.y)[:, None],
            u.ustrip("kpc", orbit.q.z)[:, None],
        ],
        axis=1,
    )
    np.testing.assert_allclose(ws[:, :3], ref, rtol=0, atol=1e-8)


def test_lattice_steps_exact() -> None:
    """A fixed-step solve over a lattice slice reproduces the saved states."""
    solver = default_solver()
    ws = _states_at(*progenitor_states(POT, W0, SCHED, solver), ...)
    lattice = SCHED.lattice()
    i = 7
    out = solve_on(
        solver,
        host_terms(POT, solver),
        (ws[i, :3], ws[i, 3:]),
        lattice[i:],
    )
    np.testing.assert_allclose(jnp.concat(out), ws[-1], rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "adjoint",
    [dfx.RecursiveCheckpointAdjoint(), dfx.ForwardMode(), dfx.DirectAdjoint()],
)
def test_adaptive_needs_int_max_steps(adjoint) -> None:
    """Unbounded, a NaN state would hang instead of giving NaN."""
    solver = dfxtra.DiffEqSolver(
        dfx.Dopri5(),
        stepsize_controller=dfx.PIDController(rtol=1e-6, atol=1e-6),
        adjoint=adjoint,
        max_steps=None,
    )
    with pytest.raises(ValueError, match="max_steps"):
        progenitor_states(POT, W0, SCHED, solver)


def test_adaptive_auto_max_steps() -> None:
    """The default ``max_steps="auto"`` resolves as in `diffraxtra.DiffEqSolver`."""
    solver = dfxtra.DiffEqSolver(
        dfx.Dopri8(),
        stepsize_controller=dfx.PIDController(rtol=1e-10, atol=1e-10),
        adjoint=dfx.RecursiveCheckpointAdjoint(),
    )
    assert solver.max_steps == "auto"
    ws = _states_at(*progenitor_states(POT, W0, SCHED, solver), ...)
    other = dataclasses.replace(solver, max_steps=4096)
    ref = _states_at(*progenitor_states(POT, W0, SCHED, other), ...)
    np.testing.assert_array_equal(ws, ref)


def test_failed_solve_gives_nan() -> None:
    """Too few ``max_steps`` gives NaN, under jit and with one lane failing."""
    solver = dfxtra.DiffEqSolver(
        dfx.Dopri5(),
        stepsize_controller=dfx.PIDController(rtol=1e-10, atol=1e-10),
        adjoint=dfx.RecursiveCheckpointAdjoint(),
        max_steps=3,
    )
    term = dfx.ODETerm(lambda t, y, args: jnp.asarray([y[1], -y[0]]))  # noqa: ARG005
    y0 = jnp.asarray([1.0, 0.0])

    def run(span: Array) -> Array:
        return solve_on(solver, term, y0, jnp.stack([0.0, span]))

    out = jax.jit(run)(jnp.asarray(100.0))
    assert np.all(np.isnan(out))

    spans = jnp.asarray([0.01, 100.0])
    good, bad = jax.jit(jax.vmap(run))(spans)
    np.testing.assert_allclose(good, [np.cos(0.01), -np.sin(0.01)], atol=1e-8)
    assert np.all(np.isnan(bad))


# --- Index time on a `Uniform` lattice, and the forward's memory ---------

NFW = gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")
W_NFW = jnp.asarray([30.0, 10.0, 20.0, 0.01, -0.15, -0.02])
KEY = jax.random.key(0)
MSAT = jnp.asarray(1e5)
LEAP = default_solver()
TSIT = dfxtra.DiffEqSolver(
    dfx.Tsit5(),
    stepsize_controller=dfx.ConstantStepSize(),
    adjoint=dfx.RecursiveCheckpointAdjoint(),
)


def _plummer(m: Array) -> gp.AbstractPotential:
    return gp.PlummerPotential(m_tot=m, r_s=4e-3, units="galactic")


def _run(mode, prog, solver, schedule, w=W_NFW) -> Array:
    """``(lead, trail, progenitor)`` stacked, ``(2 n + 1, 6)``."""
    sim = gs.spray.SpraySimulator(
        gs.spray.Fardal2015DF(), mode, progenitor_potential=prog, solver=solver
    )
    r = sim(KEY, NFW, w, MSAT, schedule)
    return jnp.concat([r.lead, r.trail, r.progenitor[None]])


def _while_bodies(hlo: str) -> list[str]:
    """Return the text of every while loop's body computation in ``hlo``."""
    comps = {
        m[1]: m[0]
        for m in re.findall(
            r"^((?:ENTRY )?%?([\w.\-]+) [^\n]*\{\n.*?\n\})$",
            hlo,
            flags=re.MULTILINE | re.DOTALL,
        )
    }
    return [comps[b] for b in re.findall(r"body=%?([\w.\-]+)", hlo)]


def test_uniform_time_map_has_no_grid_array() -> None:
    """A solve's gradient loop carries at most the step controller's index grid.

    `StepTo` keeps its ``(M,)`` index grid in the backward loops, two arrays of
    that size in all. Read from a ``(M,)`` table, the step's times would add
    to them, and to the forward loops.
    """
    sched = Uniform(jnp.asarray(300.0), 4, 20)  # M = 61 lattice points
    m = sched.n_steps() + 1
    mode = gs.spray.PerParticle(gs.spray.Copies())

    def loss(w: Array, t_age: Array) -> Array:
        return jnp.sum(_run(mode, _plummer, LEAP, Uniform(t_age, 4, 20), w))

    hlo = jax.jit(jax.grad(loss, argnums=(0, 1))).lower(W_NFW, sched.t_age)
    bodies = _while_bodies(hlo.compile().as_text())
    assert len(bodies) >= 6  # forward and backward of three solves
    for body in bodies:
        carry = body.split("\n")[0]
        assert len(re.findall(rf"f64\[{m}\]", carry)) <= 2, carry


def test_release_gate_ignores_an_ulp_of_index_time() -> None:
    """A time one ulp below a release index has reached it; a stage's does not."""
    start = jnp.asarray([0.0, 4000.0, 4065.0])
    ulp_below = jnp.nextafter(start, -jnp.inf)
    assert jnp.all(_reached(ulp_below, start))
    assert jnp.all(~_reached(start - 0.02, start))  # the stage of a `Tsit5` step


@pytest.mark.parametrize(
    "mode",
    [gs.spray.WholeStream(), gs.spray.PerParticle(gs.spray.Copies())],
    ids=["whole", "copies"],
)
def test_forward_has_no_full_trajectory_copy(mode) -> None:
    """The forward gathers the release states from the saved ``(q, p)``."""
    sched = Uniform(jnp.asarray(300.0), 4, 20)
    m = sched.n_steps() + 1
    run = jax.jit(lambda w: _run(mode, _plummer, LEAP, sched, w))
    assert f"f64[{m},6]" not in run.lower(W_NFW).compile().as_text()


_MODES = {
    "whole": (gs.spray.WholeStream(), _plummer),
    "copies-vmap": (gs.spray.PerParticle(gs.spray.Copies()), _plummer),
    "copies-scan1": (gs.spray.PerParticle(gs.spray.Copies(), lstrat.Scan), _plummer),
    "copies-scan4": (
        gs.spray.PerParticle(gs.spray.Copies(), lstrat.Scan, 4),
        _plummer,
    ),
    "track-vmap": (gs.spray.PerParticle(gs.spray.SharedTrack()), _plummer),
    "track-scan4": (
        gs.spray.PerParticle(gs.spray.SharedTrack(), lstrat.Scan, 4),
        _plummer,
    ),
    "none-vmap": (gs.spray.PerParticle(gs.spray.Copies()), None),
}
_SCHEDULES = {
    "uniform": Uniform(jnp.asarray(300.0), 6, 5),
    "times": Times(jnp.asarray([-120.0, -300.0, -30.0, -225.0, -165.0, -270.0]), 12),
}


@pytest.mark.filterwarnings("ignore:Chen2024DF without a progenitor:RuntimeWarning")
@pytest.mark.array_compare(
    file_format="text",
    reference_dir="reference/time_map",
    write_kwargs={"fmt": "%.17e"},  # every bit of a float64
    rtol=1e-9,  # see reference/README.md
    atol=1e-15,
)
@pytest.mark.parametrize("solver", [LEAP, TSIT], ids=["leapfrog", "tsit5"])
@pytest.mark.parametrize("schedule", list(_SCHEDULES))
@pytest.mark.parametrize("mode", list(_MODES))
def test_time_map_matches_base(mode, schedule, solver) -> np.ndarray:
    """The fixed-step forward as before a `Uniform` lattice's times came from scalars.

    The references are #1195's values. The index-time map reads each lattice
    point with the lattice's own expression, linear between points as on the
    table it replaces, so `Tsit5`'s stage times are unchanged too.
    """
    return np.asarray(_run(*_MODES[mode], solver, _SCHEDULES[schedule]))


# --- The `Uniform` map against its own lattice array ---------------------


def _grid(grid, sched):
    """``sched`` itself, or the array ``sched.lattice()``."""
    return sched if grid == "scalars" else sched.lattice()


def _seam(name, solver, w, grid):
    """Run one solve over ``grid`` from the rows ``w`` in the time-dependent host."""
    terms = host_terms(TD_HOST, solver)
    split = isinstance(solver.solver, gf.Leapfrog)
    w0 = w + 1e-3 * jnp.arange(10.0).reshape(5, 2, 1)  # 5 releases of 2 rows
    if name == "per_particle":
        idx = jnp.asarray([0, 3, 6, 9, 12])
        return evolve_per_particle(
            terms, solver, w0, idx, grid, lstrat.VMap, max_bands=2
        )
    if name == "whole_stream":
        grids = jax.tree.map(lambda x: jnp.asarray(x)[None], grid)
        active = jnp.ones((1, 9), bool)  # row 0 is the progenitor: 9 tracers
        return evolve_whole_stream(terms, solver, w0.reshape(10, 6), grids, active)
    y0 = (w0[..., :3], w0[..., 3:]) if split else w0
    y = solve_on(solver, terms, y0, grid, reverse=True)
    return jnp.concat(y, axis=-1) if split else y


@pytest.mark.parametrize("seam", ["per_particle", "whole_stream", "reverse"])
@pytest.mark.parametrize("solver", [LEAP, TSIT], ids=["leapfrog", "tsit5"])
def test_uniform_map_matches_its_lattice(seam, solver) -> None:
    """Reading a `Uniform`'s points from its scalars equals reading its array.

    Forward values and the gradients in ``w_today`` and ``t_age`` agree to
    round-off, in a time-dependent host with ``t1 != 0``. The pinned references
    check the same map against #1195, on one machine's round-off.
    """

    def run(grid, w, t_age):
        return _seam(seam, solver, w, _grid(grid, Uniform(t_age, 4, 5, TD_T1)))

    def both(w, t_age):
        return run("scalars", w, t_age), run("array", w, t_age)

    t_age = jnp.asarray(300.0)
    a, b = jax.jit(both)(W_NFW, t_age)
    assert jnp.all(jnp.isfinite(a))
    np.testing.assert_allclose(a, b, rtol=1e-13, atol=0)
    g = [
        jax.jit(jax.grad(lambda *x, k=k: jnp.sum(run(k, *x)), argnums=(0, 1)))(
            W_NFW, t_age
        )
        for k in ("scalars", "array")
    ]
    for x, y in zip(g[0], g[1], strict=True):
        assert jnp.all(jnp.isfinite(x))
        np.testing.assert_allclose(
            x, y, rtol=1e-12, atol=1e-12 * float(jnp.max(jnp.abs(y)))
        )


@pytest.mark.parametrize("solver", [LEAP, TSIT], ids=["leapfrog", "tsit5"])
def test_reversed_uniform_is_the_reversed_table(solver) -> None:
    """A reversed `Uniform` solve is the solve over its reversed table.

    The two programs compile apart, a scalar `_time_at(n - k)` against a
    vectorised lattice, so fused multiply-add may differ by an ulp; a wrong
    lattice point would be off by a whole step.
    """
    sched = Uniform(jnp.asarray(300.0), 4, 5, TD_T1)
    run = jax.jit(lambda g: _seam("reverse", solver, W_NFW, g))
    np.testing.assert_allclose(run(sched), run(sched.lattice()), rtol=1e-15, atol=0)
