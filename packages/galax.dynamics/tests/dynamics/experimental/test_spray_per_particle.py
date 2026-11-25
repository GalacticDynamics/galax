"""Tests for `SpraySimulator` in per-particle mode with progenitor copies."""

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import jaxmore.loop_strategies as lstrat
import numpy as np
import pytest

import galax.dynamics as gd
import galax.potential as gp
from .test_spray_whole_stream import (
    COUNT,
    HOST,
    KEY,
    LEAP,
    MSAT,
    USYS,
    W_TODAY,
    _Counted,
    adaptive,
    plummer,
    release_ics,
)
from galax.dynamics._src.experimental.df import sample_releases
from galax.dynamics._src.experimental.fields import _CopiesField
from galax.dynamics._src.experimental.simulator import evolve_per_particle
from galax.dynamics._src.experimental.solve import host_terms, progenitor_states

gde = gd.experimental
LOOPS = [lstrat.VMap, lstrat.Scan]


@pytest.mark.filterwarnings("ignore:Chen2024DF without a progenitor:RuntimeWarning")
@pytest.mark.parametrize("prog", [None, plummer])
@pytest.mark.parametrize("loop", LOOPS)
def test_copies_match_whole_stream(loop, prog) -> None:
    sched = gde.Uniform(jnp.asarray(300.0), 5, 8)
    df = gde.Chen2024DF()
    whole = gde.SpraySimulator(df, gde.WholeStream(), progenitor_potential=prog)
    per = gde.SpraySimulator(
        df, gde.PerParticle(gde.Copies(), loop), progenitor_potential=prog
    )
    want = whole(KEY, HOST, W_TODAY, MSAT, sched)
    got = per(KEY, HOST, W_TODAY, MSAT, sched)
    for g, w in ((got.lead, want.lead), (got.trail, want.trail)):
        np.testing.assert_allclose(g[:, :3], w[:, :3], rtol=0, atol=1e-11)
        np.testing.assert_allclose(g[:, 3:], w[:, 3:], rtol=0, atol=1e-13)
    np.testing.assert_array_equal(got.release_times, want.release_times)
    np.testing.assert_allclose(got.progenitor, W_TODAY, rtol=0, atol=1e-12)


def test_unknown_loop_raises() -> None:
    with pytest.raises(TypeError, match="VMap or Scan"):
        gde.PerParticle(gde.Copies(), object)


@pytest.mark.parametrize("loop", LOOPS)
def test_copies_end_at_progenitor(loop) -> None:
    """Each copy takes the progenitor's lattice steps, so it ends at w_today."""
    sched = gde.Uniform(jnp.asarray(300.0), 5, 8)
    ws, lead0, trail0 = release_ics(sched, df=gde.Chen2024DF())
    idx, lattice = sched.release_index(), sched.lattice()
    w0 = jnp.stack([lead0, trail0], axis=1)
    w0 = jnp.stack([w0, jnp.broadcast_to(ws[idx, None], w0.shape)], axis=2)
    terms = _CopiesField(HOST, plummer(MSAT)).terms(LEAP)
    w = evolve_per_particle(terms, LEAP, w0, idx, lattice, loop)
    assert w.shape == (5, 2, 2, 6)
    np.testing.assert_allclose(
        w[:, :, 1], jnp.broadcast_to(W_TODAY, (5, 2, 6)), rtol=0, atol=1e-12
    )
    # The release at t1 is not integrated: it is its release state.
    np.testing.assert_array_equal(w[-1], w0[-1])


def test_copies_adaptive() -> None:
    sched = gde.Uniform(jnp.asarray(500.0), 8)
    df = gde.Fardal2015DF()
    solver = adaptive(1e-10, 10_000)
    whole = gde.SpraySimulator(
        df, gde.WholeStream(), progenitor_potential=plummer, solver=solver
    )
    per = gde.SpraySimulator(
        df, gde.PerParticle(gde.Copies()), progenitor_potential=plummer, solver=solver
    )
    a = whole(KEY, HOST, W_TODAY, MSAT, sched)
    b = per(KEY, HOST, W_TODAY, MSAT, sched)
    d = jnp.linalg.norm(jnp.concat([a.lead - b.lead, a.trail - b.trail])[:, :3], axis=1)
    assert jnp.median(d) < 1e-6, jnp.median(d)
    np.testing.assert_allclose(b.progenitor, W_TODAY, rtol=0, atol=1e-8)


def test_copies_own_progenitor_solver() -> None:
    """A progenitor solver unlike ``solver`` is allowed (the copies drift)."""
    sched = gde.Uniform(jnp.asarray(300.0), 4, 5)
    sim = gde.SpraySimulator(
        gde.Fardal2015DF(),
        gde.PerParticle(gde.Copies()),
        progenitor_potential=plummer,
        progenitor_solver=adaptive(1e-8, 10_000),
    )
    res = sim(KEY, HOST, W_TODAY, MSAT, sched)
    assert jnp.all(jnp.isfinite(jnp.concat([res.lead, res.trail])))


def test_copies_deep_release() -> None:
    """A release inside the core of a 1e8 Msun Plummer stays finite.

    Positions and gradients are finite, through the no-op steps before release
    and the tightly bound orbit after it.
    """
    m, r_s = jnp.asarray(1e8), 5.0

    def deep(mass: jax.Array) -> gp.AbstractPotential:
        return gp.PlummerPotential(m_tot=mass, r_s=r_s, units=USYS)

    df = gde.Fardal2015DF()
    sched = gde.Uniform(jnp.asarray(300.0), 6, 10)
    ws = progenitor_states(HOST, W_TODAY, sched, LEAP)
    wr = ws[sched.release_index()]
    xl, _, xt, _ = sample_releases(
        df, KEY, HOST, sched.release_times(), wr[:, :3], wr[:, 3:], jnp.full(6, m)
    )
    sep = jnp.linalg.norm(jnp.concat([xl, xt]) - jnp.tile(wr[:, :3], (2, 1)), axis=1)
    assert jnp.all(sep < r_s), sep

    sim = gde.SpraySimulator(
        df, gde.PerParticle(gde.Copies()), progenitor_potential=deep
    )

    def loss(w, mass, t_age):
        r = sim(KEY, HOST, w, mass, gde.Uniform(t_age, 6, 10))
        return jnp.sum(r.lead[:, :3]) + jnp.sum(r.trail[:, :3])

    res = sim(KEY, HOST, W_TODAY, m, sched)
    assert jnp.all(jnp.isfinite(jnp.concat([res.lead, res.trail])))
    g = jax.grad(loss, argnums=(0, 1, 2))(W_TODAY, m, jnp.asarray(300.0))
    assert all(jnp.all(jnp.isfinite(x)) for x in g), g


@pytest.mark.parametrize("loop", LOOPS)
def test_failed_particle_is_nan(loop) -> None:
    """A failed solve blanks its own particle, not the others."""
    solver = adaptive(1e-10, 30)
    lattice = jnp.asarray([-1000.0, -1.0, 0.0])
    w = W_TODAY + jnp.asarray([0.1, 0, 0, 0, 5e-3, 0])
    w0 = jnp.broadcast_to(jnp.stack([w, W_TODAY]), (2, 2, 2, 6))
    terms = _CopiesField(HOST, plummer(MSAT)).terms(solver)
    out = eqx.filter_jit(evolve_per_particle)(
        terms, solver, w0, jnp.arange(2), lattice, loop
    )
    assert jnp.all(jnp.isnan(out[0]))
    assert jnp.all(jnp.isfinite(out[1]))


@pytest.mark.parametrize("loop", LOOPS)
def test_nan_row_is_nan_and_cheap(loop) -> None:
    """A row with a NaN state gives NaN and runs over zero time.

    Bad points (a release after t1, a negative t_age, a NaN Msat) reach the
    per-particle solve as NaN release states over a finite lattice; stepped,
    each would run to ``max_steps``.
    """
    solver = adaptive(1e-10, 10_000)
    lattice = jnp.asarray([-10.0, -5.0, 0.0])
    w = W_TODAY + jnp.asarray([0.1, 0, 0, 0, 5e-3, 0])
    w0 = jnp.broadcast_to(jnp.stack([w, W_TODAY]), (2, 2, 2, 6))
    terms = _Counted(_CopiesField(HOST, plummer(MSAT))).terms(solver)
    run = jax.jit(
        lambda w0: evolve_per_particle(terms, solver, w0, jnp.arange(2), lattice, loop)
    )
    COUNT.clear()
    assert jnp.all(jnp.isfinite(run(w0)))
    jax.effects_barrier()
    n_good = len(COUNT)

    COUNT.clear()
    bad = run(w0.at[1].set(jnp.nan))
    jax.effects_barrier()
    assert jnp.all(jnp.isfinite(bad[0]))
    assert jnp.all(jnp.isnan(bad[1]))
    assert len(COUNT) < 2 * n_good, (len(COUNT), n_good)  # a grind is ~1.4e5


@pytest.mark.parametrize(
    ("host", "w_today"),
    [
        (HOST, W_TODAY.at[0].set(jnp.nan)),
        (gp.NFWPotential(m=jnp.nan, r_s=15.0, units=USYS), W_TODAY),
    ],
    ids=["nan-w_today", "nan-mass"],
)
def test_bad_progenitor_is_nan_and_cheap(monkeypatch, host, w_today) -> None:
    """A NaN ``w_today``, or a host with a NaN force there, gives NaN over zero time.

    Stepped, the adaptive progenitor solve would run to ``max_steps``, back
    and then forward.
    """

    def counted(pot, solver):
        term = host_terms(pot, solver)

        def vf(t, w, args):
            jax.debug.callback(lambda: COUNT.append(1))
            return term.vf(t, w, args)

        return dfx.ODETerm(vf)

    monkeypatch.setattr("galax.dynamics._src.experimental.solve.host_terms", counted)
    solver, sched = adaptive(1e-10, 10_000), gde.Uniform(jnp.asarray(300.0), 4, 5)
    run = jax.jit(lambda p, w: progenitor_states(p, w, sched, solver))
    COUNT.clear()
    assert jnp.all(jnp.isfinite(run(HOST, W_TODAY)))
    jax.effects_barrier()
    n_good = len(COUNT)

    COUNT.clear()
    assert jnp.all(jnp.isnan(run(host, w_today)))
    jax.effects_barrier()
    assert len(COUNT) < n_good, (len(COUNT), n_good)  # a grind runs to max_steps


def test_infinite_potential_is_not_bad() -> None:
    """A host with a finite force but a ``-inf`` potential is a good host.

    The integrator only uses the force; ``ZhaoPotential`` with beta <= 2 has
    no finite potential.
    """
    host = gp.ZhaoPotential(
        m=1e12, r_s=15.0, alpha=1.0, beta=2.0, gamma=1.0, units=USYS
    )
    assert jnp.isinf(gp.potential(host, W_TODAY[:3], 0.0))
    sched = gde.Uniform(jnp.asarray(300.0), 4, 5)
    for solver in (LEAP, adaptive(1e-8, 10_000)):
        assert jnp.all(jnp.isfinite(progenitor_states(host, W_TODAY, sched, solver)))
