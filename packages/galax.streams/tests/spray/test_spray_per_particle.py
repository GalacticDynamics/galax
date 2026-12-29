"""Tests for `SpraySimulator` in per-particle mode with progenitor copies."""

import math

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import jaxmore.loop_strategies as lstrat
import numpy as np
import optimistix as optx
import pytest

import diffraxtra as dfxtra

import galax.potential as gp
import galax.streams as gs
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
    table,
)
from galax.streams._src.spray import simulator as sim_mod
from galax.streams._src.spray.df import sample_releases
from galax.streams._src.spray.fields import _CopiesField
from galax.streams._src.spray.simulator import _bands, evolve_per_particle
from galax.streams._src.spray.solve import _states_at, host_terms, progenitor_states

gsp = gs.spray
LOOPS = [lstrat.VMap, lstrat.Scan]


@pytest.mark.filterwarnings("ignore:Chen2024DF without a progenitor:RuntimeWarning")
@pytest.mark.parametrize("prog", [None, plummer])
@pytest.mark.parametrize("loop", LOOPS)
def test_copies_match_whole_stream(loop, prog) -> None:
    sched = gsp.Uniform(jnp.asarray(300.0), 5, 8)
    df = gsp.Chen2024DF()
    whole = gsp.SpraySimulator(df, gsp.WholeStream(), progenitor_potential=prog)
    per = gsp.SpraySimulator(
        df, gsp.PerParticle(gsp.Copies(), loop), progenitor_potential=prog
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
        gsp.PerParticle(gsp.Copies(), object)


@pytest.mark.parametrize(
    ("loop", "batch_size"),
    [(lstrat.VMap, 2), (lstrat.Scan, 0)],
    ids=["vmap", "zero"],
)
def test_bad_batch_size_raises(loop, batch_size) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        gsp.PerParticle(gsp.Copies(), loop, batch_size)


def test_batch_size_is_an_index() -> None:
    """Any integer type is taken as a plain int; a float is not."""
    mode = gsp.PerParticle(gsp.Copies(), lstrat.Scan, np.int64(2))
    assert type(mode.batch_size) is int
    assert mode.batch_size == 2
    with pytest.raises(TypeError):
        gsp.PerParticle(gsp.Copies(), lstrat.Scan, 2.5)


@pytest.mark.parametrize(
    ("progenitor", "solver"),
    [
        (gsp.Copies(), LEAP),
        (gsp.SharedTrack(), LEAP),
        (gsp.Copies(), adaptive(1e-10, 10_000)),
    ],
    ids=["copies", "track", "copies-adaptive"],
)
def test_chunked_scan_matches_vmap(progenitor, solver) -> None:
    """Scan in chunks of 2 over 5 releases (a remainder of 1) equals VMap."""

    def loss(loop, batch_size=None):
        sim = gsp.SpraySimulator(
            gsp.Chen2024DF(),
            gsp.PerParticle(progenitor, loop, batch_size),
            progenitor_potential=plummer,
            solver=solver,
        )

        def f(w, t_age):
            r = sim(KEY, HOST, w, MSAT, gsp.Uniform(t_age, 5, 8))
            return jnp.concat([r.lead, r.trail])

        return f

    x = (W_TODAY, jnp.asarray(300.0))
    want, got = loss(lstrat.VMap), loss(lstrat.Scan, 2)
    np.testing.assert_allclose(got(*x), want(*x), rtol=1e-13, atol=1e-13)
    g_want = jax.grad(lambda *a: jnp.sum(want(*a)[:, :3]), argnums=(0, 1))(*x)
    g_got = jax.grad(lambda *a: jnp.sum(got(*a)[:, :3]), argnums=(0, 1))(*x)
    for a, b in zip(g_got, g_want, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=0)


def _copies_setup():
    """5 Chen+24 releases, each row ``[particle, progenitor copy]``."""
    sched = gsp.Uniform(jnp.asarray(300.0), 5, 8)
    ws, lead0, trail0 = release_ics(sched, df=gsp.Chen2024DF())
    idx, lattice = sched.release_index(), sched.lattice()
    w0 = jnp.stack([lead0, trail0], axis=1)
    w0 = jnp.stack([w0, jnp.broadcast_to(ws[idx, None], w0.shape)], axis=2)
    return _CopiesField(HOST, plummer(MSAT)).terms(LEAP), w0, idx, lattice


@pytest.mark.parametrize("loop", LOOPS)
def test_copies_end_at_progenitor(loop) -> None:
    """Each copy takes the progenitor's lattice steps, so it ends at w_today."""
    terms, w0, idx, lattice = _copies_setup()
    w = evolve_per_particle(terms, LEAP, w0, idx, lattice, loop)
    assert w.shape == (5, 2, 2, 6)
    np.testing.assert_allclose(
        w[:, :, 1], jnp.broadcast_to(W_TODAY, (5, 2, 6)), rtol=0, atol=1e-12
    )
    # The release at t1 is not integrated: it is its release state.
    np.testing.assert_array_equal(w[-1], w0[-1])


def test_zero_batch_size_is_one() -> None:
    """A direct call with ``batch_size=0`` equals ``batch_size=1``."""
    terms, w0, idx, lattice = _copies_setup()
    args = (terms, LEAP, w0, idx, lattice, lstrat.Scan)
    np.testing.assert_array_equal(
        evolve_per_particle(*args, 0), evolve_per_particle(*args, 1)
    )


def test_copies_adaptive() -> None:
    sched = gsp.Uniform(jnp.asarray(500.0), 8)
    df = gsp.Fardal2015DF()
    solver = adaptive(1e-10, 10_000)
    whole = gsp.SpraySimulator(
        df, gsp.WholeStream(), progenitor_potential=plummer, solver=solver
    )
    per = gsp.SpraySimulator(
        df, gsp.PerParticle(gsp.Copies()), progenitor_potential=plummer, solver=solver
    )
    a = whole(KEY, HOST, W_TODAY, MSAT, sched)
    b = per(KEY, HOST, W_TODAY, MSAT, sched)
    d = jnp.linalg.norm(jnp.concat([a.lead - b.lead, a.trail - b.trail])[:, :3], axis=1)
    assert jnp.median(d) < 1e-6, jnp.median(d)
    np.testing.assert_allclose(b.progenitor, W_TODAY, rtol=0, atol=1e-8)


def test_copies_own_progenitor_solver() -> None:
    """A progenitor solver unlike ``solver`` is allowed (the copies drift)."""
    sched = gsp.Uniform(jnp.asarray(300.0), 4, 5)
    sim = gsp.SpraySimulator(
        gsp.Fardal2015DF(),
        gsp.PerParticle(gsp.Copies()),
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

    df = gsp.Fardal2015DF()
    sched = gsp.Uniform(jnp.asarray(300.0), 6, 10)
    wr = table(HOST, sched, LEAP)[sched.release_index()]
    xl, _, xt, _ = sample_releases(
        df, KEY, HOST, sched.release_times(), wr[:, :3], wr[:, 3:], jnp.full(6, m)
    )
    sep = jnp.linalg.norm(jnp.concat([xl, xt]) - jnp.tile(wr[:, :3], (2, 1)), axis=1)
    assert jnp.all(sep < r_s), sep

    sim = gsp.SpraySimulator(
        df, gsp.PerParticle(gsp.Copies()), progenitor_potential=deep
    )

    def loss(w, mass, t_age):
        r = sim(KEY, HOST, w, mass, gsp.Uniform(t_age, 6, 10))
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


IMPLICIT = dfxtra.DiffEqSolver(
    dfx.Kvaerno3(root_finder=optx.Newton(rtol=1e-8, atol=1e-8)),
    stepsize_controller=dfx.ConstantStepSize(),
)


@pytest.mark.parametrize(
    ("loop", "batch_size", "starts"),
    [(lstrat.Scan, 1, [0, 24]), (lstrat.VMap, None, [0])],
    ids=["scan-two-bands", "vmap-one-band"],
)
def test_each_band_solves_from_its_first_release(
    monkeypatch, loop, batch_size, starts
) -> None:
    """Each band's solve starts at its first release's index.

    Releases at lattice indices 0, 8, 16, 24 and 32. With one release per chunk
    the bands are releases 0:3 and 3:5, so the second solve starts at index 24.
    """
    terms, w0, idx, _ = _copies_setup()
    lattice = gsp.Uniform(jnp.asarray(300.0), 5, 8)
    seen = []
    real = sim_mod.solve_on

    def spy(*args, **kwargs):
        seen.append(kwargs.get("start", 0))
        return real(*args, **kwargs)

    monkeypatch.setattr(sim_mod, "solve_on", spy)
    evolve_per_particle(terms, LEAP, w0, idx, lattice, loop, batch_size, band=True)
    assert seen == starts


@pytest.mark.parametrize("solver", [LEAP, IMPLICIT], ids=["leapfrog", "implicit"])
@pytest.mark.parametrize("row", [2, 4], ids=["row2", "t1-row"])
@pytest.mark.parametrize(
    ("loop", "batch_size", "banded"),
    [(lstrat.VMap, None, False), (lstrat.Scan, 2, False), (lstrat.Scan, 1, True)],
    ids=["vmap", "scan", "banded"],
)
def test_nan_release_blanks_only_itself(solver, row, loop, batch_size, banded) -> None:
    """A NaN release blanks only its own rows, for Leapfrog and an implicit solver.

    A chunk is one Leapfrog solve; an implicit solver solves each particle alone,
    since one Newton solve over a chunk would couple every particle in it.
    ``banded`` passes the `Uniform` lattice with ``band``, so the chunks solve
    in two bands. Row 2 is in the first band and the last row, the release at
    ``t1``, is in the second.
    """
    _, w0, idx, lattice = _copies_setup()
    terms = _CopiesField(HOST, plummer(MSAT)).terms(solver)
    if banded:
        lattice = gsp.Uniform(jnp.asarray(300.0), 5, 8)
        index = tuple(int(i) for i in idx)
        assert len(_bands(index, batch_size, lattice.n_steps())) == 2
    args = (idx, lattice, loop, batch_size)
    good = evolve_per_particle(terms, solver, w0, *args, band=banded)
    bad = evolve_per_particle(
        terms, solver, w0.at[row, 0, 0].set(jnp.nan), *args, band=banded
    )
    assert jnp.all(jnp.isfinite(good))
    assert jnp.all(jnp.isnan(bad[row, 0, 0]))
    keep = jnp.ones(5, bool).at[row].set(False)
    np.testing.assert_array_equal(bad[keep], good[keep])
    np.testing.assert_array_equal(bad[row, 1], good[row, 1])  # its trail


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

    monkeypatch.setattr("galax.streams._src.spray.solve.host_terms", counted)
    solver, sched = adaptive(1e-10, 10_000), gsp.Uniform(jnp.asarray(300.0), 4, 5)
    run = jax.jit(lambda p, w: _states_at(*progenitor_states(p, w, sched, solver), ...))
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
    sched = gsp.Uniform(jnp.asarray(300.0), 4, 5)
    for solver in (LEAP, adaptive(1e-8, 10_000)):
        assert jnp.all(jnp.isfinite(table(host, sched, solver)))


# --- Static bands ---------------------------------------------------------


@pytest.mark.parametrize("size", [1, 7, 64, 100, 101])
def test_bands_cover_and_shrink(size) -> None:
    """Each release is in one band and no chunk is split between bands.

    A band starts at its first release's index, or one step before the end for
    a release at ``t1``. Two bands solve fewer steps.
    """
    index = tuple(range(0, 5 * 101, 5))
    n_steps = 500
    bands = _bands(index, size, n_steps)
    firsts, stops = [a for a, _, _ in bands], [b for _, b, _ in bands]
    assert firsts[0] == 0
    assert stops[-1] == 101
    assert stops[:-1] == firsts[1:]
    n_chunks = math.ceil(101 / size)
    assert len(bands) == (2 if n_chunks > 1 else 1)
    for first, stop, start in bands:
        assert first % size == 0
        assert stop > first
        assert start == min(index[first], n_steps - 1)
    steps = sum((n_steps - g) * (b - a) for a, b, g in bands)
    if len(bands) == 1:
        assert steps == 101 * n_steps
    else:
        assert steps < 101 * n_steps
    if n_chunks >= 8:
        assert steps <= (0.75 + 0.01) * 101 * n_steps


TSIT = dfxtra.DiffEqSolver(dfx.Tsit5(), stepsize_controller=dfx.ConstantStepSize())
# Each case solves in two bands: `Scan` over more than one chunk, and no track.
_BAND_CASES = [
    (f"{name}-scan{size}", prog, size, None)
    for name, prog in (("copies", gsp.Copies()), ("none", None))
    for size in (1, 7)
] + [
    ("copies-tsit5", gsp.Copies(), 1, TSIT),
    ("copies-implicit", gsp.Copies(), 1, IMPLICIT),
]


def _band_sim(progenitor, batch_size, solver) -> gsp.SpraySimulator:
    return gsp.SpraySimulator(
        gsp.Fardal2015DF(),
        gsp.PerParticle(progenitor or gsp.Copies(), lstrat.Scan, batch_size),
        progenitor_potential=None if progenitor is None else plummer,
        **({} if solver is None else {"solver": solver}),
    )


def _band_runs(progenitor, batch_size, solver):
    """Return a function giving ``(value, grad)`` of the stream."""
    sim = _band_sim(progenitor, batch_size, solver)

    def f(w, mass, t_age):
        host = gp.NFWPotential(m=mass, r_s=15.0, units=USYS)
        r = sim(KEY, host, w, MSAT, gsp.Uniform(t_age, 12, 4))
        return jnp.concat([r.lead, r.trail])

    x = (W_TODAY, jnp.asarray(1e12), jnp.asarray(300.0))

    def run():
        value = jax.jit(f)(*x)
        grad = jax.jit(jax.grad(lambda *a: jnp.sum(f(*a)[:, :3]), argnums=(0, 1, 2)))(
            *x
        )
        return value, grad

    return run


@pytest.mark.parametrize(
    ("progenitor", "batch_size", "solver"),
    [c[1:] for c in _BAND_CASES],
    ids=[c[0] for c in _BAND_CASES],
)
def test_bands_match_whole_grid(monkeypatch, progenitor, batch_size, solver) -> None:
    """Bands change which steps are skipped, not the stream or its gradients."""
    run = _band_runs(progenitor, batch_size, solver)
    jax.clear_caches()
    value, grad = run()
    one_band = lambda index, _size, _n_steps: ((0, len(index), 0),)
    monkeypatch.setattr(sim_mod, "_bands", one_band)
    jax.clear_caches()
    want_value, want_grad = _band_runs(progenitor, batch_size, solver)()
    assert jnp.all(jnp.isfinite(value))
    # an implicit solver's no-op steps may leave its Newton iterate at round-off
    np.testing.assert_allclose(value, want_value, rtol=1e-12, atol=0)
    for g, w in zip(grad, want_grad, strict=True):
        assert jnp.all(jnp.isfinite(g))
        np.testing.assert_allclose(
            g, w, rtol=1e-12, atol=1e-12 * float(jnp.max(jnp.abs(w)))
        )


def test_bands_edge_cases(monkeypatch) -> None:
    """One release; the release at ``t1`` alone in a band; NaN lattice."""
    sim = _band_sim(gsp.Copies(), 1, None)
    one = sim(KEY, HOST, W_TODAY, MSAT, gsp.Uniform(jnp.asarray(300.0), 1))
    assert jnp.all(jnp.isfinite(jnp.concat([one.lead, one.trail])))

    # Releases at lattice indices 0, 1, 2 = ``n_steps``: with one release per
    # chunk the last is alone in the second band, solved from index 1.
    assert _bands((0, 1, 2), 1, 2) == ((0, 2, 0), (2, 3, 1))
    sched = gsp.Uniform(jnp.asarray(300.0), 3, 1)
    jax.clear_caches()
    res = sim(KEY, HOST, W_TODAY, MSAT, sched)
    got = jnp.concat([res.lead, res.trail])
    assert jnp.all(jnp.isfinite(got))
    one_band = lambda index, _size, _n_steps: ((0, len(index), 0),)
    monkeypatch.setattr(sim_mod, "_bands", one_band)
    jax.clear_caches()
    res = sim(KEY, HOST, W_TODAY, MSAT, sched)
    np.testing.assert_allclose(
        got, jnp.concat([res.lead, res.trail]), rtol=1e-12, atol=0
    )
    monkeypatch.undo()
    jax.clear_caches()

    nan = sim(KEY, HOST, W_TODAY, MSAT, gsp.Uniform(jnp.asarray(jnp.nan), 12, 4))
    assert jnp.all(jnp.isnan(jnp.concat([nan.lead, nan.trail])))


@pytest.mark.parametrize(
    ("progenitor", "prog_pot", "banded"),
    [
        (gsp.Copies(), plummer, True),
        (gsp.Copies(), None, True),
        (gsp.SharedTrack(), plummer, False),
        (gsp.SharedTrack(), None, True),  # no track is built: nothing to re-trace
    ],
    ids=["copies", "copies-no-prog", "track", "track-no-prog"],
)
def test_band_cap_by_cost(monkeypatch, progenitor, prog_pot, banded) -> None:
    """A progenitor track holds a run to one band."""
    seen = []
    real = sim_mod._bands

    def spy(index, size, n_steps):
        seen.append(True)
        return real(index, size, n_steps)

    monkeypatch.setattr(sim_mod, "_bands", spy)
    sim = gsp.SpraySimulator(
        gsp.Fardal2015DF(),
        gsp.PerParticle(progenitor, lstrat.Scan, 1),
        progenitor_potential=prog_pot,
    )
    sim(KEY, HOST, W_TODAY, MSAT, gsp.Uniform(jnp.asarray(300.0), 6, 4))
    assert seen == [True] * banded
