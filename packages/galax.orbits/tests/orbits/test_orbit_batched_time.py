"""Orbits whose times have one row per orbit, ``(*batch, T)``."""

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import quaxed.numpy as qnp
import unxt as u
from unxt.quantity import AllowValue

import galax.coordinates as gc
import galax.orbits as go
import galax.potential as gp

POT = gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units="galactic")
TS = u.Q(jnp.linspace(0, 1, 201), "Gyr")
SPEEDS = jnp.array([120.0, 160.0, 190.0])
SPANS = jnp.array([1.0, 0.8, 1.3])  # a different row of times for each orbit


def orbit_of(v, span=1.0):
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q([10.0, 0, 0], "kpc"),
        p=u.Q(jnp.array([0, 1.0, 0.3]) * v, "km/s"),  # tilted, so zmax is not 0
        t=u.Q(0.0, "Gyr"),
    )
    return go.compute_orbit(POT, w0, TS * span)


@pytest.fixture(scope="module")
def shared():
    """Three orbits in one call, rebuilt to share one row of times."""
    p = u.Q(SPEEDS[:, None] * jnp.array([0, 1.0, 0.3]), "km/s")
    w0s = gc.PhaseSpaceCoordinate(
        q=u.Q([[10.0, 0, 0]] * 3, "kpc"), p=p, t=u.Q([0.0, 0.0, 0.0], "Gyr")
    )
    orbits = go.compute_orbit(POT, w0s, TS)
    return go.Orbit(q=orbits.q, p=orbits.p, t=orbits.t[0], frame=orbits.frame)


@pytest.fixture(scope="module")
def batched(shared):
    """Return the same orbits with a row of times per orbit, ``(3, 201)``."""
    t = qnp.broadcast_to(shared.t, shared.shape)
    return go.Orbit(q=shared.q, p=shared.p, t=t, frame=shared.frame)


@pytest.fixture(scope="module")
def vmapped():
    """Each orbit solved alone, batched by `jax.vmap`."""
    return jax.vmap(orbit_of)(SPEEDS)


@pytest.fixture(scope="module")
def spans():
    """Orbits over different time spans, batched by `jax.vmap`: distinct rows."""
    return jax.vmap(orbit_of)(SPEEDS, SPANS)


@pytest.fixture(scope="module")
def alone():
    """Solve each of the `spans` orbits on its own."""
    return [orbit_of(v, s) for v, s in zip(SPEEDS, SPANS, strict=True)]


def test_vmap_gives_each_orbit_its_own_times(spans, alone):
    """Each orbit keeps its own row of times, also under an integer index."""
    assert spans.shape == spans.t.shape == (3, 201)
    for i, one in enumerate(alone):
        np.testing.assert_array_equal(spans.t.value[i], one.t.value)
        np.testing.assert_array_equal(spans[i].t.value, one.t.value)
        np.testing.assert_array_equal(spans[i, 7].t.value, one.t.value[7])
        np.testing.assert_allclose(
            spans.q.x.value[i], one.q.x.value, rtol=1e-12, atol=1e-10
        )


def test_shared_time_out_axes(shared, vmapped):
    axes = go.shared_time_out_axes(jax.eval_shape(orbit_of, SPEEDS[0]))
    out = jax.vmap(orbit_of, out_axes=axes)(SPEEDS)
    assert out.shape == (3, 201)
    assert out.t.shape == (201,)
    np.testing.assert_array_equal(out.t.value, shared.t.value)
    np.testing.assert_array_equal(out.q.x.value, vmapped.q.x.value)


def test_shared_time_out_axes_raises_for_times_that_depend_on_the_input():
    def f(t1):
        return go.compute_orbit(
            POT,
            gc.PhaseSpaceCoordinate(
                q=u.Q([10.0, 0, 0], "kpc"),
                p=u.Q([0, 160.0, 0], "km/s"),
                t=u.Q(0.0, "Gyr"),
            ),
            u.Q(jnp.linspace(0, 1, 5) * t1, "Gyr"),
        )

    axes = go.shared_time_out_axes(jax.eval_shape(f, 1.0))
    with pytest.raises(ValueError, match="out_axes"):
        jax.vmap(f, out_axes=axes)(jnp.array([1.0, 2.0]))


@pytest.mark.parametrize(
    "index",
    [
        0,
        np.int64(2),
        slice(0, 2),
        (1,),
        (1, 7),
        (slice(None), slice(3, 9)),
        (2, slice(5)),
        (Ellipsis, 5),
        (1, 7, Ellipsis),
        (slice(1, 3), 0, Ellipsis),
        (None, Ellipsis, 2),
        (None, slice(None), 2),
        (True, 0),
        (np.True_, 0),
        (0, [1, 2]),
        None,
        np.True_,
        True,
        (slice(None), None),
        jnp.array([0, 2]),
        pytest.param(jnp.array([[0, 1], [1, 0]]), id="int-array-2d"),
        jnp.array([True, False, True]),
        pytest.param(jnp.ones((3, 201), bool).at[0, :5].set(False), id="mask"),
    ],
    ids=repr,
)
def test_indexing_matches_shared_times(shared, batched, index):
    """Indexing an orbit picks the same times whichever way they are held."""
    got, want = batched[index], shared[index]
    np.testing.assert_array_equal(
        jnp.broadcast_to(got.t.value, got.shape),
        jnp.broadcast_to(want.t.value, want.shape),
    )
    np.testing.assert_allclose(got.q.x.value, want.q.x.value, rtol=1e-12)


def test_int_like_indices_act_like_an_int(shared):
    """NumPy ints and 0-d int arrays, also traced by `jax.jit`, act like an int."""
    assert isinstance(shared[np.int64(1)], gc.PhaseSpaceCoordinate)
    want = shared[..., 7]
    traced = jax.jit(lambda o, i: o[..., i])(shared, 7)
    for got in (shared[..., jnp.array(7)], shared[:, np.array(7)], traced):
        assert got.t.shape == ()
        np.testing.assert_array_equal(got.t.value, want.t.value)
        np.testing.assert_array_equal(got.q.x.value, want.q.x.value)


@pytest.mark.parametrize("index", [True, np.True_], ids=repr)
def test_a_bool_index_adds_an_axis(shared, index):
    """A bool scalar adds an axis like `None`; it is not an integer index."""
    out = shared[index]
    assert isinstance(out, go.Orbit)
    assert out.shape == (1, *shared.shape)


MASK = jnp.ones((1, 3), bool).at[0, 1].set(False)


@pytest.mark.parametrize(
    "index",
    [
        (Ellipsis, 5),
        (Ellipsis, slice(3)),
        (0, Ellipsis, 5),
        (0, 2, 5),
        (0, 2, 5, Ellipsis),
        (0, slice(1, 3), slice(2, 7), Ellipsis),
        (0, Ellipsis),
        (None, slice(None), 2),
        (MASK, 2),
        (MASK, slice(1, 3)),
        MASK,
    ],
)
def test_indexing_two_batch_axes(shared, index):
    """With two batch axes, indexing matches the orbits with a row of times each."""
    q = shared.q.reshape(1, 3, 201)
    p = shared.p.reshape(1, 3, 201)
    two = go.Orbit(q=q, p=p, t=shared.t, frame=shared.frame)
    rows = go.Orbit(q=q, p=p, t=qnp.broadcast_to(shared.t, two.shape), frame=two.frame)
    got, want = two[index], rows[index]
    assert got.shape == want.shape
    np.testing.assert_array_equal(got.q.x.value, want.q.x.value)
    np.testing.assert_array_equal(
        jnp.broadcast_to(got.t.value, got.shape), want.t.value
    )


@pytest.mark.parametrize(
    "index",
    [jnp.array([0, 2]), jnp.array([True, False, True]), (slice(0, 2),), None],
    ids=repr,
)
def test_index_with_a_scalar_time(shared, index):
    """An orbit at a single time keeps that time under any index."""
    at_one_time = shared[:, 7]
    assert at_one_time.t.shape == ()
    got = at_one_time[index]
    np.testing.assert_array_equal(got.q.x.value, at_one_time.q.x.value[index])
    np.testing.assert_array_equal(got.t.value, at_one_time.t.value, strict=True)


@pytest.mark.parametrize(
    "t",
    [lambda t: t[None], lambda t: t[:1], lambda t: qnp.broadcast_to(t, (2, 3, 201))],
    ids=["(1, T)", "(1,)", "(2, 3, T)"],
)
def test_times_must_be_shared_or_one_row_per_orbit(shared, t):
    """A ``t`` other than a scalar, ``(T,)`` or the positions' ``(3, T)`` raises."""
    with pytest.raises(ValueError, match=r"must be a scalar, \(T,\) or the positions'"):
        _ = go.Orbit(q=shared.q, p=shared.p, t=t(shared.t), frame=shared.frame).shape


SUMMARIES = pytest.mark.parametrize(
    ("summary", "unit"),
    [
        *((f, "kpc") for f in (go.pericenter, go.apocenter, go.zmax, go.eccentricity)),
        (go.estimate_period, "Myr"),
    ],
)


@SUMMARIES
def test_summaries_use_each_orbits_times(spans, alone, summary, unit):
    """Each orbit's summary matches the one of that orbit solved on its own."""
    got = u.ustrip(AllowValue, unit, summary(spans))
    for i, one in enumerate(alone):
        want = u.ustrip(AllowValue, unit, summary(one))
        np.testing.assert_allclose(got[i], want, rtol=1e-9, equal_nan=True)


@pytest.mark.parametrize("summary", [go.pericenter, go.apocenter, go.zmax])
def test_extremum_times_are_each_orbits(spans, alone, summary):
    """The times of the extrema come from each orbit's own row of times."""
    _, got = summary(spans, reduce=None)
    for i, one in enumerate(alone):
        _, want = summary(one, reduce=None)
        np.testing.assert_allclose(got.value[i], want.value, rtol=1e-9, equal_nan=True)


@SUMMARIES
def test_summaries_with_positions_shared_by_the_batch(spans, summary, unit):
    """Positions with fewer batch axes than the times still pair up per orbit."""
    q, frame = spans[0].q, spans.frame
    got = u.ustrip(
        AllowValue, unit, summary(go.Orbit(q=q, p=spans.p, t=spans.t, frame=frame))
    )
    for i in range(3):
        one = go.Orbit(q=q, p=spans.p[i], t=spans.t[i], frame=frame)
        want = u.ustrip(AllowValue, unit, summary(one))
        np.testing.assert_array_equal(got[i], want)


@SUMMARIES
def test_summaries_of_an_orbit_at_one_time_raise(shared, summary, unit):
    with pytest.raises(ValueError, match="with the T"):
        summary(shared[:, 7])


def test_an_event_keeps_diffraxs_times():
    """A solve stopped by an event marks the times it never reached with inf."""
    stop = dfx.Event(cond_fn=lambda _t, y, _args, **_: y[0][0] - 9.0)
    w0 = gc.PhaseSpaceCoordinate(
        q=u.Q([10.0, 0, 0], "kpc"), p=u.Q([0, 120.0, 0], "km/s"), t=u.Q(0.0, "Gyr")
    )
    orbit = go.compute_orbit(POT, w0, TS, solver=go.OrbitSolver(event=stop))
    assert jnp.isinf(orbit.t.value[-1])
