"""Tests for the Barnes-Hut force backend.

Two regimes. ``theta = 0.01`` in float64 accepts no cell, so values and
derivatives equal `DirectSum`'s to rounding. ``theta = 0.5`` uses cells and is
compared with tolerances.

Compilation dominates the run time, so most tests share the array shapes (512
sources and targets) and the backend settings, to hit the same jit cache.
"""

import functools as ft
import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import galax.nbody as gn
import galax.potential as gp
from .test_direct import G, massive
from galax.nbody._src.barnes_hut import (
    _common_depth,
    _leaves,
    _level_offsets,
    _level_sizes,
    _morton,
    _source_tree,
)

N = 512
LEAF = 16

EXACT = gn.BarnesHut(theta=0.01, precision="float64", leaf_size=LEAF)
TREE = gn.BarnesHut(theta=0.5, leaf_size=LEAF)  # float32, the default
TREE64 = gn.BarnesHut(theta=0.5, precision="float64", leaf_size=LEAF)
FINE64 = gn.BarnesHut(theta=0.25, precision="float64", leaf_size=LEAF)
REF = gn.DirectSum()
# TREE64 with plain-JAX sums. Off the GPU that is TREE64, sharing its jit cache.
XLA64 = (
    gn.BarnesHut(theta=0.5, precision="float64", leaf_size=LEAF, evaluation="xla")
    if jax.default_backend() == "gpu"
    else TREE64
)

NAMES = ["accelerations", "potential"]


# ---------------------------------------------------------------------------
# Helpers


def run(backend, name, s, t, G=G):
    return getattr(backend, name)(backend.prepare(s), t, G=G)


def close(got, want, rtol):
    """Compare row by row, relative to the row's own size."""
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape
    diff, size = np.abs(got - want), np.abs(want)
    if want.ndim == 2:
        diff, size = np.linalg.norm(diff, axis=1), np.linalg.norm(size, axis=1)
    np.testing.assert_array_less(diff, rtol * size + 1e-300)


def rel_errors(got, want):
    """Return the relative error of every row."""
    got, want = np.asarray(got, float), np.asarray(want, float)
    if want.ndim == 1:
        return np.abs(got - want) / np.abs(want)
    return np.linalg.norm(got - want, axis=1) / np.linalg.norm(want, axis=1)


def norm_error(got, want):
    """Return ``|got - want| / |want|`` over whole arrays."""
    return float(jnp.linalg.norm(got - want) / jnp.linalg.norm(want))


def sources(q, m=None, h=0.05):
    q = jnp.asarray(q)
    n = q.shape[0]
    m = jnp.ones(n) / n if m is None else jnp.asarray(m)
    return gn.Sources(q=q, m=m, h=jnp.broadcast_to(jnp.asarray(h, m.dtype), (n,)))


def no_self(n):
    return jnp.full(n, -1, int)


def targets(q, h=0.05, self_index=None):
    q = jnp.asarray(q)
    n = q.shape[0]
    # explicit dtypes: a weakly typed array would miss the jit cache
    idx = no_self(n) if self_index is None else jnp.asarray(self_index)
    return gn.Targets(
        q=q, h=jnp.broadcast_to(jnp.asarray(h, q.dtype), (n,)), self_index=idx
    )


def points(n=N, seed=1, scale=1.0):
    return scale * np.random.default_rng(seed).normal(size=(n, 3))


def on_sphere(n, radius, seed=2):
    v = points(n, seed)
    return radius * v / np.linalg.norm(v, axis=1)[:, None]


def arrays(s, t):
    """Return the differentiable arrays of a problem."""
    return (s.q, s.m, s.h, t.q, t.h)


def forces(backend, name, self_index, args):
    """Evaluate ``backend`` as a function of the arrays of `arrays`."""
    sq, sm, sh, tq, th = args
    t = gn.Targets(q=tq, h=th, self_index=self_index)
    return getattr(backend, name)(gn.Sources(q=sq, m=sm, h=sh), t, G=G)


def weights(shape, seed=11):
    return jnp.asarray(np.random.default_rng(seed).normal(size=shape))


def tangents(args, seed=12):
    keys = jax.random.split(jax.random.key(seed), len(args))
    return tuple(
        0.1 * jax.random.normal(k, a.shape, a.dtype)
        for k, a in zip(keys, args, strict=True)
    )


@ft.partial(jax.jit, static_argnums=(0, 1))
def value_and_grad(backend, name, self_index, args, w):
    """Return the result, and the gradient of ``sum(w * result)`` in `arrays`."""

    def loss(a):
        out = forces(backend, name, self_index, a)
        return jnp.sum(w * out), out

    (_, out), g = jax.value_and_grad(loss, has_aux=True)(args)
    return out, g


def grad(backend, name, self_index, args, w):
    return value_and_grad(backend, name, self_index, args, w)[1]


@pytest.fixture(scope="module")
def system():
    """Self-gravity with unequal masses and softenings."""
    return massive(N)


@pytest.fixture(scope="module")
def reference(system):
    return {name: run(REF, name, *system) for name in NAMES}


@pytest.fixture(scope="module")
def separate(system):
    """Targets that are not the sources."""
    s, _ = system
    return s, targets(points(seed=3, scale=0.7))


# ---------------------------------------------------------------------------
# Values


@pytest.mark.parametrize("name", NAMES)
def test_exact_regime_matches_direct_sum(system, reference, name) -> None:
    got = run(EXACT, name, *system)
    assert got.dtype == reference[name].dtype
    close(got, reference[name], 1e-10)


# measured (median, 99th percentile), float32 and float64 alike:
# accelerations 1.1e-4, 6.4e-4; potential 1.2e-5, 8.7e-5
@pytest.mark.parametrize(
    ("name", "median", "p99"),
    [("accelerations", 4e-4, 2e-3), ("potential", 6e-5, 4e-4)],
)
def test_tree_regime(system, reference, name, median, p99) -> None:
    got = run(TREE, name, *system)
    assert got.dtype == reference[name].dtype
    assert got.shape == reference[name].shape
    errs = {
        b: rel_errors(run(b, name, *system), reference[name]) for b in (TREE, TREE64)
    }
    for b in (TREE, TREE64):
        assert np.median(errs[b]) < median
        assert np.percentile(errs[b], 99) < p99
    assert np.median(errs[TREE64]) > 1e-7  # cells really are in use


def test_error_falls_with_theta(system, reference) -> None:
    """The tail: at the finer ``theta`` most rows use no cell at all."""
    errs = [
        np.percentile(
            rel_errors(run(b, "accelerations", *system), reference[NAMES[0]]), 99
        )
        for b in (TREE64, FINE64)
    ]
    assert errs[1] < 0.2 * errs[0]  # measured ratio 0.04


def test_longer_lists_match_direct_sum() -> None:
    """Enough sources for several evaluation lengths of the particle lists."""
    s, t = massive(3000, seed=4)
    b = gn.BarnesHut(theta=0.5, leaf_size=LEAF)
    err = rel_errors(b.accelerations(s, t, G=G), REF.accelerations(s, t, G=G))
    assert np.median(err) < 1e-3  # measured 2.3e-4
    assert np.percentile(err, 99) < 6e-3  # measured 1.2e-3


def test_G_scales_and_may_be_traced(system) -> None:
    s, t = system
    a = run(TREE, "accelerations", s, t)
    close(run(TREE, "accelerations", s, t, G=3 * G), 3 * a, 1e-6)
    jitted = jax.jit(lambda G: run(TREE, "accelerations", s, t, G=G))
    close(jitted(jnp.asarray(G)), a, 1e-6)
    close(jitted(jnp.asarray(-2 * G)), -2 * a, 1e-6)


@pytest.mark.parametrize("name", NAMES)
def test_multipole_error_of_a_distant_clump(name) -> None:
    """A node's error falls as ``(size / d)^3``: monopole and quadrupole.

    A monopole alone would give a ratio of 4 per doubling, not 8.
    """
    rng = np.random.default_rng(5)
    s = sources(rng.exponential(0.1, size=(N, 3)), h=0.0)  # skewed: has an octupole
    com = np.asarray(s.q).mean(0)
    errs = []
    ball = points(seed=2, scale=1e-3)
    for d in (20.0, 40.0):
        t = targets(com + d * (np.array([2.0, 1.0, 2.0]) / 3 + ball), h=0.0)
        used = TREE64.stats(s, t)["used"]
        assert (int(used["cells"]), int(used["direct"])) == (1, 0)
        errs.append(
            np.median(rel_errors(run(TREE64, name, s, t), run(REF, name, s, t)))
        )
    assert errs[0] < 1e-5  # measured 7e-7
    assert 6 < errs[0] / errs[1] < 10  # measured 8.1


@pytest.mark.parametrize("name", NAMES)
def test_zero_softening(system, name) -> None:
    s, t = system
    s = gn.Sources(q=s.q, m=s.m, h=0 * s.h)
    t = gn.Targets(q=t.q, h=0 * t.h, self_index=t.self_index)
    want = run(REF, name, s, t)
    close(run(EXACT, name, s, t), want, 1e-10)
    assert np.median(rel_errors(run(TREE, name, s, t), want)) < 6e-4


@pytest.mark.parametrize("name", NAMES)
def test_pair_softening_is_the_larger(name) -> None:
    """Widely different ``h_i`` and ``h_j``, so another pair rule would show."""
    rng = np.random.default_rng(6)
    s = sources(points(), h=rng.choice([0.0, 0.01, 0.5], N))
    t = targets(points(seed=7), h=rng.choice([0.0, 0.1, 1.0], N))
    close(run(EXACT, name, s, t), run(REF, name, s, t), 1e-10)


@pytest.mark.parametrize("name", NAMES)
def test_cell_softening(name) -> None:
    """Against a node, ``max(h_i^2, mass-weighted mean h^2)``.

    A clump much smaller than its distance, with softenings comparable to it.
    """
    rng = np.random.default_rng(8)
    s = sources(
        points(scale=1e-3), m=rng.uniform(0.5, 1.5, N), h=rng.choice([0.2, 0.4], N)
    )
    ht = np.where(np.arange(N) < N // 2, 0.0, 0.6)  # below and above all h_j
    t = targets(on_sphere(N, 1.0), h=ht)
    assert int(TREE64.stats(s, t)["used"]["direct"]) == 0

    M = s.m.sum()
    d = (s.m[:, None] * s.q).sum(0) / M - t.q
    r2 = jnp.sum(d * d, -1) + jnp.maximum(t.h**2, jnp.sum(s.m * s.h**2) / M)
    want = G * M * d / r2[:, None] ** 1.5 if name == NAMES[0] else -G * M / r2**0.5
    got = run(TREE64, name, s, t)
    close(got, want, 1e-4)

    exact = run(REF, name, s, t)
    low = ht == 0.0
    close(got[~low], exact[~low], 1e-4)  # h_i wins: the rule is exact
    close(got[low], exact[low], 2e-2)  # measured 6e-3; h = 0 is 5e-2 off or more


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("where", ["inside", "far", "on_sources"])
def test_targets_that_are_not_the_sources(system, where, name) -> None:
    s, _ = system
    q = {
        "inside": points(seed=9, scale=0.7),
        "far": on_sphere(N, 1.0) * np.geomspace(30, 1000, N)[:, None],
        "on_sources": s.q,  # no self index: the coincident source counts
    }[where]
    t = targets(q)
    want = run(REF, name, s, t)
    # nodes beyond 100 times their size are accepted even at theta = 0.01
    close(run(EXACT, name, s, t), want, 1e-6 if where == "far" else 1e-10)
    err = rel_errors(run(TREE, name, s, t), want)
    assert np.median(err) < 4e-4
    assert np.percentile(err, 99) < 5e-3


@pytest.mark.parametrize("nt", [1, 200])
def test_shuffled_subset_and_single_target(system, reference, nt) -> None:
    s, t = system
    pick = np.random.default_rng(10).permutation(N)[:nt]
    sub = gn.Targets(q=t.q[pick], h=t.h[pick], self_index=t.self_index[pick])
    got = run(EXACT, "accelerations", s, sub)
    close(got, reference["accelerations"][pick], 1e-10)


@pytest.mark.parametrize(("where", "tol"), [("far", 5e-4), ("permuted", 5e-3)])
def test_own_source_away_from_its_target(system, where, tol) -> None:
    """The source of ``self_index`` is left out wherever its target is.

    A target far from its own source meets it in an accepted cell. Eight
    sources are heavy enough for that to show: without the correction the
    errors reach 8e-2.
    """
    s, t = system
    s = gn.Sources(q=s.q, m=jnp.where(t.self_index < 8, 50 * s.m, s.m), h=s.h)
    q = {
        "far": s.q + jnp.array([30.0, 0.0, 0.0]),
        "permuted": s.q[np.random.default_rng(15).permutation(N)],
    }[where]
    t = gn.Targets(q=q, h=t.h, self_index=t.self_index)
    for name in NAMES:
        want = run(REF, name, s, t)
        close(run(EXACT, name, s, t), want, 1e-10)
        # measured up to 1.3e-4 (far) and 1.2e-3 (permuted)
        assert np.max(rel_errors(run(TREE64, name, s, t), want)) < tol

    args = arrays(s, t)
    w = weights((N, 3))
    got = grad(XLA64, "accelerations", t.self_index, args, w)
    want = grad(REF, "accelerations", t.self_index, args, w)
    # in the masses and the target positions; measured 1.2e-3 and 2.5e-4 (far),
    # against 1.1e-1 and 7.3e-3 without the correction
    assert norm_error(got[1], want[1]) < 5e-3
    assert norm_error(got[3], want[3]) < 1e-3


@pytest.mark.parametrize("name", NAMES)
def test_parked_zero_mass_rows(name) -> None:
    """Rows parked at ``1e10 * (1 + i)`` with no mass, as `NBodyField` does."""
    off = np.random.default_rng(13).uniform(size=N) < 0.3
    far = np.zeros((N, 3))
    far[:, 0] = 1e10 * (1 + np.arange(N))
    q = np.where(off[:, None], far, points())
    s = sources(q, m=np.where(off, 0.0, 1 / N))
    for t in (
        targets(q, self_index=np.arange(N)),  # self-gravity
        targets(
            np.where(off[:, None], far + np.array([1e10 * N, 0, 0]), points(seed=14))
        ),
    ):
        want = run(REF, name, s, t)
        close(run(EXACT, name, s, t), want, 1e-10)
        got = run(TREE, name, s, t)
        assert np.all(np.isfinite(got))
        err = rel_errors(got, want)
        assert np.percentile(err, 99) < 5e-3
        assert not bool(TREE.stats(s, t)["invalid"])


# ---------------------------------------------------------------------------
# Bad input and capacities


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_target_is_nan_and_isolated(system, bad) -> None:
    s, t = system
    tq = t.q.at[7].set(bad)
    t_bad = gn.Targets(q=tq, h=t.h, self_index=t.self_index)
    good = np.arange(N) != 7
    for name in NAMES:
        got = run(EXACT, name, s, t_bad)
        assert np.all(np.isnan(got[7]))
        close(got[good], run(REF, name, s, t_bad)[good], 1e-10)

    w = weights((N, 3))
    got = grad(EXACT, "accelerations", t.self_index, arrays(s, t_bad), w)
    want = grad(EXACT, "accelerations", t.self_index, arrays(s, t), w * good[:, None])
    for g, r in zip(got, want, strict=True):
        assert np.all(np.isfinite(g))
        np.testing.assert_allclose(g, r, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("flaw", ["nan_q", "inf_m", "nan_h", "negative_m"])
def test_bad_source_is_all_nan(system, flaw) -> None:
    s, t = system
    q, m, h = s.q, s.m, s.h
    if flaw == "nan_q":
        q = q.at[5].set(jnp.nan)
    elif flaw == "inf_m":
        m = m.at[5].set(jnp.inf)
    elif flaw == "nan_h":
        h = h.at[5].set(jnp.nan)
    else:
        m = m.at[5].set(-1.0)
    bad = gn.Sources(q=q, m=m, h=h)
    for name in NAMES:
        assert np.all(np.isnan(run(TREE, name, bad, t)))
    stats = TREE.stats(bad, t)
    assert bool(stats["bad_sources"])
    assert bool(stats["invalid"])


# too few leaf slots, and direct lists of one leaf
TRUNCATED = {"direct": 1, "leaf_factor": 0.1, "leaf_floor": 4}


@pytest.mark.parametrize(
    ("entry", "settings"),
    [
        ("cells", {"cells": 1, "theta": 0.5}),
        ("direct", {"direct": 1}),
        ("frontier", {"frontier": 1, "theta": 0.01}),
        ("leaves", TRUNCATED),
    ],
)
def test_capacity_overflow_is_nan(system, entry, settings) -> None:
    s, t = system
    b = gn.BarnesHut(leaf_size=LEAF, **settings)
    stats = b.stats(s, t)
    assert bool(stats["invalid"])
    assert not bool(stats["bad_sources"])
    assert bool(stats["overflow"][entry])
    assert int(stats["used"][entry]) > stats["capacity"][entry]
    assert np.all(np.isnan(b.potential(s, t, G=G)))


def test_overflow_gradients_are_nan(system) -> None:
    """With truncated lists and a truncated tree, in every input array.

    One backend with both: each derivative costs a long compilation.
    """
    s, t = system
    b = gn.BarnesHut(leaf_size=LEAF, **TRUNCATED)
    overflow = b.stats(s, t)["overflow"]
    assert bool(overflow["direct"])
    assert bool(overflow["leaves"])
    value, g = value_and_grad(b, "potential", t.self_index, arrays(s, t), weights((N,)))
    for leaf in (value, *g):
        assert np.all(np.isnan(leaf))


# ---------------------------------------------------------------------------
# Derivatives


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("which", ["system", "separate"])
def test_gradients_match_direct_sum(request, which, name) -> None:
    """In source ``q``, ``m``, ``h`` and target ``q``, ``h``."""
    s, t = request.getfixturevalue(which)
    args = arrays(s, t)
    w = weights((N, 3) if name == "accelerations" else (N,))
    got = grad(EXACT, name, t.self_index, args, w)
    want = grad(REF, name, t.self_index, args, w)
    for g, r in zip(got, want, strict=True):
        assert np.any(r)
        np.testing.assert_allclose(g, r, rtol=1e-9, atol=1e-10 * np.abs(r).max())


@pytest.mark.parametrize("which", ["system", "separate"])
def test_tree_gradients(request, which) -> None:
    s, t = request.getfixturevalue(which)
    args = arrays(s, t)
    w = weights((N, 3))
    got = grad(XLA64, "accelerations", t.self_index, args, w)
    want = grad(REF, "accelerations", t.self_index, args, w)
    # measured norm errors up to: q 2.4e-4, m 5.2e-4, h 1.3e-4, target q 1e-4,
    # target h 2.7e-4
    for g, r, tol in zip(got, want, (1e-3, 2e-3, 1e-3, 5e-4, 1e-3), strict=True):
        assert norm_error(g, r) < tol


def test_jvp(separate) -> None:
    """The tree regime; `test_linearize` pins forward mode in the exact one."""
    s, t = separate
    args = arrays(s, t)
    tan = tangents(args)

    def jvp(b):
        f = ft.partial(forces, b, "accelerations", t.self_index)
        return jax.jit(lambda a, d: jax.jvp(f, (a,), (d,))[1])(args, tan)

    assert norm_error(jvp(TREE), jvp(REF)) < 1e-3  # measured 1.3e-4


def test_linearize(separate) -> None:
    s, t = separate
    args = arrays(s, t)
    tan = tangents(args)

    def linear(b):
        f = ft.partial(forces, b, "accelerations", t.self_index)
        return jax.linearize(f, args)[1](tan)

    close(linear(EXACT), linear(REF), 1e-9)


def test_forward_over_reverse(system) -> None:
    """A Hessian-vector product."""
    s, t = system
    args = arrays(s, t)
    tan = tangents(args)
    w = weights((N, 3))

    def hvp(b):
        f = ft.partial(grad, b, "accelerations", t.self_index, w=w)
        return jax.jvp(f, (args,), (tan,))[1]

    for got, want in zip(hvp(EXACT), hvp(REF), strict=True):
        assert norm_error(got, want) < 1e-8


def test_massless_source_mass_gradient(system) -> None:
    """Zero outside the massive box; inside it, `DirectSum`'s or zero.

    Nodes with no massive particle are skipped, so a massless source in a leaf
    of its own gets no mass derivative.
    """
    s, t = system
    massless = np.arange(N) % 3 == 0
    q = s.q.at[0].set(jnp.asarray([50.0, 0.0, 0.0]))  # row 0: outside
    m = jnp.where(massless, 0.0, s.m)
    tq = jnp.asarray(points(seed=3, scale=0.7))
    w = weights((N, 3))

    def mass_grad(b):
        args = (q, m, s.h, tq, t.h)
        return np.asarray(grad(b, "accelerations", no_self(N), args, w)[1])

    got, want = mass_grad(EXACT), mass_grad(REF)
    scale = np.abs(want).max()
    same = np.abs(got - want) <= 1e-9 * scale
    assert got[0] == 0 != want[0]
    assert np.all(same[~massless])
    assert np.all(same | (got == 0))
    assert np.sum(same[massless]) > 0.5 * massless.sum()


def test_stopgrad_on_position(system) -> None:
    s, t = system
    w = weights((N, 3))

    def grads(b):
        def loss(q, m):
            tt = gn.Targets(q=q, h=t.h, self_index=t.self_index)
            return jnp.sum(w * run(b, "accelerations", gn.Sources(q, m, s.h), tt))

        return jax.grad(loss, (0, 1))(s.q, s.m)

    stop = gn.StopGrad({"q"})
    gq, gm = grads(
        gn.BarnesHut(theta=0.01, precision="float64", leaf_size=LEAF, grad=stop)
    )
    rq, rm = grads(gn.DirectSum(grad=stop))
    assert not np.any(gq)
    assert not np.any(rq)
    assert np.any(gm)
    np.testing.assert_allclose(gm, rm, rtol=1e-9, atol=1e-10 * np.abs(rm).max())


@pytest.mark.parametrize("name", NAMES)
def test_nograd(system, reference, name) -> None:
    s, t = system
    b = gn.BarnesHut(theta=0.01, precision="float64", leaf_size=LEAF, grad="none")
    close(run(b, name, s, t), reference[name], 1e-10)
    with pytest.raises(NotImplementedError, match="NoGrad"):
        jax.grad(lambda m: jnp.sum(run(b, name, gn.Sources(s.q, m, s.h), t)))(s.m)


# ---------------------------------------------------------------------------
# Transformations, sizes and precision


def test_vmap_over_systems(system) -> None:
    s, t = system
    qs = jnp.stack([s.q, 1.3 * s.q, s.q[::-1]])

    def f(q):
        tt = gn.Targets(q=q, h=t.h, self_index=t.self_index)
        return run(TREE, "accelerations", gn.Sources(q, s.m, s.h), tt)

    got = jax.vmap(f)(qs)
    for g, q in zip(got, qs, strict=True):
        close(g, f(q), 1e-5)


@pytest.mark.parametrize(
    ("n", "names"),
    [(1, NAMES), (2, NAMES[:1]), (3, NAMES[:1]), (LEAF + 1, NAMES)],
)
def test_small_systems(n, names) -> None:
    """The potential only for the smallest and for two leaves, to save compiles."""
    s, t = massive(n)
    got = jax.jit(lambda s, t: [run(EXACT, name, s, t) for name in names])(s, t)
    for g, name in zip(got, names, strict=True):
        np.testing.assert_allclose(g, run(REF, name, s, t), rtol=1e-12, atol=0)


def test_all_particles_coincident(system) -> None:
    s, t = system
    q = jnp.broadcast_to(s.q[0], s.q.shape)
    s = gn.Sources(q=q, m=s.m, h=s.h)
    t = gn.Targets(q=q, h=t.h, self_index=t.self_index)
    for b in (EXACT, TREE):
        assert not np.any(run(b, "accelerations", s, t))
        rtol = 1e-12 if b is EXACT else 1e-5
        np.testing.assert_allclose(
            run(b, "potential", s, t), run(REF, "potential", s, t), rtol=rtol
        )


@pytest.mark.parametrize(("ns", "nt"), [(0, 3), (3, 0), (0, 0)])
def test_no_sources_or_no_targets(ns, nt, system) -> None:
    s = sources(np.zeros((ns, 3)), m=np.ones(ns))
    t = targets(np.ones((nt, 3)))
    for name in NAMES:
        got, want = run(TREE, name, s, t), run(REF, name, s, t)
        assert got.shape == want.shape
        np.testing.assert_array_equal(got, want)
    # the same keys as a call that builds a tree
    stats, full = TREE.stats(s, t), TREE.stats(*system)
    assert stats.keys() == full.keys()
    assert not bool(stats["invalid"])
    assert not bool(stats["bad_sources"])
    for name in ("overflow", "used", "capacity"):
        assert stats[name].keys() == full[name].keys()
    assert not any(bool(v) for v in stats["overflow"].values())
    assert not any(int(v) for v in stats["used"].values())


@pytest.mark.parametrize("name", NAMES)
def test_precision(system, reference, name) -> None:
    """float32 and float64 sums differ by rounding, both in the result dtype."""
    single, double = (run(b, name, *system) for b in (TREE, TREE64))
    assert single.dtype == double.dtype == reference[name].dtype
    diff = rel_errors(single, double)
    assert 0 < np.max(diff) < 1e-5  # measured 1.7e-6


@pytest.mark.parametrize("name", NAMES)
def test_large_common_offset(system, name) -> None:
    """float32 sums are taken about the centre of mass."""
    s, t = system
    off = jnp.asarray([3.0e4, -2.0e4, 1.0e4])
    s = gn.Sources(q=s.q + off, m=s.m, h=s.h)
    t = gn.Targets(q=s.q, h=s.h, self_index=t.self_index)
    err = rel_errors(run(TREE, name, s, t), run(REF, name, s, t))
    assert np.median(err) < 4e-4
    assert np.percentile(err, 99) < 2e-3


def test_x64_off() -> None:
    """float32 results, and neither x64 nor the promotion rules are changed."""
    code = textwrap.dedent("""
        import warnings
        import jax
        jax.config.update("jax_enable_x64", False)
        import jax.numpy as jnp
        import numpy as np
        import galax.nbody as gn

        q = jnp.asarray(np.random.default_rng(0).normal(size=(64, 3)), jnp.float32)
        s = gn.Sources(q=q, m=jnp.ones(64) / 64, h=jnp.full(64, 0.05))
        t = gn.Targets(q=q, h=s.h, self_index=jnp.arange(64))
        before = (jax.config.jax_enable_x64, jax.config.jax_numpy_dtype_promotion)
        warnings.simplefilter("error")
        # "float64" means float32 here
        b = gn.BarnesHut(theta=0.01, precision="float64", leaf_size=16)
        for name in ("accelerations", "potential"):
            got = getattr(b, name)(s, t, G=1.0)
            want = getattr(gn.DirectSum(), name)(s, t, G=1.0)
            assert got.dtype == want.dtype == jnp.float32, got.dtype
            np.testing.assert_allclose(got, want, rtol=2e-5, atol=2e-6)
        after = (jax.config.jax_enable_x64, jax.config.jax_numpy_dtype_promotion)
        assert before == after, after
    """)
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr[-3000:]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"theta": 0.0}, "theta"),
        ({"theta": -0.5}, "theta"),
        ({"theta": 1.15}, "theta"),
        ({"precision": "float16"}, "precision"),
        ({"evaluation": "cuda"}, "evaluation"),
        ({"kernel": gn.SplineKernel()}, "PlummerKernel"),
        ({"kernel": gn.PlummerP1Kernel()}, "PlummerKernel"),
        ({"leaf_size": 0}, "positive int"),
        ({"leaf_factor": -1.0}, "leaf_factor"),
        ({"leaf_factor": float("nan")}, "leaf_factor"),
        ({"leaf_floor": -1}, "leaf_floor"),
        ({"leaf_floor": 1.5}, "leaf_floor"),
        ({"chunk": -1}, "chunk"),
        ({"chunk": 0}, "chunk"),
        ({"batch": True}, "batch"),
    ],
)
def test_bad_construction_raises(kwargs, match) -> None:
    with pytest.raises(ValueError, match=match):
        gn.BarnesHut(**kwargs)


# ---------------------------------------------------------------------------
# Keys, leaves and the tree


def keys(g):
    """Return the 63-bit keys of cells (N, 3), x most significant, in Python."""
    return [
        sum(
            ((int(c[axis]) >> bit) & 1) << (3 * bit + 2 - axis)
            for bit in range(21)
            for axis in range(3)
        )
        for c in g
    ]


def words(k):
    """Split Python keys into the ``(hi, lo)`` uint32 words."""
    return (
        jnp.asarray(np.array([x >> 32 for x in k], np.uint32)),
        jnp.asarray(np.array([x & 0xFFFFFFFF for x in k], np.uint32)),
    )


def test_morton() -> None:
    """Against Python integers, with bit 10 (which straddles the words) alone."""
    top = 2**21 - 1
    edges = [[0, 0, 0], [top, top, top], [top, 0, 0], [0, top, 0], [0, 0, top]]
    edges += [[1024, 0, 0], [0, 1024, 0], [0, 0, 1024], [1023, 1024, 2048]]
    g = np.concatenate(
        [edges, np.random.default_rng(15).integers(0, top + 1, (200, 3))]
    )
    hi, lo = _morton(jnp.asarray(g, jnp.uint32))
    got = [(int(h) << 32) | int(v) for h, v in zip(hi, lo, strict=True)]
    assert got == keys(g)


def test_common_depth() -> None:
    rng = np.random.default_rng(16)
    a = [int(x) for x in rng.integers(0, 2**63, 64)]
    # b differs from a first at every bit position, then not at all
    b = [x ^ (1 << bit) for bit, x in enumerate(a[:63])] + [a[63]]
    got = _common_depth(*words(a), *words(b))
    want = [min(63 - (x ^ y).bit_length(), 63) for x, y in zip(a, b, strict=True)]
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize(
    ("size", "n_valid"), [(1, 300), (8, 300), (8, 250), (400, 300)]
)
def test_leaves(size, n_valid) -> None:
    """Leaves hold at most ``size``, are contiguous and cover the valid keys."""
    rng = np.random.default_rng(17)
    k = [int(x) for x in rng.integers(0, 2**63, 250)] + [12345 << 40] * 50
    k = sorted(k)
    group = np.sort(rng.integers(0, 3, 300))
    hi, lo = words(k)
    zero = jnp.zeros(300, jnp.int32)
    start, count, nleaf, depth = _leaves(
        hi, lo, jnp.asarray(group), zero, n_valid, 300, size
    )
    start, count, n = np.asarray(start), np.asarray(count), int(nleaf)
    assert np.all(count[:n] >= 1)
    assert np.all(count[:n] <= size)
    assert not np.any(count[n:])
    np.testing.assert_array_equal(start[:n], np.cumsum(count[:n]) - count[:n])
    assert count.sum() == n_valid
    assert all(
        len(set(group[a : a + c])) == 1
        for a, c in zip(start[:n], count[:n], strict=True)
    )
    assert np.all((np.asarray(depth) >= 0) & (np.asarray(depth) <= 63))


def test_leaves_split_coincident_keys_and_respect_the_floor() -> None:
    hi, lo = words([7] * 20)
    zero = jnp.zeros(20, jnp.int32)
    _, count, nleaf, _ = _leaves(hi, lo, zero, zero, 20, 20, 8)
    assert int(nleaf) == 3
    np.testing.assert_array_equal(count[:3], [8, 8, 4])
    # Keys that differ in the last bits fit one leaf, unless the floor splits them.
    hi, lo = words(list(range(8)))
    zero = jnp.zeros(8, jnp.int32)
    assert int(_leaves(hi, lo, zero, zero, 8, 8, 8)[2]) == 1
    assert int(_leaves(hi, lo, zero, zero + 62, 8, 8, 8)[2]) == 4


def test_tree_invariants(system) -> None:
    """Every level's masses sum to the total; the root is the centre of mass."""
    s, _ = system
    cfg = TREE64._config()
    tree = jax.jit(ft.partial(_source_tree, cfg=cfg))(s.q, s.m, s.h)
    n0 = tree.count.shape[0]
    total = float(s.m.sum())
    np.testing.assert_allclose(tree.M[:n0].sum(), total, rtol=1e-12)
    for off, size in zip(_level_offsets(n0), _level_sizes(n0), strict=True):
        np.testing.assert_allclose(tree.M[off : off + size].sum(), total, rtol=1e-12)
    root = _level_offsets(n0)[0]
    com = (s.m[:, None] * s.q).sum(0) / total
    np.testing.assert_allclose(tree.X[root], com, rtol=1e-12)
    d = s.q - com
    xx_yy_zz = (s.m[:, None] * d * d).sum(0)
    np.testing.assert_allclose(tree.S[root, :3], xx_yy_zz, rtol=1e-12)
    np.testing.assert_allclose(tree.H2[root], (s.m * s.h**2).sum() / total, rtol=1e-12)
    assert int(tree.nleafs[root]) == int(tree.nleaf)
    assert int(tree.count.max()) <= LEAF
    assert int(tree.count.sum()) == N


# ---------------------------------------------------------------------------
# Pallas and the field


def test_pallas_matches_xla(system) -> None:
    """Values and gradients; interpret mode on CPU, compiled kernels on GPU."""
    s, t = system
    pallas = gn.BarnesHut(
        theta=0.5, precision="float64", leaf_size=LEAF, evaluation="pallas"
    )
    args = (t.self_index, arrays(s, t), weights((N, 3)))
    value, got = value_and_grad(pallas, "accelerations", *args)
    want_value, want = value_and_grad(XLA64, "accelerations", *args)
    close(value, want_value, 1e-12)
    for g, r in zip(got, want, strict=True):
        np.testing.assert_allclose(g, r, rtol=1e-10, atol=1e-11 * np.abs(r).max())


def test_pallas_potential_matches_xla(system) -> None:
    s, t = system
    pallas = gn.BarnesHut(
        theta=0.5, precision="float64", leaf_size=LEAF, evaluation="pallas"
    )
    close(run(pallas, "potential", s, t), run(XLA64, "potential", s, t), 1e-12)


def fields(backend):
    """Return `NBodyField`s with `DirectSum` and with ``backend``, and a state.

    150 massive particles, 50 massless tracers (one of them at NaN) and three
    inactive rows.
    """
    s, _ = massive(200)
    m = (s.m * 1e8).at[150:].set(0)
    active = jnp.ones(200, bool).at[jnp.asarray([2, 5, 160])].set(False)
    pot = gp.NFWPotential(m=1e11, r_s=10, units="galactic")
    out = [
        gn.NBodyField(
            m, eps=0.05, external_potential=pot, active=active, n_massive=150, backend=b
        )
        for b in (REF, backend)
    ]
    return out, s.q.at[190].set(jnp.nan), 0.1 * s.q[::-1]


@pytest.mark.parametrize(
    ("backend", "tol"),
    [
        (EXACT, 1e-11),
        (gn.BarnesHut(theta=0.7, leaf_size=4), 1e-3),  # measured 1.1e-4
    ],
    ids=["exact", "tree"],
)
def test_nbody_field_and_evolve(backend, tol) -> None:
    """Positions and velocities after five steps, against `DirectSum`'s."""
    (ref, bh), q, p = fields(backend)
    want, got = (gn.evolve(f, q, p, 0.0, 0.05, 5) for f in (ref, bh))
    good = np.arange(200) != 190
    for w, g in zip(want.ys, got.ys, strict=True):
        assert np.all(np.isnan(g[-1][190]))
        np.testing.assert_array_equal(np.isnan(g), np.isnan(w))
        np.testing.assert_allclose(g[-1][good], w[-1][good], rtol=0, atol=tol)
    np.testing.assert_array_equal(got.ys[1][-1][2], p[2])  # inactive: no force
