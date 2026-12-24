"""Tests for the Pallas direct-sum backend.

Run in interpret mode everywhere, and compiled too when a GPU is present.
"""

import functools as ft
import importlib.util
import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import galax.nbody as gn
from .test_direct import G, check_brute, massive
from .test_kernels import ALL, kernel_ids
from galax.nbody._src.direct import DirectSum
from galax.nbody._src.kernels import NewtonianKernel, PlummerKernel, SplineKernel
from galax.nbody._src.pallas_direct import PallasDirectSum
from galax.nbody._src.particles import Sources, Targets

MODES = [pytest.param(True, id="interpret")]
if jax.default_backend() == "gpu":
    MODES.append(pytest.param(False, id="compiled"))

KERNELS = [k for k in ALL if not isinstance(k, PlummerKernel)]  # Plummer: default

# jax >= 0.12.2 has no Triton: its GPU kernels are Mosaic GPU's.
MOSAIC = importlib.util.find_spec("jax.experimental.pallas.triton") is None


@pytest.fixture(params=MODES)
def interpret(request):
    return request.param


def backend(interpret, **kw):
    if MOSAIC and not interpret:  # compiled Mosaic GPU: its smallest tiles
        kw |= {"block_targets": 64, "block_sources": 32}
    kw.setdefault("block_targets", 16)
    kw.setdefault("block_sources", 16)
    return PallasDirectSum(interpret=interpret, **kw)


@pytest.mark.parametrize("n", [1, 7, 16, 37])
def test_matches_bruteforce(interpret, n) -> None:
    check_brute(backend(interpret), *massive(n))


def test_tracer_targets_against_sources(interpret) -> None:
    s, _ = massive(21)
    rng = np.random.default_rng(1)
    t = Targets(
        q=jnp.asarray(rng.normal(size=(5, 3))),
        h=jnp.asarray(rng.uniform(0.01, 0.1, 5)),
        self_index=jnp.full(5, -1),
    )
    check_brute(backend(interpret), s, t)


def test_combine_override_changes_pair_softening(interpret) -> None:
    class MinKernel(PlummerKernel):
        def combine(self, h_i, h_j):
            return jnp.minimum(h_i, h_j)

    check_brute(backend(interpret, kernel=MinKernel()), *massive(19), np.minimum)


def test_newtons_third_law(interpret) -> None:
    s, t = massive(40)
    a = backend(interpret).accelerations(s, t, G=G)
    total = jnp.sum(s.m[:, None] * a, axis=0)
    scale = jnp.sum(s.m[:, None] * jnp.abs(a))
    np.testing.assert_allclose(total, 0.0, atol=1e-14 * float(scale))


@pytest.mark.parametrize("name", ["accelerations", "potential"])
def test_gradients_match_direct_sum(interpret, name) -> None:
    s, t = massive(37)

    def loss(b, s, t, G):
        return jnp.sum(jnp.sin(getattr(b, name)(s, t, G=G)))

    grad = jax.grad(loss, argnums=(1, 2, 3), allow_int=True)
    want = grad(DirectSum(chunk_size=8), s, t, G)
    got = grad(backend(interpret), s, t, G)
    for w, g in zip(jax.tree.leaves(want), jax.tree.leaves(got), strict=True):
        if jnp.issubdtype(w.dtype, jnp.inexact):
            np.testing.assert_allclose(g, w, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("name", ["accelerations", "potential"])
def test_non_finite_target_is_nan_and_isolated(interpret, name) -> None:
    src_q = jnp.asarray([[0.0, 0.0, 0.0], [2.0, 1.0, 0.0]])
    b = backend(interpret)

    def run(src_q, x):
        s = Sources(q=src_q, m=jnp.ones(2), h=jnp.zeros(2))
        t = Targets(q=x, h=jnp.zeros(2), self_index=jnp.asarray([-1, -1]))
        return getattr(b, name)(s, t, G=1.0)

    def loss(src_q, x):
        return jnp.sum(run(src_q, x)[0] ** 2)

    good = jnp.asarray([[1.0, 1.0, 0.0], [3.0, 0.0, 0.0]])
    bad = good.at[1].set(jnp.nan)
    assert jnp.all(jnp.isnan(run(src_q, bad)[1]))
    for d in (jax.grad(loss), jax.hessian(loss), jax.jacfwd(lambda q, x: run(q, x)[0])):
        np.testing.assert_allclose(d(src_q, bad), d(src_q, good), rtol=1e-13)


@pytest.mark.parametrize("policy", ["stop", "none"])
def test_grad_policies(interpret, policy) -> None:
    """Same values as DirectSum; "stop" zeroes gradients, "none" refuses them."""
    s, t = massive(9)
    b = backend(interpret, grad=policy)
    np.testing.assert_allclose(
        b.accelerations(s, t, G=G),
        DirectSum().accelerations(s, t, G=G),
        rtol=1e-12,
    )
    grad = jax.grad(lambda m: jnp.sum(b.accelerations(Sources(s.q, m, s.h), t, G=G)))
    if policy == "stop":
        assert not jnp.any(grad(s.m))
    else:
        with pytest.raises(NotImplementedError, match="NoGrad"):
            grad(s.m)


def test_drop_in_for_nbody_field(interpret) -> None:
    """NBodyField gives the same accelerations with either backend.

    With inactive (parked) rows, massless tracers and a NaN tracer.
    """
    import galax.potential as gp

    s, _ = massive(13)
    m = (s.m * 1e9).at[10:].set(0)
    q = s.q.at[12].set(jnp.nan)
    active = jnp.ones(13, bool).at[jnp.asarray([2, 5, 11])].set(False)
    pot = gp.KeplerPotential(m_tot=1e11, units="galactic")
    fields = [
        gn.NBodyField(
            m, eps=0.01, external_potential=pot, active=active, n_massive=10, backend=b
        )
        for b in (DirectSum(), backend(interpret))
    ]
    want, got = (f.acceleration(0.0, q) for f in fields)
    np.testing.assert_allclose(got, want, rtol=1e-12)
    # Forward mode end to end, as variational equations use it.
    jac = lambda f: jax.jacfwd(lambda q: f.acceleration(0.0, q)[:12])(q)
    want, got = (jac(f) for f in fields)
    np.testing.assert_allclose(got, want, rtol=1e-10)


def test_evolve_matches_direct_sum(interpret) -> None:
    """`gn.evolve` with the kernel: trajectory, grad and vmap as with DirectSum."""
    import galax.potential as gp

    s, _ = massive(13)
    pot = gp.KeplerPotential(m_tot=1e11, units="galactic")
    p0 = 0.1 * s.q[::-1]
    fp, fd = (
        gn.NBodyField(s.m * 1e9, eps=0.05, external_potential=pot, backend=b)
        for b in (backend(interpret), DirectSum())
    )

    def final(f, q):
        return gn.evolve(f, q, p0, 0.0, 0.1, 20).ys[0][-1]

    assert "nbody_pair_sum" in str(jax.make_jaxpr(ft.partial(final, fp))(s.q))
    _close(final(fp, s.q), final(fd, s.q))
    loss = lambda f: jax.grad(lambda q: jnp.sum(jnp.sin(final(f, q))))
    _close(loss(fp)(s.q), loss(fd)(s.q))
    qs = jnp.stack([s.q, 1.1 * s.q])
    _close(jax.vmap(ft.partial(final, fp))(qs), jax.vmap(ft.partial(final, fd))(qs))


@pytest.mark.skipif(
    jax.default_backend() in ("gpu", "tpu"), reason="fallback is CPU-only"
)
@pytest.mark.parametrize("name", ["accelerations", "potential"])
def test_cpu_fallback_matches_direct_sum(name) -> None:
    """Compiled mode on CPU falls back to DirectSum, value and forward mode."""
    s, t = massive(17)
    f, fd = (
        _fns(b, name, t)[0]
        for b in (
            backend(interpret=False),
            DirectSum(chunk_size=PallasDirectSum.fallback_chunk_size),
        )
    )
    args = (s.q, s.m, s.h)
    np.testing.assert_array_equal(f(*args), fd(*args))
    tan = _tangents(args)
    _close(jax.jvp(f, args, tan), jax.jvp(fd, args, tan), 1e-14)


def _compiled(**kw):
    """Return the kernel path regardless of the host backend, for export tests."""
    return PallasDirectSum(interpret=False, **kw)._pallas


def test_lowers_for_gpu() -> None:
    """The f64 gradient lowers to the fused Triton kernel with the launch params."""
    run = _compiled(block_targets=16, block_sources=64, num_warps=4, num_stages=2)
    s, t = massive(20)

    def loss(q):
        acc = run(
            Sources(q, s.m, s.h), Targets(q, s.h, t.self_index), G=G, potential=False
        )
        return jnp.sum(jnp.sin(acc))

    from jax import export

    pytest.importorskip("jax.experimental.pallas.triton")  # none on Windows
    triton = "__gpu$xla.gpu.triton"
    mlir = export.export(
        jax.jit(jax.grad(loss)),
        platforms=["cuda"],
        disabled_checks=[export.DisabledSafetyCheck.custom_call(triton)],
    )(s.q).mlir_module()
    assert triton in mlir
    assert "num_warps = 4" in mlir
    assert "num_stages = 2" in mlir
    assert "nbody_pair_sum_fused" in mlir


@pytest.mark.parametrize(
    ("name", "transform"),
    [
        ("accelerations", lambda f: jax.value_and_grad(f, (0, 1, 2))),
        ("potential", lambda f: jax.value_and_grad(f, (0, 1, 2))),
        ("potential", lambda f: jax.hessian(f)),
    ],
    ids=["acc-grad", "pot-grad", "pot-hessian"],
)
def test_lowers_for_tpu(name, transform) -> None:
    """Pallas -> Mosaic lowering only; not run on TPU hardware."""
    from jax import export

    run = _compiled(
        kernel=SplineKernel(),
        block_targets=8,
        block_sources=128,
        precision="float32",
        compensated=True,
    )
    s, t = massive(20)  # float64 inputs, as galax uses

    def loss(q, m, h):
        out = run(
            Sources(q, m, h),
            Targets(q, h, t.self_index),
            G=G,
            potential=name == "potential",
        )
        return jnp.sum(out)

    exp = export.export(jax.jit(transform(loss)), platforms=["tpu"])
    assert "tpu_custom_call" in exp(s.q, s.m, s.h).mlir_module()


def test_tpu_defaults_to_float32(monkeypatch) -> None:
    s, t = massive(4)

    def pair_sum_dtype(b):
        run = ft.partial(b._pallas, G=G, potential=True)
        jpr = jax.make_jaxpr(run)(s, t)
        eqn = next(e for e in jpr.eqns if e.primitive.name == "nbody_pair_sum")
        return eqn.invars[0].aval.dtype

    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    assert pair_sum_dtype(PallasDirectSum()) == jnp.float32
    assert pair_sum_dtype(PallasDirectSum(precision="float64")) == jnp.float64
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert pair_sum_dtype(PallasDirectSum()) == jnp.float64


@pytest.mark.parametrize("kernel", KERNELS, ids=kernel_ids)
def test_kernels_match_direct_sum(interpret, kernel) -> None:
    """Values, gradients and Hessians, with some pairs inside the spline support."""
    s, t = massive(13)
    s = Sources(s.q, s.m, 30 * s.h)
    t = Targets(t.q, s.h, t.self_index)
    args = (s.q, s.m, s.h)
    b = backend(interpret, kernel=kernel, block_targets=8, block_sources=8)
    for name in ("accelerations", "potential"):
        fp, lp = _fns(b, name, t)
        fd, ld = _fns(DirectSum(kernel=kernel), name, t)
        _close(fp(*args), fd(*args), 1e-11)
        _close(jax.grad(lp, (0, 2))(*args), jax.grad(ld, (0, 2))(*args), 1e-9)
        _close(jax.hessian(lp, (0, 2))(*args), jax.hessian(ld, (0, 2))(*args), 1e-8)


@pytest.mark.parametrize("compensated", [False, True])
def test_float32_precision(interpret, compensated) -> None:
    """Float32 pair sum on far-off-centre float64 inputs; result stays float64."""
    s, t = massive(300)
    off = jnp.asarray([1e4, -2e4, 3e4])  # recentring keeps this from costing digits
    s, t = Sources(s.q + off, s.m, s.h), Targets(t.q + off, t.h, t.self_index)
    want = DirectSum().accelerations(s, t, G=G)
    b = backend(interpret, precision="float32", compensated=compensated)
    got = b.accelerations(s, t, G=G)
    assert got.dtype == want.dtype
    err = jnp.max(jnp.linalg.norm(got - want, axis=1) / jnp.linalg.norm(want, axis=1))
    assert err < 1e-4
    g = jax.grad(lambda q: jnp.sum(b.accelerations(Sources(q, s.m, s.h), t, G=G)))(s.q)
    assert g.dtype == s.q.dtype
    assert jnp.all(jnp.isfinite(g))


def test_kahan_reduces_error(interpret) -> None:
    """Float32 sum of exactly representable terms: Kahan keeps what plain loses.

    One target at the origin, sources at ``±x`` (unit distance, so each
    potential term is exactly ``-m``, and the centre is exactly 0). Each
    lane's sum starts at 1, then adds 1024 terms of ``2^-25``, each below
    half an ulp of 1, which a plain float32 sum drops.
    """
    lanes, n_small = 16, 1024
    m = np.concat([np.ones(lanes), np.full(lanes * n_small, 2.0**-25)])
    x = np.where(np.arange(m.size) % 2, -1.0, 1.0)
    q = np.stack([x, 0 * x, 0 * x], axis=1)
    s = Sources(jnp.asarray(q), jnp.asarray(m), jnp.zeros(m.size))
    t = Targets(jnp.zeros((1, 3)), jnp.zeros(1), jnp.full(1, -1))

    def err(*, c):
        b = backend(
            interpret,
            precision="float32",
            compensated=c,
            block_sources=lanes,
            source_slices=1,  # one slice drops every small term
        )
        return abs(float(b.potential(s, t, G=1.0)[0]) / -np.sum(m) - 1)

    assert err(c=False) > 1e-5  # the dropped terms: 2^-11 / 16
    assert err(c=True) < 1e-6


# --- Full autodiff ------------------------------------------------------------


def _fns(b, name, t):
    """Value and scalar loss of ``(q, m, h)`` for sources = targets."""

    def f(q, m, h):
        return getattr(b, name)(Sources(q, m, h), Targets(q, h, t.self_index), G=G)

    return f, lambda q, m, h: jnp.sum(jnp.sin(f(q, m, h)))


def _close(got, want, rtol=1e-10) -> None:
    for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        np.testing.assert_allclose(
            g, w, rtol=rtol, atol=rtol * float(jnp.nanmax(abs(w)))
        )


def _tangents(args):
    rng = np.random.default_rng(2)
    return tuple(jnp.asarray(rng.normal(size=x.shape)) for x in args)


@pytest.mark.parametrize("slices", [2, 3, 8])
@pytest.mark.parametrize("name", ["accelerations", "potential"])
def test_source_slices_match_direct_sum(interpret, name, slices) -> None:
    """Split source loops (4 full tiles + a padded one; 8 > tiles is allowed)."""
    s, t = massive(37)
    args = (s.q, s.m, s.h)
    b = backend(interpret, block_targets=8, block_sources=8, source_slices=slices)
    fp, lp = _fns(b, name, t)
    fd, ld = _fns(DirectSum(), name, t)
    _close(fp(*args), fd(*args))
    _close(jax.grad(lp, (0, 1, 2))(*args), jax.grad(ld, (0, 1, 2))(*args))
    tan = _tangents(args)
    _close(jax.jvp(fp, args, tan), jax.jvp(fd, args, tan))


def test_source_slices_auto_rule(monkeypatch) -> None:
    """Split small grids on GPU only; a vmapped batch counts toward the grid."""
    from galax.nbody._src import pallas_direct as pd

    monkeypatch.setattr(pd, "_sm_count", lambda: 100)
    lc = pd._Launch(16, 64, 4, None, interpret=False)

    def slices(lead, n, lc=lc, *, gpu=True):
        avals = [jax.ShapeDtypeStruct((lead, n), jnp.float32)] * 11
        return pd._slices(lc, avals, 6, gpu=gpu)

    assert slices(1, 4096) == pd._SPLIT_MAX  # 256 programs, 64 tiles
    assert slices(1, 1024) == 2  # 16 tiles: at least 8 per slice
    assert slices(1, 1 << 16) == 1  # grid already full
    assert slices(64, 4096) == 1  # vmapped batch fills it
    assert slices(1, 4096, lc._replace(slices=3)) == 3  # explicit
    assert slices(1, 4096, lc._replace(slices=3), gpu=False) == 1  # TPU


@pytest.mark.parametrize("name", ["accelerations", "potential"])
def test_forward_mode_matches_direct_sum(interpret, name) -> None:
    s, t = massive(13)
    args, tan = (s.q, s.m, s.h), _tangents((s.q, s.m, s.h))
    fp, _ = _fns(backend(interpret, block_targets=8, block_sources=8), name, t)
    fd, _ = _fns(DirectSum(chunk_size=4), name, t)
    _close(jax.jvp(fp, args, tan), jax.jvp(fd, args, tan))
    _close(jax.linearize(fp, *args)[1](*tan), jax.linearize(fd, *args)[1](*tan))
    _close(jax.jacfwd(fp, (0, 1, 2))(*args), jax.jacrev(fd, (0, 1, 2))(*args))


@pytest.mark.parametrize("name", ["accelerations", "potential"])
def test_second_order_matches_direct_sum(interpret, name) -> None:
    s, t = massive(9)
    args = (s.q, s.m, s.h)
    _, lp = _fns(backend(interpret, block_targets=8, block_sources=8), name, t)
    _, ld = _fns(DirectSum(chunk_size=4), name, t)
    want = jax.hessian(ld, (0, 1, 2))(*args)
    _close(jax.hessian(lp, (0, 1, 2))(*args), want, 1e-9)  # fwd-over-rev
    rev2 = jax.jacrev(jax.grad(lp, (0, 1, 2)), (0, 1, 2))  # rev-over-rev
    _close(rev2(*args), want, 1e-9)
    fwd2 = jax.jacfwd(jax.jacfwd(lp, (0, 1, 2)), (0, 1, 2))  # fwd-over-fwd
    _close(fwd2(*args), want, 1e-9)


def test_third_order_matches_direct_sum(interpret) -> None:
    s, t = massive(7)

    def g3(loss):
        def inner(q):
            return jnp.sum(jax.grad(loss)(q, s.m, s.h) ** 2)

        return jax.jvp(
            jax.grad(lambda q: jnp.sum(jax.grad(inner)(q) ** 2)),
            (s.q,),
            (jnp.ones_like(s.q),),
        )

    _, lp = _fns(backend(interpret), "accelerations", t)
    _, ld = _fns(DirectSum(), "accelerations", t)
    _close(g3(lp), g3(ld), 1e-8)


def test_vmap_compositions(interpret) -> None:
    s, t = massive(11)
    qs = jnp.stack([s.q, 1.1 * s.q, 0.9 * s.q])
    fp, lp = _fns(
        backend(interpret, block_targets=8, block_sources=8), "accelerations", t
    )
    fd, ld = _fns(DirectSum(), "accelerations", t)
    vgrad = lambda l: jax.vmap(jax.grad(l), (0, None, None))(qs, s.m, s.h)
    _close(vgrad(lp), vgrad(ld))

    def gvmap(f):
        def loss(q):
            return jnp.sum(jnp.cos(jax.vmap(f, (0, None, None))(q * qs, s.m, s.h)))

        return jax.grad(loss)(s.q)

    _close(gvmap(fp), gvmap(fd))
    tan = _tangents((s.q,))[0]

    def vjvp(f):
        return jax.vmap(lambda v: jax.jvp(lambda q: f(q, s.m, s.h), (s.q,), (v,))[1])(
            jnp.stack([tan, -2 * tan])
        )

    _close(vjvp(fp), vjvp(fd))
    vv = lambda f: jax.vmap(jax.vmap(f, (0, None, None)), (None, 0, None))
    ms = jnp.stack([s.m, 2 * s.m])
    _close(vv(fp)(qs, ms, s.h), vv(fd)(qs, ms, s.h))
    # An empty batch, on a batch axis other than 0.
    empty = jnp.moveaxis(qs[:0], 0, 1)
    assert jax.vmap(fp, (1, None, None))(empty, s.m, s.h).shape == (0, 11, 3)
    assert jax.vmap(jax.grad(lp), (1, None, None))(empty, s.m, s.h).shape == (0, 11, 3)


def test_vmap_over_targets_shares_sources(interpret) -> None:
    """Only the targets are batched; the sources stay shared."""
    s, _ = massive(21)
    rng = np.random.default_rng(4)
    tq = jnp.asarray(rng.normal(size=(3, 5, 3)))
    th, ti = jnp.full(5, 0.05), jnp.full(5, -1)
    b = backend(interpret, block_targets=8, block_sources=8)

    def f(backend, m):
        def one(q):
            return backend.accelerations(Sources(s.q, m, s.h), Targets(q, th, ti), G=G)

        return jnp.sum(jax.vmap(one)(tq) ** 2)

    _close(f(b, s.m), f(DirectSum(), s.m))
    _close(jax.grad(f, 1)(b, s.m), jax.grad(f, 1)(DirectSum(), s.m))


def test_shard_map_targets_sharded(interpret) -> None:
    """Targets split over a mesh, sources gathered; `check_vma` stays on."""
    from jax.sharding import Mesh, PartitionSpec as P

    mesh = Mesh(np.array(jax.devices()), ("d",))
    s, _ = massive(8 * mesh.size)

    def sharded(backend):
        def body(q, m, h):
            idx = jax.lax.axis_index("d") * q.shape[0] + jnp.arange(q.shape[0])
            g = lambda x: jax.lax.all_gather(x, "d", tiled=True)
            src = Sources(g(q), g(m), g(h))
            return backend.accelerations(src, Targets(q, h, idx), G=G)

        return jax.shard_map(body, mesh=mesh, in_specs=P("d"), out_specs=P("d"))

    fp = sharded(backend(interpret, block_targets=8, block_sources=8))
    fd = sharded(DirectSum())
    args = (s.q, s.m, s.h)
    _close(fp(*args), fd(*args))
    loss = lambda f: lambda *a: jnp.sum(jnp.sin(f(*a)))
    _close(jax.grad(loss(fp), (0, 1))(*args), jax.grad(loss(fd), (0, 1))(*args))
    tan = _tangents((s.q,))[0]
    jv = lambda f: jax.jvp(lambda q: f(q, s.m, s.h), (s.q,), (tan,))[1]
    _close(jv(fp), jv(fd))

    # Independent systems: the batch is split over the mesh, vmapped inside.
    def batched(backend):
        def one(q, m, h):
            t = Targets(q, h, jnp.arange(q.shape[0]))
            return backend.accelerations(Sources(q, m, h), t, G=G)

        return jax.shard_map(
            jax.vmap(one), mesh=mesh, in_specs=P("d"), out_specs=P("d")
        )

    k = 2 * mesh.size
    bargs = (
        s.q * jnp.linspace(0.5, 1.5, k)[:, None, None],
        jnp.broadcast_to(s.m, (k, *s.m.shape)),
        jnp.broadcast_to(s.h, (k, *s.h.shape)),
    )
    _close(batched(backend(interpret))(*bargs), batched(DirectSum())(*bargs))


def test_coincident_particles_finite_derivatives(interpret) -> None:
    m, h, idx = jnp.ones(2), jnp.full(2, 0.05), jnp.arange(2)
    q0 = jnp.array([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]])
    b = backend(interpret)

    def f(q):
        a = b.accelerations(Sources(q, m, h), Targets(q, h, idx), G=G)
        return jnp.sum(a**2) + jnp.sum(a)

    assert jnp.all(jnp.isfinite(jax.grad(f)(q0)))
    assert jnp.all(jnp.isfinite(jax.hessian(f)(q0)))


def test_float32_precision_forward_mode(interpret) -> None:
    s, t = massive(40)
    b = backend(interpret, precision="float32")
    args = (s.q, s.m, s.h)
    tan = _tangents(args)
    want, got = (
        jax.jvp(_fns(x, "accelerations", t)[0], args, tan) for x in (DirectSum(), b)
    )
    assert all(g.dtype == jnp.float64 for g in got)
    _close(got, want, 1e-4)


# ---------------------------------------------------------------------------
# Fused two-sided VJP (`pair_sum_ab_p`). Compiled on GPU it runs the atomic
# kernel; elsewhere it lowers to the two pair sums, so these check its rules.


@pytest.mark.parametrize("name", ["accelerations", "potential"])
def test_fused_grad_matches_unfused(interpret, name) -> None:
    s, t = massive(23)
    args = (s.q, s.m, s.h)
    (_, lf), (_, lu) = (
        _fns(backend(interpret, fused_grad=f), name, t) for f in (True, False)
    )
    _close(jax.grad(lf, (0, 1, 2))(*args), jax.grad(lu, (0, 1, 2))(*args))
    _close(jax.hessian(lf, (0, 1, 2))(*args), jax.hessian(lu, (0, 1, 2))(*args), 1e-9)
    rr = lambda f: jax.jacrev(jax.grad(f))(*args)  # transposes the fused op's JVP
    _close(rr(lf), rr(lu), 1e-9)
    vg = lambda f: jax.vmap(jax.grad(f), (0, None, None))(
        jnp.stack([s.q, 1.1 * s.q]), s.m, s.h
    )
    _close(vg(lf), vg(lu))


def test_fused_grad_policy() -> None:
    s, t = massive(9)
    args = (s.q, s.m, s.h)

    def used(fused, dtype):
        _, loss = _fns(backend(interpret=True, fused_grad=fused), "accelerations", t)
        jpr = jax.make_jaxpr(jax.grad(loss))(*(x.astype(dtype) for x in args))
        return "nbody_pair_sum_ab" in str(jpr)

    assert used(fused=None, dtype=jnp.float64)
    assert not used(fused=None, dtype=jnp.float32)
    assert used(fused=True, dtype=jnp.float32)
    assert not used(fused=False, dtype=jnp.float64)


def test_fused_linear_transpose() -> None:
    """The fused op is linear in the cotangent; transposing it uses its rule."""
    s, t = massive(11)
    (f, _), (u, _) = (
        _fns(backend(interpret=True, fused_grad=fu), "accelerations", t)
        for fu in (True, False)
    )
    _, vjp_f = jax.vjp(lambda q: f(q, s.m, s.h), s.q)
    _, vjp_u = jax.vjp(lambda q: u(q, s.m, s.h), s.q)
    ct = jnp.ones_like(s.q)
    tf = jax.linear_transpose(lambda c: vjp_f(c)[0], ct)
    tu = jax.linear_transpose(lambda c: vjp_u(c)[0], ct)
    _close(tf(s.q), tu(s.q))


@pytest.mark.parametrize(
    ("n", "slices", "kernel", "potential", "mixed"),
    [
        (5, 1, NewtonianKernel(), False, False),
        (37, 1, NewtonianKernel(), False, False),
        (37, 3, SplineKernel(), True, False),
        (37, 3, SplineKernel(), False, True),
    ],
)
def test_fused_kernel_matches_two_pass(n, slices, kernel, potential, mixed) -> None:
    """The atomic kernel itself, in interpret mode (padding on both sides).

    ``mixed``: self pairs off the diagonal tiles, tracers and an ``ok = 0`` row.
    """
    from galax.nbody._src.pallas_direct import _Base, _call_ab, _Launch, _Vjp, pair_sum

    pytest.importorskip("jax.experimental.pallas.triton")  # atomic_add
    s, t = massive(n)
    rng = np.random.default_rng(3)
    si, ok = t.self_index.astype(jnp.int32), jnp.ones(n, jnp.int32)
    if mixed:
        perm = rng.permutation(n)
        s = Sources(s.q[perm], s.m[perm], s.h[perm])
        si = jnp.asarray(np.where(rng.uniform(size=n) < 0.3, -1, np.argsort(perm)))
        ok = ok.at[5].set(0)
    a = (*t.q.T, t.h, si, ok)
    b = (*s.q.T, s.m, s.h)
    ct = tuple(jnp.asarray(rng.normal(size=n)) for _ in range(1 if potential else 3))
    da, db = tuple(x.dtype for x in a), tuple(x.dtype for x in b)
    f, wrt = _Base(kernel, potential=potential), (0, 1, 2, 3)
    lc = _Launch(16, 8, None, None, interpret=True, split=True, slices=slices)
    vjp = _Vjp(f, wrt, wrt, n_ct=len(ct), dtypes_a=da, dtypes_b=db)
    vjp_a, vjp_b = vjp.sides()
    row = lambda xs: [x[None] for x in xs]
    got = _call_ab(*row((*a, *ct, *b)), fn=vjp, n_a=len(a) + len(ct), lc=lc)
    want_a = pair_sum(vjp_a, row((*a, *ct)), row(b), lc, n_lin_a=len(ct))
    want_b = pair_sum(vjp_b, row(b), row((*a, *ct)), lc, n_lin_b=len(ct))
    _close(got, [*want_a, *want_b], 1e-12)


def test_self_pairs_in_any_tile(interpret) -> None:
    """Self pairs off the diagonal tiles, mixed with tracers and a NaN target."""
    s, _ = massive(53)
    rng = np.random.default_rng(5)
    perm = rng.permutation(53)
    si = jnp.asarray(np.where(rng.uniform(size=53) < 0.3, -1, perm))
    q = s.q[perm].at[7].set(jnp.nan)
    t = Targets(q=q, h=s.h[perm], self_index=si)
    b = backend(interpret, block_targets=8, block_sources=8)
    ok = np.isfinite(np.asarray(q)).all(1)
    tt = Targets(q=q[ok], h=t.h[ok], self_index=si[ok])
    check_brute(b, s, tt)
    acc = b.accelerations(s, t, G=G)
    assert np.isnan(acc[7]).all()
    assert np.isfinite(np.delete(acc, 7, 0)).all()

    def loss(bk, q):
        out = bk.accelerations(Sources(q, s.m, s.h), t, G=G)
        return jnp.sum(jnp.sin(jnp.where(jnp.isfinite(out), out, 0.0)))

    _close(
        jax.grad(ft.partial(loss, b))(s.q), jax.grad(ft.partial(loss, DirectSum()))(s.q)
    )


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("name", ["accelerations", "potential"])
def test_reverse_over_forward_matches_direct_sum(interpret, name, fused) -> None:
    """Transposing the JVP of a transposed pair sum (rev-over-fwd)."""
    s, t = massive(13)
    v = _tangents((s.q,))[0]
    b = backend(interpret, block_targets=8, block_sources=8, fused_grad=fused)
    _, lp = _fns(b, name, t)
    _, ld = _fns(DirectSum(), name, t)

    def rev_fwd(loss):
        jv = lambda q: jax.jvp(lambda x: loss(x, s.m, s.h), (q,), (v,))[1]
        return jax.grad(jv)(s.q), jax.jacrev(jax.jacfwd(loss))(s.q, s.m, s.h)

    _close(rev_fwd(lp), rev_fwd(ld), 1e-9)


def test_shard_map_grad_of_replicated_operand(interpret) -> None:
    """Sources sharded, targets replicated: the targets' cotangent is summed."""
    from jax.sharding import Mesh, PartitionSpec as P

    mesh = Mesh(np.array(jax.devices()), ("d",))
    s, _ = massive(8 * mesh.size)
    tq = jnp.asarray(np.random.default_rng(2).normal(size=(5, 3)))
    th, ti = jnp.full(5, 0.05), jnp.full(5, -1)

    def loss(backend):
        def body(q, m, h, x):
            a = backend.accelerations(Sources(q, m, h), Targets(x, th, ti), G=G)
            return jax.lax.psum(a, "d")

        f = jax.shard_map(
            body, mesh=mesh, in_specs=(P("d"),) * 3 + (P(),), out_specs=P()
        )
        return lambda x, m: jnp.sum(jnp.sin(f(s.q, m, s.h, x)))

    b = backend(interpret, block_targets=8, block_sources=8)
    _close(
        jax.grad(loss(b), (0, 1))(tq, s.m), jax.grad(loss(DirectSum()), (0, 1))(tq, s.m)
    )


@pytest.mark.parametrize("name", ["accelerations", "potential"])
def test_empty_particle_sets(interpret, name) -> None:
    s, t = massive(5)
    none = Sources(jnp.zeros((0, 3)), jnp.zeros(0), jnp.zeros(0))
    t_none = Targets(jnp.zeros((0, 3)), jnp.zeros(0), jnp.zeros(0, int))
    t_bad = Targets(t.q.at[0].set(jnp.nan), t.h, jnp.full(5, -1))
    b = backend(interpret)
    for src, tgt in ((none, t_bad), (s, t_none)):
        np.testing.assert_array_equal(
            getattr(b, name)(src, tgt, G=G), getattr(DirectSum(), name)(src, tgt, G=G)
        )


def test_float32_negative_masses(interpret) -> None:
    """Recentring stays inside the sources when the masses nearly cancel."""
    s, t = massive(40)
    m = s.m * jnp.where(jnp.arange(40) % 2, -1.0, 1.0)
    m = m.at[0].add(-jnp.sum(m) - 1e-6)  # total mass -1e-6
    s = Sources(s.q, m, s.h)
    want = DirectSum().accelerations(s, t, G=G)
    got = backend(interpret, precision="float32").accelerations(s, t, G=G)
    err = jnp.linalg.norm(got - want, axis=1) / jnp.linalg.norm(want, axis=1)
    assert jnp.max(err) < 1e-4


@pytest.mark.filterwarnings("ignore:A JAX array is being set as static")
def test_kernel_with_array_field_is_rejected() -> None:
    for x in (jnp.asarray(2.0), np.asarray(2.0)):

        class Scaled(PlummerKernel):
            scale: object = eqx.field(default_factory=lambda x=x: x)

        with pytest.raises(TypeError, match="hashable kernel"):
            PallasDirectSum(kernel=Scaled())


def test_kernel_with_scalar_field_under_jit(interpret) -> None:
    """The kernel is static, so a float field survives `jax.jit` of the backend."""

    class Scaled(PlummerKernel):
        scale: float = 2.0

        def force_factor(self, r2, h):
            return self.scale * super().force_factor(r2, h)

        def potential(self, r2, h):
            return self.scale * super().potential(r2, h)

    s, t = massive(9)
    acc = jax.jit(lambda b, s, t: b.accelerations(s, t, G=G))
    _close(
        acc(backend(interpret, kernel=Scaled()), s, t),
        acc(DirectSum(kernel=Scaled()), s, t),
    )


def test_disable_jit(interpret) -> None:
    s, t = massive(9)
    with jax.disable_jit():
        got = backend(interpret).accelerations(s, t, G=G)
    _close(got, DirectSum().accelerations(s, t, G=G))


def test_wider_precision_keeps_input_differences(interpret) -> None:
    """A precision wider than the inputs upcasts them without re-rounding.

    Pairs 1e-5 apart, spread around the centre: subtracting the centre in
    float32 would round each coordinate and cost the pairs ~3 digits.
    """
    rng = np.random.default_rng(6)
    base = 0.3 + 0.5 * rng.normal(size=(8, 3))
    q = np.concat([base, base + 1e-5 * rng.normal(size=(8, 3))])
    q = jnp.asarray(q, jnp.float32)
    s = Sources(q, jnp.ones(16, jnp.float32), jnp.full(16, 1e-7, jnp.float32))
    t = Targets(q, s.h, jnp.arange(16))
    got = backend(interpret, precision="float64").accelerations(s, t, G=G)
    up = lambda x: x.astype(jnp.float64)
    want = DirectSum().accelerations(
        Sources(up(q), up(s.m), up(s.h)), Targets(up(q), up(s.h), t.self_index), G=G
    )
    assert got.dtype == jnp.float32
    _close(got, want, 1e-6)


@pytest.mark.parametrize("precision", [None, "float32"])
@pytest.mark.parametrize("dtype", [jnp.int32, jnp.float16, jnp.bfloat16])
def test_integer_and_16bit_inputs(interpret, precision, dtype) -> None:
    """Integer and 16-bit inputs give DirectSum's dtype and values."""
    q = jnp.asarray([[0, 0, 0], [2, 0, 0], [0, 3, 0]], dtype)
    s = Sources(q, jnp.ones(3, dtype), jnp.zeros(3, dtype))
    t = Targets(q, s.h, jnp.arange(3))
    b = backend(interpret, precision=precision)
    for name in ("accelerations", "potential"):
        want = getattr(DirectSum(), name)(s, t, G=G)
        got = getattr(b, name)(s, t, G=G)
        assert got.dtype == want.dtype
        assert not jax.typeof(got).weak_type
        small = jnp.dtype(want.dtype).itemsize == 2
        tol = 1e-2 if small else 1e-12 if precision is None else 1e-6
        _close(got.astype(float), want.astype(float), tol)


NEAR_2_31 = 2_000_000_000 + 3 * np.arange(18).reshape(6, 3)
SPREAD = np.asarray([[0, 0, 0], [1, 0, 0], [40_000_000, 0, 0], [40_000_001, 0, 0]])


@pytest.mark.parametrize(
    ("q", "m_dtype", "precision"),
    [
        (NEAR_2_31, jnp.int32, "float32"),
        (SPREAD, jnp.float32, None),
    ],
    ids=["near-int32", "spread-None"],
)
def test_large_integer_positions(interpret, q, m_dtype, precision) -> None:
    """Integer positions keep their differences.

    The centre is computed without integer overflow, and the positions aren't
    rounded to float32 when only the masses and softenings are float32.
    """
    q = jnp.asarray(q, jnp.int32)
    s = Sources(q, jnp.full(len(q), 2, m_dtype), jnp.ones(len(q), m_dtype))
    t = Targets(q, s.h, jnp.arange(len(q)))
    got = backend(interpret, precision=precision).accelerations(s, t, G=G)
    want = DirectSum().accelerations(s, t, G=G)
    _close(got.astype(float), want.astype(float), 1e-5)


def test_float64_precision_without_x64(interpret) -> None:
    """With x64 off, ``precision="float64"`` runs in float32 without warnings."""
    with jax.enable_x64(False):  # noqa: FBT003
        s, t = massive(4)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = backend(interpret, precision="float64").accelerations(s, t, G=G)
        want = backend(interpret).accelerations(s, t, G=G)
    assert got.dtype == jnp.float32
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize(
    ("k", "q", "h"),
    [
        (NewtonianKernel(), jnp.float32, jnp.float64),
        (NewtonianKernel(), jnp.int32, jnp.float16),
        (PlummerKernel(), jnp.float32, jnp.float64),
    ],
    ids=["newtonian-f64h", "newtonian-f16h", "plummer-f64h"],
)
def test_output_dtype_follows_kernel(interpret, k, q, h) -> None:
    """The result has DirectSum's dtype, which follows the kernel's use of ``h``."""
    pos = jnp.asarray([[0, 0, 0], [2, 0, 0], [0, 3, 0]], q)
    s = Sources(pos, jnp.ones(3, q), jnp.full(3, 0.1, h))
    t = Targets(pos, s.h, jnp.arange(3))
    for name in ("accelerations", "potential"):
        want = getattr(DirectSum(kernel=k), name)(s, t, G=G)
        got = getattr(backend(interpret, kernel=k), name)(s, t, G=G)
        assert got.dtype == want.dtype
        _close(got, want, 1e-6)


def test_scalar_G_required(interpret) -> None:
    s, t = massive(4)
    with pytest.raises(ValueError, match="scalar G"):
        backend(interpret).potential(s, t, G=jnp.ones(3))


def test_precision_validated() -> None:
    with pytest.raises(ValueError, match="precision"):
        PallasDirectSum(precision="bfloat16")


def test_float32_recentring_ignores_parked_rows(interpret) -> None:
    """Massless sources parked far away (as NBodyField does) don't move the centre."""
    s, t = massive(12)
    far = jnp.zeros((4, 3)).at[:, 0].set(1e10 * (1.0 + jnp.arange(4)))
    s = Sources(
        jnp.concat([s.q, far]),
        jnp.concat([s.m, jnp.zeros(4)]),
        jnp.concat([s.h, s.h[:4]]),
    )
    b = backend(interpret, precision="float32")
    _close(b.accelerations(s, t, G=G), DirectSum().accelerations(s, t, G=G), 1e-4)


@pytest.mark.parametrize(
    ("field", "value"),
    [("q", jnp.inf), ("q", jnp.nan), ("m", jnp.inf), ("q0", jnp.nan)],
    ids=["inf-position", "nan-position", "inf-mass", "nan-position-massless"],
)
def test_float32_recentring_non_finite_source(interpret, field, value) -> None:
    """A non-finite source doesn't move the centre: potentials match DirectSum."""
    s, t = massive(12)
    if field == "q0":  # no mass: the median centre
        s = Sources(s.q.at[3, 0].set(value), 0 * s.m, s.h)
    elif field == "q":
        s = Sources(s.q.at[3, 0].set(value), s.m, s.h)
    else:
        s = Sources(s.q, s.m.at[3].set(value), s.h)
    b = backend(interpret, precision="float32")
    _close(b.potential(s, t, G=G), DirectSum().potential(s, t, G=G), 1e-5)


def test_array_G_keeps_precision(interpret) -> None:
    """``G`` multiplies before the cast, so float64 precision survives it."""
    s, t = massive(16)
    to32 = lambda x: x.astype(jnp.float32)
    s32 = Sources(to32(s.q), to32(s.m), to32(s.h))
    t32 = Targets(s32.q, s32.h, t.self_index)
    up = Sources(*(x.astype(jnp.float64) for x in (s32.q, s32.m, s32.h)))
    g = jnp.float64(1.7)  # strong, unlike jnp.asarray(1.7)
    got = backend(interpret, precision="float64").accelerations(s32, t32, G=g)
    want = DirectSum().accelerations(up, Targets(up.q, up.h, t.self_index), G=g)
    assert got.dtype == jnp.float64
    _close(got, want, 1e-12)


@pytest.mark.parametrize("precision", [None, "float32"])
@pytest.mark.parametrize("q_dtype", [jnp.float32, jnp.int32])
def test_strict_dtype_promotion(interpret, precision, q_dtype) -> None:
    """Mixed float widths and integer positions work under strict promotion."""
    s, t = massive(4)
    s = Sources((10 * s.q).astype(q_dtype), s.m, s.h)
    b = backend(interpret, precision=precision)
    with jax.numpy_dtype_promotion("strict"):
        got = b.accelerations(s, t, G=G)
    want = DirectSum().accelerations(s, t, G=G)
    _close(got, want, 1e-5)


def test_mismatched_lengths_raise(interpret) -> None:
    s, t = massive(4)
    b = backend(interpret)
    for bad_s, bad_t in (
        (Sources(s.q, s.m[:3], s.h), t),
        (Sources(s.q, s.m, s.h[:, None]), t),
        (s, Targets(t.q, t.h[:2], t.self_index)),
        (s, Targets(t.q, t.h, t.self_index[:2])),
    ):
        with pytest.raises(ValueError, match="one row per particle"):
            b.accelerations(bad_s, bad_t, G=G)


def test_float32_massless_sources(interpret) -> None:
    """With no mass to weight by, recentring still lands among the sources."""
    s, t = massive(40)
    off = jnp.asarray([1e4, -2e4, 3e4])
    s, t = Sources(s.q + off, 0 * s.m, s.h), Targets(t.q + off, t.h, t.self_index)
    b = backend(interpret, precision="float32")
    for name in ("accelerations", "potential"):
        grad = lambda bk, name=name: jax.grad(
            lambda m: jnp.sum(getattr(bk, name)(Sources(s.q, m, s.h), t, G=G))
        )(s.m)
        _close(grad(b), grad(DirectSum()), 1e-4)


def test_fallback_chunk_size_validated() -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        PallasDirectSum(fallback_chunk_size=0)


@pytest.mark.parametrize("has_triton", [True, False], ids=["triton", "mosaic"])
def test_gpu_kernel_follows_triton_module(monkeypatch, has_triton) -> None:
    """The GPU kernel is Triton's iff `jax.experimental.pallas.triton` exists."""
    import importlib.machinery

    from jax import export

    import galax.nbody._src.pallas_direct as pd

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda n, *a: (importlib.machinery.ModuleSpec(n, None) if has_triton else None)
        if n == pd._TRITON
        else find_spec(n, *a),
    )

    class ChosenError(Exception):
        pass

    def chosen(name):
        def call(*_, **__):
            raise ChosenError(name)

        return call

    monkeypatch.setattr(pd, "_call", chosen("triton"))
    monkeypatch.setattr(pd, "_call_mgpu", chosen("mosaic"))
    monkeypatch.setattr(pd, "_gpu_params", lambda _: None)  # needs the module
    pd._use_triton.cache_clear()
    run = _compiled()
    s, t = massive(9)
    try:
        with pytest.raises(ChosenError, match="triton" if has_triton else "mosaic"):
            export.export(
                jax.jit(lambda q: run(Sources(q, s.m, s.h), t, G=G, potential=False)),
                platforms=["cuda"],
            )(s.q)
    finally:
        pd._use_triton.cache_clear()


_MOSAIC_ONLY = pytest.mark.skipif(
    not MOSAIC, reason="Mosaic GPU kernels need jax without pallas.triton"
)


@_MOSAIC_ONLY
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("fn_kind", ["acc", "pot", "jvp", "vjp-a", "vjp-b"])
def test_mosaic_kernel_matches_pallas_call(dtype, fn_kind) -> None:
    """The Mosaic GPU kernel, in its interpreter, against `pallas_call`'s.

    Padding on both sides, a batch of 3 with shared sources, 3 source slices,
    Kahan sums, self pairs off the diagonal tiles and an ``ok = 0`` target.
    """
    import galax.nbody._src.pallas_direct as pd

    na, nb, L = 70, 100, 3  # two padded target blocks either way round; L != 2
    rng = np.random.default_rng(7)
    s, _ = massive(nb)
    q = jnp.asarray(rng.normal(size=(L, na, 3)), dtype)
    si = np.where(rng.uniform(size=(L, na)) < 0.5, -1, rng.integers(0, nb, (L, na)))
    si[0] = np.arange(na)  # self-gravity-like: a strict subrange of exact tiles
    si = jnp.asarray(si, jnp.int32)
    ok = jnp.ones((L, na), jnp.int32).at[1, 5].set(0)
    a = (*jnp.moveaxis(q, -1, 0), jnp.full((L, na), 0.05, dtype), si, ok)
    b = tuple(x.astype(dtype)[None] for x in (*s.q.T, s.m, s.h))  # shared: L = 1
    f = pd._Base(SplineKernel(), potential=fn_kind == "pot")
    if fn_kind == "jvp":
        f = pd._Jvp(f, len(a), len(b), (0, 1, 2), (3,))
        a = (*a, *(x * 0.3 for x in a[:3]))
        b = (*b, b[3] * 0.7)
    elif fn_kind.startswith("vjp"):
        da, db = tuple(x.dtype for x in a), tuple(x.dtype for x in b)
        vjp = pd._Vjp(f, (0, 1, 2), (0, 1, 2, 3), 3, da, db)
        ct = tuple(jnp.asarray(rng.normal(size=(L, na)), dtype) for _ in range(3))
        vjp_a, vjp_b = vjp.sides()
        f, a, b = (vjp_a, (*a, *ct), b) if fn_kind == "vjp-a" else (vjp_b, b, (*a, *ct))
    lc = pd._Launch(
        64,
        32,
        None,
        None,
        interpret=True,
        compensated=fn_kind != "jvp",
        split=True,
        slices=3,
    )
    got = pd._call_mgpu(*a, *b, fn=f, n_a=len(a), lc=lc)
    want = pd._call(*a, *b, fn=f, n_a=len(a), lc=lc._replace(block_a=16, block_b=8))
    tol = 1e-5 if dtype == jnp.float32 else 1e-12
    _close(got, want, tol)


@_MOSAIC_ONLY
@pytest.mark.parametrize("arch", [(8, 0), (9, 0)], ids=["sm80", "sm90"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("kernel", ALL, ids=kernel_ids)
@pytest.mark.parametrize(
    ("name", "transform"),
    [
        ("accelerations", lambda f: f),
        ("accelerations", lambda f: jax.grad(f, (0, 1, 2))),
        ("accelerations", lambda f: lambda *a: jax.jvp(f, a, a)[1]),
        ("potential", lambda f: jax.grad(f, (0, 1, 2))),
        ("potential", lambda f: jax.hessian(f)),
    ],
    ids=["acc", "acc-grad", "acc-jvp", "pot-grad", "pot-hessian"],
)
def test_mosaic_lowers_for_cuda(
    monkeypatch, arch, precision, kernel, name, transform
) -> None:
    """Pallas -> Mosaic GPU lowering on the host; PTX and hardware not run."""
    from jax import export
    from jax.experimental.mosaic.gpu import utils as mgpu_utils

    monkeypatch.setattr(mgpu_utils, "_infer_arch", lambda: arch)  # no GPU here
    run = _compiled(kernel=kernel, precision=precision, compensated=True)
    s, t = massive(70)  # two target blocks, a padded one included

    def loss(q, m, h):
        out = run(
            Sources(q, m, h),
            Targets(q, h, t.self_index),
            G=G,
            potential=name == "potential",
        )
        return jnp.sum(jnp.sin(out))

    exp = export.export(jax.jit(transform(loss)), platforms=["cuda"])
    assert "mosaic_gpu" in exp(s.q, s.m, s.h).mlir_module()


@_MOSAIC_ONLY
@pytest.mark.parametrize("blocks", [(16, 32), (64, 16)])
def test_mosaic_block_rules(blocks) -> None:
    """Mosaic GPU tiles are 64k targets by 32k sources."""
    from jax import export

    run = _compiled(block_targets=blocks[0], block_sources=blocks[1])
    s, t = massive(9)
    with pytest.raises(ValueError, match="multiple of 64.*multiple of 32"):
        export.export(
            jax.jit(lambda q: run(Sources(q, s.m, s.h), t, G=G, potential=False)),
            platforms=["cuda"],
        )(s.q)


@_MOSAIC_ONLY
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
@pytest.mark.parametrize("potential", [False, True], ids=["acc", "pot"])
def test_mosaic_lowers_16bit_inputs(monkeypatch, dtype, potential) -> None:
    """Mosaic GPU loads 4-byte words, so 16-bit inputs sum in float32."""
    from jax import export
    from jax.experimental.mosaic.gpu import utils as mgpu_utils

    monkeypatch.setattr(mgpu_utils, "_infer_arch", lambda: (9, 0))  # no GPU here
    run = _compiled()
    s, t = massive(9)
    s = Sources(*(x.astype(dtype) for x in (s.q, s.m, s.h)))
    t = Targets(s.q, s.h, t.self_index)
    f = jax.jit(lambda s, t: run(s, t, G=G, potential=potential))
    assert "mosaic_gpu" in export.export(f, platforms=["cuda"])(s, t).mlir_module()


@_MOSAIC_ONLY
@pytest.mark.parametrize(("batch", "n_t"), [(None, 64 * 70_000), (70_000, 9)])
def test_mosaic_launch_grid_fits_cuda(monkeypatch, batch, n_t) -> None:
    """CUDA caps grid y and z at 65535: many targets or systems must still launch."""
    from jax import export
    from jax.experimental.mosaic.gpu import core, utils as mgpu_utils

    monkeypatch.setattr(mgpu_utils, "_infer_arch", lambda: (9, 0))  # no GPU here
    grids = []
    launch = core._launch
    monkeypatch.setattr(
        core,
        "_launch",
        lambda tok, grid, *a, **k: grids.append(grid) or launch(tok, grid, *a, **k),
    )
    run = _compiled(source_slices=1)
    f32 = lambda *shape: jax.ShapeDtypeStruct(shape, jnp.float32)  # never allocated
    i32 = lambda *shape: jax.ShapeDtypeStruct(shape, jnp.int32)
    n_s = 9

    def pot(qs, qt, it):
        s = Sources(qs, jnp.ones(n_s, jnp.float32), jnp.ones(n_s, jnp.float32))
        return run(s, Targets(qt, jnp.ones(n_t, jnp.float32), it), G=G, potential=True)

    f = pot if batch is None else jax.vmap(pot, in_axes=(0, 0, None))
    lead = () if batch is None else (batch,)
    export.export(jax.jit(f), platforms=["cuda"])(
        f32(*lead, n_s, 3), f32(*lead, n_t, 3), i32(n_t)
    )
    assert grids, "no Mosaic GPU launch"
    assert all(max(g[1:]) <= 65_535 for g in grids), grids
