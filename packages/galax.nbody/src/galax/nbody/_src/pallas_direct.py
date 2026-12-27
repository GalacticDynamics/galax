"""Direct-sum force backend as a tiled Pallas kernel.

Everything is a pair sum ``out[i] = sum_j fn(A[i], B[j])`` over column
operands ``A`` and row operands ``B``, run by one primitive, `pair_sum_p`.
Each program owns ``block_targets`` rows of ``A`` and loops over ``B`` in tiles
of ``block_sources``, so the pair matrix is never stored.

Autodiff stays inside the primitive, so all modes compose to any order:

- JVP: the tangent is the pair sum of ``jvp(fn)``, linear in the tangents.
- Transpose: the pair sum of ``vjp(fn)``. Cotangents of ``A`` sum over ``B``;
  those of ``B`` sum over ``A``, with the two sides swapped.
- vmap: a leading batch axis on every operand becomes a grid axis.

When a transpose needs cotangents on both sides, `pair_sum_ab_p` can compute
them in one kernel: ``A``'s summed in registers, ``B``'s added atomically
(Triton GPU only; ``_Launch.fused``). Elsewhere it lowers to the two pair sums.

Small grids on GPU also split the source loop over a third grid axis
(``_Launch.slices``); the slices' partial sums are added in plain JAX.

Padding, NaN targets and ``G`` are handled in plain JAX outside.

GPU kernels are Triton's where jax has `jax.experimental.pallas.triton`
(before 0.12.2), and Mosaic GPU's `plgpu.kernel` otherwise. The Triton kernels
are tested on NVIDIA GPUs (Ampere, Ada). The Mosaic GPU kernels and TPU lower
on the host but are untested on hardware.
"""

__all__ = ["PallasDirectSum"]

import contextlib
import dataclasses
import functools as ft
import importlib
import importlib.util

from collections.abc import Callable, Sequence
from jaxtyping import Array
from types import ModuleType
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

from .backend import AbstractForceBackend
from .direct import (
    DirectSum,
    _as_chunk_size,
    direct_sum_accelerations,
    direct_sum_potential,
)
from .kernels import AbstractSofteningKernel, PlummerKernel
from .particles import Sources, Targets

_Arrs = tuple[Array, ...]

# jax 0.12.2 removed this module, and with it every compiled GPU lowering of
# `pallas_call`; GPU kernels there are Mosaic GPU's `plgpu.kernel`. Both
# modules load by name, so type checking passes whichever this jax has.
_TRITON = "jax.experimental.pallas.triton"


@ft.cache
def _use_triton() -> bool:
    """Whether GPU kernels are Triton's (else Mosaic GPU's)."""
    return importlib.util.find_spec(_TRITON) is not None


def _pltr() -> ModuleType:
    return importlib.import_module(_TRITON)


def _plgpu() -> ModuleType:
    return importlib.import_module("jax.experimental.pallas.mosaic_gpu")


@ft.cache
def _mgpu_add_any() -> None:
    """Lower ``add_any``, `jax.vjp`'s cotangent sum, like ``add`` on Mosaic GPU.

    Mosaic GPU has no rule for it (jax 0.12.2); Triton and TPU lower it as an
    add. A rule jax adds later is kept.
    """
    from jax._src import ad_util  # private: no public hook for either

    lowering = importlib.import_module("jax._src.pallas.mosaic_gpu.lowering")
    for rules in lowering.mosaic_lowering_rules.values():
        if jax.lax.add_p in rules:
            rules.setdefault(ad_util.add_any_p, rules[jax.lax.add_p])


# JAX >= 0.11 moved `vma` into `manual_axis_type.varying` and dropped
# `lax.pvary` (now `lax.pcast(..., to="varying")`). Support both.
_ManualAxisType: Any = getattr(jax.sharding, "ManualAxisType", None)


def _vma_kw(vma: frozenset[str]) -> dict[str, Any]:
    if _ManualAxisType is None:
        return {"vma": vma}
    return {"manual_axis_type": _ManualAxisType(varying=vma)} if vma else {}


def _sds(shape: tuple[int, ...], dtype: Any, vma: frozenset[str] = frozenset()) -> Any:
    sds: Any = jax.ShapeDtypeStruct
    return sds(shape, dtype, **_vma_kw(vma))


def _pvary(x: Array, vma: frozenset[str]) -> Array:
    lax: Any = jax.lax
    axes = tuple(sorted(vma))
    if hasattr(lax, "pvary"):
        return lax.pvary(x, axes)  # type: ignore[no-any-return]
    return lax.pcast(x, axes, to="varying")  # type: ignore[no-any-return]


def _no_check_vma() -> Any:
    from jax._src import config  # private: no public switch

    state = getattr(config, "_check_vma", None)
    return contextlib.nullcontext() if state is None else state(False)  # noqa: FBT003


def _vma_of(x: Any) -> frozenset[str]:
    mat = getattr(x, "manual_axis_type", None)
    return frozenset(getattr(x, "vma", frozenset()) if mat is None else mat.varying)


def _vma(avals: Sequence[Any]) -> frozenset[str]:
    """Mesh axes an output varies over under `shard_map`: any operand's."""
    return frozenset().union(*(_vma_of(x) for x in avals))


def _undef(x: Any) -> bool:
    return bool(ad.is_undefined_primal(x))  # type: ignore[no-untyped-call]


def _aval(x: Any) -> Any:
    return x.aval if _undef(x) else jax.typeof(x)


class _Launch(NamedTuple):
    """Launch parameters of `pair_sum_p` (hashable)."""

    block_a: int
    block_b: int
    num_warps: int | None
    num_stages: int | None
    interpret: bool
    compensated: bool = False
    fused: bool = False
    split: bool = False  # set at lowering: skip masking off the self tiles
    slices: int | None = None  # source slices S; None: chosen at lowering


# ---------------------------------------------------------------------------
# Pair functions. Called on targets ``a`` and sources ``b`` with global indices
# ``ia`` and ``jb`` that broadcast to a (BA, BB) tile (Triton: (BA, 1) columns
# and (1, BB) rows; Mosaic GPU: full tiles); return a tuple of terms. They must
# be elementwise in the pair, so swapping sides transposes them.
# ``exact_tiles(a, bb, n)`` (``a`` as (BA, 1), or (BA,) on Mosaic GPU) gives the
# range of ``b`` tiles that may hold a skipped pair for this block of ``a``
# (None: all); elsewhere the kernel calls them with ``exact=False``, which
# skips the masking.
# Frozen dataclasses: hashable by value, so jit caches hit.


@dataclasses.dataclass(frozen=True)
class _Base:
    """Softened gravity. ``a = (x, y, z, h, self_index, ok)``, ``b = (x, y, z, m, h)``.

    Pairs with ``self_index == j`` or ``ok == 0`` are skipped with a double
    ``where``, so every derivative of a skipped pair is finite and zero.
    """

    kernel: AbstractSofteningKernel
    potential: bool

    def __call__(
        self, a: _Arrs, b: _Arrs, ia: Array, jb: Array, *, exact: bool = True
    ) -> _Arrs:
        del ia
        xt, yt, zt, ht, it, okt = a
        xs, ys, zs, ms, hs = b
        dx, dy, dz = xs - xt, ys - yt, zs - zt
        r2 = dx * dx + dy * dy + dz * dz
        skip = (it == jb) | (okt == 0)
        keep: Callable[[Array], Array] = lambda x: (
            jnp.where(skip, jnp.zeros_like(x), x) if exact else x
        )
        r2s = jnp.where(skip, jnp.ones_like(r2), r2) if exact else r2
        hp = self.kernel.combine(ht, hs)
        if self.potential:
            return (keep(self.kernel.potential(r2s, hp)) * ms,)
        w = keep(self.kernel.force_factor(r2s, hp)) * ms
        return (w * dx, w * dy, w * dz)

    def exact_tiles(self, a: _Arrs, bb: int, n: int) -> tuple[Array, Array] | None:
        """``[lo, hi)``: tiles with this block's self pairs; all if any ``ok == 0``."""
        it, okt = a[4], a[5]
        has = it >= 0
        lo = jnp.min(jnp.where(has, it, jnp.full_like(it, n * bb))) // bb
        hi = jnp.max(jnp.where(has, it, jnp.full_like(it, -bb))) // bb + 1
        bad = jnp.max((okt == 0).astype(jnp.int32)) > 0  # no reduce_or in Triton
        lo = jnp.where(bad, jnp.zeros_like(lo), jnp.clip(lo, 0, n))
        hi = jnp.where(bad, jnp.full_like(hi, n), jnp.clip(hi, lo, n))
        return lo, hi


def _fill(
    kept: Sequence[Array],
    zero: tuple[int, ...],
    dtypes: tuple[Any, ...],
    shape: tuple[int, ...],
) -> list[Array]:
    """Reinsert the operands at ``zero`` as zeros of ``shape``."""
    it = iter(kept)
    return [
        jnp.zeros(shape, dt) if k in zero else next(it) for k, dt in enumerate(dtypes)
    ]


@dataclasses.dataclass(frozen=True)
class _Jvp:
    """Tangent of ``f``. Operands: ``f``'s, then tangents of ``nz_a`` / ``nz_b``."""

    f: Any
    n_a: int
    n_b: int
    nz_a: tuple[int, ...]
    nz_b: tuple[int, ...]

    def exact_tiles(self, a: _Arrs, bb: int, n: int) -> tuple[Array, Array] | None:
        return self.f.exact_tiles(a[: self.n_a], bb, n)  # type: ignore[no-any-return]

    def __call__(
        self, a: _Arrs, b: _Arrs, ia: Array, jb: Array, *, exact: bool = True
    ) -> _Arrs:
        fa, ta = list(a[: self.n_a]), a[self.n_a :]
        fb, tb = list(b[: self.n_b]), b[self.n_b :]

        def g(pa: _Arrs, pb: _Arrs) -> _Arrs:
            xa, xb = list(fa), list(fb)
            for k, v in zip(self.nz_a, pa, strict=True):
                xa[k] = v
            for k, v in zip(self.nz_b, pb, strict=True):
                xb[k] = v
            return tuple(self.f(tuple(xa), tuple(xb), ia, jb, exact=exact))

        # A primal and its tangent can differ in shape, e.g. a (BA, BB) operand
        # of a transposed pair sum with a (BA, 1) tangent: broadcast both.
        pt = [
            jnp.broadcast_arrays(p, t)
            for p, t in zip(
                [fa[k] for k in self.nz_a] + [fb[k] for k in self.nz_b],
                [*ta, *tb],
                strict=True,
            )
        ]
        n = len(self.nz_a)
        prim = (tuple(p for p, _ in pt[:n]), tuple(p for p, _ in pt[n:]))
        tan = (tuple(t for _, t in pt[:n]), tuple(t for _, t in pt[n:]))
        _, out = jax.jvp(g, prim, tan)
        return tuple(out)


@dataclasses.dataclass(frozen=True)
class _Vjp:
    """Per-pair cotangents of ``f``'s operands ``wrt_a`` and ``wrt_b``, one VJP.

    Operands are ``(f_a kept + ct, f_b kept)``, summed over ``f``'s ``b``; with
    ``swap`` they are ``(f_b kept, f_a kept + ct)``, so the sum runs over
    ``f``'s ``a``. Returns the ``wrt_a`` cotangents, then the ``wrt_b`` ones,
    all per pair. Operands in ``zero_a`` / ``zero_b`` are left out and set to
    zero (``f`` must be linear in them).
    """

    f: Any
    wrt_a: tuple[int, ...]
    wrt_b: tuple[int, ...]
    n_ct: int
    dtypes_a: tuple[Any, ...]
    dtypes_b: tuple[Any, ...]
    zero_a: tuple[int, ...] = ()
    zero_b: tuple[int, ...] = ()
    swap: bool = False

    def exact_tiles(self, a: _Arrs, bb: int, n: int) -> tuple[Array, Array] | None:
        if self.swap:  # f's a operands are rows here
            return None
        fa = _fill(a[: -self.n_ct], self.zero_a, self.dtypes_a, (1, 1))
        return self.f.exact_tiles(tuple(fa), bb, n)  # type: ignore[no-any-return]

    def __call__(
        self, a: _Arrs, b: _Arrs, ia: Array, jb: Array, *, exact: bool = True
    ) -> _Arrs:
        shape = jnp.broadcast_shapes(ia.shape, jb.shape)
        if self.swap:
            a, b, ia, jb = b, a, jb, ia
        ka, ct = a[: -self.n_ct], a[-self.n_ct :]
        fa = _fill(ka, self.zero_a, self.dtypes_a, shape)
        fb = _fill(b, self.zero_b, self.dtypes_b, shape)

        def g(xa: _Arrs, xb: _Arrs) -> _Arrs:
            for k, v in zip(self.wrt_a, xa, strict=True):
                fa[k] = v
            for k, v in zip(self.wrt_b, xb, strict=True):
                fb[k] = v
            out = self.f(tuple(fa), tuple(fb), ia, jb, exact=exact)
            return tuple(jnp.broadcast_to(o, shape) for o in out)

        xa = tuple(jnp.broadcast_to(fa[k], shape) for k in self.wrt_a)
        xb = tuple(jnp.broadcast_to(fb[k], shape) for k in self.wrt_b)
        out, vjp = jax.vjp(g, xa, xb)
        ga, gb = vjp(
            tuple(
                jnp.broadcast_to(c, shape).astype(o.dtype)
                for c, o in zip(ct, out, strict=True)
            )
        )
        return (*ga, *gb)

    def sides(self) -> "tuple[_Vjp, _Vjp]":
        """Return the one-sided VJPs: ``wrt_a`` only, then ``wrt_b`` only (swapped)."""
        return (
            dataclasses.replace(self, wrt_b=()),
            dataclasses.replace(self, wrt_a=(), swap=True),
        )


def _zero(x: Any) -> Any:
    """Symbolic zero tangent for primal ``x``."""
    return ad.Zero(jax.typeof(x).to_tangent_aval())


def _out_dtypes(fn: Any, da: tuple[Any, ...], db: tuple[Any, ...]) -> tuple[Any, ...]:
    """Output dtypes of ``fn`` on operands of dtypes ``da``, ``db``."""
    return _out_dtypes_x64(fn, da, db, x64=jax.config.jax_enable_x64)


@ft.lru_cache(maxsize=512)
def _out_dtypes_x64(
    fn: Any, da: tuple[Any, ...], db: tuple[Any, ...], *, x64: bool
) -> tuple[Any, ...]:
    del x64  # only a cache key
    sds = lambda dt: _sds((1, 1), dt)
    out = jax.eval_shape(
        lambda a, b: fn(
            a, b, jnp.zeros((1, 1), jnp.int32), jnp.zeros((1, 1), jnp.int32)
        ),
        tuple(map(sds, da)),
        tuple(map(sds, db)),
    )
    return tuple(np.dtype(o.dtype) for o in out)


# ---------------------------------------------------------------------------
# Kernel


def _sweep(
    fn: Any,
    a: _Arrs,
    nb: int,
    lc: _Launch,
    step: Callable[..., Any],
    carry: Any,
    program_id: Callable[[int], Array] = pl.program_id,
) -> Any:
    """Run ``step(j0, carry, masked=..., exact=...)`` over this program's tiles.

    Source slice ``s = program_id(2)`` of ``S`` takes a contiguous run of the
    full tiles; the last slice also takes the padded last tile.
    """
    bb, n_s = lc.block_b, lc.slices or 1
    n_full, rem = divmod(nb, bb)
    s = program_id(2) if n_s > 1 else None
    k0, k1 = (
        (_i32(0), _i32(n_full))
        if s is None
        else (s * n_full // n_s, (s + 1) * n_full // n_s)
    )

    def full(*, exact: bool) -> Callable[[Array, Any], Any]:
        return lambda k, c: step(k * bb, c, masked=False, exact=exact)

    # Exact only where needed, in three plain loops rather than a branch per
    # tile: a `cond` in the loop body slows the Triton kernel down more than
    # the masking costs. Off on TPU: Mosaic fails to lower the data-dependent
    # loop bounds.
    rng = fn.exact_tiles(a, bb, n_full) if lc.split else None
    if rng is None:
        carry = jax.lax.fori_loop(k0, k1, full(exact=True), carry)
    else:
        lo, hi = (jnp.clip(x.astype(jnp.int32), k0, k1) for x in rng)
        carry = jax.lax.fori_loop(k0, lo, full(exact=False), carry)
        carry = jax.lax.fori_loop(lo, hi, full(exact=True), carry)
        carry = jax.lax.fori_loop(hi, k1, full(exact=False), carry)
    if not rem:
        return carry

    def last(c: Any) -> Any:  # static start
        return step(n_full * bb, c, masked=True, exact=True)

    if s is None:
        return last(carry)
    return jax.lax.cond(s == n_s - 1, last, lambda c: c, carry)


def _i32(x: int | Array) -> Array:
    """Loop bounds as int32; Mosaic (TPU) can't lower int64 under x64."""
    return jnp.asarray(x, dtype=jnp.int32)


def _kernel(*refs: Any, fn: Any, n_a: int, n_b: int, nb: int, lc: _Launch) -> None:
    a_refs, b_refs, out_refs = refs[:n_a], refs[n_a : n_a + n_b], refs[n_a + n_b :]
    ba, bb = lc.block_a, lc.block_b
    a = tuple(r[...] for r in a_refs)
    ia = pl.program_id(1) * ba + jax.lax.broadcasted_iota(jnp.int32, (ba, 1), 0)

    def load_b(j0: Array | int) -> tuple[_Arrs, Array]:
        b = tuple(r[:, pl.ds(j0, bb)] for r in b_refs)
        return b, j0 + jax.lax.broadcasted_iota(jnp.int32, (1, bb), 1)

    def store(k: int, x: Array) -> None:
        out_refs[k][...] = jnp.sum(x, axis=1, keepdims=True)

    shape = (ba, bb)
    zeros = ft.partial(jnp.zeros, shape)
    dts = tuple(o.dtype for o in out_refs)
    _pair_body(fn, a, a, ia, load_b, zeros, store, dts, nb, lc)


def _pair_body(
    fn: Any,
    a_cols: _Arrs,
    a: _Arrs,
    ia: Array,
    load_b: Callable[[Array | int], tuple[_Arrs, Array]],
    zeros: Callable[[Any], Array],
    store: Callable[[int, Array], None],
    dtypes: tuple[Any, ...],
    nb: int,
    lc: _Launch,
    program_id: Callable[[int], Array] = pl.program_id,
) -> None:
    """Sum ``fn`` over this program's source tiles and ``store`` each sum.

    ``a_cols``: the targets as vectors along the tile's rows, for
    ``fn.exact_tiles``; ``a``:
    as ``fn`` takes them. ``load_b(j0)``: the source tile at ``j0`` and its
    indices. ``zeros(dtype)``: one (BA, BB) accumulator.
    """

    def tile(
        j0: Array | int, carry: tuple[_Arrs, _Arrs], *, masked: bool, exact: bool
    ) -> tuple[_Arrs, _Arrs]:
        b, jb = load_b(j0)
        out = fn(a, b, ia, jb, exact=exact)
        shape = (lc.block_a, lc.block_b)
        terms = tuple(
            jnp.broadcast_to(x, shape).astype(dt)
            for x, dt in zip(out, dtypes, strict=True)
        )
        if masked:  # padded rows of B
            terms = tuple(jnp.where(jb < nb, x, jnp.zeros_like(x)) for x in terms)
        acc, comp = carry
        if not lc.compensated:
            return tuple(x + p for x, p in zip(acc, terms, strict=True)), comp
        ys = tuple(p - c for p, c in zip(terms, comp, strict=True))  # Kahan
        new = tuple(x + y for x, y in zip(acc, ys, strict=True))
        comp = tuple((n - x) - y for n, x, y in zip(new, acc, ys, strict=True))
        return new, comp

    # Accumulate per pair; reduce across lanes once at the end.
    zero = tuple(zeros(dt) for dt in dtypes)
    init = (zero, zero if lc.compensated else ())
    acc, comp = _sweep(fn, a_cols, nb, lc, tile, init, program_id)
    if lc.compensated:
        acc = tuple(x - c for x, c in zip(acc, comp, strict=True))
    for k, x in enumerate(acc):
        store(k, x)


def _pad_to(n: int, b: int) -> int:
    return pl.cdiv(n, b) * b


def _call(
    *ops: Array, fn: Any, n_a: int, lc: _Launch, compiler_params: Any = None
) -> list[Array]:
    """Run ``fn``'s pair sum. Operands are (L, N) with L = 1 or the batch size."""
    a, b = ops[:n_a], ops[n_a:]
    lead = max(x.shape[0] for x in ops)
    vma = _vma([jax.typeof(x) for x in ops])
    na, nb = a[0].shape[1], b[0].shape[1]
    na_p, nb_p = _pad_to(na, lc.block_a), _pad_to(nb, lc.block_b)
    a = tuple(jnp.pad(x, ((0, 0), (0, na_p - na)))[:, :, None] for x in a)
    b = tuple(jnp.pad(x, ((0, 0), (0, nb_p - nb)))[:, None, :] for x in b)

    col, row = _specs(lc, nb_p)
    n_s = lc.slices or 1
    dts = _out_dtypes(fn, tuple(x.dtype for x in a), tuple(x.dtype for x in b))
    out = pl.pallas_call(
        ft.partial(_kernel, fn=fn, n_a=n_a, n_b=len(b), nb=nb, lc=lc),
        grid=(lead, na_p // lc.block_a, n_s),
        in_specs=[col(x) for x in a] + [row(x) for x in b],
        out_specs=[_part_spec(lc)] * len(dts),
        out_shape=[_sds((n_s, lead, na_p, 1), dt, vma) for dt in dts],
        compiler_params=compiler_params,
        interpret=lc.interpret,
        name="nbody_pair_sum",
    )(*a, *b)
    return [x.sum(0)[:, :na, 0] for x in out]  # add the source slices


def _specs(lc: _Launch, nb_p: int) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """BlockSpecs of column (``A``) and row (``B``) operands on the grid (g, i, s)."""

    def col(x: Array) -> Any:
        one = x.shape[0] == 1
        return pl.BlockSpec(
            (None, lc.block_a, 1), lambda g, i, _: (0 if one else g, i, 0)
        )

    def row(x: Array) -> Any:
        one = x.shape[0] == 1
        return pl.BlockSpec((None, 1, nb_p), lambda g, *_: (0 if one else g, 0, 0))

    return col, row


def _part_spec(lc: _Launch) -> Any:
    """Per-target partial sums, one per source slice: (S, L, Na, 1)."""
    return pl.BlockSpec((None, None, lc.block_a, 1), lambda g, i, s: (s, g, i, 0))


# Mosaic GPU's grid axes: source slice, then batch x target block. The last
# is CUDA's x, the only one not capped at 65535.
_GRID = ("s", "gi")


def _kernel_mgpu(*refs: Any, fn: Any, n_a: int, n_b: int, nb: int, lc: _Launch) -> None:
    """`_kernel` on Mosaic GPU: (L, N) operands in global memory, a warpgroup each.

    Tiles are in the WGMMA register layout; targets load as its column
    vectors, sources as its row vectors, and both broadcast to the tile.
    """
    plgpu = _plgpu()
    wg = plgpu.Layout.WGMMA
    a_refs, b_refs, out_refs = refs[:n_a], refs[n_a : n_a + n_b], refs[n_a + n_b :]
    ba, bb = lc.block_a, lc.block_b
    s, gi = (jax.lax.axis_index(n) for n in _GRID)
    n_i = a_refs[0].shape[1] // ba  # target blocks per batch member
    g, i = gi // n_i, gi % n_i
    shape = (ba, bb)

    def load(r: Any, j0: Array | int, n: int, d: int) -> Array:
        """``r[g, j0 : j0 + n]`` as a vector along tile axis ``d``."""
        g_r = g if r.shape[0] > 1 else 0  # L = 1: shared by the batch
        x: Array = plgpu.load(r.at[g_r, pl.ds(j0, n)], layout=wg.reduce(1 - d))
        return x

    def full(x: Array, d: int) -> Array:
        return jax.lax.broadcast_in_dim(x, shape, (d,))

    a = tuple(load(r, i * ba, ba, 0) for r in a_refs)
    ia = i * ba + plgpu.broadcasted_iota(jnp.int32, shape, 0, layout=wg)

    def load_b(j0: Array | int) -> tuple[_Arrs, Array]:
        b = tuple(full(load(r, j0, bb, 1), 1) for r in b_refs)
        return b, j0 + plgpu.broadcasted_iota(jnp.int32, shape, 1, layout=wg)

    def store(k: int, x: Array) -> None:
        out_refs[k][s, g, pl.ds(i * ba, ba)] = jnp.sum(x, axis=1)

    _pair_body(
        fn,
        a,
        tuple(full(x, 0) for x in a),
        ia,
        load_b,
        lambda dt: plgpu.layout_cast(jnp.zeros(shape, dt), wg),
        store,
        tuple(o.dtype for o in out_refs),
        nb,
        lc,
        lambda k: (g, i, s)[k],
    )


def _call_mgpu(*ops: Array, fn: Any, n_a: int, lc: _Launch) -> list[Array]:
    """`_call` on Mosaic GPU, for jax without Triton (>= 0.12.2)."""
    plgpu = _plgpu()
    _mgpu_add_any()
    ba, bb = lc.block_a, lc.block_b
    if ba % 64 or bb % 32:  # warpgroup tiles; whole 128-byte lines of int32
        msg = (
            "On Mosaic GPU, block_targets must be a multiple of 64 and"
            f" block_sources a multiple of 32; got {ba} and {bb}"
        )
        raise ValueError(msg)
    a, b = ops[:n_a], ops[n_a:]
    lead = max(x.shape[0] for x in ops)
    vma = _vma([jax.typeof(x) for x in ops])
    na, nb = a[0].shape[1], b[0].shape[1]
    na_p, nb_p = _pad_to(na, ba), _pad_to(nb, bb)
    a = tuple(jnp.pad(x, ((0, 0), (0, na_p - na))) for x in a)
    b = tuple(jnp.pad(x, ((0, 0), (0, nb_p - nb))) for x in b)
    n_s = lc.slices or 1
    dts = _out_dtypes(fn, tuple(x.dtype for x in a), tuple(x.dtype for x in b))
    out = plgpu.kernel(
        ft.partial(_kernel_mgpu, fn=fn, n_a=n_a, n_b=len(b), nb=nb, lc=lc),
        out_type=[_sds((n_s, lead, na_p), dt, vma) for dt in dts],
        grid=(n_s, lead * (na_p // ba)),
        grid_names=_GRID,
        interpret=plgpu.InterpretGPUParams() if lc.interpret else None,  # tests
    )(*a, *b)
    return [x.sum(0)[:, :na] for x in out]  # add the source slices


def _kernel_ab(
    *refs: Any, fn: _Vjp, n_a: int, n_b: int, na: int, nb: int, lc: _Launch
) -> None:
    """One VJP per pair: ``A``'s cotangents summed here, ``B``'s added atomically."""
    pltr = _pltr()
    n_ga, n_gb = len(fn.wrt_a), len(fn.wrt_b)
    a_refs, b_refs = refs[:n_a], refs[n_a : n_a + n_b]
    out_a = refs[n_a + n_b + n_gb : n_a + n_b + n_gb + n_ga]  # after aliased zeros
    out_b = refs[n_a + n_b + n_gb + n_ga :]
    ba, bb = lc.block_a, lc.block_b
    a = tuple(r[...] for r in a_refs)
    ia = pl.program_id(1) * ba + jax.lax.broadcasted_iota(jnp.int32, (ba, 1), 0)
    shape = (ba, bb)

    def tile(j0: Array | int, acc: _Arrs, *, masked: bool, exact: bool) -> _Arrs:
        b = tuple(r[:, pl.ds(j0, bb)] for r in b_refs)
        jb = j0 + jax.lax.broadcasted_iota(jnp.int32, (1, bb), 1)
        g = fn(a, b, ia, jb, exact=exact)
        ok = ia < na
        if masked:
            ok = ok & (jb < nb)
        ga, gb = (
            tuple(
                jnp.where(ok, jnp.broadcast_to(x, shape), jnp.zeros(shape, o.dtype))
                for x, o in zip(xs, outs, strict=True)
            )
            for xs, outs in ((g[:n_ga], out_a), (g[n_ga:], out_b))
        )
        idx = (pl.ds(_i32(0), 1), pl.ds(_i32(j0), bb))
        for o, x in zip(out_b, gb, strict=True):
            pltr.atomic_add(o, idx, x.sum(0, keepdims=True))
        return tuple(s + x for s, x in zip(acc, ga, strict=True))

    acc = tuple(jnp.zeros(shape, o.dtype) for o in out_a)
    acc = _sweep(fn, a, nb, lc, tile, acc)
    for o, x in zip(out_a, acc, strict=True):
        o[...] = jnp.sum(x, axis=1, keepdims=True)


def _call_ab(
    *ops: Array, fn: _Vjp, n_a: int, lc: _Launch, compiler_params: Any = None
) -> list[Array]:
    """Run `_kernel_ab`. Operands as for `_call`."""
    a, b = ops[:n_a], ops[n_a:]
    lead = max(x.shape[0] for x in ops)
    vma = _vma([jax.typeof(x) for x in ops])
    na, nb = a[0].shape[1], b[0].shape[1]
    na_p, nb_p = _pad_to(na, lc.block_a), _pad_to(nb, lc.block_b)
    a = tuple(jnp.pad(x, ((0, 0), (0, na_p - na)))[:, :, None] for x in a)
    b = tuple(jnp.pad(x, ((0, 0), (0, nb_p - nb)))[:, None, :] for x in b)

    col, row = _specs(lc, nb_p)
    n_s = lc.slices or 1
    n_ga = len(fn.wrt_a)
    dts = _out_dtypes(fn, tuple(x.dtype for x in a), tuple(x.dtype for x in b))
    zeros = [jnp.zeros((lead, 1, nb_p), dt) for dt in dts[n_ga:]]
    if vma:  # aliased to outputs, so they must vary like them
        zeros = [_pvary(z, vma) for z in zeros]
    n_in = len(a) + len(b)
    out = pl.pallas_call(
        ft.partial(_kernel_ab, fn=fn, n_a=n_a, n_b=len(b), na=na, nb=nb, lc=lc),
        grid=(lead, na_p // lc.block_a, n_s),
        in_specs=[col(x) for x in a] + [row(x) for x in (*b, *zeros)],
        out_specs=[_part_spec(lc)] * n_ga + [row(z) for z in zeros],
        out_shape=[_sds((n_s, lead, na_p, 1), dt, vma) for dt in dts[:n_ga]]
        + [_sds(z.shape, z.dtype, vma) for z in zeros],
        input_output_aliases={n_in + k: n_ga + k for k in range(len(zeros))},
        compiler_params=compiler_params,
        interpret=lc.interpret,
        name="nbody_pair_sum_fused",
    )(*a, *b, *zeros)
    ga = [x.sum(0)[:, :na, 0] for x in out[:n_ga]]
    return ga + [x[:, 0, :nb] for x in out[n_ga:]]


# ---------------------------------------------------------------------------
# Primitive

pair_sum_p = Primitive("nbody_pair_sum")


def _bind(*ops: Array, **params: Any) -> list[Array]:
    return list(pair_sum_p.bind(*ops, **params))  # type: ignore[no-untyped-call]


def pair_sum(
    fn: Any,
    a: Sequence[Array],
    b: Sequence[Array],
    lc: _Launch,
    *,
    n_lin_a: int = 0,
    n_lin_b: int = 0,
) -> list[Array]:
    """Return ``out[k][g, i] = sum_j fn(a[:][g, i], b[:][g, j])[k]``.

    Operands are (L, N) arrays with L = 1 (shared) or the batch size. The last
    ``n_lin_a`` / ``n_lin_b`` operands of each side are ones ``fn`` is linear in;
    only those can be transposed.
    """
    # Under `shard_map`, make every operand vary like the output, as JAX's own
    # n-ary primitives do: the transpose of that `pvary` sums the cotangent of
    # an operand that doesn't vary.
    ops = [*a, *b]
    vma = _vma([jax.typeof(x) for x in ops])
    ops = [
        _pvary(x, vma - v) if (v := _vma_of(jax.typeof(x))) != vma else x for x in ops
    ]
    return _bind(*ops, fn=fn, n_a=len(a), n_lin_a=n_lin_a, n_lin_b=n_lin_b, lc=lc)


def _impl(bind: Callable[..., list[Array]]) -> Callable[..., list[Array]]:
    """Eager evaluation of a primitive: ``bind`` under `jax.jit`, cached per params."""

    @ft.lru_cache(maxsize=256)
    def jitted(**params: Any) -> Callable[..., Any]:
        return jax.jit(ft.partial(bind, **params))

    def impl(*ops: Array, **params: Any) -> list[Array]:
        with jax.disable_jit(disable=False):  # else `bind` reenters this rule
            out: list[Array] = jitted(**params)(*ops)
        return out

    return impl


def _abstract_eval(*ops: Any, fn: Any, n_a: int, **_: Any) -> list[Any]:
    a, b = ops[:n_a], ops[n_a:]
    lead = max(x.shape[0] for x in ops)
    dts = _out_dtypes(fn, tuple(x.dtype for x in a), tuple(x.dtype for x in b))
    return _out_avals(ops, [(lead, a[0].shape[1])] * len(dts), dts)


def _out_avals(
    ops: Sequence[Any], shapes: Sequence[tuple[int, ...]], dts: Sequence[Any]
) -> list[Any]:
    """Output avals, varying over every mesh axis an operand varies over."""
    vma = _vma(ops)
    sharding = None
    if vma:  # the operands' (manual) mesh
        mesh = next(x.sharding.mesh for x in ops if _vma_of(x))
        spec = jax.sharding.PartitionSpec()  # type: ignore[no-untyped-call]
        sharding = jax.sharding.NamedSharding(mesh, spec)
    aval: Any = jax.core.ShapedArray
    return [
        aval(s, dt, sharding=sharding, **_vma_kw(vma))
        for s, dt in zip(shapes, dts, strict=True)
    ]


def _gpu_params(lc: _Launch) -> Any:
    return _pltr().CompilerParams(num_warps=lc.num_warps, num_stages=lc.num_stages)


# Source split, on GPU when the grid is small: split while it has fewer than
# _SPLIT_FILL programs per SM, into at most _SPLIT_MAX slices of at least
# _SPLIT_MIN_TILES source tiles each.
_SPLIT_FILL = 8
_SPLIT_MAX = 4
_SPLIT_MIN_TILES = 8


@ft.cache
def _sm_count() -> int:
    try:
        return int(jax.devices("gpu")[0].core_count)
    except (RuntimeError, AttributeError):
        return 0


def _slices(lc: _Launch, avals: Sequence[Any], n_a: int, *, gpu: bool) -> int:
    """Source slices S for one launch: ``lc.slices``, else automatic on GPU."""
    if not gpu and not lc.interpret:
        return 1  # TPU: Mosaic can't lower the per-slice loop bounds
    if lc.slices is not None or lc.interpret:
        return max(1, lc.slices or 1)
    lead = max(x.shape[0] for x in avals)
    programs = lead * pl.cdiv(avals[0].shape[1], lc.block_a)
    target = _SPLIT_FILL * _sm_count()
    if programs >= target:
        return 1
    tiles = avals[n_a].shape[1] // lc.block_b
    return int(
        max(1, min(pl.cdiv(target, programs), tiles // _SPLIT_MIN_TILES, _SPLIT_MAX))
    )


def _lowering(*, gpu: bool) -> Callable[..., Any]:
    def rule(ctx: Any, *ops: Any, fn: Any, n_a: int, lc: _Launch, **_: Any) -> Any:
        # Interpret mode runs `pallas_call`'s interpreter on every jax: Mosaic
        # GPU's has ordered effects, which this primitive can't carry.
        mosaic = gpu and not lc.interpret and not _use_triton()
        params = _gpu_params(lc) if gpu and not lc.interpret and not mosaic else None
        n_s = _slices(lc, ctx.avals_in, n_a, gpu=gpu)
        lc = lc._replace(split=gpu or lc.interpret, slices=n_s)
        f = (
            ft.partial(_call_mgpu, fn=fn, n_a=n_a, lc=lc)
            if mosaic
            else ft.partial(_call, fn=fn, n_a=n_a, lc=lc, compiler_params=params)
        )
        # The Pallas interpreter loses `vma` on refs carried through loops, so
        # `shard_map`'s check fails inside it; lowering doesn't need it.
        with _no_check_vma() if lc.interpret else contextlib.nullcontext():
            return mlir.lower_fun(f, multiple_results=True)(ctx, *ops)

    return rule


def _jvp(
    primals: Sequence[Array],
    tangents: Sequence[Any],
    *,
    fn: Any,
    n_a: int,
    n_lin_a: int,
    n_lin_b: int,
    lc: _Launch,
) -> tuple[list[Array], list[Any]]:
    out = _bind(*primals, fn=fn, n_a=n_a, n_lin_a=n_lin_a, n_lin_b=n_lin_b, lc=lc)
    t_out = _tangent(primals, tangents, fn=fn, n_a=n_a, lc=lc)
    if t_out is None:
        return out, [_zero(o) for o in out]
    return out, t_out


def _tangent(
    primals: Sequence[Array], tangents: Sequence[Any], *, fn: Any, n_a: int, lc: _Launch
) -> list[Array] | None:
    """Tangent of ``pair_sum(fn, ...)``, or None if all ``tangents`` are zero."""
    nz = [
        type(t) is not ad.Zero and jnp.dtype(t.dtype) != jax.dtypes.float0
        for t in tangents
    ]
    nz_a = tuple(k for k in range(n_a) if nz[k])
    nz_b = tuple(k - n_a for k in range(n_a, len(primals)) if nz[k])
    if not nz_a and not nz_b:
        return None
    a, b = primals[:n_a], primals[n_a:]
    ta = [tangents[k] for k in nz_a]
    tb = [tangents[n_a + k] for k in nz_b]
    jfn = _Jvp(fn, n_a, len(b), nz_a, nz_b)
    return pair_sum(
        jfn,
        [*a, *ta],
        [*b, *tb],
        lc._replace(compensated=False),
        n_lin_a=len(ta),
        n_lin_b=len(tb),
    )


def _transpose(
    cts: Sequence[Any],
    *ops: Any,
    fn: Any,
    n_a: int,
    n_lin_a: int,
    n_lin_b: int,
    lc: _Launch,
) -> list[Any]:
    n = len(ops)
    lin = set(range(n_a - n_lin_a, n_a)) | set(range(n - n_lin_b, n))
    for k, x in enumerate(ops):
        if _undef(x) and k not in lin:
            msg = "pair_sum can only be transposed in its linear operands"
            raise NotImplementedError(msg)
    res: list[Any] = [None] * n
    if all(type(c) is ad.Zero for c in cts):
        return res
    lead = max(_aval(x).shape[0] for x in ops)
    ct = [ad.instantiate_zeros(c) for c in cts]  # type: ignore[no-untyped-call]
    ct = [jnp.broadcast_to(c, (lead, c.shape[1])) for c in ct]
    lc = lc._replace(compensated=False)
    und_a = tuple(k for k in range(n_a) if _undef(ops[k]))
    und_b = tuple(k - n_a for k in range(n_a, n) if _undef(ops[k]))

    if isinstance(fn, _Jvp) and (n_lin_a, n_lin_b) == (len(fn.nz_a), len(fn.nz_b)):
        # Transpose of a JVP: VJP of the underlying function at the primal.
        f, nfa = fn.f, fn.n_a
        fa, fb = list(ops[:nfa]), list(ops[n_a : n_a + fn.n_b])
        wrt_a = tuple(fn.nz_a[k - nfa] for k in und_a)
        wrt_b = tuple(fn.nz_b[k - fn.n_b] for k in und_b)
        zero_a: tuple[int, ...] = ()
        zero_b: tuple[int, ...] = ()
    else:
        # Generic linear fn: drop the linear operands (as zeros).
        f, nfa = fn, n_a
        zero_a = tuple(range(n_a - n_lin_a, n_a))
        zero_b = tuple(range(n - n_a - n_lin_b, n - n_a))
        fa = [x for k, x in enumerate(ops[:n_a]) if k not in zero_a]
        fb = [x for k, x in enumerate(ops[n_a:]) if k not in zero_b]
        wrt_a, wrt_b = und_a, und_b

    nfb = n - n_a if f is fn else fn.n_b
    da = tuple(_aval(x).dtype for x in ops[:nfa])
    db = tuple(_aval(x).dtype for x in ops[n_a : n_a + nfb])

    def put(idx: tuple[int, ...], offset: int, vals: Sequence[Array]) -> None:
        for k, v in zip(idx, vals, strict=True):
            target = _aval(ops[offset + k])
            shared = target.shape[0] == 1 and v.shape[0] != 1
            res[offset + k] = (v.sum(0, keepdims=True) if shared else v).astype(
                target.dtype
            )

    vjp = _Vjp(f, wrt_a, wrt_b, len(ct), da, db, zero_a, zero_b)
    if wrt_a and wrt_b and lc.fused:
        g = _bind_ab(*fa, *ct, *fb, fn=vjp, n_fa=len(fa), n_ct=len(ct), lc=lc)
        put(und_a, 0, g[: len(wrt_a)])
        put(und_b, n_a, g[len(wrt_a) :])
        return res
    vjp_a, vjp_b = vjp.sides()
    if wrt_a:
        put(und_a, 0, pair_sum(vjp_a, [*fa, *ct], fb, lc, n_lin_a=len(ct)))
    if wrt_b:
        put(und_b, n_a, pair_sum(vjp_b, fb, [*fa, *ct], lc, n_lin_b=len(ct)))
    return res


def _batch(
    bind: Callable[..., list[Array]],
    args: Sequence[Array],
    dims: Sequence[Any],
    **params: Any,
) -> tuple[list[Array], list[int]]:
    """Fold a batch axis into the leading (grid) axis of every operand."""
    size = next(x.shape[d] for x, d in zip(args, dims, strict=True) if d is not None)
    if size == 0:  # an empty grid can't launch
        one = [
            _sds(x.shape if d is None else x.shape[:d] + x.shape[d + 1 :], x.dtype)
            for x, d in zip(args, dims, strict=True)
        ]
        out = jax.eval_shape(ft.partial(bind, **params), *one)
        return [jnp.zeros((0, *o.shape), o.dtype) for o in out], [0] * len(out)
    old = max(x.shape[1 if d == 0 else 0] for x, d in zip(args, dims, strict=True))
    ops = []
    for x, d in zip(args, dims, strict=True):
        if d is None and x.shape[0] == 1:
            ops.append(x)  # shared by the whole batch
            continue
        y = jnp.moveaxis(x, d, 0) if d is not None else x[None]
        y = jnp.broadcast_to(y, (size, old, y.shape[2]))
        ops.append(y.reshape(size * old, y.shape[2]))
    out = bind(*ops, **params)
    return [o.reshape(size, old, o.shape[1]) for o in out], [0] * len(out)


def _register(
    prim: Primitive,
    bind: Callable[..., list[Array]],
    abstract_eval: Callable[..., Any],
    lowering: Callable[..., Any],
    jvp: Callable[..., Any],
    transpose: Callable[..., Any],
) -> None:
    prim.multiple_results = True
    prim.def_impl(_impl(bind))  # type: ignore[no-untyped-call]
    prim.def_abstract_eval(abstract_eval)  # type: ignore[no-untyped-call]
    mlir.register_lowering(prim, lowering(gpu=False))
    for plat in ("cuda", "rocm"):
        mlir.register_lowering(prim, lowering(gpu=True), platform=plat)
    ad.primitive_jvps[prim] = jvp
    ad.primitive_transposes[prim] = transpose
    batching.primitive_batchers[prim] = ft.partial(_batch, bind)  # type: ignore[assignment,unused-ignore]


_register(pair_sum_p, _bind, _abstract_eval, _lowering, _jvp, _transpose)


# ``(*f_a, *ct, *f_b) -> (cotangents of wrt_a, cotangents of wrt_b)``: the
# pair sums of ``fn.sides()``, fused on GPU via ``fn``.
pair_sum_ab_p = Primitive("nbody_pair_sum_ab")


def _bind_ab(*ops: Array, **params: Any) -> list[Array]:
    return list(pair_sum_ab_p.bind(*ops, **params))  # type: ignore[no-untyped-call]


def _ab_parts(
    ops: Sequence[Any], *, n_fa: int, n_ct: int
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """``ops`` reordered as the operands of the two unfused pair sums."""
    fa, ct, fb = ops[:n_fa], ops[n_fa : n_fa + n_ct], ops[n_fa + n_ct :]
    return (*fa, *ct, *fb), (*fb, *fa, *ct)


def _ab_two_pass(
    *ops: Array, fn: _Vjp, n_fa: int, n_ct: int, lc: _Launch
) -> list[Array]:
    fn_a, fn_b = fn.sides()
    pa, pb = _ab_parts(ops, n_fa=n_fa, n_ct=n_ct)
    nb = len(ops) - n_fa - n_ct
    ga = _bind(*pa, fn=fn_a, n_a=n_fa + n_ct, n_lin_a=n_ct, n_lin_b=0, lc=lc)
    gb = _bind(*pb, fn=fn_b, n_a=nb, n_lin_a=0, n_lin_b=n_ct, lc=lc)
    return [*ga, *gb]


def _ab_abstract_eval(*ops: Any, fn: _Vjp, n_fa: int, n_ct: int, **_: Any) -> Any:
    n_a = n_fa + n_ct
    a, b = ops[:n_a], ops[n_a:]
    lead = max(x.shape[0] for x in ops)
    dts = _out_dtypes(fn, tuple(x.dtype for x in a), tuple(x.dtype for x in b))
    n_ga = len(fn.wrt_a)
    shapes = [(lead, (a if k < n_ga else b)[0].shape[1]) for k in range(len(dts))]
    return _out_avals(ops, shapes, dts)


def _ab_lowering(*, gpu: bool) -> Callable[..., Any]:
    def rule(ctx: Any, *ops: Any, **params: Any) -> Any:
        lc = params["lc"]
        if gpu and not lc.interpret and _use_triton():  # bound only when `lc.fused`
            n_a = params["n_fa"] + params["n_ct"]
            n_s = _slices(lc, ctx.avals_in, n_a, gpu=gpu)
            f: Any = ft.partial(
                _call_ab,
                fn=params["fn"],
                n_a=n_a,
                lc=lc._replace(split=True, slices=n_s),
                compiler_params=_gpu_params(lc),
            )
        else:
            f = ft.partial(_ab_two_pass, **params)
        return mlir.lower_fun(f, multiple_results=True)(ctx, *ops)

    return rule


def _ab_jvp(
    primals: Sequence[Array], tangents: Sequence[Any], **params: Any
) -> tuple[list[Array], list[Any]]:
    """Tangents via the two unfused pair sums (their transposes fuse again)."""
    out = _bind_ab(*primals, **params)
    n_fa, n_ct, lc = params["n_fa"], params["n_ct"], params["lc"]
    n_ga = len(params["fn"].wrt_a)
    parts = zip(
        _ab_parts(primals, n_fa=n_fa, n_ct=n_ct),
        _ab_parts(tangents, n_fa=n_fa, n_ct=n_ct),
        params["fn"].sides(),
        (n_fa + n_ct, len(primals) - n_fa - n_ct),
        (out[:n_ga], out[n_ga:]),
        strict=True,
    )
    t_out: list[Any] = []
    for p, t, fn, n_a, o in parts:
        t_part = _tangent(p, t, fn=fn, n_a=n_a, lc=lc)
        t_out += [_zero(x) for x in o] if t_part is None else t_part
    return out, t_out


def _ab_transpose(cts: Sequence[Any], *ops: Any, **params: Any) -> list[Any]:
    """Linear in ``ct`` only; transpose the two-pass form."""
    und = [k for k, x in enumerate(ops) if _undef(x)]

    def f(*xs: Array) -> list[Array]:
        full = list(ops)
        for k, x in zip(und, xs, strict=True):
            full[k] = x
        return _ab_two_pass(*full, **params)

    avals = [
        _sds(ops[k].aval.shape, ops[k].aval.dtype, _vma_of(ops[k].aval)) for k in und
    ]
    g = jax.linear_transpose(f, *avals)(
        [ad.instantiate_zeros(c) for c in cts]  # type: ignore[no-untyped-call]
    )
    res: list[Any] = [None] * len(ops)
    for k, v in zip(und, g, strict=True):
        res[k] = v
    return res


_register(
    pair_sum_ab_p,
    _bind_ab,
    _ab_abstract_eval,
    _ab_lowering,
    _ab_jvp,
    _ab_transpose,
)


# ---------------------------------------------------------------------------
# Forces. The helpers are shared with `BarnesHut`.


def _default_launch(dtype: Any, *, interpret: bool) -> _Launch:
    """Return the default launch settings on `jax.default_backend`.

    ``dtype`` is the pair sum's.
    """
    tpu = jax.default_backend() == "tpu"
    mosaic = not (tpu or interpret or _use_triton())
    return _Launch(
        block_a=8 if tpu else 64 if mosaic else 16,
        block_b=128 if tpu else 32 if mosaic else 64,
        num_warps=4,
        num_stages=None,
        interpret=interpret,
        fused=dtype == jnp.float64,
    )


def _check_inputs(name: str, sources: Sources, targets: Targets, G: Any) -> None:
    """Raise unless ``G`` is a scalar and every field has one row per particle."""
    if jnp.ndim(G) != 0:
        msg = f"{name} needs a scalar G"
        raise ValueError(msg)
    n_t, n_s = targets.q.shape[0], sources.q.shape[0]
    if {targets.h.shape, targets.self_index.shape} != {(n_t,)} or {
        sources.m.shape,
        sources.h.shape,
    } != {(n_s,)}:
        msg = "every Sources and Targets field needs one row per particle"
        raise ValueError(msg)


def _dtypes(
    sources: Sources,
    targets: Targets,
    kernel: AbstractSofteningKernel,
    *,
    potential: bool,
) -> tuple[Any, Any]:
    """Return `DirectSum`'s dtype, ``G`` aside, and the positions' float dtype."""
    run = direct_sum_potential if potential else direct_sum_accelerations
    with jax.numpy_dtype_promotion("standard"):  # also under "strict"
        # DirectSum's dtype, which follows the kernel.
        out_dtype = jax.eval_shape(
            ft.partial(run, kernel=kernel, G=1.0, chunk_size=1), sources, targets
        ).dtype
        # The weak 0.0 makes integer positions float, as in DirectSum.
        q_dtype = jnp.result_type(targets.q, sources.q, 0.0)
    return out_dtype, q_dtype


def _finish(
    out: Array,
    G: float | Array,
    ok: Array,
    out_dtype: Any,
    adjust: Callable[[Array], Array] | None = None,
) -> Array:
    """Return ``G * out`` in the result dtype, NaN in the rows not ``ok``.

    ``adjust``, if given, maps ``G * out`` before the NaN and the cast.
    """
    with jax.numpy_dtype_promotion("standard"):  # also under "strict"
        # G in the wider of the two dtypes, before the cast, so neither
        # side's range or digits are lost
        res_dtype = jnp.result_type(G, out_dtype)
        out = out.astype(jnp.promote_types(out.dtype, res_dtype))
        scaled = G * out
        if adjust is not None:
            scaled = adjust(scaled)
        return jnp.where(ok[:, None], scaled, jnp.nan).astype(res_dtype)


class PallasDirectSum(AbstractForceBackend):
    """`DirectSum` as a fused Pallas kernel, for GPU and TPU.

    Supports every autodiff mode (``grad``, ``jvp``, ``linearize``, ``vmap``,
    and higher orders); each derivative is another Pallas pair sum.
    `jax.linear_transpose` in the masses isn't supported. When
    `jax.default_backend` is neither GPU nor TPU (e.g. CPU), or there are no
    sources or no targets, it runs `DirectSum` with
    ``chunk_size=fallback_chunk_size``, ignoring ``precision`` and
    ``compensated``; ``interpret=True`` runs the `pallas_call` kernel anywhere,
    slowly. Block sizes default by backend: (16, 64) on GPU, (8, 128) on TPU.
    On jax 0.12.2 and later the GPU kernel is Mosaic GPU's rather than
    Triton's: blocks default to (64, 32) and must be multiples of those,
    ``num_warps`` and ``num_stages`` (Triton's launch parameters) are ignored,
    and ``precision=None`` sums 16-bit inputs in float32.

    The kernel is static: it must be hashable, so a kernel with array fields
    raises `TypeError`, and changing a field's value recompiles. Swap it with
    `dataclasses.replace`; `equinox.tree_at` can't replace a static field.

    ``precision`` (``"float32"`` or ``"float64"``, which means float32 when
    x64 is off) evaluates the pair sum in that dtype; the result has
    `DirectSum`'s dtype either way (off the fallback, never a weak type).
    ``None`` (default) picks a dtype wide enough for the positions (float64
    for integers under x64) and for that result with a Python-float ``G``;
    on TPU, which has no float64, it is ``"float32"``. On the kernel path
    ``G`` must be a scalar. When the pair sum is narrower than the positions,
    they are first recentred on the finite sources' centre weighted by
    ``|m|``, which stays among the sources when the masses nearly cancel and
    ignores massless (parked) rows. ``compensated=True`` adds Kahan summation
    to the forward pass.

    ``fused_grad``: on GPU with Triton, compute reverse-mode cotangents of
    targets and sources in one pass, adding the sources' atomically (their
    summation order, so the last bits, can vary between runs). ``None``
    (default) turns it on when the pair sum runs in float64.

    ``source_slices``: split each program's loop over sources into this many
    slices, run in parallel and added in a fixed order (deterministic). Helps
    when there are too few targets to fill the GPU. ``None`` (default) picks it
    per launch from the grid size (vmapped batches included) and the GPU's SM
    count; ``1`` turns it off. Not used on TPU.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import galax.nbody as gn
    >>> q = jnp.array([[0.0, 0, 0], [2, 0, 0]])
    >>> s = gn.Sources(q=q, m=jnp.ones(2), h=jnp.zeros(2))
    >>> t = gn.Targets(q=s.q, h=s.h, self_index=jnp.arange(2))
    >>> gn.PallasDirectSum(interpret=True).accelerations(s, t, G=1.0)
    Array([[ 0.25,  0.  ,  0.  ],
           [-0.25,  0.  ,  0.  ]], dtype=float64)

    """

    kernel: AbstractSofteningKernel = eqx.field(default=PlummerKernel(), static=True)
    block_targets: int | None = eqx.field(default=None, static=True)
    block_sources: int | None = eqx.field(default=None, static=True)
    num_warps: int | None = eqx.field(default=4, static=True)
    num_stages: int | None = eqx.field(default=None, static=True)
    interpret: bool = eqx.field(default=False, static=True)
    fallback_chunk_size: int = eqx.field(
        default=1024, static=True, converter=_as_chunk_size
    )
    precision: str | None = eqx.field(default=None, static=True)
    compensated: bool = eqx.field(default=False, static=True)
    fused_grad: bool | None = eqx.field(default=None, static=True)
    source_slices: int | None = eqx.field(default=None, static=True)

    def __check_init__(self) -> None:
        try:
            hash(self.kernel)
        except TypeError:
            msg = "PallasDirectSum needs a hashable kernel (no array or list fields)"
            raise TypeError(msg) from None
        # ponytail: 16-bit precisions need more dtype care; revisit with
        # double-word types (two float16 ~ one float32).
        if self.precision not in (None, "float32", "float64"):
            msg = f"precision must be 'float32' or 'float64', got {self.precision!r}"
            raise ValueError(msg)

    def _pallas(
        self, sources: Sources, targets: Targets, *, G: float | Array, potential: bool
    ) -> Array:
        """Return the accelerations (Nt, 3) or potentials (Nt,) by the pair sum."""
        _check_inputs("PallasDirectSum", sources, targets, G)
        tpu = jax.default_backend() == "tpu"
        mosaic = not (tpu or self.interpret or _use_triton())
        out_dtype, q_dtype = _dtypes(sources, targets, self.kernel, potential=potential)
        with jax.numpy_dtype_promotion("standard"):  # also under "strict"
            wide = jnp.promote_types(out_dtype, q_dtype)
        dtype = jax.dtypes.canonicalize_dtype(
            self.precision
            if self.precision is not None
            # Mosaic GPU loads at least 4 bytes per thread.
            else ("float32" if tpu or (mosaic and wide.itemsize < 4) else wide)
        )
        ok = jnp.all(jnp.isfinite(targets.q), axis=-1)
        qt = jnp.where(ok[:, None], targets.q, 0).astype(q_dtype)
        qs = sources.q.astype(q_dtype)
        if dtype.itemsize < q_dtype.itemsize:
            # Recentre before narrowing (see the class docstring). With no mass
            # the median ignores parked rows while they are under half.
            m = sources.m.astype(q_dtype)
            fin = jnp.all(jnp.isfinite(qs), axis=-1) & jnp.isfinite(m)
            qf = jnp.where(fin[:, None], qs, 0)  # an infinite source can't move it
            w = jnp.where(fin, jnp.abs(m), 0)
            wtot = jnp.sum(w)
            com = jax.lax.stop_gradient(
                jnp.where(
                    wtot > 0,
                    jnp.sum(w[:, None] * qf, 0) / jnp.where(wtot > 0, wtot, 1),
                    jnp.median(qf, axis=0),
                )
            )
            qt, qs = qt - com, qs - com
        qt, qs = qt.astype(dtype), qs.astype(dtype)
        a = (
            *qt.T,
            targets.h.astype(dtype),
            targets.self_index.astype(jnp.int32),
            ok.astype(jnp.int32),
        )
        b = (
            *qs.T,
            sources.m.astype(dtype),
            sources.h.astype(dtype),
        )
        default = _default_launch(dtype, interpret=self.interpret)
        lc = default._replace(
            block_a=self.block_targets or default.block_a,
            block_b=self.block_sources or default.block_b,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            compensated=self.compensated,
            fused=default.fused if self.fused_grad is None else self.fused_grad,
            slices=self.source_slices,
        )
        fn = _Base(self.kernel, potential)
        terms = pair_sum(fn, [x[None] for x in a], [x[None] for x in b], lc)
        out = jnp.stack([o[0] for o in terms], axis=1)
        out = _finish(out, G, ok, out_dtype)
        return out[:, 0] if potential else out

    def prepare(self, sources: Sources) -> Sources:
        """Return ``sources`` unchanged."""
        return sources

    def _run(
        self, s: Sources, t: Targets, G: float | Array, *, potential: bool
    ) -> Array:
        empty = 0 in (s.q.shape[0], t.q.shape[0])  # nothing to tile
        if empty or not (self.interpret or jax.default_backend() in ("gpu", "tpu")):
            fb = DirectSum(
                kernel=self.kernel, chunk_size=self.fallback_chunk_size, grad=self.grad
            )
            return (fb.potential if potential else fb.accelerations)(s, t, G=G)
        return self.grad.apply(ft.partial(self._pallas, G=G, potential=potential), s, t)

    def accelerations(
        self, prepared: Sources, targets: Targets, *, G: float | Array
    ) -> Array:
        """Return the accelerations (Nt, 3) at ``targets``."""
        return self._run(prepared, targets, G, potential=False)

    def potential(
        self, prepared: Sources, targets: Targets, *, G: float | Array
    ) -> Array:
        """Return the potentials (Nt,) at ``targets``."""
        return self._run(prepared, targets, G, potential=True)
