"""Barnes-Hut force backend: monopole + quadrupole octree with static shapes.

Sources are Morton sorted and cut into leaves of at most ``leaf_size``
particles, with the octree levels above them in flat arrays. Targets get their
own sort and leaves. For every batch of target leaves, interaction lists are
built level by level, evaluated in chunks and dropped. Array shapes depend only
on the numbers of particles and the static settings.

The tree and the lists are fixed topology, under ``stop_gradient``. Values
differentiate through the moments and the pair and multipole sums.
"""

__all__ = ["BarnesHut"]

import dataclasses
import functools as ft
import math
import numbers

from collections.abc import Callable
from jaxtyping import Array
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .backend import AbstractForceBackend
from .direct import DirectSum
from .kernels import AbstractSofteningKernel, PlummerKernel, _rsqrt
from .pallas_direct import (
    _check_inputs,
    _default_launch,
    _dtypes,
    _finish,
    pair_sum,
)
from .particles import Sources, Targets

_BITS = 21  # Morton bits per dimension
_LEVELS = _BITS + 1  # octree levels, root included
_CELL_TIER = 256  # shortest evaluation length of a cell list
_SRC_TIER = 512  # same, of a source-particle list
_GROWTH = 1.25  # ratio between evaluation lengths


class _Config(NamedTuple):
    """Static (hashable) solver settings; see `BarnesHut`."""

    theta: float
    precision: str
    platform: str  # `jax.default_backend()`: the kernels are lowered for it
    pallas: bool
    interpret: bool  # the Pallas sums run in the interpreter
    leaf_size: int
    frontier: int
    cells: int
    direct: int
    leaf_factor: float
    leaf_floor: int
    chunk: int | None


class _Tree(NamedTuple):
    """Source octree. Nodes ``0 .. n0 - 1`` are the leaves; then level by level."""

    order: Array  # (N,) sorted -> input index
    pos: Array  # (N, 3) sorted
    mass: Array  # (N,)
    h: Array  # (N,)
    start: Array  # (n0,) first sorted index of each leaf
    count: Array  # type: ignore[assignment]  # (n0,) particles in leaf, 0 if unused
    nleaf: Array  # leaves required; more than n0 is an overflow
    M: Array  # (nnode,) node mass
    X: Array  # (nnode, 3) centre of mass
    S: Array  # (nnode, 6) second moment about X: xx yy zz xy xz yz
    H2: Array  # (nnode,) mass-weighted mean of h^2
    lo: Array  # (nnode, 3) box of the massive particles; +inf / -inf if none
    hi: Array  # (nnode, 3)
    first: Array  # (nnode,) first leaf covered
    nleafs: Array  # (nnode,) number of leaves covered
    child: Array  # (nnode,) node id of the first child
    nchild: Array  # (nnode,) number of children, contiguous
    key_hi: Array  # (N,) sorted Morton keys, two words
    key_lo: Array
    depth: Array  # (N,) key bits that define the particle's leaf cell
    n_in: Array  # particles in the tree; the rest are sorted last
    box_lo: Array  # (3,) box of the massive particles, the key grid
    box_hi: Array  # (3,)
    rank: Array  # (N,) input -> sorted index
    leaf: Array  # (N,) sorted, the particle's leaf; -1 if not in the tree


class _Leaves(NamedTuple):
    """Target leaves."""

    order: Array  # (Nt,) sorted -> input index
    start: Array  # (n0,)
    count: Array  # type: ignore[assignment]  # (n0,)
    nleaf: Array
    lo: Array  # (n0, 3)
    hi: Array  # (n0, 3)


def _leaf_capacity(n: int, cfg: _Config) -> int:
    """Return the number of source leaf slots for ``n`` particles."""
    return min(n, int(-(-cfg.leaf_factor * n // cfg.leaf_size)) + cfg.leaf_floor)


def _target_capacity(n_t: int, n_s: int, cfg: _Config) -> int:
    """Return the number of target leaf slots.

    Target leaves are no coarser than the source leaf around them, so sparse
    targets need up to about one leaf per source leaf.
    """
    extra = int(-(-cfg.leaf_factor * n_t // cfg.leaf_size)) + cfg.leaf_floor
    return min(n_t, extra + _leaf_capacity(n_s, cfg))


def _level_sizes(n0: int) -> tuple[int, ...]:
    return tuple(min(8**j, n0) for j in range(_LEVELS))


def _level_offsets(n0: int) -> tuple[int, ...]:
    """Return the node id of the first node of every level."""
    out = [n0]
    for n in _level_sizes(n0)[:-1]:
        out.append(out[-1] + n)
    return tuple(out)


# ---------------------------------------------------------------------------
# Keys and leaves. A key is 63 bits in two uint32 words (31 high, 32 low), so
# that nothing needs x64.


def _grid(x: Array, lo: Array, scale: Array) -> Array:
    """Return the integer cell (N, 3) of ``x`` on the ``2^21`` grid."""
    return jnp.clip((x - lo) * scale, 0, 2**_BITS - 1).astype(jnp.uint32)


def _spread(v: Array) -> Array:
    """Insert two zero bits between the low 10 bits of ``v``."""
    for shift, mask in (
        (16, 0x030000FF),
        (8, 0x0300F00F),
        (4, 0x030C30C3),
        (2, 0x09249249),
    ):
        v = (v | (v << shift)) & mask
    return v


def _morton(g: Array) -> tuple[Array, Array]:
    """Interleave cells (N, 3) of 21 bits into the key words ``(hi, lo)``."""

    def interleave(v: Array) -> Array:
        s = _spread(v)
        return (s[:, 0] << 2) | (s[:, 1] << 1) | s[:, 2]

    mid = (g >> 10) & 1  # bit 10 of each axis straddles the two words
    lo = interleave(g & 0x3FF) | (mid[:, 2] << 30) | (mid[:, 1] << 31)
    hi = (interleave(g >> 11) << 1) | mid[:, 0]
    return hi, lo


def _common_depth(hi_a: Array, lo_a: Array, hi_b: Array, lo_b: Array) -> Array:
    """Return the number of leading key bits (0..63) two keys share."""
    x = hi_a ^ hi_b
    d = jnp.where(
        x != 0,
        lax.clz(x).astype(jnp.int32) - 1,
        31 + lax.clz(lo_a ^ lo_b).astype(jnp.int32),
    )
    return jnp.minimum(d, 63)


def _lexsort(*keys: Array) -> Array:
    """Sort by several keys, least significant first.

    Successive stable single-key sorts: XLA's GPU radix sort takes one key.
    """
    order = jnp.argsort(keys[0]).astype(jnp.int32)
    for k in keys[1:]:
        order = order[jnp.argsort(k[order])]
    return order


def _leaves(
    hi: Array,
    lo: Array,
    group: Array,
    floor: Array,
    n_valid: Array,
    n0: int,
    size: int,
) -> tuple[Array, Array, Array, Array]:
    """Cut sorted keys into leaves of at most ``size``.

    A leaf is a binary radix cell. It holds one ``group`` only and is at least
    ``floor`` bits deep. Only the first ``n_valid`` keys are used. Returns
    ``(start, count, number of leaves needed, depth of every key)``.
    """
    N = hi.shape[0]
    i = jnp.arange(N, dtype=jnp.int32)

    def shared(a: slice, b: slice) -> Array:
        d = _common_depth(hi[a], lo[a], hi[b], lo[b])
        return jnp.where(group[a] == group[b], d, -1)

    # A cell holds > size keys iff it contains some pair (j, j + size). The leaf
    # depth of key i is one bit below the deepest such cell around it.
    wide = jnp.full(N, -1, jnp.int32)
    if size < N:
        pair = shared(slice(None, -size), slice(size, None))
        wide = wide.at[: N - size].set(jnp.where(i[size:] < n_valid, pair, -1))
    deepest = lax.reduce_window(
        wide, jnp.int32(-1), lax.max, (size + 1,), (1,), [(size, 0)]
    )
    depth = jnp.minimum(jnp.maximum(deepest + 1, floor), 63)
    new_cell = jnp.concat(
        [jnp.ones(1, bool), shared(slice(1, None), slice(None, -1)) < depth[1:]]
    )
    first = lax.cummax(jnp.where(new_cell, i, 0))
    valid = i < n_valid
    head = ((i - first) % size == 0) & valid  # also splits coincident keys
    leaf = jnp.cumsum(head, dtype=jnp.int32) - 1
    start = jnp.zeros(n0, jnp.int32).at[jnp.where(head, leaf, n0)].set(i, mode="drop")
    count = jnp.zeros(n0, jnp.int32).at[jnp.where(valid, leaf, n0)].add(1, mode="drop")
    return start, count, jnp.sum(head, dtype=jnp.int32), depth


def _slots(start: Array, count: Array, width: int) -> tuple[Array, Array]:
    """Sorted index and validity of ``width`` particle slots of some leaves.

    Invalid slots repeat the leaf's first particle.
    """
    b = jnp.arange(width, dtype=jnp.int32)
    ok = b < count[..., None]
    return jnp.where(ok, start[..., None] + b, start[..., None]), ok


# ---------------------------------------------------------------------------
# Source tree


def _outer6(d: Array) -> Array:
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return jnp.stack([x * x, y * y, z * z, x * y, x * z, y * z], axis=-1)


def _leaf_moments(m: Array, h: Array, p: Array, ok: Array) -> tuple[Array, ...]:
    """``(M, X, S, m h^2, lo, hi)`` of (n0, B) particle slots."""
    m = jnp.where(ok, m, 0)
    M = jnp.sum(m, axis=1)
    ref = p[:, :1]  # sum offsets from a particle, for float32 accuracy
    safe = jnp.where(M > 0, M, 1)[:, None]
    X = ref[:, 0] + jnp.sum(m[..., None] * (p - ref), axis=1) / safe
    S = jnp.sum(m[..., None] * _outer6(p - X[:, None]), axis=1)
    MH = jnp.sum(m * h * h, axis=1)
    box = lax.stop_gradient(p)
    massive = (ok & (m != 0))[..., None]
    lo = jnp.min(jnp.where(massive, box, jnp.inf), axis=1)
    hi = jnp.max(jnp.where(massive, box, -jnp.inf), axis=1)
    return M, X, S, MH, lo, hi


def _level(
    leaf: tuple[Array, ...], node: Array, head: Array, n: int
) -> tuple[Array, ...]:
    """Moments of the ``n`` nodes of one level, summed straight from the leaves.

    ``node`` is the node of every leaf (``n`` for unused ones: dropped) and
    ``head`` marks the first leaf of every node.
    """
    Ml, Xl, Sl, MHl, lol, hil = leaf
    n0, dtype = Ml.shape[0], Ml.dtype
    i = jnp.arange(n0, dtype=jnp.int32)
    first = jnp.zeros(n, jnp.int32).at[jnp.where(head, node, n)].set(i, mode="drop")
    nleafs = jnp.zeros(n, jnp.int32).at[node].add(1, mode="drop")
    M = jnp.zeros(n, dtype).at[node].add(Ml, mode="drop")
    MH = jnp.zeros(n, dtype).at[node].add(MHl, mode="drop")
    safe = jnp.where(M > 0, M, 1)[:, None]
    ref = Xl[first]
    off = Ml[:, None] * (Xl - ref[node])
    X = ref + jnp.zeros((n, 3), dtype).at[node].add(off, mode="drop") / safe
    terms = Sl + Ml[:, None] * _outer6(Xl - X[node])  # parallel-axis theorem
    S = jnp.zeros((n, 6), dtype).at[node].add(terms, mode="drop")
    lo = jnp.full((n, 3), jnp.inf, dtype).at[node].min(lol, mode="drop")
    hi = jnp.full((n, 3), -jnp.inf, dtype).at[node].max(hil, mode="drop")
    return M, X, S, MH, lo, hi, first, nleafs


def _source_tree(q: Array, m: Array, h: Array, cfg: _Config) -> _Tree:
    """Build the octree of finite sources with non-negative masses.

    Massless particles outside the box of the massive ones are sorted last and
    left out. Those inside stay, so that mass derivatives reach them.
    """
    N = q.shape[0]
    x = lax.stop_gradient(q)
    massive = m != 0
    some = jnp.any(massive)
    box_lo = jnp.min(jnp.where(massive[:, None], x, jnp.inf), axis=0)
    box_hi = jnp.max(jnp.where(massive[:, None], x, -jnp.inf), axis=0)
    box_lo, box_hi = jnp.where(some, box_lo, 0), jnp.where(some, box_hi, 0)
    inside = jnp.all((x >= box_lo) & (x <= box_hi), axis=-1)
    used = massive | (some & inside)
    span = jnp.max(box_hi - box_lo)
    scale = 2**_BITS / jnp.where(span > 0, span, 1)
    key_hi, key_lo = _morton(_grid(x, box_lo, scale))
    key_hi = jnp.where(used, key_hi, jnp.uint32(0xFFFFFFFF))
    order = _lexsort(key_lo, key_hi)
    ps, ms, hs = q[order], m[order], h[order]
    key_hi, key_lo = key_hi[order], key_lo[order]
    n_in = jnp.sum(used, dtype=jnp.int32)

    n0 = _leaf_capacity(N, cfg)
    zero = jnp.zeros(N, jnp.int32)
    start, count, nleaf, depth = _leaves(
        key_hi, key_lo, zero, zero, n_in, n0, cfg.leaf_size
    )
    idx, ok = _slots(start, count, cfg.leaf_size)
    leaf = _leaf_moments(ms[idx], hs[idx], ps[idx], ok)

    # a leaf starts a node at level j if it shares < 3j bits with its neighbour
    i = jnp.arange(n0, dtype=jnp.int32)
    in_use = i < nleaf
    h0, l0 = key_hi[start], key_lo[start]
    common = jnp.concat(
        [
            jnp.full(1, -1, jnp.int32),
            _common_depth(h0[1:], l0[1:], h0[:-1], l0[:-1]),
        ]
    )
    sizes, offs = _level_sizes(n0), _level_offsets(n0)
    heads = [in_use & (common < 3 * j) for j in range(_LEVELS)]
    nodes = [
        jnp.where(in_use, jnp.cumsum(hd, dtype=jnp.int32) - 1, n)
        for hd, n in zip(heads, sizes, strict=True)
    ]
    levels = []
    for j, n in enumerate(sizes):
        moments = _level(leaf, nodes[j], heads[j], n)
        first, nleafs = moments[-2:]
        child, nchild = jnp.zeros(n, jnp.int32), jnp.zeros(n, jnp.int32)
        if j + 1 < _LEVELS:
            c0 = nodes[j + 1][first]
            c1 = nodes[j + 1][first + jnp.maximum(nleafs, 1) - 1]
            child = c0 + offs[j + 1]
            nchild = jnp.where(nleafs > 0, c1 - c0 + 1, 0)
        levels.append((*moments, child, nchild))

    one, none = jnp.ones(n0, jnp.int32), jnp.zeros(n0, jnp.int32)
    levels.insert(0, (*leaf, i, one, none, none))
    M, X, S, MH, lo, hi, first, nleafs, child, nchild = (
        jnp.concat(a) for a in zip(*levels, strict=True)
    )
    H2 = MH / jnp.where(M > 0, M, 1)
    sorted_ = jnp.arange(N, dtype=jnp.int32)
    rank = jnp.zeros(N, jnp.int32).at[order].set(sorted_)
    heads0 = jnp.zeros(N, jnp.int32).at[jnp.where(in_use, start, N)].add(1, mode="drop")
    leaf_of = jnp.where(sorted_ < n_in, jnp.cumsum(heads0, dtype=jnp.int32) - 1, -1)
    return _Tree(
        order, ps, ms, hs, start, count, nleaf,
        M, X, S, H2, lo, hi, first, nleafs, child, nchild,
        key_hi, key_lo, depth, n_in, box_lo, box_hi, rank, leaf_of,
    )  # fmt: skip


def _source_depth(tree: _Tree, hi: Array, lo: Array) -> Array:
    """Return, per key, the depth of the source leaf or empty cell holding it."""
    N = tree.order.shape[0]
    a = jnp.zeros(hi.shape, jnp.int32)
    b = jnp.full(hi.shape, N, jnp.int32)
    for _ in range(N.bit_length()):  # first source key >= (hi, lo)
        mid = a + (b - a) // 2
        km = tree.key_hi[mid]
        less = (km < hi) | ((km == hi) & (tree.key_lo[mid] < lo))
        active = a < b
        a = jnp.where(active & less, mid + 1, a)
        b = jnp.where(active & ~less, mid, b)

    def probe(j: Array, exists: Array) -> tuple[Array, Array]:
        c = _common_depth(tree.key_hi[j], tree.key_lo[j], hi, lo)
        c = jnp.where(exists, c, -1)
        d = tree.depth[j]
        return c, d

    below, above = a > 0, a < tree.n_in
    c0, d0 = probe(jnp.maximum(a - 1, 0), below)
    c1, d1 = probe(jnp.minimum(a, N - 1), above)
    empty = jnp.maximum(c0, c1) + 1
    return jnp.where(below & (c0 >= d0), d0, jnp.where(above & (c1 >= d1), d1, empty))


def _target_leaves(x: Array, ok: Array, tree: _Tree, cfg: _Config) -> _Leaves:
    """Sort the targets and cut them into leaves.

    Targets inside the source box use the source key grid, so their leaves line
    up with the source cells and are no coarser than them. The others are
    grouped by the side(s) of the box they are on, which keeps a leaf's box off
    the sources, and keyed in a logarithmically compressed coordinate, so that
    very distant ones don't cost the rest their resolution. Targets with
    ``ok`` false go last, in no leaf.
    """
    Nt = x.shape[0]
    x = lax.stop_gradient(x)
    span = jnp.max(tree.box_hi - tree.box_lo)
    scale = 2**_BITS / jnp.where(span > 0, span, 1)

    side = jnp.where(x < tree.box_lo, 1, jnp.where(x > tree.box_hi, 2, 0))
    group = (side[:, 0] + 3 * side[:, 1] + 9 * side[:, 2]).astype(jnp.int32)
    group = jnp.where(ok, group, 27)
    half = jnp.where(span > 0, 0.5 * span, 1)
    v = (x - 0.5 * (tree.box_lo + tree.box_hi)) / half
    u = jnp.sign(v) * jnp.log1p(jnp.abs(v))
    outside = ok & (group != 0)
    top = jnp.max(jnp.where(outside[:, None], jnp.abs(u), 0))
    top = jnp.where(top > 0, top, 1)
    cell = jnp.where(
        (group == 0)[:, None],
        _grid(x, tree.box_lo, scale),
        _grid(u, -top, 2 ** (_BITS - 1) / top),
    )
    hi, lo = _morton(cell)
    order = _lexsort(lo, hi, group)
    hi, lo, group = hi[order], lo[order], group[order]

    floor = jnp.where(group == 0, _source_depth(tree, hi, lo), 0)
    n0 = _target_capacity(Nt, tree.order.shape[0], cfg)
    n_valid = jnp.sum(ok, dtype=jnp.int32)
    start, count, nleaf, _ = _leaves(hi, lo, group, floor, n_valid, n0, cfg.leaf_size)
    idx, used = _slots(start, count, cfg.leaf_size)
    p = x[order][idx]
    blo = jnp.min(jnp.where(used[..., None], p, jnp.inf), axis=1)
    bhi = jnp.max(jnp.where(used[..., None], p, -jnp.inf), axis=1)
    return _Leaves(order, start, count, nleaf, blo, bhi)


# ---------------------------------------------------------------------------
# Interaction lists


def _list_capacity(n0: int, cfg: _Config) -> tuple[int, int]:
    """(cells, direct) list lengths; a list can't be longer than the leaf count."""
    return min(cfg.cells, n0), min(cfg.direct, n0)


def _append(
    out: Array, count: Array, values: Array, mask: Array
) -> tuple[Array, Array]:
    """Write ``values[mask]`` to ``out`` from ``count`` on.

    Entries beyond the capacity are not stored; the returned count includes
    them, which is how overflow is detected.
    """
    slot = count + jnp.cumsum(mask, dtype=jnp.int32) - 1
    slot = jnp.where(mask, slot, out.shape[0])  # out of bounds -> not written
    out = out.at[slot].set(values, mode="drop")
    return out, count + jnp.sum(mask, dtype=jnp.int32)


def _accept(tree: _Tree, nodes: Array, tmin: Array, tmax: Array, theta: float) -> Array:
    """Return which of ``nodes`` pass the opening test against a target box."""
    X, lo, hi = tree.X[nodes], tree.lo[nodes], tree.hi[nodes]
    gap = jnp.maximum(jnp.maximum(tmin - X, X - tmax), 0)
    d = jnp.sqrt(jnp.sum(gap * gap, axis=-1))
    size = jnp.max(hi - lo, axis=-1)
    off = X - 0.5 * (lo + hi)
    s = jnp.sqrt(jnp.sum(off * off, axis=-1))
    # size > 0: a zero-size leaf (e.g. one particle) must not accept itself
    return (d >= size / theta + s) & (size > 0)


def _expand_leaves(
    tree: _Tree, nodes: Array, on: Array, size: int
) -> tuple[Array, Array]:
    """Return the leaf ids under ``nodes[on]``, packed into ``size`` slots."""
    n = jnp.where(on, tree.nleafs[nodes], 0)
    slot = jnp.arange(size, dtype=jnp.int32)
    which = jnp.repeat(
        jnp.arange(nodes.shape[0], dtype=jnp.int32), n, total_repeat_length=size
    )
    before = jnp.cumsum(n, dtype=jnp.int32) - n
    leaf = tree.first[nodes[which]] + slot - before[which]
    return leaf, slot < jnp.sum(n, dtype=jnp.int32)


def _sort_nodes(
    tree: _Tree,
    nodes: Array,
    state: tuple[Array, ...],
    box: tuple[Array, Array],
    theta: float,
    width: int,
) -> tuple[Array, ...]:
    """Send each of ``nodes`` (-1: none) to a list or to the nodes to open.

    The lists are the cell list and the direct list. Nodes without mass are
    dropped.
    """
    cells, ncell, direct, ndir = state
    valid = (nodes >= 0) & (tree.lo[nodes, 0] <= tree.hi[nodes, 0])
    acc = valid & _accept(tree, nodes, *box, theta)
    one = valid & (tree.nleafs[nodes] == 1)  # terminal: recorded by leaf id
    leaf = tree.first[nodes]
    cells, ncell = _append(cells, ncell, jnp.where(one, leaf, nodes), acc)
    direct, ndir = _append(direct, ndir, leaf, one & ~acc)
    opened = valid & ~acc & ~one
    if width:
        new, nnew = _append(jnp.full(width, -1, jnp.int32), jnp.int32(0), nodes, opened)
    else:  # deepest level: coincident keys, sum all their leaves directly
        leaves, ok = _expand_leaves(tree, nodes, opened, direct.shape[0] + 1)
        direct, ndir = _append(direct, ndir, leaves, ok)
        new, nnew = nodes[:0], jnp.int32(0)
    return new, cells, ncell, direct, ndir, nnew


def _lists(
    tree: _Tree, tmin: Array, tmax: Array, theta: float, cfg: _Config
) -> tuple[Array, Array, Array]:
    """Return the interaction lists of the target boxes (k, 3).

    Returns cells (k, Kc) node ids, direct (k, Kd) leaf ids, both padded with
    -1, and (k, 3) used lengths: the most nodes opened on one level, the cell
    list and the direct list.
    """
    tree = jax.tree.map(lax.stop_gradient, tree)
    k, n0 = tmin.shape[0], tree.count.shape[0]
    sizes, offs = _level_sizes(n0), _level_offsets(n0)
    widths = [min(n, cfg.frontier) for n in sizes[:-1]] + [0]
    kc, kd = _list_capacity(n0, cfg)

    root = jnp.where(tmin[:, :1] <= tmax[:, :1], offs[0], -1).astype(jnp.int32)
    state: tuple[Array, ...] = (
        jnp.full((k, kc), -1, jnp.int32),
        jnp.zeros(k, jnp.int32),
        jnp.full((k, kd), -1, jnp.int32),
        jnp.zeros(k, jnp.int32),
    )

    def top(
        nodes: Array, s: tuple[Array, ...], lo: Array, hi: Array
    ) -> tuple[Array, ...]:
        return _sort_nodes(tree, nodes, s, (lo, hi), theta, widths[0])

    opened, *rest, peak = jax.vmap(top)(root, state, tmin, tmax)
    state = tuple(rest)

    for width in widths[1:]:

        def one(
            front: Array,
            s: tuple[Array, ...],
            lo: Array,
            hi: Array,
            width: int = width,
        ) -> tuple[Array, ...]:
            child = jnp.arange(8, dtype=jnp.int32)
            ok = (front >= 0)[:, None] & (child < tree.nchild[front][:, None])
            nodes = jnp.where(ok, tree.child[front][:, None] + child, -1).ravel()
            return _sort_nodes(tree, nodes, s, (lo, hi), theta, width)

        def visit(carry: Any, one: Callable[..., Any] = one) -> Any:
            front, s, peak = carry
            front, *s, n = jax.vmap(one)(front, s, tmin, tmax)
            return front, tuple(s), jnp.maximum(peak, n)

        def skip(carry: Any, width: int = width) -> Any:
            return (jnp.full((k, width), -1, jnp.int32), *carry[1:])

        opened, state, peak = lax.cond(
            jnp.any(opened >= 0), visit, skip, (opened, state, peak)
        )
    cells, ncell, direct, ndir = state
    return cells, direct, jnp.stack([peak, ncell, ndir], axis=1)


_STATS = ("frontier", "cells", "direct", "leaves", "target_leaves")


def _capacities(n_s: int, n_t: int, cfg: _Config) -> dict[str, int]:
    """Return the capacity behind every entry of `BarnesHut.stats`."""
    n0 = _leaf_capacity(n_s, cfg)
    cells, direct = _list_capacity(n0, cfg)
    sizes = (cfg.frontier, cells, direct, n0, _target_capacity(n_t, n_s, cfg))
    return dict(zip(_STATS, sizes, strict=True))


# ---------------------------------------------------------------------------
# Evaluation. The pair functions follow `pair_sum`'s contract and are also
# called directly, on broadcast operands, for the plain-JAX path. Frozen
# dataclasses: hashable, so jit caches hit.


@dataclasses.dataclass(frozen=True)
class _PairFn:
    """Plummer pair with softening ``max(h_i, h_j)``.

    ``a = (x, y, z, h, self_index)``, ``b = (x, y, z, h, m, index)``; padded
    sources have ``m = 0`` and index -1. Skipped pairs are masked with a
    double ``where``.
    """

    potential: bool

    def exact_tiles(self, a: Any, bb: int, n: int) -> None:
        del a, bb, n  # masking is by index, in every tile

    def __call__(
        self, a: Any, b: Any, ia: Any, jb: Any, *, exact: bool = True
    ) -> tuple[Array, ...]:
        del ia, jb, exact
        xt, yt, zt, ht, it = a
        xs, ys, zs, hs, ms, js = b
        x, y, z = xs - xt, ys - yt, zs - zt
        r2 = x * x + y * y + z * z
        h = jnp.maximum(ht, hs)
        e2 = h * h
        # A padded slot copies a real source: a pair at zero distance.
        skip = (it == js) | (js == -1) | ((ms == 0) & (r2 + e2 == 0))
        inv = _rsqrt(jnp.where(skip, jnp.ones_like(r2), r2) + e2)
        s = jnp.where(skip, jnp.zeros_like(r2), ms) * inv
        if self.potential:
            return (-s,)
        # m / r^2 times a unit vector: m / r^3 underflows float32 far away
        t = s * inv
        return t * (x * inv), t * (y * inv), t * (z * inv)


@dataclasses.dataclass(frozen=True)
class _CellFn:
    """Monopole and quadrupole of a node.

    ``a = (x, y, z, h, self_index)``, ``b = (X, Y, Z, H2, M, Sxx, Syy, Szz,
    Sxy, Sxz, Syz)``; padded nodes have ``M = 0`` and ``S = 0``. The softening
    is ``max(h_i^2, H2)``.
    """

    potential: bool

    def exact_tiles(self, a: Any, bb: int, n: int) -> None:
        del a, bb, n

    def __call__(
        self, a: Any, b: Any, ia: Any, jb: Any, *, exact: bool = True
    ) -> tuple[Array, ...]:
        del ia, jb, exact
        xt, yt, zt, ht, _ = a
        X, Y, Z, H2, M, Sxx, Syy, Szz, Sxy, Sxz, Syz = b
        x, y, z = xt - X, yt - Y, zt - Z
        x = jnp.where(M == 0, jnp.ones_like(x), x)  # padding: keep r > 0
        inv = _rsqrt(x * x + y * y + z * z + jnp.maximum(ht * ht, H2))
        ux, uy, uz = x * inv, y * inv, z * inv
        sx = Sxx * ux + Sxy * uy + Sxz * uz
        sy = Sxy * ux + Syy * uy + Syz * uz
        sz = Sxz * ux + Syz * uy + Szz * uz
        uSu = ux * sx + uy * sy + uz * sz
        tr = Sxx + Syy + Szz
        w = inv * inv
        if self.potential:
            return (-inv * (M + 0.5 * (3 * uSu - tr) * w),)
        radial = M + (7.5 * uSu - 1.5 * tr) * w
        c = 3 * w
        return (
            (c * sx - radial * ux) * w,
            (c * sy - radial * uy) * w,
            (c * sz - radial * uz) * w,
        )


def _tile_width(cfg: _Config, dtype: Any) -> int:
    """Target slots per leaf: whole Pallas target tiles, else ``leaf_size``."""
    if not cfg.pallas:
        return cfg.leaf_size
    block = _default_launch(dtype, interpret=cfg.interpret).block_a
    return -(-cfg.leaf_size // block) * block


def _sum(fn: Any, a: tuple[Array, ...], b: tuple[Array, ...], cfg: _Config) -> Array:
    """``fn`` summed over sources: (Q, T) targets, (Q, K) sources -> (Q, T, n)."""
    if cfg.pallas:
        launch = _default_launch(a[0].dtype, interpret=cfg.interpret)
        out = pair_sum(fn, a, b, launch)
    else:
        cols = tuple(x[:, :, None] for x in a)
        rows = tuple(x[:, None, :] for x in b)
        out = [jnp.sum(t, axis=2) for t in fn(cols, rows, None, None)]
    return jnp.stack(out, axis=-1)


def _sources(tree: _Tree, direct: Array, size: int) -> Array:
    """Expand source leaves (D,) to ``size`` packed sorted particle indices."""
    on = direct >= 0
    k = jnp.where(on, direct, 0)
    n = jnp.where(on, tree.count[k], 0)
    slot = jnp.arange(size, dtype=jnp.int32)
    which = jnp.repeat(
        jnp.arange(direct.shape[0], dtype=jnp.int32), n, total_repeat_length=size
    )
    before = jnp.cumsum(n, dtype=jnp.int32) - n
    j = tree.start[k[which]] + slot - before[which]
    return jnp.where(slot < jnp.sum(n, dtype=jnp.int32), j, -1)


def _tiers(cap: int, first: int) -> tuple[int, ...]:
    """Return static list lengths from ``first`` to ``cap``, `_GROWTH` apart."""
    out = []
    while first < cap:
        out.append(first)
        first = -(-int(first * _GROWTH) // 64) * 64
    return (*out, cap)


def _switch(
    length: Array, sizes: tuple[int, ...], run: Callable[[int], Array], zero: Array
) -> Array:
    """``run(size)`` with the shortest static ``size`` that holds ``length``."""
    tier = jnp.sum(length > jnp.array(sizes, jnp.int32), dtype=jnp.int32)
    tier = jnp.minimum(tier, len(sizes) - 1)  # overflow: flagged by the caller
    out: Array = lax.switch(
        jnp.where(length > 0, tier + 1, 0),
        # checkpoint: otherwise reverse mode allocates every branch's residuals,
        # including the capacity-sized one
        [lambda: zero] + [jax.checkpoint(ft.partial(run, z)) for z in sizes],
    )
    return out


def _chunk(
    tree: _Tree,
    a: tuple[Array, ...],
    cells: Array,
    direct: Array,
    cfg: _Config,
    *,
    potential: bool,
) -> Array:
    """Return the sums (Q, T, n) over the lists of targets ``a``, each (Q, T)."""
    N = tree.order.shape[0]
    ncell = jnp.max(jnp.sum(cells >= 0, axis=1, dtype=jnp.int32))
    count = jnp.where(direct >= 0, tree.count[direct], 0)
    nsrc = jnp.max(jnp.sum(count, axis=1, dtype=jnp.int32))
    zero = jnp.zeros((*a[0].shape, 1 if potential else 3), a[0].dtype)

    def multipoles(size: int) -> Array:  # lists are packed from the front
        k = cells[:, :size]
        on = k >= 0
        k = jnp.where(on, k, 0)
        b = (
            *(tree.X[k, n] for n in range(3)),
            tree.H2[k],
            jnp.where(on, tree.M[k], 0),
            *(jnp.where(on, tree.S[k, n], 0) for n in range(6)),
        )
        return _sum(_CellFn(potential), a, b, cfg)

    def particles(size: int) -> Array:
        j = jax.vmap(lambda d: _sources(tree, d, size))(direct)
        on = j >= 0
        k = jnp.where(on, j, 0)
        b = (
            *(tree.pos[k, n] for n in range(3)),
            tree.h[k],
            jnp.where(on, tree.mass[k], 0),
            jnp.where(on, tree.order[k], -1),
        )
        return _sum(_PairFn(potential), a, b, cfg)

    cell_cap, direct_cap = cells.shape[1], direct.shape[1]
    src_cap = min(direct_cap * cfg.leaf_size, N)
    far = _switch(ncell, _tiers(cell_cap, _CELL_TIER), multipoles, zero)
    near = _switch(nsrc, _tiers(src_cap, _SRC_TIER), particles, zero)
    return far + near


def _own(
    tree: _Tree,
    a: tuple[Array, ...],
    ok: Array,
    lo: Array,
    hi: Array,
    direct: Array,
    *,
    potential: bool,
) -> Array:
    """Return the pair term of each target's own source that a cell holds.

    `_PairFn` leaves a target's own source out of the direct sums, but a target
    far from that source meets it in an accepted cell. No cell holding a source
    is accepted while the source lies in the target leaf's box (``lo``, ``hi``;
    ``theta < 2 / sqrt(3)``), so the usual chunk, of targets at their sources,
    skips the search of the direct lists. ``ok`` marks the real target slots.
    """
    N = tree.order.shape[0]
    own = a[4]
    on = ok & (own >= 0) & (own < N)
    r = tree.rank[jnp.where(on, own, 0)]
    leaf = jnp.where(on, tree.leaf[r], -1)
    pos = tuple(tree.pos[r, n] for n in range(3))
    inside = on
    for n, p in enumerate(pos):
        inside = inside & (p >= lo[:, None, n]) & (p <= hi[:, None, n])
    check = (leaf >= 0) & ~inside

    def remove() -> Array:
        listed = jnp.any(direct[:, None, :] == leaf[:, :, None], axis=2)
        mass = jnp.where(check & ~listed, tree.mass[r], 0)
        b = (*pos, tree.h[r], mass, jnp.full_like(own, -2))
        return jnp.stack(_PairFn(potential)(a, b, None, None), axis=-1)

    out: Array = lax.cond(
        jnp.any(check),
        remove,
        lambda: jnp.zeros((*own.shape, 1 if potential else 3), a[0].dtype),
    )
    return out


def _batch_shape(n0: int, cfg: _Config) -> tuple[int, int]:
    """(leaves per chunk, chunks per batch); no more chunks than needed.

    Pallas is faster with more leaves per launch, while XLA's memory grows with
    them.
    """
    Q = cfg.chunk or (256 if cfg.pallas else 64)
    return Q, min(32 if cfg.pallas else 64, -(-n0 // Q))


def _evaluate(
    tree: _Tree,
    leaves: _Leaves,
    targets: tuple[Array, ...],
    cfg: _Config,
    *,
    potential: bool,
) -> tuple[Array, Array]:
    """Return the sums (Nt, n) in input order and the maximum used lengths.

    ``targets`` are the columns of `_PairFn`'s ``a``, in the sorted order.
    """
    Nt, n0 = leaves.order.shape[0], leaves.count.shape[0]
    n_out = 1 if potential else 3
    dtype = targets[0].dtype
    T = _tile_width(cfg, dtype)
    # sized for the usual number of leaves, not for all `n0` slots: lists are
    # built for every slot of a batch, and batches past `nleaf` are skipped
    Q, m = _batch_shape(_leaf_capacity(Nt, cfg), cfg)
    L = Q * m

    def batch(first: Array) -> tuple[Array, Array]:
        """Return the sums of the leaves first .. first + L - 1, from their lists."""
        t = first + jnp.arange(L, dtype=jnp.int32)
        real = t < n0
        t = jnp.where(real, t, 0)
        cells, direct, used = _lists(tree, leaves.lo[t], leaves.hi[t], cfg.theta, cfg)
        cells = jnp.where(real[:, None], cells, -1)
        direct = jnp.where(real[:, None], direct, -1)

        def chunk(args: tuple[Array, ...]) -> Array:
            k, t, c, d = args

            def run() -> Array:
                idx, ok = _slots(leaves.start[t], leaves.count[t], T)
                a = tuple(x[idx] for x in targets)
                out = _chunk(tree, a, c, d, cfg, potential=potential)
                box = leaves.lo[t], leaves.hi[t]
                return out - _own(tree, a, ok, *box, d, potential=potential)

            out: Array = lax.cond(
                first + k * Q < leaves.nleaf,
                run,
                lambda: jnp.zeros((Q, T, n_out), dtype),
            )
            return out

        parts = (x.reshape((m, Q) + x.shape[1:]) for x in (t, cells, direct))
        out = lax.map(jax.checkpoint(chunk), (jnp.arange(m, dtype=jnp.int32), *parts))
        return out.reshape(L, T, n_out), jnp.max(used, axis=0)

    def guarded(first: Array) -> tuple[Array, Array]:
        out: tuple[Array, Array] = lax.cond(
            first < leaves.nleaf,
            lambda: batch(first),
            lambda: (jnp.zeros((L, T, n_out), dtype), jnp.zeros(3, jnp.int32)),
        )
        return out

    firsts = jnp.arange(-(-n0 // L), dtype=jnp.int32) * L
    out, used = lax.map(jax.checkpoint(guarded), firsts)
    out = out.reshape(-1, T, n_out)[:n0]
    idx, ok = _slots(leaves.start, leaves.count, T)
    dst = jnp.where(ok, leaves.order[idx], Nt).ravel()  # Nt -> dropped
    total = (
        jnp.zeros((Nt, n_out), dtype).at[dst].set(out.reshape(-1, n_out), mode="drop")
    )
    return total, jnp.max(used, axis=0)


# ---------------------------------------------------------------------------
# Forces


@jax.custom_jvp
def _invalid_term(invalid: Array, inputs: Array) -> Array:
    """NaN if ``invalid``, else 0, to add to a result.

    ``inputs`` is the sum of everything the result depends on. An invalid result
    has NaN derivatives in all of it, including particles that a truncated tree
    left out; a valid one gets exactly zero from here.
    """
    return jnp.where(invalid, jnp.nan, jnp.zeros_like(inputs))


@_invalid_term.defjvp
def _invalid_term_jvp(
    primals: tuple[Array, Array], tangents: tuple[Any, Array]
) -> tuple[Array, Array]:
    (invalid, inputs), (_, t) = primals, tangents
    # two `where`s: the transpose of one alone would give 0 * NaN when valid
    scale = jnp.where(invalid, jnp.nan, jnp.zeros_like(t))
    return _invalid_term(invalid, inputs), jnp.where(invalid, scale * t, 0)


# Targets farther than this many length units from the centre of mass see a
# point mass: the next term of the expansion is below 1e-14 of it.
_FAR = 2.0**24
# The largest softening of a massive source, in sizes, that narrow sums can
# hold with every target up to `_FAR` softenings away still in range.
_SOFT = 2.0**30
# A target softening, in length units, from which float32's 1 / h^3 is zero.
_WIDE = 2.0**52


def _point_mass(
    d: Array,
    shift: Array,
    mass: Array,
    ht: Array,
    big: Array,
    wide: Array,
    *,
    potential: bool,
) -> tuple[Array, Array]:
    """Return the far rows, and a point mass's results there.

    A row is far if ``d`` (N, 3) is longer than ``big`` or its softening
    ``ht`` (N,) is larger than ``wide``. The results are the potentials (N, 1)
    or accelerations (N, 3) at ``d`` of ``mass`` (N, 1) at ``-shift`` (N, 3)
    with softening ``ht``, without ``G``, and zero in the other rows. The norm
    is taken after dividing by the largest term, so it can't overflow.
    """
    x = lax.stop_gradient(d)
    e = lax.stop_gradient(ht)[:, None]
    top = jnp.max(jnp.abs(x), axis=1, keepdims=True)
    top = jnp.where(top > 0, top, 1)  # a constant: nothing depends on it
    far = jnp.sum((x / top) ** 2, axis=1, keepdims=True) > (big / top) ** 2
    far = far | (e > wide)
    top = jnp.maximum(top, jnp.where(jnp.isfinite(e), e, 0))
    # all four `where`s: the other rows give no NaN derivative
    part = jnp.where(far, (d + shift) / top, 1)
    soft = jnp.where(far, ht[:, None], 0) / top
    norm = jnp.sqrt(jnp.sum(part * part, axis=1, keepdims=True) + soft * soft)
    inv = 1 / top / norm  # 1 / sqrt(r^2 + softening^2)
    mass = jnp.where(far, mass, 0)
    value = -mass * inv if potential else -mass * inv * inv * (part / norm)
    return far[:, 0], jnp.where(far, value, 0)


def _least(x: Array) -> Array:
    """Return the smallest finite value above zero in ``x``, or 0 if none is."""
    least = jnp.min(jnp.where((x > 0) & jnp.isfinite(x), x, jnp.inf))
    return jnp.where(jnp.isfinite(least), least, 0)


def _unit(x: Array) -> Array:
    """Return the power of two just above ``x``, or 1 for zero, as a constant.

    Dividing by it is exact. The exponent is kept within +-1000, so the unit
    and its inverse are finite.
    """
    x = lax.stop_gradient(x)
    return jnp.ldexp(jnp.ones_like(x), jnp.clip(jnp.frexp(x)[1], -1000, 1000))


@ft.partial(jax.jit, static_argnames=("cfg", "potential"))
def _solve(
    sources: Sources,
    targets: Targets,
    G: float | Array,
    *,
    cfg: _Config,
    potential: bool,
) -> tuple[Array, dict[str, Any]]:
    """Return the accelerations (Nt, 3) or potentials (Nt,), and the statistics."""
    _check_inputs("BarnesHut", sources, targets, G)
    out_dtype, q_dtype = _dtypes(sources, targets, PlummerKernel(), potential=potential)
    dtype = jax.dtypes.canonicalize_dtype(cfg.precision)

    ok = jnp.all(jnp.isfinite(targets.q), axis=-1)
    # the widest input dtype: masses or softenings may be wider than positions
    wide = jnp.promote_types(out_dtype, q_dtype)
    qt = jnp.where(ok[:, None], targets.q, 0).astype(wide)
    qs = sources.q.astype(wide)
    m, h = sources.m, sources.h
    fin = jnp.all(jnp.isfinite(qs), axis=-1) & jnp.isfinite(m) & jnp.isfinite(h)
    bad_sources = ~jnp.all(fin) | jnp.any(m < 0)
    qs = jnp.where(fin[:, None], qs, 0)
    m, h = jnp.where(fin & (m >= 0), m, 0), jnp.where(fin, h, 0)
    ht, inside = targets.h, ok
    # An index that names no source is no index. The test is in the index's
    # own dtype, against a bound that fits it: the number of sources may not
    # (int8), and a cast to int32 first would wrap a larger index onto a
    # source. Then the cast, as an unsigned dtype has no -1.
    own = targets.self_index
    if not jnp.issubdtype(own.dtype, jnp.integer):
        own = own.astype(jnp.int32)
    most = jnp.iinfo(own.dtype).max  # type: ignore[no-untyped-call]
    last = min(m.shape[0] - 1, int(most))  # there is a source: the callers check
    named = (own >= 0) & (own <= last)
    own = jnp.where(named, jnp.where(named, own, 0).astype(jnp.int32), -1)
    # the far rows and their results; the tree's unit of the result
    point: tuple[Array, Array, Array] | None = None
    if jnp.dtype(dtype).itemsize < jnp.dtype(wide).itemsize:
        # Recentre before narrowing, as `PallasDirectSum` does.
        w, hw = m.astype(wide), h.astype(wide)
        # The massive sources' box. A massless source outside it has no mass
        # derivative, here as in the tree.
        heavy = w > 0
        top = jnp.max(jnp.where(heavy[:, None], qs, -jnp.inf), axis=0)
        low = jnp.min(jnp.where(heavy[:, None], qs, jnp.inf), axis=0)
        inbox = jnp.all((qs >= low) & (qs <= top), axis=1)
        w = jnp.where(inbox, w, lax.stop_gradient(w))
        wtot = jnp.sum(w)
        mass = _unit(wtot)
        extent = jnp.max(top / 2 - low / 2)  # exactly zero for one point
        # One point is its own centre whatever the masses, and without the
        # mean's rounding error: that would count as a distance where there
        # is none. The weights are in units of `mass`, so nothing overflows.
        wc = jnp.where(extent == 0, lax.stop_gradient(w), w) / mass
        com = jnp.sum(wc[:, None] * qs, 0) / jnp.where(wtot > 0, jnp.sum(wc), 1)
        exact = jnp.where(top == low, top, com)  # also on one axis alone
        com = com + lax.stop_gradient(exact - com)
        com = jnp.where(wtot > 0, com, jnp.median(qs, axis=0))
        lim = jnp.finfo(wide).max  # type: ignore[no-untyped-call]
        d = jnp.clip(qt - com, -lim, lim)  # the difference may have overflowed
        # The narrow dtype can't hold every unit system (metres, kilograms).
        # So the tree works in units of the massive sources' size and mass.
        # Powers of two: nothing is rounded, and the tree is the same in any
        # units. The size is half the longest side of their box or their
        # smallest softening, whichever is larger: no pair of them is
        # effectively closer. If both are zero the sources are a point with
        # an unsoftened particle. The size is then the first of these that
        # is not zero: their smallest softening that is, the median distance
        # of the targets away from them, the smallest softening there is.
        soft = _least(jnp.where(heavy, hw, 0))
        size = jnp.where(jnp.any(heavy & (hw <= 0)), 0, soft)
        size = jnp.maximum(extent, size)
        size = jnp.where(size > 0, size, soft)
        dist = jnp.max(jnp.abs(d), axis=1)
        reach = jnp.nanmedian(jnp.where(ok & (dist > 0), dist, jnp.nan))
        size = jnp.where(size > 0, size, reach)  # NaN if there is none
        soft = _least(jnp.concatenate([hw, ht.astype(wide)]))
        size = jnp.where(size > 0, size, soft)
        length = _unit(jnp.where(size > 0, size, 0))
        # A massive source's softening that the narrow dtype can't hold next
        # to the system's size.
        hmax = jnp.max(jnp.where(heavy, hw, 0))
        bad_sources = bad_sources | (hmax > _SOFT * jnp.where(size > 0, size, 1))
        # From `_FAR` lengths on the sources are a point mass to rounding,
        # and the narrow dtype starts to lose the derivatives (powers of
        # 1 / r) to underflow. A target out there gets the point mass's
        # result in the wide dtype, and no leaf. It must also be that far
        # from the largest softening, which then counts for nothing; only
        # the target's own softening is left. So does a target with a
        # softening of `_WIDE` lengths, wherever it is: no source's is
        # larger, and the sources' extent is nothing next to it. A target's
        # own source is left out: the rest is `wtot - w_own`, centred
        # `shift` from `com` (exact unless that source holds nearly all the
        # mass).
        k = jnp.maximum(own, 0)
        w_own = jnp.where(own >= 0, w[k], 0)[:, None]
        rest = wtot - w_own
        shift = jnp.where(rest > 0, w_own / jnp.where(rest > 0, rest, 1), 0)
        shift = shift * jnp.where(own[:, None] >= 0, qs[k] - com, 0)
        far, value = _point_mass(
            d,
            shift,
            rest,
            ht.astype(wide),
            _FAR * jnp.maximum(length, hmax),
            _WIDE * length,
            potential=potential,
        )
        gain = mass / length if potential else mass / length / length
        point, inside = (far, value, gain), ok & ~far
        com = lax.stop_gradient(com)  # the tree's results don't depend on it
        qt = jnp.where(far[:, None], 0, (qt - com) / length)
        qs, m = (qs - com) / length, m.astype(wide) / mass
        h, ht = hw / length, ht.astype(wide) / length
    qt, qs, m, h = (x.astype(dtype) for x in (qt, qs, m, h))
    # A softening whose square the sums can't hold: bad on a massive source.
    # A massless one's only enters its own mass derivative, and is clipped.
    cap = jnp.sqrt(jnp.finfo(dtype).max) / 4  # type: ignore[no-untyped-call]
    bad_sources = bad_sources | jnp.any((m > 0) & (h > cap))
    h = jnp.where(m > 0, h, jnp.minimum(h, cap))

    tree = _source_tree(qs, m, h, cfg)
    leaves = _target_leaves(qt, inside, tree, cfg)
    order = leaves.order
    columns = (
        *(qt[order, n] for n in range(3)),
        ht.astype(dtype)[order],
        own[order],
    )
    out, used = _evaluate(tree, leaves, columns, cfg, potential=potential)

    used_all = {
        "frontier": used[0],
        "cells": used[1],
        "direct": used[2],
        "leaves": tree.nleaf,
        "target_leaves": leaves.nleaf,
    }
    capacity = _capacities(sources.q.shape[0], targets.q.shape[0], cfg)
    overflow = {k: used_all[k] > capacity[k] for k in capacity}
    invalid = bad_sources | jnp.any(jnp.stack(list(overflow.values())))
    stats = {
        "invalid": invalid,
        "bad_sources": bad_sources,
        "overflow": overflow,
        "used": used_all,
    }

    inputs = jnp.asarray(
        G
        + sum(
            jnp.sum(x) for x in (sources.q, sources.m, sources.h, targets.q, targets.h)
        )
    )

    def adjust(x: Array) -> Array:  # in the result's wider dtype
        if point is not None:
            far, value, gain = point  # `value` is without G, `x` with it
            x = jnp.where(far[:, None], G * value, x * gain).astype(x.dtype)
        return x + _invalid_term(invalid, inputs.astype(x.dtype))

    out = _finish(out, G, ok, out_dtype, adjust)
    return (out[:, 0] if potential else out), stats


def _is_int(v: Any, low: int) -> bool:
    """Whether ``v`` is an integer, not a bool, of at least ``low``."""
    return isinstance(v, int) and not isinstance(v, bool) and v >= low


def _is_positive(v: Any) -> bool:
    """Whether ``v`` is a positive finite number, not a bool."""
    number = isinstance(v, numbers.Real) and not isinstance(v, bool)
    return number and 0 < v < math.inf


def _plain(v: Any) -> Any:
    """Return a NumPy scalar as a Python one: equinox warns of it in a static field."""
    return v.item() if isinstance(v, np.generic) else v


class BarnesHut(AbstractForceBackend):
    """Octree gravity with monopoles and quadrupoles, for large particle numbers.

    A node is accepted by a target leaf when the distance from the leaf's box to
    the node's centre of mass is at least ``size / theta + s``, with ``size``
    the longest side of the node's box and ``s`` the offset of the centre of
    mass from the box centre. Targets need not be the sources.

    The softening is per particle: ``max(h_i, h_j)`` between pairs, and
    ``max(h_i^2, <h^2>)`` against a node, with the mass-weighted mean over the
    node. The mean is exact for equal softenings. It costs accuracy, in
    values and derivatives, where a node is accepted closer than the
    softening of some of its particles and others have a far smaller one. In
    a Gaussian cloud of 5e5 particles, half with softening 0.01 of its scale
    and half with 0.1, the 99th-percentile error is the 1e-3 of equal
    softenings; with 0.3 it is 2e-2 and with 1 it is 0.2, on the particles
    with the small softening. A single source with a softening far beyond a
    target's distance can remove its whole node's force there, in any
    precision; `stats` flags it only if the softening is too large for the
    sums (below).
    Only `PlummerKernel` is supported, and masses and softenings must be
    non-negative. Sources with zero mass exert nothing. Their mass derivative
    is approximate, and without meaning if their softening is far larger than
    their node (it grows as the softening squared). It is zero for one
    outside the box of the massive particles or, near a target, in a leaf
    that holds no mass.

    The tree and interaction lists are fixed under differentiation; values
    differentiate in the source positions, masses and softenings and the target
    positions and softenings.

    Every list has a static capacity. If one overflows, or a source is not
    finite or has a negative mass, every result (and derivative) is NaN;
    `stats` says which, at the cost of one potential evaluation.
    ``leaf_factor`` and ``leaf_floor`` set the number of leaf slots,
    ``leaf_factor * N / leaf_size + leaf_floor``. Two known limits. A few
    targets spread across a face of the sources' bounding box and very close
    to it can overflow ``frontier`` or ``direct`` when the sources are dense
    there; raise them. Many clumps of a few times ``leaf_size`` particles or
    fewer are cut into more leaves than there are slots; raise
    ``leaf_factor``.

    Three kinds of input give other results than `DirectSum`. A source with a
    negative mass, or with a softening that is infinite or, if it has mass,
    too large for the sums (it would make a node's softening infinite), makes
    every result NaN, where `DirectSum`'s are finite. Too large means more
    than about 1e153 for float64 sums and 1e18 for float32 sums, and for
    float32 sums of float64 inputs more than about 1e9 times the system's
    size (below). A target at the exact position of a massless source that is
    not its own (``self_index``), both with zero softening, skips that pair
    and stays finite, where `DirectSum` gives NaN.

    The first call for a given set of array shapes compiles, which takes tens
    of seconds at large N. For a batch of systems use `jax.lax.map`: under
    `jax.vmap` every list length and every skipped batch is evaluated, which
    takes many times the time and memory.

    ``precision`` is the dtype of the tree and the sums (``"float64"`` means
    float32 when x64 is off); the result has `DirectSum`'s dtype. It defaults
    to ``"float32"``, unlike `PallasDirectSum`, whose default ``None`` (the
    positions' dtype) is not accepted here.

    float32 sums of float64 inputs are taken about the sources' centre of
    mass, in units of the massive sources' size and total mass, so the unit
    system does not matter. The size is half the longest side of their box,
    or their smallest softening if that is larger. For sources at one point
    with an unsoftened one among them it is their smallest softening that is
    not zero, else the median distance of the targets away from them, else
    the smallest softening that is not zero of any source or target. The
    sums still drop accuracy that the inputs carry and that
    `PallasDirectSum`'s default keeps. Use ``precision="float64"`` in these
    cases:

    - Groups of particles much farther apart than their size (say 1e-3 across
      and 1e4 apart) lose their internal forces.
    - Unsoftened particles closer together than about 1e-7 of their distance
      from the centre of mass can land on one float32 position, which gives
      NaN or infinity. So does any pair closer, softening included, than
      about 1e-19 sizes, and its derivatives from about 1e-10.
    - A target away from its own source, when that source holds more than
      about 1e4 times the other sources' mass, loses digits: the source's
      term is taken out of its node's sum.
    - A potential, acceleration or derivative below about 1e-38 in those
      units is lost, and so is one with a term that small on the way: with a
      target softening above about 1e8 sizes, the derivative in it. The mass
      derivative of a source with less than about 1e-12 of the total mass is
      rounding noise.
      Tangents and cotangents pass through float32 in those units too:
      scale them, or the loss, to the system, or use ``precision="float64"``.

    A target farther than about 2e7 sizes from the centre of mass, and than
    2e7 times the largest softening of a massive source, gets the result of
    the sources as one point mass with the target's softening, computed in
    float64: the sources are that to rounding, and float32 would lose the
    derivatives to underflow. So does a target with a softening above about
    1e16 sizes, wherever it is. The target's own source is left out, as
    everywhere. The derivatives are the point mass's: in the sources'
    softenings they are zero, and all of the softening's is the target's.
    Between the two distances, which differ only if a softening is far larger
    than the system, float32 loses derivatives from about 1e9 sizes.

    ``evaluation`` picks the sums: ``"xla"`` (plain JAX), ``"pallas"``
    (`pair_sum` kernels) or ``"auto"``, which is ``"pallas"`` on GPU and TPU
    and ``"xla"`` elsewhere. Off GPU and TPU, ``"pallas"`` runs the plain JAX
    sums too, unless ``interpret=True``. That runs the kernels in the Pallas
    interpreter on any platform, as in `PallasDirectSum`: for tests, and very
    slow. ``"auto"`` never interprets.

    ``leaf_size`` is the most particles in a leaf. Per target leaf,
    ``frontier`` is the most nodes opened on one level, ``cells`` the longest
    list of accepted nodes and ``direct`` the longest list of source leaves
    summed directly. ``chunk`` is the number of target leaves per evaluation
    (``None`` picks it by ``evaluation``); fewer take less memory and are a
    little slower.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import galax.nbody as gn
    >>> q = jnp.array([[0.0, 0, 0], [2, 0, 0]])
    >>> s = gn.Sources(q=q, m=jnp.ones(2), h=jnp.zeros(2))
    >>> t = gn.Targets(q=s.q, h=s.h, self_index=jnp.arange(2))
    >>> b = gn.BarnesHut(evaluation="xla")
    >>> b.potential(b.prepare(s), t, G=1.0)
    Array([-0.5, -0.5], dtype=float64)

    """

    theta: float = eqx.field(default=0.6, static=True, converter=_plain)
    precision: str = eqx.field(default="float32", static=True)
    kernel: AbstractSofteningKernel = eqx.field(default=PlummerKernel(), static=True)
    evaluation: str = eqx.field(default="auto", static=True)
    interpret: bool = eqx.field(default=False, static=True)
    leaf_size: int = eqx.field(default=64, static=True, converter=_plain)
    frontier: int = eqx.field(default=256, static=True, converter=_plain)
    cells: int = eqx.field(default=8192, static=True, converter=_plain)
    direct: int = eqx.field(default=2048, static=True, converter=_plain)
    leaf_factor: float = eqx.field(default=3.0, static=True, converter=_plain)
    leaf_floor: int = eqx.field(default=128, static=True, converter=_plain)
    chunk: int | None = eqx.field(default=None, static=True, converter=_plain)

    def __check_init__(self) -> None:
        # from 2 / sqrt(3) on, a node containing the target could be accepted
        if not 0 < self.theta < 1.15:
            msg = f"theta must lie in (0, 1.15), got {self.theta!r}"
            raise ValueError(msg)
        if self.precision not in ("float32", "float64"):
            msg = f"precision must be 'float32' or 'float64', got {self.precision!r}"
            raise ValueError(msg)
        if type(self.kernel) is not PlummerKernel:
            msg = f"BarnesHut supports only PlummerKernel, got {self.kernel!r}"
            raise ValueError(msg)
        if self.evaluation not in ("auto", "pallas", "xla"):
            msg = (
                f"evaluation must be 'auto', 'pallas' or 'xla', got {self.evaluation!r}"
            )
            raise ValueError(msg)
        ints = ("leaf_size", "frontier", "cells", "direct")
        chunk = self.chunk is None or _is_int(self.chunk, 1)
        valid = {
            "interpret": (isinstance(self.interpret, bool), "a bool"),
            **{n: (_is_int(getattr(self, n), 1), "a positive int") for n in ints},
            "leaf_factor": (_is_positive(self.leaf_factor), "a positive number"),
            "leaf_floor": (_is_int(self.leaf_floor, 0), "a non-negative int"),
            "chunk": (chunk, "None or a positive int"),
        }
        for name, (ok, what) in valid.items():
            if not ok:
                msg = f"{name} must be {what}, got {getattr(self, name)!r}"
                raise ValueError(msg)

    def _config(self) -> _Config:
        """Return the settings, with the platform.

        The platform is part of the jit cache key: a trace made for one
        backend is not reused on another.
        """
        platform = jax.default_backend()
        interpret = self.interpret and self.evaluation == "pallas"
        pallas = interpret or (self.evaluation != "xla" and platform in ("gpu", "tpu"))
        return _Config(
            theta=self.theta,
            precision=self.precision,
            platform=platform,
            pallas=pallas,
            interpret=interpret,
            leaf_size=self.leaf_size,
            frontier=self.frontier,
            cells=self.cells,
            direct=self.direct,
            leaf_factor=self.leaf_factor,
            leaf_floor=self.leaf_floor,
            chunk=self.chunk,
        )

    def prepare(self, sources: Sources) -> Sources:
        """Return ``sources`` unchanged; the tree is built at evaluation."""
        return sources

    def _run(
        self, s: Sources, t: Targets, G: float | Array, *, potential: bool
    ) -> Array:
        _check_inputs("BarnesHut", s, t, G)  # also when nothing is built
        if 0 in (s.q.shape[0], t.q.shape[0]):
            fb = DirectSum(kernel=self.kernel, grad=self.grad)
            return (fb.potential if potential else fb.accelerations)(s, t, G=G)
        cfg = self._config()

        def fn(s: Sources, t: Targets) -> Array:
            with jax.numpy_dtype_promotion("standard"):  # also under "strict"
                out: Array = _solve(s, t, G, cfg=cfg, potential=potential)[0]
            return out

        out: Array = self.grad.apply(fn, s, t)
        return out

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

    def stats(self, prepared: Sources, targets: Targets) -> dict[str, Any]:
        """Return whether a call is invalid, and each capacity against its use.

        ``"used"`` and ``"capacity"`` hold the most nodes opened on one level
        (``frontier``), the longest cell and direct lists of any target leaf,
        and the source and target leaf counts. The capacities are Python ints;
        a list capacity is at most the number of source leaf slots. With no
        sources or no targets nothing is built or checked: the flags are False
        and the used counts zero.
        """
        cfg = self._config()
        n_s, n_t = prepared.q.shape[0], targets.q.shape[0]
        capacity = {"capacity": _capacities(n_s, n_t, cfg)}
        if 0 in (n_s, n_t):
            no, zero = jnp.zeros((), bool), jnp.zeros((), jnp.int32)
            return {
                "invalid": no,
                "bad_sources": no,
                "overflow": dict.fromkeys(_STATS, no),
                "used": dict.fromkeys(_STATS, zero),
            } | capacity
        prepared, targets = jax.tree.map(lax.stop_gradient, (prepared, targets))
        with jax.numpy_dtype_promotion("standard"):
            out = _solve(prepared, targets, 1.0, cfg=cfg, potential=True)
        stats: dict[str, Any] = out[1] | capacity
        return stats
