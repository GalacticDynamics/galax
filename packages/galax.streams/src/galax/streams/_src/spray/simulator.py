"""The spray-stream simulator: run modes, result and `SpraySimulator`."""

__all__ = [
    "Copies",
    "PerParticle",
    "SharedTrack",
    "SprayResult",
    "SpraySimulator",
    "WholeStream",
    "to_mockstream",
]

import operator
import warnings
from dataclasses import KW_ONLY
from itertools import pairwise

from collections.abc import Callable
from jaxtyping import Array, PRNGKeyArray
from typing import Any, TypeAlias

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import jaxmore.loop_strategies as lstrat
from plum import dispatch

import diffraxtra as dfxtra
import unxt as u

import galax.coordinates as gc
import galax.fields as gf
import galax.potential as gp
from .df import AbstractKinematicDF, Chen2024DF, sample_releases
from .fields import _CopiesField, _TrackField, _WholeStreamField
from .schedule import Times, Uniform
from .solve import (
    _states_at,
    default_solver,
    host_terms,
    is_lattice,
    progenitor_states,
    solve_on,
)
from .track import make_track
from galax.streams._src.mockstream.arm import MockStreamArm
from galax.streams._src.mockstream.core import MockStream

ProgenitorPotential: TypeAlias = (
    gp.AbstractPotential | Callable[[Array], gp.AbstractPotential] | None
)


class WholeStream(eqx.Module):
    """Integrate the whole stream and the progenitor as one system.

    One progenitor shared by every tracer. An implicit solver's Newton solve is
    dense in the whole stream, so there `PerParticle` is much cheaper for more
    than a few releases.

    The state holds the progenitor and every tracer. A tracer is frozen at its
    release state until its release time, then moves in the host plus the
    progenitor potential centred on the progenitor row. With fixed steps, it is
    one solve over the schedule's grid, in which each tracer's steps have zero
    length until its release; the step that ends at the release computes the
    force at the release state, so the first step after it uses that force too.
    With an adaptive controller, each stretch between consecutive release times
    is its own solve, so a tracer's first step uses the force at its release
    state.

    With an adaptive controller, diffrax's default error norm is the RMS over
    the whole state, frozen tracers included. So one particle's error can reach
    about ``sqrt(N)`` times the tolerance for ``N`` rows. Pass a max norm to the
    controller (``diffrax.PIDController(..., norm=optimistix.max_norm)``) if the
    tolerance should hold per particle.
    """


class SharedTrack(eqx.Module):
    """Per-particle progenitor model: one shared track of the progenitor.

    One progenitor shared by every particle, like `WholeStream`: exact at the
    lattice points with `Leapfrog` (a fixed-step Runge-Kutta solver's stages
    read the Hermite interpolant between knots), Hermite-interpolated between
    knots with an adaptive progenitor solver. The gradient's cost grows with
    ``len(theta)`` (below).

    Every particle feels the progenitor potential centred on the same track:
    the progenitor's orbit from ``progenitor_solver``, Hermite-interpolated
    between knots (its fixed-step lattice, or ``max(20 n_release, 2**14)``
    uniform knots of an adaptive solve; with `Times`, ``n_release`` there is
    ``steps + 1``). Gradients use the knots' sensitivity
    ``S`` to ``theta``, the inexact array leaves of ``(w_today, pot,
    schedule)`` that ``wrt`` selects, computed once with `jax.jacfwd`. Under
    `jax.jit` a forward-only run never computes ``S``: nothing uses it, so XLA
    drops it as dead code.

    ``S`` takes one tangent progenitor solve per entry of ``theta`` and holds
    ``(n_knots, 6, len(theta))`` floats, so the gradient's cost and memory grow
    with ``len(theta)``. A host with many parameters (a multipole expansion
    has thousands) can restrict ``theta`` with ``wrt``.

    With a `Times` schedule the knots are on its uniform lattice
    (`Times.uniform`), not on the merged grid of the release times, so
    ``theta`` holds that schedule's ``t_age`` and ``t1`` and ``wrt`` is given
    it as ``schedule``. With fixed steps that orbit is a separate solve along
    the lattice, which differs from the merged-grid orbit the releases come
    from by the two discretizations' difference.

    An adaptive ``progenitor_solver`` makes ``S`` costly: it takes
    ``len(theta)`` tangent solves through `jax.jacfwd`, each running the
    adaptive solver over every knot, so its cost is many adaptive progenitor
    solves and grows with the knot count. A fixed-step ``progenitor_solver``
    avoids this.

    First derivatives are exact. Second derivatives through the track are not:
    its sensitivity is held constant, so the track's own curvature in those
    inputs is dropped.

    Parameters
    ----------
    wrt : Callable | None
        Like `equinox.tree_at`'s ``where``: called with the call's
        ``(w_today, pot, schedule)``, it returns the leaves or subtrees to
        differentiate, e.g. ``lambda w, pot, s: (w, pot["halo"].m, s.t_age)``.
        Every inexact array under them goes into ``theta``. `None` (the
        default) means every inexact array leaf. The schedule's inexact
        leaves (``t_age``, ``t1``) are always in ``theta``, whatever ``wrt``
        returns: they move the knot times, so holding the knots' values would
        shift the track spuriously in time. Leaves outside ``theta`` get no
        gradient through the track: the part of their gradient from moving the
        progenitor that the particles orbit is dropped, not approximated.
        Their effect on the release states and on the host's force on the
        particles is kept. The dropped part can dominate: leaving out a host
        mass scale can make its gradient wrong by a large factor, so leave a
        leaf out only if the progenitor's orbit doesn't depend on it.
    """

    wrt: Callable[..., Any] | None = None


class Copies(eqx.Module):
    """Per-particle progenitor model: each particle carries its own copy.

    A copy starts from the progenitor's state at the release (from
    ``progenitor_solver``) and moves with ``solver``. With the same fixed-step
    solver it equals the progenitor to round-off; with different solvers it
    drifts from it by their difference.
    """


class PerParticle(eqx.Module):
    """Integrate each particle from its own release to ``t1``.

    With fixed steps, a particle steps on the schedule's grid from its release
    (for `Times`, the merged grid, like `WholeStream`), and the particles of a
    chunk of releases share one solve (an implicit solver, a
    `diffrax.AbstractImplicitSolver`, solves each particle on its own); an
    adaptive solve is one per particle, from its release time,
    and a failed one gives NaN for its particle.
    ``loop`` (`jaxmore` `VMap` or `Scan`) sets the chunks: `VMap` takes every
    release at once, `Scan` scans over chunks of ``batch_size`` releases (one
    by default; for adaptive steps, vmapped chunks with `jax.lax.map`).
    With fixed steps, a chunk steps over the grid from its band's first
    release, as no-ops before its own releases. A fixed-step `Scan` over more
    than one chunk, on a `Uniform` schedule, groups the chunks in bands, and
    each band solves only the tail of the grid from its first release, so part
    of the early grid is skipped; a `SharedTrack` with a progenitor potential
    keeps one band. `VMap`, a single chunk, `Times` and adaptive solves never
    band, so every chunk steps over the whole grid. With `Leapfrog` use `VMap`
    or a large ``batch_size``: one release per chunk is much slower, and saves
    little gradient memory over a large one (`benchmarks/spray_vs_legacy.py`).
    """

    progenitor: SharedTrack | Copies
    loop: type[lstrat.Scan | lstrat.VMap] = eqx.field(default=lstrat.VMap, static=True)
    batch_size: int | None = eqx.field(
        default=None,
        static=True,
        converter=lambda b: None if b is None else operator.index(b),
    )

    def __check_init__(self) -> None:
        if self.loop not in (lstrat.Scan, lstrat.VMap):
            msg = f"loop must be jaxmore's VMap or Scan, not {self.loop!r}"
            raise TypeError(msg)
        if self.batch_size is not None and (
            self.loop is not lstrat.Scan or self.batch_size < 1
        ):
            msg = (
                "batch_size must be None or a positive int with loop=Scan, "
                f"got {self.batch_size!r} with {self.loop.__name__}"
            )
            raise ValueError(msg)


class SprayResult(eqx.Module):
    """The stream at ``t1``, as raw arrays in the host potential's units.

    ``lead[i]`` and ``trail[i]`` were both released at ``release_times[i]``,
    in the schedule's order (for `Times`, the order of its ``ts``).
    """

    lead: Array  # (n_release, 6)
    trail: Array  # (n_release, 6)
    release_times: Array  # (n_release,)
    progenitor: Array  # (6,), the progenitor at t1
    t1: Array  # ()


class SpraySimulator(eqx.Module):
    """Spray a stellar stream from a progenitor's state today.

    Calling it with ``(key, pot, w_today, Msat, schedule)`` returns a
    `SprayResult`. ``schedule`` is a `Uniform` (releases on a lattice) or a
    `Times` (releases at any times).
    ``w_today`` is the progenitor's state at ``schedule.t1``,
    ``Msat`` a scalar or, with a fixed or no progenitor potential, one mass per
    release. A failed solve gives NaN, for the whole result in `WholeStream`,
    and in `PerParticle` for that particle (for every particle, if the
    progenitor's solve fails); it never raises. Gradients at a
    failed point are not meaningful: some come out NaN and some finite, so
    test the outputs, not the gradients, for failure. ``lead[i]`` and
    ``trail[i]`` share ``release_times[i]``. All inputs and outputs are raw
    arrays in the host potential's units. The call is jitted: pass ``Msat`` as
    a JAX array, since a Python float is static and retraces for each value.

    Gradients: the default adjoint, `diffrax.RecursiveCheckpointAdjoint`,
    supports reverse mode (`jax.grad`). For `jax.jvp` or `jax.jacfwd` use
    `diffrax.ForwardMode` in ``solver`` (and ``progenitor_solver``); it can't
    be reverse-differentiated, and the default adjoint can't be
    forward-differentiated. `diffrax.DirectAdjoint` supports both, e.g. for
    `jax.hessian`, at a higher cost. Second derivatives through a
    `SharedTrack` are not exact.

    Parameters
    ----------
    df : AbstractKinematicDF
        Release distribution, e.g. `Fardal2015DF` or `Chen2024DF`.
    mode : WholeStream | PerParticle
        How the particles are integrated.
    progenitor_potential : AbstractPotential | Callable | None
        The progenitor's potential, centred on it, felt by the particles. A
        callable is given ``Msat`` (a scalar, traced) and returns the potential.
        It must use the host's unit system.
    solver : diffraxtra.DiffEqSolver
        Settings of the stream's solves. A `diffrax.ConstantStepSize`
        controller steps on the schedule's grid (`Uniform`'s lattice, or
        `Times`'s merged grid of lattice points and release times); any other
        is adaptive.
    progenitor_solver : diffraxtra.DiffEqSolver | None
        Settings of the progenitor's orbit in the per-particle modes; `None`
        means ``solver``. `WholeStream` integrates the progenitor with the
        stream, so there it must be `None` or equal to ``solver``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import jax.random as jr
    >>> import galax.potential as gp
    >>> import galax.streams as gs

    A whole stream of 4 releases over 300 Myr, 5 Leapfrog steps apart, in
    kpc, Myr and Msun:

    >>> pot = gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")
    >>> w_today = jnp.array([30.0, 10.0, 20.0, 0.01, -0.15, -0.02])
    >>> schedule = gs.spray.Uniform(jnp.asarray(300.0), 4, 5)
    >>> sim = gs.spray.SpraySimulator(
    ...     gs.spray.Fardal2015DF(), gs.spray.WholeStream()
    ... )
    >>> res = sim(jr.key(0), pot, w_today, jnp.asarray(1e5), schedule)
    >>> res.lead.shape, res.trail.shape
    ((4, 6), (4, 6))
    >>> res.release_times
    Array([-300., -200., -100.,    0.], dtype=float64)

    """

    df: AbstractKinematicDF
    mode: WholeStream | PerParticle
    _: KW_ONLY
    progenitor_potential: ProgenitorPotential = None
    solver: dfxtra.DiffEqSolver = eqx.field(default_factory=default_solver)
    progenitor_solver: dfxtra.DiffEqSolver | None = None

    def __check_init__(self) -> None:
        if self.progenitor_potential is None and isinstance(self.df, Chen2024DF):
            warnings.warn(
                "Chen2024DF without a progenitor_potential is the "
                '"no progenitor" variant of the Chen+24 model; pass e.g. '
                "progenitor_potential=lambda m: PlummerPotential(m_tot=m, "
                'r_s=u.Q(4, "pc"), units=...) for its default model.',
                RuntimeWarning,
                stacklevel=3,  # past equinox's __call__, to the constructor call
            )

    @eqx.filter_jit
    def __call__(
        self,
        key: PRNGKeyArray,
        pot: gp.AbstractPotential,
        w_today: Array,
        Msat: Array,
        schedule: Uniform | Times,
        /,
    ) -> SprayResult:
        return simulate(self, key, pot, w_today, Msat, schedule)


def simulate(
    sim: SpraySimulator,
    key: PRNGKeyArray,
    pot: gp.AbstractPotential,
    w_today: Array,
    Msat: Array,
    schedule: Uniform | Times,
    /,
) -> SprayResult:
    """Sample the releases on the progenitor's orbit and integrate them."""
    w_today = jnp.asarray(w_today, dtype=float)
    # Times has 1-d ts, Uniform a scalar t_age.
    times = schedule.ts if isinstance(schedule, Times) else schedule.t_age
    if (
        jnp.shape(w_today) != (6,)
        or jnp.ndim(times) != int(isinstance(schedule, Times))
        or jnp.ndim(schedule.t1) != 0
    ):
        msg = (
            "w_today must have shape (6,), t1 and t_age be scalars and ts be "
            f"1-d, got w_today {jnp.shape(w_today)}, t1 {jnp.shape(schedule.t1)} "
            f"and t_age or ts {jnp.shape(times)}; vmap over a batch"
        )
        raise ValueError(msg)
    psolver = sim.solver if sim.progenitor_solver is None else sim.progenitor_solver
    orbit = progenitor_states(pot, w_today, schedule, psolver)
    ts = schedule.release_times()
    Ms = jnp.broadcast_to(jnp.asarray(Msat, dtype=float), ts.shape)
    wr = _states_at(*orbit, schedule.release_index())
    xl, vl, xt, vt = sample_releases(sim.df, key, pot, ts, wr[:, :3], wr[:, 3:], Ms)
    pp = sim.progenitor_potential
    if pp is not None and not isinstance(pp, gp.AbstractPotential):
        if jnp.ndim(Msat) != 0:
            msg = (
                "a callable progenitor_potential needs a scalar Msat; pass a "
                "time-dependent potential for a varying mass"
            )
            raise ValueError(msg)
        pp = pp(Msat)
    lead, trail, prog = _evolve(
        sim.mode,
        sim,
        pot,
        pp,
        schedule,
        w_today,
        orbit,
        jnp.concat([xl, vl], axis=-1),
        jnp.concat([xt, vt], axis=-1),
    )
    return SprayResult(lead, trail, ts, prog, jnp.asarray(schedule.t1, dtype=float))


def _segments(ts: Array, t1: Array) -> tuple[Array, Array]:
    """Return the adaptive whole-stream segments ``(grids, on)``.

    One segment between each pair of consecutive sorted release times ``ts``,
    then one to ``t1``: ``grids`` (n, 2) are its ends and ``on`` (n, n) the
    releases made by its start, which move in it.
    """
    u = jnp.sort(ts)
    grids = jnp.stack(
        [u, jnp.concat([u[1:], jnp.asarray(t1, dtype=float)[None]])], axis=1
    )
    # A NaN time gives NaN release states, so NaN rows: solve over zero time,
    # not NaN time.
    grids = jnp.where(jnp.all(jnp.isfinite(grids)), grids, 0.0)
    # By sorted position, not time: of tied releases, only those before a
    # segment's start in ``ts`` order move in it.
    rank = jnp.argsort(jnp.argsort(ts))
    on = rank[None, :] <= jnp.arange(ts.shape[0])[:, None]
    return grids, on


def evolve_whole_stream(
    terms: Any,
    solver: dfxtra.DiffEqSolver,
    w0: Array,
    grids: Array | Uniform,
    active: Array,
    gate: Callable[[dfx.AbstractTerm], Any] | None = None,
) -> Array:
    """Evolve the rows ``w0`` (R, 6) with ``terms`` over the segments ``grids``.

    Segment ``s`` is one solve along ``grids[s]`` (S, L + 1) with the tracers
    ``active[s]`` (S, R - 1) moving and the rest frozen. ``gate`` goes to
    `solve_on`. A fixed-step solve is one segment with every tracer in
    ``active``: its ``gate``, `_Gate`, freezes each row until its release, not
    ``active``; its grid may be a `Uniform` whose leaves have a leading axis
    of 1. If ``w0`` is not finite
    or a segment fails, every row comes out NaN. After that, an adaptive
    solver's later segments span zero time: a NaN state would make it run to
    ``max_steps``.
    """
    split = isinstance(solver.solver, gf.Leapfrog)
    adaptive = not is_lattice(solver)

    def segment(
        carry: tuple[Any, Array], xs: tuple[Any, Array]
    ) -> tuple[tuple[Any, Array], None]:
        y, failed = carry
        grid, on = xs
        if adaptive:
            grid = jnp.where(failed, grid[0], grid)
        y1 = solve_on(solver, terms, y, grid, args={"active": on}, gate=gate)
        bad = jnp.any(~jnp.isfinite(jnp.concat(jax.tree.leaves(y1), axis=None)))
        y1 = jax.tree.map(lambda a, b: jnp.where(bad, a, b), y, y1)
        return (y1, failed | bad), None

    y0: Any = (w0[:, :3], w0[:, 3:]) if split else w0
    bad0 = jnp.any(~jnp.isfinite(w0))
    (y, failed), _ = jax.lax.scan(segment, (y0, bad0), (grids, active))
    w = jnp.concat(y, axis=-1) if split else y
    return jnp.where(failed, jnp.nan, w)


def _reached(t: Array, start: Array) -> Array:
    """Whether index time ``t`` is at or past the grid index ``start``.

    Index times can be off by an ulp, so a time just below ``start`` counts
    as having reached it. The tolerance is far below the steps' fractions of a
    step, which `Tsit5`'s stages sit at.
    """
    return t >= start - 1e-6


class _FromRelease(dfx.AbstractTerm):  # type: ignore[misc]
    """An index-time ``term`` held at the releases' grid indices ``start``.

    ``start`` (B,) is one index per release, the leading axis of the state.
    For a release, every step ``k < start`` has a zero control, in value and
    tangent, so it leaves the state exactly as it is; later steps are the
    plain ``term``'s. Held by index, not time, a release tied with the grid
    point before it never travels the zero step between them, so only the
    particle's own steps carry tangents.

    The field and control are read at the step's own time, shared by every
    release, so work that depends on time alone (the grid lookup, a shared
    track) runs once per step; the field read before ``start`` is multiplied
    by the zero control.
    """

    term: dfx.AbstractTerm
    start: Array

    def vf(self, t: Array, y: Any, args: Any) -> Any:
        return self.term.vf(t, y, args)

    def contr(self, t0: Array, t1: Array, **kwargs: Any) -> Any:  # noqa: ARG002
        return jnp.where(_reached(t0, self.start), self.term.contr(t0, t1), 0.0)

    def prod(self, vf: Any, control: Array) -> Any:
        # One control per release, over the release's (lead, trail, ...) rows.
        return jax.tree.map(
            lambda v: v * control.reshape(control.shape + (1,) * (v.ndim - 1)), vf
        )


def evolve_per_particle(
    terms: Any,
    solver: dfxtra.DiffEqSolver,
    w0: Array,
    i0: Array,
    lattice: Array | Uniform,
    loop: type[lstrat.Scan | lstrat.VMap],
    batch_size: int | None = None,
    release_index: tuple[int, ...] | None = None,
    *,
    max_bands: int,
) -> Array:
    """Evolve each ``w0[i, j]`` (..., 6) alone, from ``lattice[i0[i]]`` to the end.

    ``lattice`` is the grid, an array or a `Uniform` lattice. A fixed-step
    solve steps over the ``lattice`` (static shapes), with
    no-op steps up to index ``i0[i]``, so each particle takes exactly the
    lattice steps from there. Every particle of a band takes the same steps, so each
    chunk of releases (`PerParticle`) is one solve with ``terms`` acting on
    every row; a vmapped solve would keep its gradient's accumulators for the
    closed-over inputs (the host, the lattice) once per particle. An implicit
    solver solves each particle on its own instead, as its Newton solve over a
    chunk would be dense in the whole chunk. With a `Uniform` ``lattice`` and
    its static ``release_index`` (the releases' lattice indices, increasing),
    the chunks are grouped in bands (`_bands`: one, or two if ``max_bands`` is
    above 1), and each band solves only the tail of the lattice from its first
    release,
    so the later chunks skip the steps before them; ``release_index`` must have
    one entry per row of ``i0``. Without ``release_index`` every chunk solves
    the whole ``lattice``. An adaptive solve takes each particle's own steps
    from ``lattice[i0[i]]``, vmapped over ``j`` (lead, trail) and over ``i``
    (`jax.lax.map` for `Scan`).

    A failed adaptive solve gives NaN for its particle only. A non-finite
    ``lattice`` gives NaN for every particle and never raises. An adaptive
    solve of a non-finite ``w0`` or ``lattice`` runs over zero time instead, so
    a bad point never grinds to ``max_steps``.
    """
    split = isinstance(solver.solver, gf.Leapfrog)
    grid = lattice.lattice() if isinstance(lattice, Uniform) else lattice
    ok = jnp.all(jnp.isfinite(grid))

    if is_lattice(solver):
        implicit = isinstance(solver.solver, dfx.AbstractImplicitSolver)

        def chunk(start: int) -> Callable[[Array, Array], Array]:
            def one_chunk(w: Array, i: Array) -> Array:
                gate = lambda x: _FromRelease(x, i)
                y: Any = (w[..., :3], w[..., 3:]) if split else w
                y = solve_on(solver, terms, y, lattice, gate=gate, start=start)
                return jnp.concat(y, axis=-1) if split else y

            # One Newton solve over a chunk would be dense in the whole chunk,
            # so an implicit solver solves each particle on its own (vmapped).
            def one_particle(w: Array, i: Array) -> Array:
                return one_chunk(w[None, None], i[None])[0, 0]

            return (
                jax.vmap(jax.vmap(one_particle, in_axes=(0, None)))
                if implicit
                else one_chunk
            )

        # VMap is one chunk, so it keeps one band: there is no chunk to split off.
        size = (
            (1 if batch_size is None else batch_size)
            if loop is lstrat.Scan
            else i0.shape[0]
        )
        bands: tuple[tuple[int, int, int], ...]
        if release_index is None or not isinstance(lattice, Uniform):
            bands = ((0, i0.shape[0], 0),)
        else:
            bands = _bands(release_index, size, lattice.n_steps(), split=max_bands > 1)
        w = jnp.concat(
            [_chunked(chunk(g), w0[a:b], i0[a:b], size) for a, b, g in bands]
        )
        return jnp.where(ok, w, jnp.nan)

    grid = jnp.where(ok, grid, 0.0)

    def to_end(w: Array, i: Array) -> Array:
        t0 = jnp.where(jnp.all(jnp.isfinite(w)), grid[i], grid[-1])
        y: Any = (w[..., :3], w[..., 3:]) if split else w
        y = solve_on(solver, terms, y, jnp.stack([t0, grid[-1]]))
        return jnp.concat(y, axis=-1) if split else y

    pair = jax.vmap(to_end, in_axes=(0, None))
    if loop is lstrat.Scan:
        w: Array = jax.lax.map(lambda x: pair(*x), (w0, i0), batch_size=batch_size)
    else:
        w = jax.vmap(pair)(w0, i0)
    return jnp.where(ok, w, jnp.nan)


def _bands(
    release_index: tuple[int, ...], size: int, n_steps: int, *, split: bool
) -> tuple[tuple[int, int, int], ...]:
    """Return ``(first, stop, grid_start)`` of each band of chunks of releases.

    A band is the releases ``first:stop`` in order, a whole number of chunks of
    ``size`` (``first % size == 0``), and solves the lattice from index
    ``grid_start``, at most its first release's index. All the chunks are one
    band, as each band is one more solve to compile. With ``split`` and more
    than one chunk, the first band takes the larger half of the chunks and
    solves every step, and the second takes the rest and solves the lattice
    only from its first release. No band is a zero-step solve: the release at
    ``n_steps`` is solved from ``n_steps - 1``.
    """
    n = len(release_index)
    cut = (-(-n // size) + 1) // 2 * size if split else n
    edges = (0, cut, n) if cut < n else (0, n)
    return tuple((a, b, min(release_index[a], n_steps - 1)) for a, b in pairwise(edges))


def _chunked(
    f: Callable[[Array, Array], Array], w: Array, i: Array, size: int
) -> Array:
    """``f(w, i)`` scanned over chunks of ``size`` rows.

    The last chunk is padded with copies of the last row, whose results are
    dropped, so ``f`` is traced once.
    """
    n = i.shape[0]
    if size >= n:
        return f(w, i)
    pad = -n % size
    w, i = (
        jnp.pad(x, [(0, pad)] + [(0, 0)] * (x.ndim - 1), mode="edge") for x in (w, i)
    )
    out: Array = jax.lax.map(
        lambda c: f(*c), (w.reshape(-1, size, *w.shape[1:]), i.reshape(-1, size))
    )
    return out.reshape(-1, *out.shape[2:])[:n]


class _Gate(_FromRelease):
    """An index-time whole-stream term with each row frozen until its release.

    ``start[r]`` is row ``r``'s release grid index (0 for the progenitor row),
    and the row's derivatives are switched off (``args["active"]``) before it.
    The step that ends at a release evaluates the row's force at its release
    state, with the progenitor row at the release time, so `Leapfrog`'s cached
    force is right for the next step: no kick leaks across the release.
    """

    def vf(self, t: Array, y: Any, args: Any) -> Any:  # noqa: ARG002
        return self.term.vf(t, y, {"active": _reached(t, self.start)[1:]})


@dispatch.abstract
def _evolve(mode: Any, *args: Any) -> tuple[Array, Array, Array]:
    """Integrate the release states to ``t1``: ``(lead, trail, progenitor)``."""


@dispatch
def _evolve(
    mode: WholeStream,  # noqa: ARG001
    sim: SpraySimulator,
    pot: gp.AbstractPotential,
    prog_pot: gp.AbstractPotential | None,
    schedule: Uniform | Times,
    w_today: Array,  # noqa: ARG001
    orbit: tuple[Array, Array, Array],
    lead0: Array,
    trail0: Array,
) -> tuple[Array, Array, Array]:
    # The tracers orbit the progenitor row, so it must start from (and its
    # release states come from) the same solver.
    psolver = sim.progenitor_solver
    if (
        psolver is not None
        and psolver is not sim.solver
        and eqx.tree_equal(psolver, sim.solver) is not True
    ):
        msg = (
            "WholeStream integrates the progenitor with the stream: "
            "progenitor_solver must be None or equal to solver"
        )
        raise ValueError(msg)
    n = lead0.shape[0]
    terms = _WholeStreamField(pot, prog_pot).terms(sim.solver)
    gate = None
    if is_lattice(sim.solver):
        # One solve over the grid, each row gated by its release's grid index;
        # the progenitor row starts at the grid's first point.
        idx = schedule.release_index()
        first = jnp.concat([jnp.zeros(1, dtype=idx.dtype), idx, idx])
        gate = lambda x: _Gate(x, first)
        grid = schedule if isinstance(schedule, Uniform) else schedule.grid()
        # One segment: the grid with a leading axis for the scan over segments.
        grids = jax.tree.map(lambda x: jnp.asarray(x)[None], grid)
        on = jnp.ones((1, n), dtype=bool)
    else:
        grids, on = _segments(schedule.release_times(), schedule.t1)
    w = evolve_whole_stream(
        terms,
        sim.solver,
        jnp.concat([_states_at(*orbit, 0)[None], lead0, trail0]),  # at min(ts)
        grids,
        jnp.concat([on, on], axis=1),
        gate,
    )
    return w[1 : n + 1], w[n + 1 :], w[0]


@dispatch
def _evolve(
    mode: PerParticle,
    sim: SpraySimulator,
    pot: gp.AbstractPotential,
    prog_pot: gp.AbstractPotential | None,
    schedule: Uniform | Times,
    w_today: Array,
    orbit: tuple[Array, Array, Array],
    lead0: Array,
    trail0: Array,
) -> tuple[Array, Array, Array]:
    idx = schedule.release_index()
    w0 = jnp.stack([lead0, trail0], axis=1)  # (n, 2, 6)
    if prog_pot is None:  # no progenitor model needed: the host alone
        terms = host_terms(pot, sim.solver)
    elif isinstance(mode.progenitor, Copies):  # rows [particle, copy]
        terms = _CopiesField(pot, prog_pot).terms(sim.solver)
        wr = _states_at(*orbit, idx)[:, None]
        w0 = jnp.stack([w0, jnp.broadcast_to(wr, w0.shape)], axis=2)
    else:  # one row about the shared track
        psolver = sim.progenitor_solver
        psolver = sim.solver if psolver is None else psolver
        # With `Times`, the knots are on its uniform lattice, so theta holds
        # that schedule's t_age and t1, not every release time.
        ksched = schedule.uniform() if isinstance(schedule, Times) else schedule
        korbit = orbit
        if isinstance(schedule, Times) and is_lattice(psolver):
            korbit = progenitor_states(pot, w_today, ksched, psolver)
        track = make_track(pot, w_today, ksched, psolver, korbit, mode.progenitor.wrt)
        terms = _TrackField(pot, prog_pot, track).terms(sim.solver)
        w0 = w0[:, :, None]
    # A fixed-step solve steps on the grid (for `Times`, the merged grid, like
    # `WholeStream`): a copy then takes the progenitor's own steps.
    grid = schedule if isinstance(schedule, Uniform) else schedule.grid()
    index = (
        tuple(
            range(
                0,
                schedule.n_release * schedule.steps_per_release,
                schedule.steps_per_release,
            )
        )
        if isinstance(schedule, Uniform)
        else None
    )
    # A track keeps one band: each band re-traces the track's rule, which adds
    # compile time.
    track_run = prog_pot is not None and isinstance(mode.progenitor, SharedTrack)
    w = evolve_per_particle(
        terms,
        sim.solver,
        w0,
        idx,
        grid,
        mode.loop,
        mode.batch_size,
        index,
        max_bands=1 if track_run else 2,
    )
    if prog_pot is not None:
        w = w[:, :, 0]
    return w[:, 0], w[:, 1], _states_at(*orbit, -1)


def to_mockstream(result: SprayResult, units: Any, /) -> MockStream:
    """Return ``result`` as a legacy `MockStream` with arms "lead" and "trail".

    ``units`` is the host potential's unit system (the result's units).
    """
    usys = u.unitsystem(units)
    rt = u.Q(result.release_times, usys["time"])
    t = u.Q(jnp.full_like(result.release_times, result.t1), usys["time"])

    def arm(w: Array) -> MockStreamArm:
        return MockStreamArm(
            q=u.Q(w[:, :3], usys["length"]),
            p=u.Q(w[:, 3:], usys["speed"]),
            t=t,
            release_time=rt,
            frame=gc.frames.simulation_frame,
        )

    return MockStream({"lead": arm(result.lead), "trail": arm(result.trail)})
