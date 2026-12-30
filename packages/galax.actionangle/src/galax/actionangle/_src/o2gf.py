"""O2GF actions, angles and frequencies of loop and box orbits.

The method of Sanders & Binney (2014), following gala's ``find_actions_o2gf``.
A loop orbit is aligned so that it circulates about z and is mapped through an
isochrone toy; a box orbit is mapped through a harmonic-oscillator toy. The
true actions, angles and frequencies then come from two linear solves over the
samples of the orbit (`solve_o2gf`).
"""

__all__ = ["O2GF"]

import functools as ft
import warnings
from dataclasses import KW_ONLY

from jaxtyping import Array
from typing import Any, Final, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from plum import dispatch

import unxt as u

import galax.coordinates as gc
import galax.potential as gp
from ._o2gf_nvecs import BOX_STEPS, LOOP_STEPS, n_vectors
from ._o2gf_orbit import align_circulation_with_z, circulating_axes
from ._o2gf_solve import solve_o2gf
from ._o2gf_toy import (
    IsochroneToy,
    OscillatorToy,
    _oscillator_seed,
    fit_isochrone,
    fit_oscillator,
    toy_aaf,
)
from ._parse import parse_qpt, parse_w, wrap_result
from ._utils import G_in_units, fill_masked, finite_rows, mod_2pi, safe_div
from .result import ActionsAnglesFrequencies
from .staeckel import StaeckelFudge

# An orbit with more masked (non-finite) toy samples than this is flagged. gala
# drops the NaN samples and allows one.
NAN_MAX: Final = 1

# An axis is at rest when its toy action is below this fraction of the total
# at every sample.
_REST: Final = 1e-12
# The oscillator toy has collapsed when a fitted omega_i on an axis not at rest
# is below this fraction of its seed. On 137 random triaxial-NFW and LMJ09 box
# orbits and 898 box runs of a near-planar sweep (triaxial NFW, triaxial
# Hernquist, LMJ09), the toys that did not collapse had omega/seed >= 0.12 and
# the collapsed ones <= 5.4e-3.
_COLLAPSE: Final = 0.02
# A box orbit is thin when the smallest mean toy action on an axis not at rest
# is below this fraction of the sum. In the sweep the near-planar boxes with
# bad actions reached 5.8e-5 and one borderline orbit sat at 1.7e-4. The
# smallest unflagged random 3-D box was at 1.6e-3, and a good LMJ09 box with a
# thin in-plane axis at 6.4e-4. None of 79 random 3-D boxes fell below it.
_THIN_BOX: Final = 3e-4


class O2GF(eqx.Module):
    """Actions, angles and frequencies of orbits, by O2GF.

    The method of Sanders & Binney (2014), as in gala's
    ``find_actions_o2gf``, for `actions_angles_freqs`. Each orbit is mapped
    through a toy potential whose actions and angles are known, and the true
    actions, angles and frequencies come from a least-squares fit of the
    generating function over the samples. Loop orbits use an isochrone toy,
    after the circulation axis is swapped with z. Box orbits use a
    harmonic-oscillator toy.

    The orbits are ``q``, ``p`` of shape (..., T, 3) with ``t`` of shape
    (..., T), or an orbit ``w`` (e.g. from `galax.dynamics.evaluate_orbit`)
    whose time axis is its last batch axis. A scalar ``t`` or a single
    phase-space point (fewer than 2 samples) raises `ValueError`. The samples
    should be in time order with no long gaps; see ``n_bad_cover``. An orbit
    whose sample times are all equal is flagged. ``pot`` supplies the units
    of bare arrays and G, and seeds the isochrone fit.

    Parameters
    ----------
    n_max : int
        The largest ``|n|`` of the n-vectors in the generating function.
        Static.
    toy : potential, optional
        A fixed `galax.potential.IsochronePotential` (loop) or
        `galax.potential.HarmonicOscillatorPotential` (box) toy, which skips
        the fit, e.g. ``result.info.toy`` from an earlier run with ``family``
        set (with ``family=None`` it is a pair; pass one of the two). Its
        parameters must be constant in time, and may carry the batch axes of
        the orbits in front. A batched ``omega`` keeps the Cartesian axis
        last, so one rate per orbit has shape ``(..., 1)``. Its own units and
        G are honoured: the toy's ``G M`` is what counts. An isochrone toy
        always takes the loop path and an oscillator toy the box path; see
        ``family_mismatch``. Traced, so a new toy does not recompile.
    family : {None, "loop", "box"}, optional
        ``None`` classifies each orbit and runs both paths. A fixed family
        runs only that path; see ``family_mismatch``. A family that
        contradicts ``toy`` raises `ValueError`. Static.

    Notes
    -----
    The result's actions, angles and frequencies have the batch shape of the
    orbits in front. The angles are those at ``t = 0``, in ``[0, 2 pi)``.
    Loop orbits are in the aligned frame and ordered (R, φ, z); box orbits
    are ordered (x, y, z). J_phi is signed. ``result.info`` holds, each with
    the batch shape of the orbits in front except the static ``nvecs``:

    - ``toy``: the toy each orbit used, fitted or given, as a
      `galax.potential.IsochronePotential` or
      `galax.potential.HarmonicOscillatorPotential` in ``pot.units``
      with ``pot``'s G. Only its ``potential`` and ``density`` work
      batched; they take points whose last batch axes are the orbits'
      (e.g. ``q`` moved to shape (T, ..., 3)).
    - ``is_loop``: whether the orbit took the loop path.
    - ``aligned_axis``: the axis (0, 1 or 2) that was swapped with z
      before the loop path, 2 when none was. To go back, swap axis 2
      with ``aligned_axis``. The swap is a reflection, so after one
      J_phi is -L_x or -L_y, as in gala.
    - ``sn``, ``dsn_dj``: the generating function S_n for each n-vector
      and its derivative dS_n/dJ, flattened from shape (3, N). ``sn``
      has the unit of the actions when that carries units, and is
      bare otherwise. ``dsn_dj`` is dimensionless and always a bare array.
    - ``nvecs``: the n-vectors, shape (N, 3). With ``family=None`` and
      no ``toy``, ``toy`` is the pair (isochrone, oscillator),
      ``nvecs`` is the pair ``(loop_nvecs, box_nvecs)``, and the box
      S_n and each block of the box dS_n/dJ are zero-padded to the loop
      length.
    - ``n_bad_cover``: the number of n-vectors whose angle covers less
      than 2 pi, or whose span divided by the number of kept (unmasked)
      samples exceeds pi (the mean step, as in gala). All of them count
      when some toy angle is predicted to step by more than pi / 2
      between two kept samples, e.g. across a gap in ``t`` or with
      samples out of time order, since the angles then cannot be
      unwrapped. The step is predicted from the faster of the toy
      frequency and the angle's mean rate along the orbit, because a
      fitted toy's frequency can be several times too slow (up to 4
      times for Omega_z on the disk loops tested). It leaves out the
      n-vectors that involve a rest axis and the resonant n-vectors. A
      mode below the resonance threshold whose angles do not each span
      2 pi is left out of the fit too, but counted here.
    - ``n_nan``: the number of samples dropped for non-finite toy
      values. Samples with a non-finite input are also left out of the
      classification and the toy fit.
    - ``n_resonant``: the number of n-vectors whose angle ``n . theta``
      is constant along the orbit (an exact resonance, e.g.
      ``(0, 2, -2)`` when ``Omega_phi = Omega_z`` in a spherical
      potential). Constant means a span below
      ``max(1e-6, 100 eps max|n . theta|)`` rad while each toy angle it
      involves spans at least 2 pi. They are left out of the fit, with
      S_n = 0, and do not flag the orbit.
    - ``fit_converged``: whether the toy fit's solver converged (True
      for a given toy). It does not show that the toy is a good one. In
      float32 the fitted isochrone can be far from the best one on
      near-circular orbits with ``fit_converged`` True, and the
      oscillator fit can collapse an axis with it True (see
      ``toy_degenerate``). Coverage does not catch every bad toy either.
    - ``toy_degenerate``: whether a box orbit's oscillator toy has
      collapsed. That is, a fitted omega_i on an axis not at rest is
      below 0.02 of its seed. On many triaxial box orbits the best
      variance fit wants a negative omega_i^2, and the fit stops at
      omega_i = 0 with the solver converged. The actions then come out
      wrong by orders of magnitude, often with coverage that passes.
      Always False on the loop path.
    - ``thin_box``: whether a box orbit is nearly planar or nearly
      linear, that is, the smallest mean toy action on an axis not at
      rest is below 3e-4 of the sum. The fit modes that involve the
      thin axis then absorb the fit error on the other axes. That moves
      every action, and the thin axis's action can be off by up to the
      whole of it. The flag also catches thin boxes whose actions are
      right. A planar orbit, with an axis at rest, is not affected.
      Always False on the loop path.
    - ``family_mismatch``: whether the path forced by ``family`` or by
      the type of ``toy`` disagrees with the orbit's classification, in
      either direction. Always False with ``family=None`` and no ``toy``.
    - ``flagged``: ``n_bad_cover > 0``, or ``n_nan > NAN_MAX`` (with
      ``NAN_MAX = 1``), or the fit did not converge, or
      ``toy_degenerate``, or ``thin_box``, or ``family_mismatch``.

    A flagged orbit keeps its values, so check ``flagged``. Enable 64-bit
    floats (``jax_enable_x64``) for precision.

    Accuracy varies by potential and orbit, and ``flagged`` does not catch
    every inaccurate orbit. Orbits known to come out wrong without a flag
    include eccentric orbits in cuspy spherical potentials such as NFW and
    Hernquist (mostly in J_r), orbits near a low-order resonance such as 3:2
    in Omega_z and Omega_r, and tubes about the long axis of a triaxial
    potential and some regular boxes, whose actions change with ``n_max``. A
    longer orbit or a higher ``n_max`` does not reliably fix these. Very
    small actions carry an absolute error relative to the sum of the
    actions, with an arbitrary sign, so they can come out negative. The
    tests that measure accuracy are in ``tests/actionangle/test_o2gf.py``
    and ``test_o2gf_vs_gala.py`` (exact isochrone actions and gala) and in
    ``tests/integration/agama`` and ``tests/integration/galpy`` (agama and
    galpy).

    On flagged, ill-conditioned orbits the fitted toy can depend on what
    else is in the batch, so their actions can change when the other orbits
    in the batch change. Unflagged orbits agree with single-orbit runs, and
    the same batch always gives the same result.

    In a spherical or nearly spherical potential, numerical noise in the
    samples, e.g. from a loosely integrated orbit, can keep a resonant mode
    just above the resonance cutoff (see ``n_resonant``). The orbit then
    stays flagged however long it is or however low ``n_max`` is (short of
    ``n_max=2``), and integrating the orbit more precisely removes the flag.

    Both linear systems are solved by minimum-norm least squares, which
    agrees with gala on a regular system and picks the smallest S_n where
    the system is singular.

    For an axis whose toy action is 0 along the whole orbit (e.g. z for a
    planar orbit), the n-vectors that involve it are left out, the action is
    0, and the conjugate angle and frequency are undefined and returned as
    NaN.

    Sample many periods of the orbit's slowest frequency; about 40 is a good
    start. Many disk orbits in `galax.potential.MilkyWayPotential2022` are
    still flagged at 10 periods with ``n_max=8``. In those orbits some
    ``n . Omega`` is so close to 0 that its angle covers less than 2 pi. For an
    orbit that stays flagged, first try a lower ``n_max``, which often
    clears the flag while changing the actions little. A longer orbit or
    more samples per period helps less often. If none of these works, treat
    the result as unreliable.

    The fitted toy differs from gala's (Powell) at the fit tolerance, so
    pass a ``toy`` to compare with gala exactly. At odd ``n_max`` the
    n-vectors differ from gala's.

    References
    ----------
    Sanders J. L., Binney J., 2014, MNRAS, 441, 3284.

    Examples
    --------
    >>> import unxt as u
    >>> import galax.actionangle as ga
    >>> import galax.coordinates as gc
    >>> import galax.dynamics as gd
    >>> import galax.potential as gp
    >>> import quaxed.numpy as jnp
    >>> pot = gp.MilkyWayPotential2022()
    >>> w0 = gc.PhaseSpaceCoordinate(q=u.Q([8.0, 0, 0.5], "kpc"),
    ...                              p=u.Q([10.0, 220, 20], "km/s"),
    ...                              t=u.Q(0.0, "Myr"))
    >>> orbit = gd.evaluate_orbit(pot, w0, u.Q(jnp.linspace(0, 2000, 2000), "Myr"))
    >>> res = ga.actions_angles_freqs(pot, orbit, ga.O2GF(n_max=4))
    >>> res.actions.shape, str(res.actions.unit)
    ((3,), 'kpc2 / Myr')
    >>> round(float(u.ustrip("kpc2/Myr", res.actions[1])), 2)
    1.8
    >>> bool(res.info.is_loop), bool(res.info.flagged)
    (True, False)

    The fitted toy can be given back, which skips the fit:

    >>> toy = res.info.toy[0]  # the loop path's isochrone
    >>> res2 = ga.actions_angles_freqs(pot, orbit, ga.O2GF(n_max=4, toy=toy))
    >>> a, a2 = (u.ustrip("kpc2/Myr", r.actions) for r in (res, res2))
    >>> bool(jnp.max(jnp.abs(a2 - a)) < 1e-10 * jnp.max(jnp.abs(a)))
    True
    """

    n_max: int = eqx.field(static=True)
    _: KW_ONLY
    toy: Any = None
    family: str | None = eqx.field(default=None, static=True)


class O2GFInfo(eqx.Module):
    """What `O2GF` adds to its result, as ``result.info``; see `O2GF`."""

    toy: Any
    is_loop: Array
    aligned_axis: Array
    sn: Array
    dsn_dj: Array
    n_bad_cover: Array
    n_resonant: Array
    n_nan: Array
    fit_converged: Array
    toy_degenerate: Array
    thin_box: Array
    family_mismatch: Array
    flagged: Array
    nvecs: np.ndarray | tuple[np.ndarray, np.ndarray] = eqx.field(static=True)


class _Out(NamedTuple):
    """Per-orbit output of one path, named as in `O2GFInfo`."""

    toy: Any
    fit_converged: Array
    aligned_axis: Array
    J: Array
    th0: Array
    Om: Array
    sn: Array
    dsn_dj: Array
    n_bad_cover: Array
    n_nan: Array
    n_resonant: Array
    is_loop: Array
    toy_degenerate: Array
    thin_box: Array
    family_mismatch: Any = None


def _path(
    loop: bool,  # noqa: FBT001
    pot: Any,
    G: Array,
    q: Array,
    p: Array,
    t: Array,
    keep: Array,
    circ: Array,
    toy: Any,
    nvecs: np.ndarray,
) -> _Out:
    """Run the loop or the box path on one orbit.

    ``keep`` marks the samples with finite ``q``, ``p`` and ``t``, which the
    fits and the classification use, and ``circ`` the circulating axes.
    """
    if loop:
        q, p, axis = align_circulation_with_z(q, p, circ)
    else:
        axis = jnp.asarray(2)
    # Masked samples take the values of a kept sample, so their NaN does not
    # reach the toy map or the gradient. The fits fill them on their own.
    qm, pm, tm = (fill_masked(x, keep) for x in (q, p, t))
    fitted = toy is None
    if fitted:
        # Fit in the default float: optimistix's Levenberg-Marquardt mixes in
        # float64 under jax_enable_x64, which a float32 problem rejects.
        f = jnp.result_type(float)
        qf, pf, tf = q.astype(f), p.astype(f), t.astype(f)
        toy, ok = (
            fit_isochrone(pot, qf, pf, tf, keep)
            if loop
            else fit_oscillator(qf, pf, tf, keep)
        )
        toy = jax.tree.map(lambda x: x.astype(q.dtype), toy)
    else:
        ok = jnp.asarray(True)  # noqa: FBT003
    # Map the masked samples through the toy at a kept sample, then mark them
    # NaN for the solve to drop.
    J, th, Om_toy = toy_aaf(toy, G, qm, pm)
    J = jnp.where(keep[:, None], J, jnp.nan)
    theta = jnp.where(keep[:, None], th, jnp.nan)
    # An axis whose toy action stays 0 (a planar orbit) has no angle to fit.
    aJ = jnp.abs(J)
    # The mean toy action per axis, for the thin-box check below.
    mJ = jax.lax.stop_gradient(jnp.nanmean(aJ, axis=0))
    tiny = (aJ <= _REST * aJ.sum(axis=1, keepdims=True)) | ~jnp.isfinite(aJ)
    rest = jax.lax.stop_gradient(jnp.all(tiny, axis=0))
    # Solve about the mean time, which conditions the angle system far better
    # (it matters in float32), then step the angles back to t = 0.
    tc = jnp.mean(jnp.where(jnp.isfinite(t), t, 0.0))
    # The unwrap along T needs each toy angle to step by less than pi between
    # kept samples. A gap in t, or samples out of time order, breaks that.
    # Predict each step from the faster of the toy frequency and the angle's
    # mean rate along the orbit: a fitted toy's frequency can be several
    # times too slow (Omega_z on a disk loop), and the angle's own rate
    # varies by ~1.5x along the orbit, so flag predicted steps above pi / 2.
    dt = jnp.abs(jnp.diff(tm))
    dth = jnp.abs(mod_2pi(jnp.diff(th, axis=0) + jnp.pi) - jnp.pi)
    mean_rate = safe_div(jnp.nansum(dth, axis=0), dt.sum())
    rate = jnp.fmax(jnp.abs(Om_toy[1:]), mean_rate)
    step = jnp.where(rest, 0.0, rate * dt[:, None])
    # Equal sample times leave the frequencies undetermined.
    coarse = (jnp.nanmax(step, initial=0.0) > jnp.pi / 2) | (dt.sum() == 0)
    coarse = jax.lax.stop_gradient(coarse)
    J, sn, th0, Om, dsn, n_bad, n_nan, n_res = solve_o2gf(
        J, theta, t - tc, nvecs, rest, coarse
    )
    th0 = mod_2pi(th0 - Om * tc)
    # On an axis at rest J is 0, and its angle and frequency are undefined.
    J = jnp.where(rest, 0.0, J)
    th0 = jnp.where(rest, jnp.nan, th0)
    Om = jnp.where(rest, jnp.nan, Om)
    degenerate = thin = jnp.asarray(False)  # noqa: FBT003
    if not loop:
        # On a thin box the n_z != 0 modes absorb the in-plane fit residual,
        # which moves every action. Use the toy actions, which do not depend
        # on that solve.
        thin = jnp.min(jnp.where(rest, jnp.inf, mJ)) < _THIN_BOX * mJ.sum()
        # A small negative J_i is not a sign of collapse: a near-planar box
        # carries a J_z offset of arbitrary sign with a good toy.
        if fitted:
            omega0 = _oscillator_seed(
                fill_masked(qf, keep), fill_masked(tf, keep), keep
            )
            degenerate = jnp.any(~rest & (toy.omega < _COLLAPSE * omega0))
    return _Out(
        toy,
        ok,
        axis,
        J,
        th0,
        Om,
        sn,
        dsn,
        n_bad,
        n_nan,
        n_res,
        jnp.asarray(loop),
        degenerate,
        thin,
    )


@ft.partial(jax.jit, static_argnames=("n_max", "family"))
def _o2gf(
    pot: Any, q: Array, p: Array, t: Array, toy: Any, *, n_max: int, family: Any
) -> _Out:
    """Batched core; ``q``, ``p`` are (..., T, 3) and ``t`` is (..., T)."""
    G = jnp.asarray(G_in_units(pot), dtype=q.dtype)
    loop_n, box_n = n_vectors(n_max, LOOP_STEPS), n_vectors(n_max, BOX_STEPS)

    def one(q: Array, p: Array, t: Array, toy: Any) -> _Out:
        keep = finite_rows(q, p, t)
        circ = circulating_axes(q, p, keep)
        sel = circ.any()
        if family is not None:
            loop = family == "loop"
            n = loop_n if loop else box_n
            out = _path(loop, pot, G, q, p, t, keep, circ, toy, n)
            # The forced path may not be the orbit's family.
            return out._replace(family_mismatch=sel != loop)
        lo = _path(True, pot, G, q, p, t, keep, circ, None, loop_n)  # noqa: FBT003
        bo = _path(False, pot, G, q, p, t, keep, circ, None, box_n)  # noqa: FBT003
        # Zero-pad the box S_n, and each of the 3 blocks of dS_n/dJ, to the
        # loop length.
        k = len(loop_n) - len(bo.sn)
        dsn = jnp.pad(bo.dsn_dj.reshape(3, -1), ((0, 0), (0, k))).reshape(-1)
        bo = bo._replace(sn=jnp.pad(bo.sn, (0, k)), dsn_dj=dsn)
        mixed: _Out = jax.tree.map(
            lambda a, b: jnp.where(sel, a, b),
            lo._replace(toy=None),
            bo._replace(toy=None),
        )
        return mixed._replace(
            toy=(lo.toy, bo.toy),
            family_mismatch=jnp.asarray(False),  # noqa: FBT003
        )

    for _ in q.shape[:-2]:
        one = jax.vmap(one)
    return one(q, p, t, toy)


_TOYS: Final = {gp.IsochronePotential: "loop", gp.HarmonicOscillatorPotential: "box"}


def _read_toy(pot: Any, toy: Any) -> IsochroneToy | OscillatorToy:
    """Return the kernel's bare toy, in ``pot.units`` and scaled to ``pot``'s G."""
    if type(toy) not in _TOYS:
        msg = (
            "toy must be one galax.potential.IsochronePotential or "
            f"HarmonicOscillatorPotential, got {type(toy).__name__}"
        )
        if isinstance(toy, tuple):
            msg += "; for a pair, pass result.info.toy[0] (loop) or [1] (box)"
        raise TypeError(msg)
    if toy.time_symmetry is not gp.TimeSymmetry.STATIC:
        msg = f"the parameters of a toy must be constant in time, got {toy}"
        raise TypeError(msg)
    usys, t0 = pot.units, u.Q(0.0, pot.units["time"])
    if type(toy) is gp.HarmonicOscillatorPotential:
        return OscillatorToy(omega=toy.omega(t0, ustrip=usys["frequency"]))
    # keep the toy's G M: the kernel multiplies by pot's G
    g = u.ustrip("", toy.constants["G"] / pot.constants["G"])
    return IsochroneToy(
        m=toy.m_tot(t0, ustrip=usys["mass"]) * g, b=toy.r_s(t0, ustrip=usys["length"])
    )


def _toy_pot(pot: Any, toy: Any) -> Any:
    """``info.toy``: the kernel's bare toy (or pair) as a potential."""
    usys, kw = pot.units, {"units": pot.units, "constants": pot.constants}
    if isinstance(toy, tuple):
        return tuple(_toy_pot(pot, x) for x in toy)
    if isinstance(toy, OscillatorToy):
        return gp.HarmonicOscillatorPotential(
            omega=u.Q(toy.omega, usys["frequency"]), **kw
        )
    return gp.IsochronePotential(
        m_tot=u.Q(toy.m, usys["mass"]), r_s=u.Q(toy.b, usys["length"]), **kw
    )


def _run(
    pot: Any,
    q: Array,
    p: Array,
    t: Array,
    as_quantity: bool,  # noqa: FBT001
    method: O2GF,
) -> ActionsAnglesFrequencies:
    n_max, toy, family = method.n_max, method.toy, method.family
    if q.ndim < 2 or q.shape[-2] < 2:
        msg = (
            "O2GF needs orbits with a time axis of at least 2 samples, so q "
            f"must have shape (..., T, 3) with T >= 2, got {q.shape}; a single "
            "phase-space point has no time axis"
        )
        raise ValueError(msg)
    if family not in (None, "loop", "box"):
        msg = f"family must be None, 'loop' or 'box', got {family!r}"
        raise ValueError(msg)
    if toy is not None:
        toy_family = _TOYS.get(type(toy))
        toy = _read_toy(pot, toy)
        if family not in (None, toy_family):
            msg = (
                f"family={family!r} contradicts a {type(method.toy).__name__} "
                f"toy, which needs family={toy_family!r}"
            )
            raise ValueError(msg)
        family = toy_family
        # broadcast the toy over the orbit batch; omega has an axis of 3
        shape = q.shape[:-2] + ((3,) if isinstance(toy, OscillatorToy) else ())
        toy = jax.tree.map(
            lambda x: jnp.broadcast_to(jnp.asarray(x, dtype=q.dtype), shape), toy
        )

    loop_n, box_n = n_vectors(n_max, LOOP_STEPS), n_vectors(n_max, BOX_STEPS)
    for name, n in (("loop", loop_n), ("box", box_n)):
        if family in (None, name) and len(n) == 0:
            msg = f"n_max={n_max!r} gives no n-vectors for the {name} path"
            raise ValueError(msg)
    out = _o2gf(pot, q, p, t, toy, n_max=n_max, family=family)
    nvecs: np.ndarray | tuple[np.ndarray, np.ndarray] = (
        (loop_n, box_n) if family is None else loop_n if family == "loop" else box_n
    )
    fields = out._asdict()
    J, th0, Om = fields.pop("J"), fields.pop("th0"), fields.pop("Om")
    with warnings.catch_warnings():
        # equinox warns about any array in a static field; nvecs is a
        # trace-time NumPy constant, so static is what we want.
        warnings.filterwarnings("ignore", "A JAX array is being set as static")
        info = O2GFInfo(
            **fields
            | {
                "toy": _toy_pot(pot, out.toy),
                # S_n has the units of an action
                "sn": u.Q(out.sn, pot.units["length"] ** 2 / pot.units["time"])
                if as_quantity
                else out.sn,
                "flagged": (out.n_bad_cover > 0)
                | (out.n_nan > NAN_MAX)
                | ~out.fit_converged
                | out.toy_degenerate
                | out.thin_box
                | out.family_mismatch,
                "nvecs": nvecs,
            }
        )
    return wrap_result(J, th0, Om, pot, as_quantity, info)


@dispatch
def actions_angles_freqs(
    pot: gp.AbstractPotential, q: Any, p: Any, t: Any, method: O2GF, /
) -> ActionsAnglesFrequencies:
    """O2GF from positions and velocities (..., T, 3) and times (..., T)."""
    # A q without a time axis is left to _run, which raises its own ValueError.
    if jnp.ndim(q) >= 2 and (jnp.ndim(t) == 0 or jnp.shape(t)[-1] != jnp.shape(q)[-2]):
        msg = (
            f"t needs a time axis of length T: q has shape {jnp.shape(q)}, "
            f"so t needs shape (..., {jnp.shape(q)[-2]}), but t has shape "
            f"{jnp.shape(t)}."
        )
        raise ValueError(msg)
    q, p, t, as_quantity = parse_qpt(pot, q, p, t)
    return _run(pot, q, p, t, as_quantity, method)


@dispatch
def actions_angles_freqs(
    pot: gp.AbstractPotential, w: gc.AbstractPhaseSpaceCoordinate, method: O2GF, /
) -> ActionsAnglesFrequencies:
    """O2GF from an orbit, whose time axis is the last batch axis."""
    q, p, t = parse_w(pot, w)
    return _run(pot, q, p, t, True, method)  # noqa: FBT003


def _no_method(pot: Any, after: str) -> TypeError:
    return TypeError(
        f"{type(pot).__name__} has no exact rule; pass a method after {after}: "
        "ga.O2GF(n_max) for orbits or ga.StaeckelFudge(delta)"
    )


@dispatch
def actions_angles_freqs(
    pot: gp.AbstractPotential, _q: Any, _p: Any, _t: Any, /
) -> Any:
    """Raise: this potential has no exact rule, so it needs a method."""
    if isinstance(_t, O2GF | StaeckelFudge):
        msg = "t is missing: call actions_angles_freqs(pot, q, p, t, method)"
        raise TypeError(msg)
    raise _no_method(pot, "t")


@dispatch
def actions_angles_freqs(
    pot: gp.AbstractPotential, _w: gc.AbstractPhaseSpaceCoordinate, /
) -> Any:
    """Raise: this potential has no exact rule, so it needs a method."""
    raise _no_method(pot, "w")
