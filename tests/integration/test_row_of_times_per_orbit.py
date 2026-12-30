"""The public readers of an orbit or coordinate take one row of times per orbit.

For each function or method in `READERS`, the result for a batch equals the
results for the single orbits, stacked. A row whose value does not depend on
the times checks only the shape.
"""

import functools as ft
import operator as op

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import unxt as u

import galax.actionangle as ga
import galax.coordinates as gc
import galax.df as gdf
import galax.orbits as go
import galax.potential as gp
import galax.streams.cluster as gsc

POT = gp.IsochronePotential(m_tot=1e11, r_s=3, units="galactic")
# The mass grows with time, so the value at a point depends on its time.
GROWING = gp.HernquistPotential(
    m_tot=gp.params.Linear(slope=u.Q(1e8, "Msun/Myr"), point_value=u.Q(1e11, "Msun")),
    r_s=u.Q(3, "kpc"),
    units="galactic",
)
HO = gp.HarmonicOscillatorPotential(omega=u.Q(0.05, "1/Myr"), units="galactic")
DF = gdf.solve(
    gdf.CuddefordProblem(POT, gdf.SphericalTracer(), u.Q(0, "Myr")),
    gdf.Eddington(r_min=u.Q(0.01, "kpc"), r_max=u.Q(1000, "kpc")),
)
MASS = u.Q(1e4, "Msun")
# One row of unevenly spaced times per orbit; every other orbit runs backward.
# Each orbit takes the gaps in its own order (the last one reversed, since 11
# gaps have only 11 rotations): a summary's parabola fit cannot tell apart rows
# that are shifted or scaled copies of one another.
T = 12
GAPS = jnp.array([60.0, 90, 40, 110, 70, 120, 50, 80, 100, 60, 90])
TIMES = jnp.stack(
    [
        10.0 * i
        + (i % 2) * 1000
        + (-1) ** i
        * jnp.concat(
            [
                jnp.zeros(1),
                jnp.cumsum(jnp.roll(GAPS if i < len(GAPS) else GAPS[::-1], i)),
            ]
        )
        for i in range(T)
    ]
)

SUMMARIES = "apocenter circulation eccentricity estimate_period pericenter zmax".split()

# name -> (callable on one input, input kinds it takes)
O, P, C = "orbit", "psc", "composite"
READERS: dict[str, tuple[Callable[[Any], Any], tuple[str, ...]]] = {
    **{f"galax.orbits.{n}": (getattr(go, n), (O,)) for n in SUMMARIES},
    "galax.orbits.circulation[composite]": (go.circulation, (C,)),
    "galax.orbits.specific_angular_momentum": (go.specific_angular_momentum, (O, P)),
    "galax.orbits.angular_speed": (go.angular_speed, (O, P)),
    **{
        f"galax.potential.{n}": (ft.partial(getattr(gp, n), GROWING), (O, P, C))
        for n in (
            "potential gradient laplacian density hessian acceleration tidal_tensor"
            " local_circular_velocity spherical_mass_enclosed potential_energy"
            " total_energy dpotential_dr d2potential_dr2"
        ).split()
    },
    "galax.streams.cluster.tidal_strength": (
        lambda w: gsc.tidal_strength(GROWING, w),
        (O, P),
    ),
    "galax.streams.cluster.tidal_radius": (
        lambda w: gsc.tidal_radius(GROWING, w, mass=MASS),
        (O, P),
    ),
    "galax.actionangle.actions_angles_freqs[isochrone]": (
        lambda w: ga.actions_angles_freqs(POT, w),
        (O, P),
    ),
    "galax.actionangle.actions_angles_freqs[harmonic_oscillator]": (
        lambda w: ga.actions_angles_freqs(HO, w),
        (O, P),
    ),
    # info.toy carries pot's G, one scalar for the whole batch, so it is left out.
    "galax.actionangle.actions_angles_freqs[o2gf]": (
        lambda w: eqx.tree_at(
            lambda r: r.info.toy, ga.actions_angles_freqs(POT, w, ga.O2GF(2)), None
        ),
        (O, P),
    ),
    "galax.actionangle.staeckel_fudge_delta": (
        lambda w: ga.staeckel_fudge_delta(POT, w),
        (O, P),
    ),
    "galax.df.distribution_function": (
        lambda w: gdf.distribution_function(POT, DF, w),
        (O, P, C),
    ),
    # The other summary methods are one-line calls to the functions above.
    "Orbit.circulation": (op.methodcaller("circulation"), (O,)),
    # Reads no time, so only a composite, which sorts its parts by time.
    "kinetic_energy": (op.methodcaller("kinetic_energy"), (C,)),
    # Not on a composite: its shape counts one time too many, on main too.
    "w": (op.methodcaller("w", units="galactic"), (O, P)),
    "wt": (op.methodcaller("wt", units="galactic"), (O, P)),
}


@ft.cache
def _orbits(n: int) -> list[go.Orbit]:
    out = []
    for i in range(n):
        w0 = gc.PhaseSpaceCoordinate(
            q=u.Q([8.0 + 0.2 * i, 0, 1], "kpc"),
            p=u.Q([0, 120 + i, 20], "km/s"),
            t=u.Q(TIMES[i, 0], "Myr"),
        )
        out.append(go.compute_orbit(POT, w0, u.Q(TIMES[i], "Myr")))
    return out


def _stack(*xs: Any) -> Any:
    return jax.tree.map(lambda *a: jnp.stack(a), *xs)


EVERY_TIME = slice(None)


def _psc(o: Any, sl: slice = EVERY_TIME) -> gc.PhaseSpaceCoordinate:
    return gc.PhaseSpaceCoordinate(q=o.q[..., sl], p=o.p[..., sl], t=o.t[..., sl])


def _composite(o: Any) -> gc.CompositePhaseSpaceCoordinate:
    # The later half of the samples first, so each row must be sorted.
    return gc.CompositePhaseSpaceCoordinate(
        a=_psc(o, slice(T // 2, None)), b=_psc(o, slice(T // 2))
    )


def _inputs(kind: str, n: int) -> tuple[Any, list[Any]]:
    if kind == "psc at one time":
        batch, singles = _inputs(P, n)
        return batch[..., :1], [w[:1] for w in singles]
    singles = _orbits(n)
    batch = go.Orbit(
        q=_stack(*(o.q for o in singles)),
        p=_stack(*(o.p for o in singles)),
        t=_stack(*(o.t for o in singles)),
        frame=singles[0].frame,
    )
    if kind == P:
        return _psc(batch), [_psc(o) for o in singles]
    if kind == C:
        return _composite(batch), [_composite(o) for o in singles]
    return batch, singles


CASES = [
    pytest.param(name, kind, n, id=f"{name}-{kind}-B{n}")
    for name, (_, kinds) in READERS.items()
    for kind, n in [(k, n) for k in kinds for n in (2, T)]
    + ([("psc at one time", 3)] if P in kinds and "o2gf" not in name else [])
]  # O2GF fits a Fourier series in time, so it needs T >= 2


@pytest.mark.parametrize(("name", "kind", "n"), CASES)
def test_batch_equals_stacked_singles(name, kind, n):
    f = READERS[name][0]
    batch, singles = _inputs(kind, n)
    got = jax.tree.leaves(f(batch))
    # Stack leaf by leaf: some results keep arrays in their static fields.
    want = [
        jnp.stack(ls)
        for ls in zip(*(jax.tree.leaves(f(w)) for w in singles), strict=True)
    ]
    assert len(got) == len(want)
    for g, w in zip(got, want, strict=True):
        assert g.shape == w.shape
        assert np.all(np.isfinite(w)), "NaN would compare equal to NaN"
        # O2GF's batched least-squares fit differs from the single fits by up to
        # ~1e-8 relative (macOS more than Linux), so its rows get rtol=1e-7.
        rtol = 1e-7 if "o2gf" in name else 1e-8
        np.testing.assert_allclose(g, w, rtol=rtol, atol=1e-12)
