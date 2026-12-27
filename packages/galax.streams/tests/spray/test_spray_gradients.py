"""Gradients of `SpraySimulator` in every mode, DF and progenitor model."""

import diffrax as dfx
import jax
import jax.numpy as jnp
import jaxmore.loop_strategies as lstrat
import numpy as np
import pytest

import diffraxtra as dfxtra

import galax.fields as gf
import galax.potential as gp
import galax.streams as gs
from .test_spray_whole_stream import DFS, KEY, LEAP, MSAT, USYS, W_TODAY, plummer

gsp = gs.spray
FWD = dfxtra.DiffEqSolver(
    gf.Leapfrog(), stepsize_controller=dfx.ConstantStepSize(), adjoint=dfx.ForwardMode()
)
MODES = {
    "whole": lambda _: gsp.WholeStream(),
    "copies": lambda loop: gsp.PerParticle(gsp.Copies(), loop),
    "track": lambda loop: gsp.PerParticle(gsp.SharedTrack(), loop),
}
MODE_LOOPS = [("whole", None)] + [
    (m, loop) for m in ("copies", "track") for loop in (lstrat.VMap, lstrat.Scan)
]


def _case(mode, loop, df_cls, prog):
    """Return a matrix entry: CI runs WholeStream fully, the rest on Chen+Plummer."""
    fast = mode == "whole" or (df_cls is gsp.Chen2024DF and prog is not None)
    parts = (mode, getattr(loop, "__name__", None), df_cls.__name__)
    name = "-".join(p for p in parts if p) + ("-plummer" if prog else "-no-prog")
    return pytest.param(
        mode,
        loop,
        df_cls,
        prog,
        id=name,
        marks=() if fast else pytest.mark.slow,
    )


CASES = [
    _case(m, lp, df, prog)
    for m, lp in MODE_LOOPS
    for df in DFS
    for prog in (None, plummer)
]
X = (jnp.asarray(1.0), W_TODAY, jnp.asarray(500.0), jnp.asarray(0.0))
EPS = jnp.concat([jnp.asarray([1e-6]), jnp.full(6, 1e-6), jnp.asarray([1e-4, 1e-4])])


def _flat(gs):
    return jnp.concat([jnp.ravel(a) for a in gs])


@pytest.mark.filterwarnings("ignore:Chen2024DF without a progenitor:RuntimeWarning")
@pytest.mark.parametrize(("mode", "loop", "df_cls", "prog"), CASES)
def test_gradient_matrix(mode, loop, df_cls, prog) -> None:
    """Reverse mode vs central differences and vs ``jvp`` with ForwardMode.

    20 particles over 500 Myr, Leapfrog with 50 steps per release; the inputs
    are the host's mass scale, the progenitor's state, ``t_age`` and ``t1``.
    """

    def make(solver):
        sim = gsp.SpraySimulator(
            df_cls(), MODES[mode](loop), progenitor_potential=prog, solver=solver
        )

        def f(s, w, t_age, t1):
            pot = gp.NFWPotential(m=1e12 * s, r_s=15.0, units=USYS)
            r = sim(KEY, pot, w, MSAT, gsp.Uniform(t_age, 10, 50, t1))
            return jnp.sum(r.lead[:, :3]) + jnp.sum(r.trail[:, :3])

        return f

    f = make(LEAP)
    g = _flat(jax.jit(jax.grad(f, argnums=(0, 1, 2, 3)))(*X))
    jf = _flat(jax.jit(jax.jacfwd(make(FWD), argnums=(0, 1, 2, 3)))(*X))
    np.testing.assert_allclose(g, jf, rtol=1e-10, atol=1e-10 * jnp.abs(g).max())

    flat = _flat(X)

    def f_flat(z):
        return f(z[0], z[1:7], z[7], z[8])

    fd = jnp.asarray(
        [
            (f_flat(flat.at[i].add(EPS[i])) - f_flat(flat.at[i].add(-EPS[i])))
            / (2 * EPS[i])
            for i in range(flat.size)
        ]
    )
    np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7 * jnp.abs(g).max())


LONG_MODES = [
    pytest.param(gsp.Fardal2015DF, gsp.WholeStream(), None, id="whole"),
    pytest.param(
        gsp.Fardal2015DF,
        gsp.PerParticle(gsp.Copies(), lstrat.VMap),
        None,
        id="copies-vmap",
    ),
    pytest.param(
        gsp.Fardal2015DF,
        gsp.PerParticle(gsp.Copies(), lstrat.Scan, 76),
        None,
        id="copies-scan",
    ),
    pytest.param(
        gsp.Chen2024DF,
        gsp.PerParticle(gsp.SharedTrack(), lstrat.VMap),
        plummer,
        id="track-vmap",
    ),
]


@pytest.mark.filterwarnings("ignore:Chen2024DF without a progenitor:RuntimeWarning")
@pytest.mark.parametrize(("df_cls", "mode", "prog"), LONG_MODES)
def test_gradient_many_releases(df_cls, mode, prog) -> None:
    """Reverse mode matches central differences with many releases.

    151 releases of 10 steps each, over 2500 Myr. A fixed-step solve that
    stepped with `diffrax.ConstantStepSize` instead of `diffrax.StepTo` over
    the index grid gave a wrong gradient from about this size, with the same
    values, so the 10-release matrix above did not see it.
    """
    sim = gsp.SpraySimulator(df_cls(), mode, progenitor_potential=prog, solver=LEAP)

    def f(s):
        pot = gp.NFWPotential(m=1e12 * s, r_s=15.0, units=USYS)
        r = sim(KEY, pot, W_TODAY, MSAT, gsp.Uniform(2500.0, 151, 10))
        return jnp.sum(r.lead[:, :3]) + jnp.sum(r.trail[:, :3])

    s, h = jnp.asarray(1.0), 1e-7
    fd = (jax.jit(f)(s + h) - jax.jit(f)(s - h)) / (2 * h)
    np.testing.assert_allclose(jax.jit(jax.grad(f))(s), fd, rtol=1e-5)
