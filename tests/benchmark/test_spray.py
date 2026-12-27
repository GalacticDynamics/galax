"""Benchmark `galax.streams.spray.SpraySimulator`.

64 releases (128 particles) over 1 Gyr, Leapfrog with 4 steps per release,
Chen+24 with a 4 pc Plummer progenitor in an NFW host. The gradient is of the
summed positions in the host's mass scale, the progenitor's state and
``t_age``. Each `test_execute` case is compiled in a fixture, so the timed body
is one call; `test_compile` times the whole-stream forward compilation on its
own.

Under CodSpeed's Valgrind every case pays for a compilation, so the cases are
few. The per-particle modes here are
timed through their gradient, which also runs the forward solve.
``benchmarks/spray_vs_legacy.py`` times every mode, and is run by hand.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import jaxmore.loop_strategies as lstrat
import pytest

import galax.potential as gp
import galax.streams as gs

gsp = gs.spray
X = (
    jnp.asarray(1.0),
    jnp.asarray([30.0, 10.0, 20.0, 0.01, -0.15, -0.02]),
    jnp.asarray(1000.0),
)
MODES = {
    "whole": gsp.WholeStream(),
    "copies-chunk16": gsp.PerParticle(gsp.Copies(), lstrat.Scan, 16),
    "track-vmap": gsp.PerParticle(gsp.SharedTrack(), lstrat.VMap),
    "track-chunk16": gsp.PerParticle(gsp.SharedTrack(), lstrat.Scan, 16),
}
EXECUTE = [
    ("whole", "fwd"),
    ("copies-chunk16", "grad"),
    ("track-vmap", "grad"),
    ("track-chunk16", "grad"),
]


def _jitted(mode: str, what: str):
    sim = gsp.SpraySimulator(
        gsp.Chen2024DF(),
        MODES[mode],
        progenitor_potential=lambda m: gp.PlummerPotential(
            m_tot=m, r_s=4e-3, units="galactic"
        ),
    )

    def loss(s, w, t_age):
        pot = gp.NFWPotential(m=1e12 * s, r_s=15.0, units="galactic")
        r = sim(jr.key(0), pot, w, jnp.asarray(1e5), gsp.Uniform(t_age, 64, 4))
        return jnp.sum(r.lead[:, :3]) + jnp.sum(r.trail[:, :3])

    return jax.jit(loss if what == "fwd" else jax.grad(loss, argnums=(0, 1, 2)))


@pytest.fixture
def compiled(mode: str, what: str):
    """Compile the case outside the timed body, and only when it is selected."""
    return _jitted(mode, what).lower(*X).compile()


@pytest.mark.parametrize(("mode", "what"), [("whole", "fwd")])
@pytest.mark.benchmark(group="galax.streams.spray")
def test_compile(mode: str, what: str) -> None:
    """Trace and compile the simulator."""
    _jitted(mode, what).lower(*X).compile()


@pytest.mark.parametrize(("mode", "what"), EXECUTE)
@pytest.mark.benchmark(group="galax.streams.spray")
def test_execute(compiled) -> None:
    """Run the compiled simulator once."""
    jax.block_until_ready(compiled(*X))
