"""Fixed-step kick-drift-kick leapfrog as a `jax.lax.scan`.

Unlike a `diffrax` solve, the number of steps is static, so the whole integration is
one `jax.lax.scan`: reverse-mode differentiation works (`jax.grad`, `jax.hessian`,
forward-over-reverse), memory is bounded by checkpointing blocks of steps, and saving
every ``save_every``-th state costs nothing extra.
"""

__all__ = ["leapfrog_scan"]

from collections.abc import Callable
from jaxtyping import Array, Float
from typing import TypeAlias

import jax
import jax.numpy as jnp

Vec: TypeAlias = Float[Array, "*batch 3"]
Saved: TypeAlias = Float[Array, "S *batch 3"]
Carry: TypeAlias = tuple[Vec, Vec, Vec]
AccFn: TypeAlias = Callable[[Float[Array, ""], Vec], Vec]


def leapfrog_scan(
    acc: AccFn,
    q0: Vec,
    p0: Vec,
    /,
    t0: float,
    dt: float,
    n_steps: int,
    *,
    save_every: int = 1,
    checkpoint: bool = True,
) -> tuple[Saved, Saved]:
    """Integrate ``n_steps`` kick-drift-kick leapfrog steps of size ``dt`` from ``t0``.

    Each step reuses the previous step's end force, so it costs one evaluation of
    ``acc``. ``dt`` may be negative (integrate backward). Returns the positions and
    velocities after every ``save_every``-th step, ``n_steps // save_every`` of them.

    Parameters
    ----------
    acc
        Acceleration ``acc(t, q)``, on raw arrays in consistent units.
    q0, p0
        Initial positions and velocities.
    t0, dt, n_steps
        Start time, step (signed) and number of steps; ``n_steps`` must be a multiple
        of ``save_every``.
    save_every
        Save the state after every this many steps.
    checkpoint
        Checkpoint each block of ``save_every`` steps (`jax.checkpoint`), so reverse
        mode stores one state per block instead of one per step.

    Examples
    --------
    A harmonic oscillator over one period, and its derivative with respect to the
    initial position by reverse mode:

    >>> import jax, jax.numpy as jnp
    >>> from galax.dynamics._src.experimental import leapfrog_scan
    >>> acc = lambda t, q: -q
    >>> q0, p0 = jnp.array([[1.0, 0.0, 0.0]]), jnp.zeros((1, 3))
    >>> dt = 2 * jnp.pi / 1000
    >>> qs, ps = leapfrog_scan(acc, q0, p0, 0.0, dt, 1000, save_every=100)
    >>> qs.shape, bool(jnp.allclose(qs[-1], q0, atol=1e-4))
    ((10, 1, 3), True)
    >>> end_x = lambda x: leapfrog_scan(acc, x, p0, 0.0, dt, 1000)[0][-1, 0, 0]
    >>> bool(jnp.allclose(jax.grad(end_x)(q0), jnp.array([[1.0, 0, 0]]), atol=1e-4))
    True

    """
    if n_steps % save_every:
        msg = f"n_steps ({n_steps}) must be a multiple of save_every ({save_every})"
        raise ValueError(msg)

    def step(carry: Carry, t1: Float[Array, ""]) -> tuple[Carry, None]:
        q, p, a = carry
        p = p + 0.5 * dt * a
        q = q + dt * p
        a = acc(t1, q)
        return (q, p + 0.5 * dt * a, a), None

    def block(carry: Carry, ts: Float[Array, " B"]) -> tuple[Carry, tuple[Vec, Vec]]:
        carry, _ = jax.lax.scan(step, carry, ts)
        return carry, carry[:2]

    blk = jax.checkpoint(block) if checkpoint else block
    dtype = jnp.result_type(q0)
    # each step's end time, one row per saved block
    ts = t0 + dt * jnp.arange(1, n_steps + 1, dtype=dtype)
    carry0 = (q0, p0, acc(jnp.asarray(t0, dtype=dtype), q0))
    _, (qs, ps) = jax.lax.scan(blk, carry0, ts.reshape(-1, save_every))
    return qs, ps
