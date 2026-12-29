---
description:
  How OrbitSolver integrates a batch of orbits, as one system with one step-size
  controller or orbit by orbit, and when to choose each.
---

# Batches of orbits

`OrbitSolver` can integrate a batch of orbits in two ways, and they give
different answers. The solver's `loop_strategy` field picks one.

## One system, or one orbit at a time

With shared control, `loop_strategy=NoLoop`, the batch is one system of
equations with one step-size controller, and every orbit takes the same steps.
The controller's default error norm is the root mean square over the whole
batch, so it can accept a step whose error for one orbit is above the tolerance
when the rest of the batch has small errors. An orbit's result also depends on
which other orbits are in its batch. A controller with
`norm=optimistix.max_norm` holds the tolerance for every orbit;
[How to choose Leapfrog's steps adaptively](../how-to/adaptive-leapfrog.md#integrate-a-batch-of-orbits)
shows one.

With per-orbit control, `VMap`, `Vectorize` or `Scan`, each orbit has its own
controller, and its result doesn't depend on the rest of the batch. `Scan`
solves the orbits one after another and needs less memory.

For large batches, J. Bovy measured the shared solve as two to three times
cheaper per orbit than per-orbit control
([arXiv:2611.14614](https://arxiv.org/abs/2611.14614), Section 4.5).

## An example

Here an orbit close to the centre of a Hernquist potential, which needs small
steps, is integrated alone and in a batch with 255 copies of an outer disc
orbit. The numbers are the inner orbit's largest position error over 300 Myr,
against a solve at a much tighter tolerance, divided by its largest radius.

```pycon
>>> import diffrax as dfx
>>> import jax
>>> import jax.numpy as jnp
>>> import jaxmore.loop_strategies as lstrat
>>> import galax.orbits as go
>>> import galax.potential as gp
>>> jax.config.update("jax_enable_x64", True)

>>> field = go.HamiltonianField(gp.HernquistPotential(m_tot=1e12, r_s=5, units="galactic"))
>>> # kpc and kpc/Myr
>>> inner = (jnp.array([0.3, 0.0, 0.0]), jnp.array([0.0, 0.5, 0.1]))
>>> outer = (jnp.array([8.0, 0.0, 0.0]), jnp.array([0.0, 0.225, 0.0]))
>>> ts = jnp.linspace(0.0, 300.0, 301)  # Myr

>>> tight = go.OrbitSolver(stepsize_controller=dfx.PIDController(rtol=1e-12, atol=1e-12))
>>> q_ref = tight.solve(field, inner, 0.0, 300.0, saveat=ts).ys[0]

>>> def inner_error(strategy, n_outer):
...     q0 = jnp.stack([inner[0]] + [outer[0]] * n_outer)
...     p0 = jnp.stack([inner[1]] + [outer[1]] * n_outer)
...     solver = go.OrbitSolver(loop_strategy=strategy)
...     q = solver.solve(field, (q0, p0), 0.0, 300.0, saveat=ts).ys[0][0]
...     err = jnp.linalg.norm(q - q_ref, axis=-1).max()
...     return float(err / jnp.linalg.norm(q_ref, axis=-1).max())
...

>>> [f"{inner_error(lstrat.NoLoop, n):.0e}" for n in (0, 255)]
['2e-07', '7e-06']
>>> [f"{inner_error(lstrat.VMap, n):.0e}" for n in (0, 255)]
['2e-07', '2e-07']
```

With shared control the inner orbit's error grows in the large batch. With
per-orbit control it stays the same.

## The default

`OrbitSolver` defaults to `loop_strategy=Determine`. A batch on a shared time
grid gets shared control. A batch with batched start or end times, or a batched
first step `dt0`, gets per-orbit control: `Scan` on a CPU and `Vectorize` on
other devices. An N-body field, whose particles pull on each other, is always
solved as one system, and a per-orbit strategy raises an error for it.

## Choosing

Choose per-orbit control when every orbit has to meet the tolerance, or when an
orbit's result must not depend on the rest of its batch, as in a fit or a
gradient. Set the strategy when you build the solver, or copy a solver with
`dataclasses.replace` for one call:

```pycon
>>> import dataclasses
>>> import jaxmore.loop_strategies as lstrat
>>> import galax.orbits as go
>>> solver = go.OrbitSolver(loop_strategy=lstrat.VMap)
>>> scan = dataclasses.replace(solver, loop_strategy=lstrat.Scan)
```

`compute_orbit` and `evaluate_orbit` take the strategy from the solver passed to
them.

## The layout of the result

`OrbitSolver.solve` returns `ys` with the batch first, then the save times, then
the three components: `(*batch, time, 3)`. `ts` is `(*batch, time)`, one row per
orbit. `t0`, `t1`, `result` and `stats` have one entry per orbit. An `Orbit` has
the same order, so `orbit.shape` is `(*batch, time)`.
