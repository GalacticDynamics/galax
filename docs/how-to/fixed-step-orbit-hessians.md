---
description:
  Integrate orbits on a fixed grid of steps with diffraxtra's ScanAdjoint, save
  every k-th step, and take Hessians with respect to the initial conditions.
---

# How to save and differentiate a fixed-step orbit

Fitting a stellar stream often needs second derivatives of an orbit with respect
to its initial conditions. This guide integrates orbits on a fixed grid of steps
with `diffraxtra.ScanAdjoint`, which supports both reverse- and forward-mode
autodiff, so `jax.hessian` works through the solve. It also shows how to save
every $k$-th step with `saveat=`, which is the cheapest way to save under
`ScanAdjoint`.

```pycon
>>> import diffrax as dfx
>>> import jax
>>> import diffraxtra as dfxtra
>>> import quaxed.numpy as jnp
>>> import unxt as u
>>> import galax.coordinates as gc
>>> import galax.fields as gf
>>> import galax.orbits as go
>>> import galax.potential as gp
```

## Build a fixed-step solver

`ScanAdjoint` runs exactly `max_steps` steps, so it needs a fixed grid.
`diffraxtra.fixed_steps` gives the start, the end, a `diffrax.StepTo` controller
on the grid, and the number of steps. The times are in the potential's time
unit, here Myr. We take 1000 steps of 1 Myr with the `Leapfrog` solver:

```pycon
>>> pot = gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")
>>> t0, t1, stepto, n_steps = dfxtra.fixed_steps(0.0, 1.0, 1000)
>>> solver = go.OrbitSolver(
...     gf.Leapfrog(),
...     stepsize_controller=stepto,
...     adjoint=dfxtra.ScanAdjoint(),
...     max_steps=n_steps,
... )
```

## Save every k-th step

`compute_orbit` takes a `diffrax.SaveAt` as `saveat=`. The times `ts` then give
only the start and the end of the integration. `SaveAt(t0=True, steps=100)`
saves the start and every 100th step. The initial conditions can be arrays in
the potential's units, quantities, or a `PhaseSpacePosition`:

```pycon
>>> saveat = dfx.SaveAt(t0=True, steps=100)
```

=== "Arrays"

    ```pycon
    >>> w0 = jnp.array([15.0, 0, 10, 0, 0.17, -0.05])  # kpc, kpc/Myr
    >>> orbit = go.compute_orbit(
    ...     pot, w0, jnp.array([0.0, 1000.0]), solver=solver, saveat=saveat
    ... )
    >>> orbit.t
    Q([   0.,  100.,  200.,  300.,  400.,  500.,  600.,  700.,  800.,  900.,
       1000.], 'Myr')
    ```

=== "Quantities"

    ```pycon
    >>> w0 = (u.Q([15.0, 0, 10], "kpc"), u.Q([0, 0.17, -0.05], "kpc/Myr"))
    >>> orbit = go.compute_orbit(
    ...     pot, w0, u.Q([0.0, 1000.0], "Myr"), solver=solver, saveat=saveat
    ... )
    >>> orbit.t
    Q([   0.,  100.,  200.,  300.,  400.,  500.,  600.,  700.,  800.,  900.,
       1000.], 'Myr')
    ```

=== "Coordinates"

    ```pycon
    >>> w0 = gc.PhaseSpacePosition(
    ...     q=u.Q([15.0, 0, 10], "kpc"), p=u.Q([0, 0.17, -0.05], "kpc/Myr")
    ... )
    >>> orbit = go.compute_orbit(
    ...     pot, w0, u.Q([0.0, 1000.0], "Myr"), solver=solver, saveat=saveat
    ... )
    >>> orbit.t
    Q([   0.,  100.,  200.,  300.,  400.,  500.,  600.,  700.,  800.,  900.,
       1000.], 'Myr')
    ```

These are the values that saving at `ts` on the same grid gives. Saving at `ts`
costs more, because under `ScanAdjoint` every step evaluates its interpolant at
the next save times. Keep `ts` for times off the grid. `Leapfrog` interpolates
linearly between steps, so those saves are only as accurate as the second-order
scheme.

A `PhaseSpaceCoordinate` does not work with this solver. `compute_orbit` first
integrates it from its time `t` to `ts[0]` with the same solver, and that leg is
not on the grid, even when `t` equals `ts[0]`. Start from a `PhaseSpacePosition`
or from arrays as above.

## Take the Hessian

`jax.hessian` works through the solve. Here is the Hessian of the squared radius
at the end with respect to the six initial coordinates:

```pycon
>>> def r2_end(w, solver):
...     orbit = go.compute_orbit(
...         pot, w, jnp.array([0.0, 1000.0]), solver=solver, saveat=saveat
...     )
...     return jnp.sum(u.ustrip("kpc", orbit.q.x[-1]) ** 2)
...
>>> w0 = jnp.array([15.0, 0, 10, 0, 0.17, -0.05])
>>> hess = jax.jit(jax.hessian(r2_end))(w0, solver)
>>> hess.shape
(6, 6)
```

`diffrax.DirectAdjoint` gives the same Hessian, but its reverse mode is usually
slower.

`OrbitSolver`'s default adjoint, `diffrax.ForwardMode`, has no reverse mode, and
`diffrax.RecursiveCheckpointAdjoint` has no forward mode, so `jax.hessian` fails
through both.
