---
description:
  Choose the solver, tolerance or time step for an orbit or a field, and check
  that the result is accurate enough.
---

# How to choose a solver

`galax.orbits.compute_orbit` and `galax.integrate.integrate_field` both take a
`solver`. This guide shows when to keep the default, how to change its
tolerance, and how to switch to a solver with a fixed step.

- To integrate an orbit accurately, keep the default and tighten its tolerance
  if you need to.
- To step on a fixed grid, or to have an energy error that stays level instead
  of growing slowly, use the leapfrog solver. Its error can still be much larger
  than the default's, as the
  [comparison over 10 Gyr](#compare-the-solvers-over-10-gyr) shows.

The examples turn on 64-bit floats, which
[Precision](../explanation/precision.md) explains:

```pycon
>>> from dataclasses import replace
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import diffrax as dfx
>>> import diffraxtra as dfxtra
>>> import quaxed.numpy as jnp
>>> import unxt as u
>>> import coordinax as cx
>>> import galax.coordinates as gc
>>> import galax.integrate as gi
>>> import galax.orbits as go
>>> import galax.potential as gp
```

## Start with the default

By default `compute_orbit` uses `galax.integrate.default_solver`. This is the
adaptive solver [`diffrax.Dopri8`][diffrax.Dopri8], which picks its own steps to
meet an error tolerance. The times you pass set where the orbit starts, ends and
is saved, but not where the solver steps.

This star moves between 2.1 and 8 kpc from the center of the Milky Way. We
integrate it for 1 Gyr:

```pycon
>>> pot = gp.MilkyWayPotential()
```

=== "Arrays"

    ```pycon
    >>> w0 = (jnp.array([8.0, 0, 0]), jnp.array([0, 0.1, 0.05]))  # kpc, kpc/Myr
    >>> t = jnp.linspace(0.0, 1_000.0, 101)  # Myr
    >>> orbit = go.compute_orbit(pot, w0, t)
    ```

=== "Quantities"

    ```pycon
    >>> w0 = (u.Q([8.0, 0, 0], "kpc"), u.Q([0, 0.1, 0.05], "kpc/Myr"))
    >>> t = u.Q(jnp.linspace(0.0, 1_000.0, 101), "Myr")
    >>> orbit = go.compute_orbit(pot, w0, t)
    ```

=== "Coordinates"

    ```pycon
    >>> w0 = gc.PhaseSpacePosition(
    ...     q=cx.CartesianPos3D.from_([8.0, 0, 0], "kpc"),
    ...     p=cx.CartesianVel3D.from_([0, 0.1, 0.05], "kpc/Myr"),
    ... )
    >>> t = u.Q(jnp.linspace(0.0, 1_000.0, 101), "Myr")
    >>> orbit = go.compute_orbit(pot, w0, t)
    ```

This potential does not change with time, so the star's energy is constant and
any change in it is the solver's error. Here the relative change stays below
$10^{-7}$:

```pycon
>>> def energy_error(orbit):
...     E = gp.total_energy(pot, orbit)
...     return float(jnp.abs(E / E[..., :1] - 1).max())
...

>>> energy_error(orbit) < 1e-7
True
```

## Change the tolerance

A small energy error does not guarantee a small position error. To check the
positions, integrate again with a tighter tolerance and compare. `rtol` and
`atol` are the relative and absolute tolerances of the step size controller, and
the default is `1e-8` for both:

```pycon
>>> tight = go.OrbitSolver(stepsize_controller=dfx.PIDController(rtol=1e-12, atol=1e-12))
>>> orbit_tight = go.compute_orbit(pot, w0, t, solver=tight)

>>> def largest_offset(orbit1, orbit2):
...     return (orbit1.q - orbit2.q).norm().max().ustrip("pc")
...

>>> bool(largest_offset(orbit, orbit_tight) < 1e-2)
True
```

The two orbits agree to within 0.01 pc over 1 Gyr, so the default is accurate
enough here. If they differ by more than you can accept, use the tighter
tolerance and compare it with one that is tighter still.

For float32 the default tolerance is too tight, and
[Precision](../explanation/precision.md) gives one that works.

## Use another adaptive solver

Pass another adaptive diffrax solver, such as [`diffrax.Tsit5`][diffrax.Tsit5],
as the `solver`. It runs with the other settings of the default:

```pycon
>>> orbit_tsit5 = go.compute_orbit(pot, w0, t, solver=dfx.Tsit5())
>>> bool(largest_offset(orbit_tsit5, orbit_tight) < 0.1)
True
```

## Take fixed steps with leapfrog

`galax.integrate.Leapfrog` is a symplectic solver. With a fixed step its energy
error goes up and down along the orbit but does not keep growing. Give it
`diffrax.ConstantStepSize()` and a step, `dt0`:

```pycon
>>> leapfrog = go.OrbitSolver(gi.Leapfrog(), stepsize_controller=dfx.ConstantStepSize())
>>> orbit_1 = go.compute_orbit(pot, w0, t, solver=leapfrog, dt0=u.Q(1.0, "Myr"))
```

To choose the step, halve it and compare the two orbits:

```pycon
>>> orbit_2 = go.compute_orbit(pot, w0, t, solver=leapfrog, dt0=u.Q(0.5, "Myr"))
>>> bool(largest_offset(orbit_1, orbit_2) < 50)
True
```

The error of leapfrog falls by a factor of about four each time you halve the
step. So the orbit with the 0.5 Myr step is off by about a third of the
difference between the two.

- Save a whole number of steps after the start, as we do here. Between steps
  `Leapfrog` interpolates linearly, which adds to the error.
- The step has to be short enough for the part of the orbit closest to the
  center, where the star moves fastest.
- `OrbitSolver` stops with an error after 65,536 steps. For a longer run, raise
  `max_steps`.
- With `error_estimate=True`, Leapfrog can also choose its own steps to meet a
  tolerance, but then its energy error grows slowly. See
  [how to choose Leapfrog's steps adaptively](adaptive-leapfrog.md).

## Compare the solvers over 10 Gyr

This figure shows the energy error of the same star over 10 Gyr. The blue line
is the default solver and the orange line is leapfrog with a step of 1 Myr:

```python exec="on" html="on"
import io

import diffrax as dfx
import jax
import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt

import quaxed.numpy as jnp
import galax.integrate as gi
import galax.orbits as go
import galax.potential as gp

with jax.enable_x64(True):  # the docs build does not set jax_enable_x64
    pot = gp.MilkyWayPotential()
    w0 = (jnp.array([8.0, 0, 0]), jnp.array([0, 0.1, 0.05]))
    t = jnp.linspace(0.0, 10_000.0, 1_001)
    leapfrog = go.OrbitSolver(gi.Leapfrog(), stepsize_controller=dfx.ConstantStepSize())

    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    for label, color, kw in (
        ("Dopri8, tolerance 1e-8 (default)", "tab:blue", {}),
        ("Leapfrog, 1 Myr", "tab:orange", {"solver": leapfrog, "dt0": 1.0}),
    ):
        E = gp.total_energy(pot, go.compute_orbit(pot, w0, t, **kw))
        error = jnp.abs(E / E[0] - 1).ustrip("")
        ax.semilogy(t[1:] / 1_000, error[1:], color=color, lw=0.8, label=label)
ax.set(xlabel="$t$ [Gyr]", ylabel="relative energy error", ylim=(1e-12, 1e-1))
ax.legend(loc="lower right")

svg = io.StringIO()
fig.savefig(svg, format="svg")
plt.close(fig)
print(svg.getvalue())
```

The error of the default solver grows slowly but stays below $10^{-7}$. The
error of leapfrog stays level, below $2 \times 10^{-3}$. The table gives upper
bounds on the largest errors over the same 10 Gyr, measured on orbits saved
every 1 Myr and rounded up. The position error is the distance to an orbit
integrated with `Dopri8` at a tolerance of 1e-13. The cost is the approximate
number of times the solver evaluates the force:

| solver     | tolerance or step | force evaluations | energy error | position error |
| ---------- | ----------------- | ----------------- | ------------ | -------------- |
| `Dopri8`   | 1e-6              | 33,000            | 5e-6         | 5 pc           |
| `Dopri8`   | 1e-8 (default)    | 52,000            | 5e-8         | 0.2 pc         |
| `Dopri8`   | 1e-12             | 140,000           | 2e-11        | 1e-5 pc        |
| `Tsit5`    | 1e-6              | 21,000            | 2e-5         | 500 pc         |
| `Tsit5`    | 1e-8              | 46,000            | 5e-7         | 2 pc           |
| `Leapfrog` | 1 Myr             | 10,000            | 2e-3         | 500 pc         |
| `Leapfrog` | 0.5 Myr           | 20,000            | 5e-4         | 100 pc         |

For this orbit, `Dopri8` is more accurate than `Tsit5` at the same tolerance.
These numbers are for one orbit in one potential, so check your own orbit as
above.

## Take a gradient through the orbit

Both `jax.jacfwd` and `jax.grad` work through an orbit with the default solver,
or with a scheme such as `dfx.Tsit5()`. If you need only one of them, a solver
made for it is faster: up to 3 times for `jax.jacfwd`, and up to 1.8 times for
`jax.grad`.

```pycon
>>> forward = replace(gi.default_solver, adjoint=dfx.ForwardMode())
>>> reverse = replace(gi.default_solver, adjoint=dfx.RecursiveCheckpointAdjoint())
```

For second derivatives, see
[How to save and differentiate a fixed-step orbit](fixed-step-orbit-hessians.md).

## Integrate a field

`galax.integrate.integrate_field` uses `galax.integrate.default_solver`:
`Dopri8` with adaptive steps and a tolerance of 1e-8. To change the tolerance,
replace its controller:

```pycon
>>> field = go.HamiltonianField(pot)
>>> y0 = (jnp.array([8.0, 0, 0]), jnp.array([0, 0.1, 0.05]))  # kpc, kpc/Myr
>>> ts = jnp.linspace(0.0, 1_000.0, 101)  # Myr
>>> solver = replace(
...     gi.default_solver, stepsize_controller=dfx.PIDController(rtol=1e-10, atol=1e-10)
... )
>>> soln = gi.integrate_field(field, y0, ts[0], ts[-1], saveat=ts, solver=solver)
```

A diffrax scheme, such as `solver=dfx.Tsit5()`, keeps the default's other
settings, so its steps are adaptive.

For fixed steps, give the whole grid of steps to `diffrax.StepTo`. Its times are
in the field's time unit, and the first and last have to be the start and the
end:

```pycon
>>> grid = jnp.linspace(0.0, 1_000.0, 1_001)  # steps of 1 Myr
>>> solver = dfxtra.DiffEqSolver(gi.Leapfrog(), stepsize_controller=dfx.StepTo(ts=grid))
>>> soln = gi.integrate_field(field, y0, ts[0], ts[-1], saveat=ts, solver=solver)
>>> bool(jnp.allclose(soln.ys[0][:, 0], orbit_1.q.x.ustrip("kpc")))
True
```

The tutorial [Integrating fields](../tutorials/integrate-a-field.md) covers
fields and their units.

## Fix a solver error

| Message                                                                              | What to do                                                                                                                                                                                                                                   |
| ------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| "The maximum number of solver steps was reached"                                     | Raise the solver's `max_steps`, loosen its tolerance, or take a longer step.                                                                                                                                                                 |
| "Cannot use adaptive step sizes with a solver that does not provide error estimates" | For `compute_orbit`, give `OrbitSolver` `stepsize_controller=diffrax.ConstantStepSize()`, and pass `dt0` to `compute_orbit`. For `integrate_field`, use `diffrax.StepTo`. For adaptive steps with `gi.Leapfrog`, pass `error_estimate=True`. |
| "Constant step size solvers cannot select step size automatically"                   | Pass `dt0` to `compute_orbit`. With `integrate_field`, pass `dt0` too, or use `diffrax.PIDController` for an adaptive solver.                                                                                                                |
| "Reverse-mode differentiation does not work for lax.while_loop"                      | Use the default solver, or give yours `adjoint=diffrax.RecursiveCheckpointAdjoint()`.                                                                                                                                                        |

## Compare with gala

- gala uses `LeapfrogIntegrator` by default for a static frame, with the step
  you pass as `dt`. `galax` uses an adaptive solver, so there is no `dt` to
  choose.
- `LeapfrogIntegrator` corresponds to `galax.integrate.Leapfrog`, and `dt` to
  `dt0`.
- For `DOPRI853Integrator`, use the default `Dopri8`. It is a different method
  of the same order. For potentials with C code, gala's tolerances are 1e-10 by
  default. Otherwise they are SciPy's, `rtol=1e-6` and `atol=1e-12`.
