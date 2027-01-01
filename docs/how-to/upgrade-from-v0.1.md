---
description: What to change in code written for galax v0.1.
---

# How to upgrade from galax v0.1

Code written for galax v0.1 needs new names in a few places, and some calls on a
batch of orbits return their arrays in a different order. This page lists both.

## Reinstall galax

galax used to be one package. It is now several (`galax.potential`,
`galax.orbits`, ...), and `galax` installs the main ones. Use a new environment,
or uninstall the old version first:

```bash
python -m pip uninstall galax
```

If you let `pip` upgrade v0.1 in place, it removes the old package last, and
that deletes files the new packages have just installed.

Then follow [How to install galax](install.md). The gala and galpy converters
and the matplotlib plots are now packages of their own. Installing gala, galpy
or matplotlib is no longer enough to get them, so ask for the extras:
`interop-gala`, `interop-galpy` and `plot-matplotlib`.

## Change the names

The table uses `gc`, `gd` and `gp` for `galax.coordinates`, `galax.dynamics` and
`galax.potential`.

<!-- prettier-ignore-start -->
| v0.1 | Now |
| --- | --- |
| `gp.TranslatedPotential(pot, translation=d)` | `gp.translate(pot, translation=d)` |
| `gp.FlattenedInThePotential(pot, q_z=0.8)` | `gp.flatten(pot, q_z=0.8)` |
| `gp.TriaxialInThePotential(pot, y_over_x=0.9, z_over_x=0.8)` | `gp.TransformedPotential(pot, gp.ops.Stretch(y_over_x=0.9, z_over_x=0.8))` |
| `gp.Vogelsberger08TriaxialNFWPotential` | `gp.papers.doi_10_1111_j_1365_2966_2007_12746_x` |
| `pot.compute_orbit(w, t)`, `pot.evaluate_orbit(w, t)` | `gd.compute_orbit(pot, w, t)`, `gd.evaluate_orbit(pot, w, t)` |
| `pot.parameters` | `pot.param_objs` |
| `ParametersAttribute`, `AbstractParametersAttribute`, `CompositeParametersAttribute` in `gp.params` | `ParamObjsAttribute`, `AbstractParamObjsAttribute`, `CompositeParamObjsAttribute` |
| `w.potential_energy(pot)`, `w.total_energy(pot)` | `gp.potential_energy(pot, w)`, `gp.total_energy(pot, w)` |
| `w.angular_momentum()` | `gd.specific_angular_momentum(w)` |
| `gc.ops.ConstantRotationZOperator(Omega_z=Omega)` | `gp.ops.ZRotation(gp.params.Linear(slope=Omega, point_value=u.Q(0, "deg")))` |
| `gd.cluster`, `gd.lagrange_points`, `gd.tidal_radius` | `galax.streams.cluster` and the functions in it |
| `gd.MockStream`, `gd.MockStreamArm` | the same names in `galax.streams` |
| the rest of `gd.mockstream`, such as `MockStreamGenerator` and `FardalStreamDF` | the same names in `galax.streams.legacy` |
| `gd.integrate_field(field, y0, ts)` | `gd.integrate_field(field, y0, ts[0], ts[-1], saveat=ts)` |
| `gd.loop_strategies` | `from galax.dynamics import loop_strategies` |
| `solver.solve(strategy, field, ...)` | `dataclasses.replace(solver, loop_strategy=strategy).solve(field, ...)` |
| `galax.interop.optional_deps` | `galax.interop.gala.optional_deps`, with `GSL_ENABLED` and `GALA_VERSION`; `OptDeps` is gone |
<!-- prettier-ignore-end -->

A few of these need more than the new name:

- **Moved and stretched potentials.** `gp.translate` and `gp.flatten` take the
  potential by position, not as `base_potential=`. They return a
  `gp.TransformedPotential`, so change any `isinstance` check. The parameters
  are on its operator: `pot.q_z` is now `pot.xop.q_z`. A function of time used
  as a translation must return a quantity, such as `u.Q([1, 0, 0], "kpc")`.
- **The Vogelsberger et al. (2008) halo.** Pass `m` and `r_s` by position. The
  old `q1` is now `b`, with `a = 1`, and the old ratio `a_r` is now a length,
  `r_a = a_r * r_s`. Give `c` too, which the old class fixed by
  $c^2 = 3 - q_1^2$. The function scales the axes so that $a^2 + b^2 + c^2 = 3$,
  as the paper does, and the old class didn't, so the numbers differ.
- **Rotation.** `Omega` must be an angle per time, so write `km rad/(s kpc)` for
  a pattern speed in `km/(s kpc)`. `ZRotation` also turns the velocity of a
  phase-space coordinate and adds the motion of the rotating frame. The old
  operator changed only the position.
- **Loop strategies.** A solver now follows the strategy you give it. v0.1
  ignored it when the times were scalars and solved the whole batch with shared
  steps. With `VMap`, `Vectorize` or `Scan` each orbit now takes its own steps,
  so the numbers change within the solver's tolerance.
- **Integrating a field.** `gd.integrate_field` takes the start and the end time
  by position, and the times to save as `saveat=`. Its default tolerance is now
  1e-8 instead of 1e-7, so the numbers change within that. A bare diffrax
  scheme, such as `solver=dfx.Tsit5()`, now takes adaptive steps.
- **N-body fields.** Solving an `NBodyField` needs float64. Turn on
  `jax_enable_x64` at the start of the program.
- **Events of a solver.** `gd.compute_orbit` no longer lets a solver's event act
  between the coordinate's own time and the first time you ask for. An event
  there used to stop the orbit early, under the later times.
- **Release times.** `ReleaseTimeSampler` no longer takes `units`.

`gp.params.ConstantParameter`, `LinearParameter` and `CustomParameter`,
`gd.omega`, and the `Integrator` class still work, with a `DeprecationWarning`
that says what to use. Pass the arguments of `LinearParameter` by name, because
their order changed.

## Index batches of orbits by orbit first

In v0.1, a batch of orbits shared one row of times, and when they also shared a
start and an end time, `OrbitSolver.solve` put time first. Now the batch always
comes first and every orbit has its own row of times:

```pycon
>>> import quaxed.numpy as jnp
>>> import unxt as u
>>> import galax.coordinates as gc
>>> import galax.dynamics as gd
>>> import galax.potential as gp

>>> pot = gp.HernquistPotential(
...     m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"), units="galactic"
... )
>>> w = gc.PhaseSpaceCoordinate(
...     q=u.Q([[8.0, 0, 0], [9.0, 0, 0]], "kpc"),
...     p=u.Q([[0, 220.0, 0], [0, 200.0, 0]], "km/s"),
...     t=u.Q(0.0, "Myr"),
... )
>>> ts = u.Q(jnp.linspace(0.0, 100.0, 5), "Myr")

>>> soln = gd.OrbitSolver().solve(gd.HamiltonianField(pot), w, ts[-1], saveat=ts)
>>> soln.ys[0].shape, soln.ts.shape  # v0.1: (5, 2, 3) and (5,)
((2, 5, 3), (2, 5))

>>> orbits = gd.compute_orbit(pot, w, ts)
>>> orbits.q.shape, orbits.t.shape  # v0.1: (2, 5) and (5,)
((2, 5), (2, 5))
```

For the last position of every orbit, `soln.ys[0][-1]` becomes
`soln.ys[0][..., -1, :]`. The solution's `t0`, `t1`, `result` and `stats` have
one entry per orbit too. When `OrbitSolver` solves an `NBodyField`, the bodies
are the batch, so `ys` is `(body, time, 3)`.

Two calls keep the old layout: `gd.integrate_field` still puts time first, and
the deprecated `gd.evaluate_orbit(..., integrator=...)` still gives one shared
row of times.

An integer index picks an orbit, with all of its times. In v0.1 `orbits[0]` kept
only the first time. To get every orbit at one time, index the last axis:

```pycon
>>> orbits[0].t
Q([  0.,  25.,  50.,  75., 100.], 'Myr')

>>> orbits[..., 0].t
Q([0., 0.], 'Myr')
```

A single orbit is unchanged: `orbit[0]` is still its first time.

## Replace the abstract classes that are gone

`gp.AbstractMultipolePotential`, `gp.AbstractPreCompositedPotential` and
`gp.AbstractTransformedPotential` are no longer public.

- In an `isinstance` check, name the classes you mean, such as
  `gp.TransformedPotential`.
- To write a potential of your own, subclass `gp.AbstractSinglePotential`, as in
  [How to define your own potential](define-a-potential.md).
- For a sum of potentials, build a `gp.CompositePotential`.
- For a class that wraps another potential, subclass `gp.AbstractPotential`, and
  define `units` and `constants` as properties that return the wrapped
  potential's. `gp.AbstractSinglePotential` can't see that the wrapped potential
  changes in time, and reports the wrapper as static.

## Add the temperature unit to a hand-built galactic system

galax now needs unxt 2.2 or later, where the `galactic` unit system has a
temperature unit. A system built from four units no longer equals it, so add
`K`:

```pycon
>>> u.unitsystem("kpc", "Myr", "solMass", "rad") == u.unitsystem("galactic")
False
>>> u.unitsystem("kpc", "Myr", "solMass", "rad", "K") == u.unitsystem("galactic")
True
```
