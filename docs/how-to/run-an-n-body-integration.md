---
description:
  Integrate particles that pull on each other, alone or inside a galaxy, and
  check the time step and the gradients.
---

# How to run an N-body integration

`galax.nbody` integrates particles that pull on each other. This guide follows a
massless star around a massive body. It then gives the star mass, and last puts
the body and the massless star inside the Milky Way.

If your particles only feel a potential and not each other, use
`galax.orbits.compute_orbit` instead, as in
[Orbits in an NFW halo](../tutorials/orbits-in-an-nfw-halo.md).

`galax.nbody` needs 64-bit floats, so turn them on first:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> from dataclasses import replace
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import galax.nbody as gn
>>> import galax.potential as gp
```

## Describe the particles

Put each group of particles in a `galax.nbody.Component`. It takes positions `q`
and velocities `p` of shape `(N, 3)`, masses `m` and softening lengths `h`. By
default a particle pulls like a Plummer sphere with scale radius `h`. The `kind`
is `"massive"` (the default) for particles that pull on the others, or
`"tracer"` for massless particles that only feel the pull.

Here the body has $10^7\,M_\odot$ and moves at 1.5 km/s along $y$. The star is a
tracer 100 pc away, moving 5 km/s faster:

=== "Arrays"

    Plain arrays are read in the units you give the system below. For
    `"galactic"` these are kpc, kpc/Myr and $M_\odot$:

    ```pycon
    >>> kms = u.Q(1.0, "km/s").ustrip("kpc/Myr")
    >>> body = gn.Component(
    ...     name="body",
    ...     q=jnp.array([[0.0, 0.0, 0.0]]),
    ...     p=jnp.array([[0.0, 1.5, 0.0]]) * kms,
    ...     m=1e7,
    ...     h=0.2,
    ... )
    >>> star = gn.Component(
    ...     name="star",
    ...     q=jnp.array([[0.1, 0.0, 0.0]]),
    ...     p=jnp.array([[0.0, 6.5, 0.0]]) * kms,
    ...     m=0.0,
    ...     h=0.2,
    ...     kind="tracer",
    ... )
    ```

=== "Quantities"

    ```pycon
    >>> body = gn.Component(
    ...     name="body",
    ...     q=u.Q([[0.0, 0.0, 0.0]], "kpc"),
    ...     p=u.Q([[0.0, 1.5, 0.0]], "km/s"),
    ...     m=u.Q(1e7, "Msun"),
    ...     h=u.Q(200.0, "pc"),
    ... )
    >>> star = gn.Component(
    ...     name="star",
    ...     q=u.Q([[0.1, 0.0, 0.0]], "kpc"),
    ...     p=u.Q([[0.0, 6.5, 0.0]], "km/s"),
    ...     m=0.0,
    ...     h=u.Q(200.0, "pc"),
    ...     kind="tracer",
    ... )
    ```

=== "Coordinates"

    Convert the position and velocity of a phase-space position to Quantities:

    ```pycon
    >>> from plum import convert
    >>> import galax.coordinates as gc
    >>> w_body = gc.PhaseSpacePosition(
    ...     q=u.Q([[0.0, 0.0, 0.0]], "kpc"), p=u.Q([[0.0, 1.5, 0.0]], "km/s")
    ... )
    >>> w_star = gc.PhaseSpacePosition(
    ...     q=u.Q([[0.1, 0.0, 0.0]], "kpc"), p=u.Q([[0.0, 6.5, 0.0]], "km/s")
    ... )
    >>> body = gn.Component(
    ...     name="body",
    ...     q=convert(w_body.q, u.Q),
    ...     p=convert(w_body.p, u.Q),
    ...     m=u.Q(1e7, "Msun"),
    ...     h=u.Q(200.0, "pc"),
    ... )
    >>> star = gn.Component(
    ...     name="star",
    ...     q=convert(w_star.q, u.Q),
    ...     p=convert(w_star.p, u.Q),
    ...     m=0.0,
    ...     h=u.Q(200.0, "pc"),
    ...     kind="tracer",
    ... )
    ```

A pair uses the larger of its two softening lengths, so giving the star the same
`h` does not change the force on it. It does let the time-step check below
include the star.

Join the components into a `galax.nbody.System`. It converts them to one unit
system, here `"galactic"`, which is kpc, Myr and $M_\odot$, with velocities in
kpc/Myr:

```pycon
>>> system = gn.System.from_(body, star, units="galactic")
>>> system.names
('body', 'star')
```

## Integrate

A `galax.nbody.NBodyField` gives the acceleration of every particle, from the
massive particles and from a background potential. Build it from the system and
the potential, which must have the same units. With no background, use
[`galax.potential.NullPotential`][galax.potential.null.NullPotential]:

```pycon
>>> field = gn.NBodyField.from_(system, gp.NullPotential(units="galactic"))
```

`galax.nbody.evolve` takes steps of a fixed size `dt`.
`galax.nbody.check_timestep` returns the largest step it considers safe for the
positions and the time you give it, as a number in the field's time unit, here
Myr. It warns if your `dt` is larger. The safe step is shorter where the
acceleration is larger, the softening length is smaller, or the background is
denser. A particle with `h = 0` is checked only against the background density,
so with no background it is not checked at all.

`system.particles` holds the positions `q` and velocities `p` of all the
particles as plain arrays:

```pycon
>>> w = system.particles
>>> round(gn.check_timestep(field, w.q, 0.0, dt=u.Q(0.5, "Myr")), 2)
0.79
```

Start at time 0 and run 2000 steps of 0.5 Myr, which is 1 Gyr. Save the start
and every second step:

```pycon
>>> sol = gn.evolve(field, w.q, w.p, 0.0, u.Q(0.5, "Myr"), 2000, save_every=2)
```

`sol.ts` holds the save times. `sol.ys` holds the positions and the velocities,
as plain arrays of shape (saves, particles, 3) in the field's units.
`System.split` separates them by component along the particle axis, which is
`axis=-2`:

```pycon
>>> q = system.split(u.Q(sol.ys[0], "kpc"), axis=-2)
>>> q["star"].shape
(1001, 1, 3)
>>> q["body"][-1, 0].round(2)
Q([0.  , 1.53, 0.  ], 'kpc')
```

The body moves in a straight line, because nothing pulls on it. The star stays
between 78 and 100 pc from it:

```pycon
>>> distance = jnp.linalg.norm(u.ustrip("kpc", q["star"] - q["body"]), axis=-1)
>>> distance.min().round(3), distance.max().round(3)
(Array(0.078, dtype=float64), Array(0.1, dtype=float64))
```

The plot shows the two paths. The star (orange) loops around the body (blue) as
they move along $y$:

```python exec="on" html="on" session="nbody"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import io

    import matplotlib

    matplotlib.use("agg")

    import matplotlib.pyplot as plt

    import unxt as u
    import galax.nbody as gn
    import galax.potential as gp

    def integrate(q_body, p_body, separation, pot, dt, n_steps):
        """Return the positions (S, 2, 3) of the body and the star in kpc."""
        q_body, p_body = u.Q([q_body], "kpc"), u.Q([p_body], "km/s")
        h = u.Q(200.0, "pc")
        body = gn.Component(name="body", q=q_body, p=p_body, m=u.Q(1e7, "Msun"), h=h)
        star = gn.Component(
            name="star",
            q=q_body + u.Q([[separation, 0.0, 0.0]], "kpc"),
            p=p_body + u.Q([[0.0, 5.0, 0.0]], "km/s"),
            m=0.0,
            h=h,
            kind="tracer",
        )
        system = gn.System.from_(body, star, units="galactic")
        field = gn.NBodyField.from_(system, pot)
        w = system.particles
        save_every = n_steps // 1000
        return gn.evolve(field, w.q, w.p, 0.0, dt, n_steps, save_every=save_every).ys[0]

    qs = integrate(
        [0.0, 0.0, 0.0],
        [0.0, 1.5, 0.0],
        0.1,
        gp.NullPotential(units="galactic"),
        0.5,
        2000,
    )
    fig, ax = plt.subplots(figsize=(7, 2.5), layout="constrained")
    ax.plot(qs[:, 0, 1], qs[:, 0, 0], label="body")
    ax.plot(qs[:, 1, 1], qs[:, 1, 0], lw=1, label="star")
    ax.set(xlabel="$y$ [kpc]", ylabel="$x$ [kpc]", aspect="equal")

    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2)
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

## Give both particles mass

To make the star pull back on the body, copy it with `dataclasses.replace`,
change its `kind` and give it a mass:

```pycon
>>> companion = replace(star, m=u.Q(5e6, "Msun"), kind="massive")
>>> pair = gn.System.from_(body, companion, units="galactic")
>>> pair_field = gn.NBodyField.from_(pair, gp.NullPotential(units="galactic"))
>>> w = pair.particles
>>> pair_sol = gn.evolve(pair_field, w.q, w.p, 0.0, u.Q(0.5, "Myr"), 2000, save_every=2)
```

The body no longer moves in a straight line. The star pulls it back and forth
along $x$, as far as 67 pc:

```pycon
>>> q = pair.split(pair_sol.ys[0], axis=-2)
>>> q["body"][..., 0].max().round(3)
Array(0.067, dtype=float64)
```

## Check the time step

`check_timestep` only looks at the positions you give it, so it does not see a
closer approach later in the run. Check the finished run too.
`galax.nbody.total_energy` returns the energy of the massive particles at each
save. If the background potential does not change in time, the energy should
stay constant, so its drift is a check on the time step. For the pair above, its
relative change stays below $10^{-4}$:

```pycon
>>> energy = gn.total_energy(pair_field, pair_sol)
>>> bool(jnp.all(jnp.abs(energy / energy[0] - 1) < 1e-4))
True
```

Tracers have no mass, so this energy says nothing about them. To check a tracer,
run again with half the step. Double the number of steps and `save_every`, so
that both runs save at the same times, and compare the positions. For the first
run, every coordinate at the two step sizes agrees to within 1 pc at every save:

```pycon
>>> w = system.particles
>>> fine = gn.evolve(field, w.q, w.p, 0.0, u.Q(0.25, "Myr"), 4000, save_every=4)
>>> bool(jnp.all(jnp.abs(fine.ys[0] - sol.ys[0]) < 1e-3))
True
```

## Add a background potential

Every particle, massive or tracer, also feels the background potential. Here it
is `galax.potential.MilkyWayPotential`, which is in `"galactic"` units like the
system. The star is the massless tracer again. Start the body 10 kpc from the
center at 200 km/s, with the star 10 pc away and 5 km/s faster:

```pycon
>>> body = replace(
...     body, q=u.Q([[10.0, 0.0, 0.0]], "kpc"), p=u.Q([[0.0, 200.0, 0.0]], "km/s")
... )
>>> star = replace(
...     star, q=u.Q([[10.01, 0.0, 0.0]], "kpc"), p=u.Q([[0.0, 205.0, 0.0]], "km/s")
... )
>>> mw_system = gn.System.from_(body, star, units="galactic")
>>> mw_field = gn.NBodyField.from_(mw_system, gp.MilkyWayPotential())
```

The Milky Way's pull adds to the acceleration of both particles, so the safe
step is now shorter. It gets shorter still where the orbit comes closer to the
center, so use 0.1 Myr, well below the value at the start:

```pycon
>>> w = mw_system.particles
>>> round(gn.check_timestep(mw_field, w.q, 0.0, dt=u.Q(0.1, "Myr")), 2)
0.21
>>> mw_sol = gn.evolve(mw_field, w.q, w.p, 0.0, u.Q(0.1, "Myr"), 10_000, save_every=10)
```

The two orbits lie on top of each other in the Galaxy, so look at the position
of the star relative to the body. The star stays within 76 pc of the body for
the whole 1 Gyr, so it is still bound to it:

```pycon
>>> q = mw_system.split(mw_sol.ys[0], axis=-2)
>>> offset = q["star"] - q["body"]
>>> bool(jnp.all(jnp.linalg.norm(offset, axis=-1) < 0.076))
True
```

To check this run, halve the step as for the first run. With steps of 0.05 Myr,
the position of the star relative to the body changes by less than 0.01 pc at
every save.

The left panel shows both orbits in the Galaxy. The right panel shows the star
relative to the body, which is the blue dot:

```python exec="on" html="on" session="nbody"
with jax.enable_x64(True):
    qs = integrate(
        [10.0, 0.0, 0.0], [0.0, 200.0, 0.0], 0.01, gp.MilkyWayPotential(), 0.1, 10_000
    )
    offset = 1e3 * (qs[:, 1] - qs[:, 0])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    axes[0].plot(qs[:, 0, 0], qs[:, 0, 1], label="body")
    axes[0].plot(qs[:, 1, 0], qs[:, 1, 1], lw=1, label="star")
    axes[0].set(xlabel="$x$ [kpc]", ylabel="$y$ [kpc]", aspect="equal")
    axes[0].legend()
    axes[1].plot(offset[:, 0], offset[:, 1], lw=0.5, color="C1")
    axes[1].plot(0, 0, "o", color="C0")
    axes[1].set(
        xlabel=r"$x_\mathrm{star} - x_\mathrm{body}$ [pc]",
        ylabel=r"$y_\mathrm{star} - y_\mathrm{body}$ [pc]",
        aspect="equal",
    )
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

## Run more particles

A component can hold any number of particles. Give `q` and `p` one row per
particle, and `m` and `h` either one value or one per particle. The cost of a
step grows as the number of massive particles times the number of all particles.

`galax.nbody.DirectSum` sums the forces by default. For large runs on a GPU, use
`galax.nbody.PallasDirectSum` instead, by passing `backend=gn.PallasDirectSum()`
to `NBodyField.from_`. On a CPU it runs `DirectSum`.

From a few $10^5$ particles on a GPU, `backend=gn.BarnesHut()` is faster. It
builds a tree and takes groups of distant particles together. At a million
particles on a laptop GPU, one force evaluation is several times faster than
with `PallasDirectSum`. On a CPU it overtakes `DirectSum` from a few $10^4$
particles. The forces are approximate. `theta` sets how approximate, and at the
default 0.6 the median relative error is below about $5 \times 10^{-4}$. It
supports only Plummer softening, and computes in float32 by default.

Its lists have fixed capacities. If one overflows, the results are NaN, and its
`stats` method tells which. `stats` takes the sources and the targets, which the
field builds from the positions. The massive particles are the first `n_massive`
rows, and `self_index` is a particle's own row among the sources, or -1 for a
tracer. Give it positions from before the NaN, here the first system's initial
ones:

```pycon
>>> backend = gn.BarnesHut()
>>> null = gp.NullPotential(units="galactic")
>>> tree_field = gn.NBodyField.from_(system, null, backend=backend)
>>> q, n = system.particles.q, tree_field.n_massive
>>> rows = jnp.arange(q.shape[0])
>>> sources = gn.Sources(
...     q=q[:n],
...     m=(tree_field.masses * tree_field.active)[:n],
...     h=tree_field.softening[:n],
... )
>>> targets = gn.Targets(
...     q=q, h=tree_field.softening, self_index=jnp.where(rows < n, rows, -1)
... )
>>> stats = tree_field.backend.stats(sources, targets)
>>> bool(stats["invalid"])
False
>>> [name for name, over in stats["overflow"].items() if over]
[]
```

The list names the capacities to raise. `frontier`, `cells` and `direct` are
arguments of `BarnesHut`. `leaves` and `target_leaves` are raised through its
`leaf_factor` and `leaf_floor`.

## Check a gradient through a long run

`jax.grad` works through `evolve`. After a long run, though, the gradient may
describe only very small changes, even when the run itself is fine. Small
differences add up over many orbits. With many particles the motion is also
chaotic, and [Metz et al. (2021)](https://arxiv.org/abs/2111.05803) describe how
gradients fail in chaotic simulations.

Before you rely on a gradient, compare the change it predicts with the change
you get. Change the parameter by as much as you care about, for example by the
uncertainty of a mass or by one update of a fit. Check both directions. A
central difference averages the two, so their errors can cancel.

Here is that check for the pair in
[Give both particles mass](#give-both-particles-mass). The function multiplies
the mass of the body, which is the first particle, by a factor. It returns the
final distance between the two particles:

```pycon
>>> w = pair.particles
>>> def final_distance(factor):
...     masses = pair_field.masses.at[0].multiply(factor)
...     scaled = replace(pair_field, masses=masses)
...     sol = gn.evolve(scaled, w.q, w.p, 0.0, u.Q(0.5, "Myr"), 2000)
...     body, star = sol.ys[0][-1]
...     return jnp.linalg.norm(star - body)
...
>>> start, slope = jax.value_and_grad(final_distance)(1.0)
```

Print the predicted and the actual change of the distance in pc, for 0.01% more
mass, 3% more mass and 3% less mass:

```pycon
>>> def compare(change):
...     predicted = slope * change
...     actual = final_distance(1 + change) - start
...     return round(1e3 * float(predicted), 3), round(1e3 * float(actual), 3)
...
>>> [compare(change) for change in (1e-4, 0.03, -0.03)]
[(-0.029, -0.028), (-8.602, 19.214), (8.602, 26.391)]
```

The gradient predicts the change for 0.01% well. For 3% it does not, and for 3%
more mass it even has the wrong sign. The star goes around the body more than 12
times in this run, and by the end 3% more mass moves it by more than 50 degrees
along its orbit.

If the two changes differ by more than you can accept, change the parameter by
less at a time, shorten the run or differentiate another quantity. Repeat the
check for each quantity you differentiate and each parameter, because some fail
sooner than others.

Do not use `gn.StopGrad`, one of the settings for a backend's `grad`, as a way
around this. By default it ignores how the forces between the particles change
with their positions, masses and softening lengths. In this example it would
make the gradient exactly zero.

To make the gradient faster at the cost of memory, see `adjoint` in the
docstring of `galax.nbody.evolve`.

## Change the softening kernel or the solver

All the particles share one softening kernel, Plummer's by default. To use
another, for example `galax.nbody.SplineKernel`, pass it to the backend as
`backend=gn.DirectSum(kernel=gn.SplineKernel())`. The meaning of `h` depends on
the kernel. For `SplineKernel` it is the radius beyond which the force is
Newtonian. At the center its potential is as deep as Plummer's with a softening
of `h / 2.8`, but the forces differ. After you change the kernel,
[check the time step](#check-the-time-step) again.

`evolve` uses the leapfrog solver `galax.integrate.Leapfrog` by default. To use
another explicit diffrax solver, such as [`diffrax.Dopri8`][diffrax.Dopri8],
pass it as `solver`, for example `solver=diffrax.Dopri8()`. The steps stay fixed
at `dt` with any solver.

## Compare with gala

- gala's `DirectNBody` takes a potential for each particle. In `galax.nbody`
  every particle has a mass and a softening length, and all of them share one
  softening kernel.
- A particle whose potential is `None` in gala is a component with
  `kind="tracer"`.
- gala's `external_potential` is the second argument of `NBodyField.from_`.
- gala's `frame`, for a rotating frame, has no counterpart in `galax.nbody`.
- gala integrates with `DOPRI853Integrator` by default, which sets its own step
  from an error tolerance. `evolve` takes steps of exactly `dt`, so a `dt` from
  a gala script may be too large.
