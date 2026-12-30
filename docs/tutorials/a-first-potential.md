---
description:
  Build a Milky Way-like model from a disk, a bulge and a halo, evaluate it, and
  plot its rotation curve and its density.
---

# A Milky Way model from a disk, a bulge and a halo

In this tutorial we will build a model of a galaxy like the Milky Way from three
potentials: a disk, a bulge and a dark matter halo. We will evaluate the model's
potential, acceleration, density and circular velocity at the Sun, and finish
with two figures: the rotation curve of each component and of the whole model,
and a map of the density in a plane through the disk.

The figures need matplotlib, which the `plot-matplotlib` extra installs:

```bash
pip install "galax[plot-matplotlib]"
```

The examples turn on 64-bit floats, which
[Precision](../explanation/precision.md) explains. We start with the imports:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import coordinax as cx
>>> import unxt as u
>>> import galax.potential as gp
```

## Make the three components

First, make the disk. A Miyamoto–Nagai potential has a total mass, a scale
length `a` and a scale height `b`. We give every component the same unit system,
`"galactic"`, which measures lengths in kpc, times in Myr and masses in solar
masses:

```pycon
>>> disk = gp.MiyamotoNagaiPotential(
...     m_tot=u.Q(6e10, "Msun"), a=u.Q(3.0, "kpc"), b=u.Q(0.3, "kpc"), units="galactic"
... )
>>> disk.m_tot
Constant(Q(6.e+10, 'solMass'))
```

Notice that the mass comes back wrapped in `Constant`. Every parameter of a
potential is a function of time, and a constant one is the simplest case.

Next, make the bulge, a Hernquist sphere with a scale radius of 0.7 kpc:

```pycon
>>> bulge = gp.HernquistPotential(
...     m_tot=u.Q(1e10, "Msun"), r_s=u.Q(0.7, "kpc"), units="galactic"
... )
>>> bulge.r_s
Constant(Q(0.7, 'kpc'))
```

Then make the halo, an NFW profile with a scale radius of 16 kpc. Its mass `m`
is a scale mass, not a total mass, because the mass of an NFW halo grows without
limit as you go out:

```pycon
>>> halo = gp.NFWPotential(m=u.Q(6e11, "Msun"), r_s=u.Q(16.0, "kpc"), units="galactic")
>>> halo.units
unitsystem(['kpc', 'Myr', 'solMass', 'rad', 'K'])
```

## Put them together

Now add the three into one model with `CompositePotential`, giving each
component a name:

```pycon
>>> mw = gp.CompositePotential(disk=disk, bulge=bulge, halo=halo)
>>> list(mw)
['disk', 'bulge', 'halo']
```

Each part is a potential, like the model, so we can call the same `potential`,
`acceleration`, `density` and `local_circular_velocity` methods on `disk`,
`bulge` and `halo` as on `mw` below.

## Evaluate the potential at the Sun

Put the Sun 8 kpc from the center, in the plane of the disk, and evaluate the
potential there at time zero. A position can be a plain array, a quantity or a
coordinate object, and all three give the same number:

=== "Arrays"

    ```pycon
    >>> x = jnp.array([8.0, 0.0, 0.0])
    >>> mw.potential(x, 0.0)
    Array(-0.17315903, dtype=float64)
    ```

    A plain array is read in the model's unit system, so the position is in kpc,
    the time in Myr and the result in kpc²/Myr².

=== "Quantities"

    ```pycon
    >>> x = u.Q([8.0, 0.0, 0.0], "kpc")
    >>> mw.potential(x, u.Q(0.0, "Gyr"))
    Q(-0.17315903, 'kpc2 / Myr2')
    ```

=== "Coordinates"

    ```pycon
    >>> x = cx.CartesianPos3D.from_([8.0, 0.0, 0.0], "kpc")
    >>> mw.potential(x, u.Q(0.0, "Gyr"))
    Q(-0.17315903, 'kpc2 / Myr2')
    ```

From here on we use quantities. We keep the Sun's position and the time:

```pycon
>>> sun = u.Q([8.0, 0.0, 0.0], "kpc")
>>> t = u.Q(0.0, "Gyr")
>>> mw.potential(sun, t).uconvert("km2 / s2")
Q(-165553.4790926, 'km2 / s2')
```

## Find the acceleration

The acceleration is the force on a unit mass:

```pycon
>>> mw.acceleration(sun, t)
Q([-0.00696814, -0.        , -0.        ], 'kpc / Myr2')
```

Notice that only the $x$ component is nonzero, and that it is negative: a star
at the Sun is pulled toward the center. The gradient of the potential is the
same vector with the opposite sign:

```pycon
>>> mw.gradient(sun, t)
Q([0.00696814, 0.        , 0.        ], 'kpc / Myr2')
```

## Find the density

The model also gives the density of the mass that makes this potential. In solar
masses per cubic parsec it reads:

```pycon
>>> mw.density(sun, t).uconvert("Msun / pc3")
Q(0.08745956, 'solMass / pc3')
```

Let's see where that mass comes from. Loop over the components with `items()`:

```pycon
>>> {name: p.density(sun, t).uconvert("Msun / pc3").round(4) for name, p in mw.items()}
{'disk': Q(0.0769, 'solMass / pc3'), 'bulge': Q(0.0002, 'solMass / pc3'), 'halo': Q(0.0104, 'solMass / pc3')}
```

Notice that the disk gives most of the density at the Sun, and the halo most of
the rest.

## Find the circular velocity

A star on a circular orbit in the disk plane at the Sun moves at the circular
velocity:

```pycon
>>> mw.local_circular_velocity(sun, t).uconvert("km/s")
Q(230.86064201, 'km / s')
```

Here is what each component would give on its own:

```pycon
>>> {
...     name: p.local_circular_velocity(sun, t).uconvert("km/s").round(1)
...     for name, p in mw.items()
... }
{'disk': Q(159.6, 'km / s'), 'bulge': Q(67.4, 'km / s'), 'halo': Q(152.5, 'km / s')}
```

Notice that these do not add up to the total. The accelerations add, so the
squares of the circular velocities add.

## Evaluate many positions at once

A rotation curve needs the circular velocity at many radii. We give all the
positions in one array, with one row per position. Here are five radii in the
disk plane:

```pycon
>>> xs = u.Q([[2.0, 0, 0], [4.0, 0, 0], [8.0, 0, 0], [16.0, 0, 0], [32.0, 0, 0]], "kpc")
>>> xs.shape
(5, 3)
>>> mw.local_circular_velocity(xs, t).uconvert("km/s").round(1)
Q([195.9, 228.8, 230.9, 220.8, 209.9], 'km / s')
```

We get one circular velocity per position. Notice that the curve is nearly flat:
these five values lie between about 196 and 231 km/s.

For the plot we use 300 radii from 0.1 to 30 kpc:

```pycon
>>> R = jnp.linspace(0.1, 30.0, 300)
>>> xs = u.Q(jnp.stack([R, 0 * R, 0 * R], axis=-1), "kpc")
>>> vc = mw.local_circular_velocity(xs, t).uconvert("km/s")
>>> vc.shape
(300,)
```

## Plot the rotation curve

Now plot the circular velocity of each component and of the model against
radius:

<!-- skip: start -->

```pycon
>>> import matplotlib.pyplot as plt
>>> fig, ax = plt.subplots()
>>> for name, p in mw.items():
...     ax.plot(R, p.local_circular_velocity(xs, t).ustrip("km/s"), label=name)
...
>>> ax.plot(R, vc.ustrip("km/s"), color="k", label="total")
>>> ax.set(xlabel="R [kpc]", ylabel="circular velocity [km/s]", xlim=(0, 30), ylim=(0, 300))
>>> ax.legend(loc="upper center", ncols=4)
```

<!-- skip: end -->

```python exec="on" html="on" session="a-first-potential"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import io

    import jax.numpy as jnp
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    import unxt as u
    import galax.potential as gp

    disk = gp.MiyamotoNagaiPotential(
        m_tot=u.Q(6e10, "Msun"), a=u.Q(3.0, "kpc"), b=u.Q(0.3, "kpc"), units="galactic"
    )
    bulge = gp.HernquistPotential(
        m_tot=u.Q(1e10, "Msun"), r_s=u.Q(0.7, "kpc"), units="galactic"
    )
    halo = gp.NFWPotential(m=u.Q(6e11, "Msun"), r_s=u.Q(16.0, "kpc"), units="galactic")
    mw = gp.CompositePotential(disk=disk, bulge=bulge, halo=halo)
    t = u.Q(0.0, "Gyr")

    R = jnp.linspace(0.1, 30.0, 300)
    xs = u.Q(jnp.stack([R, 0 * R, 0 * R], axis=-1), "kpc")
    vc = mw.local_circular_velocity(xs, t).uconvert("km/s")

    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    for name, p in mw.items():
        ax.plot(R, p.local_circular_velocity(xs, t).ustrip("km/s"), label=name)
    ax.plot(R, vc.ustrip("km/s"), color="k", label="total")
    ax.set(
        xlabel="R [kpc]",
        ylabel="circular velocity [km/s]",
        xlim=(0, 30),
        ylim=(0, 300),
    )
    ax.legend(loc="upper center", ncols=4)
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(buffer.getvalue())
```

The black line is the model. The bulge, in orange, peaks at 0.7 kpc and then
falls. The disk, in blue, peaks near 4.7 kpc. The halo, in green, is still
rising at 30 kpc. Together they give a curve that stays between about 196 and
233 km/s from 2 to 30 kpc.

## Map the density

Last, we look at the density in the $x$–$z$ plane, which cuts through the disk
edge-on. Make a grid of positions with $y = 0$:

```pycon
>>> X, Z = jnp.meshgrid(jnp.linspace(-15, 15, 300), jnp.linspace(-6, 6, 120))
>>> grid = u.Q(jnp.stack([X, 0 * X, Z], axis=-1), "kpc")
>>> grid.shape
(120, 300, 3)
>>> rho = mw.density(grid, t).uconvert("Msun / pc3")
>>> rho.shape
(120, 300)
```

The grid keeps its shape, with one density per point. The grid has an even
number of points along each axis, so it misses the center, where the bulge and
halo densities are infinite. Plot the logarithm of the density as filled
contours from $10^{-2.5}$ to $10^{2}$ solar masses per cubic parsec:

<!-- skip: start -->

```pycon
>>> fig, ax = plt.subplots()
>>> levels = jnp.linspace(-2.5, 2.0, 19)
>>> log_rho = jnp.log10(rho.ustrip("Msun / pc3"))
>>> cs = ax.contourf(X, Z, log_rho, levels=levels, extend="both")
>>> ax.set(aspect="equal", xlabel="x [kpc]", ylabel="z [kpc]")
>>> fig.colorbar(cs, label="log10 density [Msun / pc3]")
```

<!-- skip: end -->

```python exec="on" html="on" session="a-first-potential"
with jax.enable_x64(True):
    X, Z = jnp.meshgrid(jnp.linspace(-15, 15, 300), jnp.linspace(-6, 6, 120))
    grid = u.Q(jnp.stack([X, 0 * X, Z], axis=-1), "kpc")
    rho = mw.density(grid, t).uconvert("Msun / pc3")

    fig, ax = plt.subplots(figsize=(7, 3.2), layout="constrained")
    levels = jnp.linspace(-2.5, 2.0, 19)
    cs = ax.contourf(
        X, Z, jnp.log10(rho.ustrip("Msun / pc3")), levels=levels, extend="both"
    )
    ax.set(aspect="equal", xlabel="x [kpc]", ylabel="z [kpc]")
    fig.colorbar(cs, label="log10 density [Msun / pc$^3$]")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(buffer.getvalue())
```

The thin bright band along $z = 0$ is the disk, and the bright spot at the
center is the bulge. Above and below the disk the contours turn round, because
there the density comes from the bulge and the halo, which are both round.

We have built a model of a galaxy from a disk, a bulge and a halo, found its
potential, acceleration, density and circular velocity at the Sun, and plotted
its rotation curve and its density.

## Next steps

- [How to combine potentials](../how-to/combine-potentials.md) starts from the
  Milky Way models that `galax` provides and changes, replaces or removes their
  components.
- [The density of a Milky Way model](density-of-a-potential.md) turns a
  potential into a density object of its own.
- [Your first orbit](first-orbit.md) integrates the orbit of a star in a Milky
  Way model.
- The [`galax.potential` reference](../reference/api/potential/index.md) lists
  every potential, among them the [disks](../reference/api/potential/disks.md)
  and the [spherical models](../reference/api/potential/spherical.md), and the
  functions [`potential`][galax.potential.potential],
  [`acceleration`][galax.potential.acceleration],
  [`gradient`][galax.potential.gradient], [`density`][galax.potential.density]
  and [`local_circular_velocity`][galax.potential.local_circular_velocity]
  behind the methods we used.
