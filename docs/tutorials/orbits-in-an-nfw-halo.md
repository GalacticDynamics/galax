---
description:
  Build an NFW dark-matter halo, integrate one orbit in it, then a thousand
  orbits in one call.
---

# Orbits in an NFW halo

In this tutorial we build a model of a dark-matter halo, integrate the orbit of
a star in it, and then integrate a thousand nearby orbits at once. At the end we
plot where those orbits have spread to after 4 Gyr, over contours of the halo's
potential.

The examples turn on 64-bit floats, which
[Precision](../explanation/precision.md) explains. We start with the imports:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import jax.random as jr
>>> import unxt as u
>>> import coordinax as cx
>>> import galax.coordinates as gc
>>> import galax.orbits as go
>>> import galax.potential as gp
```

## Build the halo

The NFW profile ([Navarro, Frenk & White 1996](https://doi.org/10.1086/177173))
describes the density of dark-matter halos in cosmological simulations. Its
density falls as $r^{-1}$ well inside a scale radius $r_s$ and as $r^{-3}$ far
outside it. Its enclosed mass grows without limit, so the profile has a mass
scale in place of a total mass. We give the scale radius, 10 kpc, and the
circular velocity at that radius, 200 km/s, and
`galax.potential.NFWPotential.from_circular_velocity` works out the mass scale
from them.

```pycon
>>> pot = gp.NFWPotential.from_circular_velocity(
...     v_c=u.Q(200.0, "km/s"), r_s=u.Q(10.0, "kpc"), units="galactic"
... )
```

The `"galactic"` unit system measures lengths in kpc, times in Myr and masses in
solar masses.

As a check, we can ask the potential for the circular velocity at
$(x, y, z) = (10, 0, 0)$ kpc, which is on the scale radius. A position can be
passed as a plain array, as a quantity, or as a `coordinax` vector. A plain
array is read in the potential's unit system, so the answer comes back as a
plain array in kpc/Myr. Plain arrays are generally the fastest form under
`jax.jit`, since they add the least overhead to each call.

=== "Arrays"

    ```pycon
    >>> x = jnp.array([10.0, 0, 0])
    >>> vc = pot.local_circular_velocity(x, 0.0)
    >>> u.Q(vc, "kpc/Myr").uconvert("km/s").round(6)
    Q(200., 'km / s')
    ```

=== "Quantities"

    ```pycon
    >>> x = u.Q([10.0, 0, 0], "kpc")
    >>> pot.local_circular_velocity(x, u.Q(0.0, "Myr")).uconvert("km/s").round(6)
    Q(200., 'km / s')
    ```

=== "Coordinates"

    ```pycon
    >>> x = cx.CartesianPos3D.from_([10.0, 0, 0], "kpc")
    >>> pot.local_circular_velocity(x, u.Q(0.0, "Myr")).uconvert("km/s").round(6)
    Q(200., 'km / s')
    ```

## Integrate one orbit

We start a star at 10 kpc from the center, moving at 175 km/s at right angles to
its position. That is slower than the circular velocity there, so the star falls
inward on an eccentric orbit. We save its phase-space position every 2 Myr for 4
Gyr.

=== "Arrays"

    ```pycon
    >>> v = u.ustrip("kpc/Myr", u.Q(175.0, "km/s"))
    >>> w0 = (jnp.array([10.0, 0, 0]), jnp.array([0, v, 0]))
    >>> t = jnp.linspace(0.0, 4_000.0, 2_001)
    >>> orbit = go.compute_orbit(pot, w0, t)
    ```

=== "Quantities"

    ```pycon
    >>> w0 = (u.Q([10.0, 0, 0], "kpc"), u.Q([0, 175.0, 0], "km/s"))
    >>> t = u.Q(jnp.linspace(0.0, 4_000.0, 2_001), "Myr")
    >>> orbit = go.compute_orbit(pot, w0, t)
    ```

=== "Coordinates"

    ```pycon
    >>> w0 = gc.PhaseSpacePosition(
    ...     q=cx.CartesianPos3D.from_([10.0, 0, 0], "kpc"),
    ...     p=cx.CartesianVel3D.from_([0, 175.0, 0], "km/s"),
    ... )
    >>> t = u.Q(jnp.linspace(0.0, 4_000.0, 2_001), "Myr")
    >>> orbit = go.compute_orbit(pot, w0, t)
    ```

The result is a `galax.orbits.Orbit` with one phase-space position per saved
time:

```pycon
>>> orbit.shape
(2001,)
>>> orbit.pericenter().round(1), orbit.apocenter().round(1)
(Q(8., 'kpc'), Q(10., 'kpc'))
```

The star swings between about 8 and 10 kpc from the center.
[What an orbit holds](../explanation/what-an-orbit-holds.md#how-the-summaries-are-estimated)
explains how these estimates are made. Here is the orbit seen from above:

<!-- skip: start -->

```pycon
>>> ax = orbit.plot(x="x", y="y")
>>> ax.set_aspect("equal")
```

<!-- skip: end -->

```python exec="on" html="on" session="nfw-halo"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import io

    import jax.numpy as jnp
    import matplotlib

    matplotlib.use("agg")

    import unxt as u
    import galax.orbits as go
    import galax.potential as gp

    pot = gp.NFWPotential.from_circular_velocity(
        v_c=u.Q(200.0, "km/s"), r_s=u.Q(10.0, "kpc"), units="galactic"
    )
    w0 = (u.Q([10.0, 0, 0], "kpc"), u.Q([0, 175.0, 0], "km/s"))
    t = u.Q(jnp.linspace(0.0, 4_000.0, 2_001), "Myr")
    orbit = go.compute_orbit(pot, w0, t)

    ax = orbit.plot(x="x", y="y")
    ax.set_aspect("equal")
    buffer = io.StringIO()
    ax.figure.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

The orbit does not close. In a halo whose density falls outward, the star turns
through between half a circle and a full circle from one pericenter to the next
(Binney & Tremaine 2008, section 3.1 and problems 3.16 and 3.17). In general
that angle is not a rational fraction of a full circle, so the orbit never
repeats itself. Over many passes it fills a ring between its pericenter and
apocenter.

## Choose a different solver

By default `galax.orbits.compute_orbit` integrates with `diffrax.Dopri8`, an
adaptive solver that chooses its own steps to meet an error tolerance. The times
we pass set where the orbit starts, ends and is saved, but not where the solver
steps. To use another solver, pass a `galax.orbits.OrbitSolver`. Here we use the
leapfrog solver `galax.integrate.Leapfrog` with a fixed step of 2 Myr. With a
fixed step its energy error stays bounded over many orbits. We pass
`diffrax.ConstantStepSize()` and the step size, `dt0`. Leapfrog can also choose
its own steps: see
[how to choose Leapfrog's steps adaptively](../how-to/adaptive-leapfrog.md).

```pycon
>>> import diffrax as dfx
>>> import galax.integrate as gi
>>> leapfrog = go.OrbitSolver(gi.Leapfrog(), stepsize_controller=dfx.ConstantStepSize())
>>> orbit_lf = go.compute_orbit(pot, w0, t, solver=leapfrog, dt0=u.Q(2.0, "Myr"))
>>> orbit_lf.pericenter().round(1), orbit_lf.apocenter().round(1)
(Q(8., 'kpc'), Q(10., 'kpc'))
```

The two solvers give the same pericenter and apocenter to 0.1 kpc.

## Integrate many orbits at once

`galax` integrates a batch of orbits in one call. We draw 1000 initial
conditions around the first star's, with a Gaussian scatter of 100 pc in each
position component and 1 km/s in each velocity component. The random numbers
come from `jax.random`, which needs a key:

```pycon
>>> n = 1_000
>>> kq, kp = jr.split(jr.key(42))
>>> dq = 0.1 * jr.normal(kq, (n, 3))  # kpc
>>> dp = jr.normal(kp, (n, 3))  # km/s
```

Then we build the batch of initial conditions and integrate it, in the same
three forms as before:

=== "Arrays"

    ```pycon
    >>> q = jnp.array([10.0, 0, 0]) + dq
    >>> p = u.ustrip("kpc/Myr", u.Q(jnp.array([0, 175.0, 0]) + dp, "km/s"))
    >>> orbits = go.compute_orbit(pot, (q, p), t)
    ```

=== "Quantities"

    ```pycon
    >>> ws = (
    ...     u.Q([10.0, 0, 0], "kpc") + u.Q(dq, "kpc"),
    ...     u.Q([0, 175.0, 0], "km/s") + u.Q(dp, "km/s"),
    ... )
    >>> orbits = go.compute_orbit(pot, ws, t)
    ```

=== "Coordinates"

    ```pycon
    >>> ws = gc.PhaseSpacePosition(
    ...     q=cx.CartesianPos3D.from_(jnp.array([10.0, 0, 0]) + dq, "kpc"),
    ...     p=cx.CartesianVel3D.from_(jnp.array([0, 175.0, 0]) + dp, "km/s"),
    ... )
    >>> orbits = go.compute_orbit(pot, ws, t)
    ```

The batch axis comes first and the time axis second:

```pycon
>>> orbits.shape
(1000, 2001)
```

## Plot where the orbits went

`orbits[:, -1]` picks out the last saved phase-space position of every orbit. We
plot those over contours of the potential in the $z = 0$ plane, which
`pot.plot.potential_contours` draws. Its `grid` argument takes one grid per
axis, or a fixed value for an axis to slice at:

<!-- skip: start -->

```pycon
>>> import matplotlib.pyplot as plt
>>> fig, ax = plt.subplots(figsize=(5, 5))
>>> grid = u.Q(jnp.linspace(-15, 15, 64), "kpc")
>>> fig = pot.plot.potential_contours(grid=(grid, grid, 0), ax=ax, cmap="Greys")
>>> final = orbits[:, -1]
>>> ax = final.plot(x="x", y="y", plot_function="scatter", ax=ax, s=1, alpha=0.5)
>>> ax.set_aspect("equal")
```

<!-- skip: end -->

```python exec="on" html="on" session="nfw-halo"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import jax.random as jr
    import matplotlib.pyplot as plt

    n = 1_000
    kq, kp = jr.split(jr.key(42))
    dq = 0.1 * jr.normal(kq, (n, 3))
    dp = jr.normal(kp, (n, 3))

    ws = (
        u.Q([10.0, 0, 0], "kpc") + u.Q(dq, "kpc"),
        u.Q([0, 175.0, 0], "km/s") + u.Q(dp, "km/s"),
    )
    orbits = go.compute_orbit(pot, ws, t)

    fig, ax = plt.subplots(figsize=(5, 5))
    grid = u.Q(jnp.linspace(-15, 15, 64), "kpc")
    pot.plot.potential_contours(grid=(grid, grid, 0), ax=ax, cmap="Greys")
    final = orbits[:, -1]
    final.plot(x="x", y="y", plot_function="scatter", ax=ax, s=1, alpha=0.5)
    ax.set_aspect("equal")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

The orbits started within several hundred parsecs of each other. Each has a
slightly different period, so after 4 Gyr they have spread along the ring that
the first orbit fills.

## Where to go from here

- [An orbit in a rotating bar](an-orbit-in-a-rotating-bar.md) makes a potential
  depend on time and checks a conserved quantity along an orbit.
- [Integrating fields](integrate-a-field.md) integrates any vector field, from
  exponential decay to an orbit.
- [What an orbit holds](../explanation/what-an-orbit-holds.md) explains the
  `galax.orbits.Orbit` object.
