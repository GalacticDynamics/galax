---
description:
  Build a Milky Way potential and integrate the orbit of a star near the Sun.
---

# Your first orbit

Welcome to the `galax` documentation!

For practical reasons, this documentation generally assumes that you are
familiar with the Python programming language, including numerical and
computational libraries like [`numpy`][numpy], [`scipy`][scipy], and
[matplotlib](https://matplotlib.org/). If you need a refresher on Python
programming, we recommend starting with the
[official Python tutorial](https://docs.python.org/3/tutorial/), but many other
good resources are available on the internet, such as tutorials and lectures
specifically designed for
[using Python for scientific applications](https://scipy-lectures.org/).

On this introductory page, we will demonstrate a few common use cases for
`galax` and give an overview of the package functionality. For the examples
below, we will assume that the following imports have already been executed
because these packages will be generally required:

```pycon
>>> import unxt as u
>>> import jax.numpy as jnp
```

## Computing your first stellar orbit

One of the most common use cases for `galax` is to compute an orbit for a star
within a mass model for the Milky Way. To do this, we need to specify two
things: (1) the model of the Milky Way that we would like to use to represent
the mass distribution, and (2) the initial conditions of the star's orbit.

Mass models in `galax` are specified using Python classes that represent
standard gravitational potential models. For example, most of the standard,
parametrized gravitational potential models introduced in Binney & Tremaine,
_Galactic Dynamics_ (2nd ed., Princeton University Press, 2008) are available as
classes in the `galax.potential` module. The standard Milky Way model
recommended for use in `galax` is the `galax.potential.MilkyWayPotential`, which
is a pre-defined, multi-component mass model with its halo and nucleus fitted to
a compilation of Milky Way mass measurements from 10 pc to 200 kpc, as
[How the Milky Way models were fit](../explanation/how-the-milky-way-models-were-fit.md)
explains. We can create an instance of this model with the fiducial parameters
by instantiating the `galax.potential.MilkyWayPotential` class without any
input:

```pycon
>>> import galax.potential as gp
>>> mw = gp.MilkyWayPotential()
>>> mw
MilkyWayPotential(
  disk=MiyamotoNagaiPotential(...),
  halo=NFWPotential(...),
  bulge=HernquistPotential(...),
  nucleus=HernquistPotential(...),
  units=...,
  constants=...
)
```

This model, by default, contains four distinct potential components as listed in
the output above: disk, bulge, nucleus, and halo components. You can configure
any of the parameters of these components, or create your own "composite"
potential model using other potential models defined in `galax.potential`, but
for now we will use the fiducial model as we defined it, the variable `mw`.

All of the `galax.potential` class instances have a set of standard methods that
enable fast calculations of computed or derived quantities. For example, we
could compute the potential energy or the acceleration at a Cartesian position
near the Sun:

```pycon
>>> xyz = u.Q([-8.0, 0, 0], "kpc")
>>> mw.potential(xyz, t=0).uconvert("kpc2 / Myr2")
Q(-0.16440296, 'kpc2 / Myr2')
>>> mw.acceleration(xyz, t=0)
Q([ 0.00702262, -0. , -0. ], 'kpc / Myr2')
```

The values that are returned by most methods in `galax` are provided as
[`unxt.Quantity`][unxt.quantity.Quantity] objects, which represent numerical
data with associated physical units. [`Quantity`][unxt.quantity.Quantity]
objects can be re-represented in any equivalent units, so, for example, we could
display the energy or acceleration in other units:

```pycon
>>> mw.potential(xyz, t=0).uconvert("km2/s2")
Q(-157181.98979398, 'km2 / s2')
>>> mw.acceleration(xyz, t=0).uconvert("km/(s Myr)")
Q([ 6.86666358, -0. , -0. ], 'km / (Myr s)')
```

Now that we have a potential model, if we want to compute an orbit, we need to
specify a set of initial conditions to initialize the numerical orbit
integration. In `galax`, initial conditions and other positions in phase-space
(locations in position and velocity space) are defined using the
`galax.coordinates.PhaseSpacePosition` class. This class allows a number of
possible inputs, but one of the most common inputs are Cartesian position and
velocity vectors. As an example orbit, we will use a position and velocity that
is close to the Sun's Galactocentric position and velocity:

```pycon
>>> import galax.coordinates as gc
>>> psp = gc.PhaseSpacePosition(
...     q=u.Q([-8.1, 0, 0.02], "kpc"), p=u.Q([13, 245, 8.0], "km/s")
... )
```

`galax.coordinates.PhaseSpacePosition` needs the Cartesian position and velocity
as [`Quantity`][unxt.quantity.Quantity] objects, that is, with units. A
potential's unit system is in its `galax.potential.AbstractPotential.units`
attribute:

```pycon
>>> mw.units
unitsystem(['kpc', 'Myr', 'solMass', 'rad', 'K'])
```

Note that we could have used any length unit for the position and any velocity
unit for the velocity, because `galax` handles the unit conversions internally.

Now with a potential model defined and a set of initial conditions, we are set
to compute an orbit! To do this, we use the `galax.dynamics.evaluate_orbit`
function, which takes the potential as its first argument:

```pycon
>>> import galax.dynamics as gd
>>> t = u.Q(jnp.arange(0.0, 2_000.0, step=1.0), "Myr")
>>> orbit = gd.evaluate_orbit(mw, psp.w(units=mw.units), t=t)
```

By default, this uses an adaptive Dopri8 solver. The returned object is an
instance of the `galax.dynamics.Orbit` class, which is similar to the
`galax.coordinates.PhaseSpacePosition` but represents a collection of
phase-space positions at times:

```pycon
>>> orbit
Orbit(
  q=CartesianPos3D( x=Q([-8.1 , ...], 'kpc'), ... ), p=CartesianVel3D(...),
  t=Q([...], 'Myr'), frame=SimulationFrame(), interpolant=None )
```

`galax.dynamics.Orbit` objects have many of their own useful methods for
performing common tasks, like plotting an orbit:

<!-- skip: next -->

```pycon
>>> ax = orbit.plot(x="x", y="y")
```

```python exec="on" html="on" session="first-orbit"
import io

import jax.numpy as jnp
import matplotlib

matplotlib.use("agg")

import unxt as u
import galax.coordinates as gc
import galax.dynamics as gd
import galax.potential as gp

mw = gp.MilkyWayPotential()
psp = gc.PhaseSpacePosition(
    q=u.Q([-8.1, 0, 0.02], "kpc"), p=u.Q([13, 245, 8.0], "km/s")
)
ts = u.Q(jnp.arange(0, 2_000, step=1), "Myr")
orbit = gd.evaluate_orbit(mw, psp, ts)

ax = orbit.plot(x="x", y="y")
buffer = io.StringIO()
ax.figure.savefig(buffer, format="svg", bbox_inches="tight")
print(buffer.getvalue())
```

`galax.dynamics.Orbit` objects by default assume and use Cartesian coordinate
representations, but these can also be transformed into other representations,
like Cylindrical coordinates. For example, we could re-represent the orbit in
cylindrical coordinates and then plot the orbit in the "meridional plane":

```pycon
>>> import coordinax as cx
```

<!-- skip: next -->

```pycon
>>> ax = orbit.plot(x="rho", y="z", vector_representation=cx.vecs.CylindricalPos)
```

```python exec="on" html="on" session="first-orbit"
import coordinax as cx

ax = orbit.plot(x="rho", y="z", vector_representation=cx.vecs.CylindricalPos)
buffer = io.StringIO()
ax.figure.savefig(buffer, format="svg", bbox_inches="tight")
print(buffer.getvalue())
```

We can also estimate the pericenter, apocenter and eccentricity of the orbit
from its samples:

```pycon
>>> orbit.pericenter()
Q(8.00..., 'kpc')
>>> orbit.apocenter()
Q(9.30..., 'kpc')
>>> float(orbit.eccentricity())
0.0751...
```

See [How to summarize an orbit](../how-to/summarize-an-orbit.md) for the other
summaries and for how the spacing of the samples sets their accuracy.

## What else can `galax` do?

This page is meant to demonstrate a few initial things you may want to do with
`galax`. There is much more functionality that you can discover either through
the [tutorials](index.md) or by perusing the [reference](../reference/index.md).
Some other commonly-used functionality includes:

- Generating simulated "mock" stellar stream models
- Transformations to action-angle coordinates
- [Nonlinear dynamics and chaos indicators](../how-to/variational-equations.md)

## Where to go from here

The [home page](../index.md#where-to-start) lists the other parts of the
documentation. If your orbits run in float32, read
[Precision](../explanation/precision.md) first.
