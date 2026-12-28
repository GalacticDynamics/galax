---
description:
  What an Orbit stores, how its arrays are shaped, and how the pericenter,
  apocenter, eccentricity, maximum height and period are estimated from its
  samples.
---

# What an orbit holds

An `Orbit` is the result of integrating one or many initial conditions in a
potential. This page describes what it stores and then explains how the
[orbit summaries](../reference/api/orbits/summaries.md) turn its samples into a
pericenter, an apocenter, an eccentricity, a maximum height and a period. To use
the summaries, see [How to summarize an orbit](../how-to/summarize-an-orbit.md).

The examples use the Kepler orbit of that guide, whose pericenter, apocenter and
radial period have closed forms. The star starts at its 10 kpc apocenter with a
speed of 160 km/s.

```pycon
>>> import quaxed.numpy as jnp
>>> import unxt as u
>>> import galax.coordinates as gc
>>> import galax.potential as gp
>>> import galax.orbits as go
>>> pot = gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units="galactic")
>>> w0 = gc.PhaseSpaceCoordinate(
...     q=u.Q([10.0, 0, 0], "kpc"),
...     p=u.Q([0, 160.0, 0], "km/s"),
...     t=u.Q(0.0, "Gyr"),
... )
>>> orbit = go.compute_orbit(pot, w0, u.Q(jnp.linspace(0, 2, 2001), "Gyr"))
```

## What an `Orbit` stores

An `Orbit` has five fields: the positions `q`, the velocities `p`, the times
`t`, the reference `frame`, and an `interpolant` that is `None` unless the orbit
was integrated with `dense=True`. It does not store the potential it was
integrated in.

The positions and velocities are coordinax vectors, which carry their own
components and units. An integration produces Cartesian vectors, and the
summaries accept any other representation of them.

```pycon
>>> type(orbit.q).__name__, type(orbit.p).__name__
('CartesianPos3D', 'CartesianVel3D')
```

The batch axes of an orbit come first and the time axis is last. A single orbit
with 2001 samples has positions of shape `(2001,)`. Three orbits integrated
together have positions of shape `(3, 2001)`, and they share one array of times
of shape `(2001,)`:

```pycon
>>> orbit.q.shape, orbit.t.shape
((2001,), (2001,))
>>> w0s = gc.PhaseSpaceCoordinate(
...     q=u.Q([[10.0, 0, 0]] * 3, "kpc"),
...     p=u.Q([[0, 120.0, 0], [0, 160.0, 0], [0, 190.0, 0]], "km/s"),
...     t=u.Q([0.0, 0.0, 0.0], "Gyr"),
... )
>>> orbits = go.compute_orbit(pot, w0s, u.Q(jnp.linspace(0, 2, 2001), "Gyr"))
>>> orbits.q.shape, orbits.t.shape
((3, 2001), (2001,))
```

In gala the time axis comes first and the orbits last, so an `Orbit` of the same
three orbits has shape `(2001, 3)` there.

An orbit's `t` can also hold one row of times per orbit, with shape
`(*batch, T)`. This is what `jax.vmap` gives when you map a function that
computes one orbit, because it stacks every array the function returns:

```pycon
>>> import jax
>>> ts = u.Q(jnp.linspace(0, 2, 2001), "Gyr")
>>> def orbit_of(v):
...     w0 = gc.PhaseSpaceCoordinate(
...         q=u.Q([10.0, 0, 0], "kpc"),
...         p=u.Q(jnp.array([0, 1.0, 0]) * v, "km/s"),
...         t=u.Q(0.0, "Gyr"),
...     )
...     return go.compute_orbit(pot, w0, ts)
...
>>> speeds = jnp.array([120.0, 160.0, 190.0])
>>> vorbits = jax.vmap(orbit_of)(speeds)
>>> vorbits.q.shape, vorbits.t.shape
((3, 2001), (3, 2001))
```

To keep one shared row of times instead, pass the `out_axes` from
`go.shared_time_out_axes`. It needs an orbit with the structure the function
returns, which `jax.eval_shape` gives without computing one:

```pycon
>>> axes = go.shared_time_out_axes(jax.eval_shape(orbit_of, speeds[0]))
>>> vorbits = jax.vmap(orbit_of, out_axes=axes)(speeds)
>>> vorbits.q.shape, vorbits.t.shape
((3, 2001), (2001,))
```

For a single orbit, indexing with an integer picks one time and gives a
phase-space coordinate, and a slice keeps an orbit with fewer samples:

```pycon
>>> type(orbit[0]).__name__, type(orbit[:3]).__name__
('PhaseSpaceCoordinate', 'Orbit')
>>> orbit[:3].t
Q([0., 1., 2.], 'Myr')
```

For a batch, an integer picks one orbit at every time and gives a phase-space
coordinate, whichever way the orbit holds its times:

```pycon
>>> vorbits[0].q.shape, vorbits[0].t.shape
((2001,), (2001,))
```

An orbit integrated with `dense=True` also stores a continuous interpolant of
the solution, and calling the orbit with a time evaluates it. The result is an
`Orbit` at that time, without an interpolant of its own. Here is the radius a
little after the first pericenter, which is at about 89 Myr:

```pycon
>>> dense = go.compute_orbit(pot, w0, u.Q(jnp.linspace(0, 2, 21), "Gyr"), dense=True)
>>> dense(u.Q(0.0895, "Gyr")).q.norm().round(3)
Q(4.239, 'kpc')
```

## How the summaries are estimated

The summaries use only the samples of an orbit. An orbit has no analytic
pericenter, and the integrator does not look for one. A pericenter is a local
minimum of the radius $r$ along the orbit, so the summaries find the local
minima among the samples and then refine and combine them.

### Local extrema as a mask

A sample is a local maximum when it is larger than both neighbours. The
summaries find them with one comparison of each sample against the sample before
it and the sample after it. The result is a boolean mask with the same shape as
the samples. A minimum is a maximum of the negated series, and `zmax` takes the
maxima of $|z|$.

The first sample has no sample before it and the last has none after it. The
code gives each of them a NaN neighbour, and a comparison with NaN is false, so
neither can be an extremum. A pericenter or apocenter that falls exactly on the
first or last sample is therefore not found, and an orbit that is too short to
contain a pericenter has none.

The pericenter, apocenter and `zmax` also accept a sample that is equal to both
of its neighbours. A circular orbit whose radius is exactly the same at every
sample has its radius as the pericenter and apocenter with this rule, and NaN
without it. An integrated circular orbit has small errors in the radius, and its
extrema come from those errors, so its pericenter and apocenter are close to the
radius. A sample equal to only one neighbour does not count, because it may be a
shoulder of a rising stretch. The period uses the strict comparison, so a flat
series has no peaks.

The orbit here has 41 samples spaced 10 Myr apart. Its radius has two minima in
0.4 Gyr, and the pericenters with `reduce=None` have a value at those two
samples and NaN at the other 39. With `approximate=True` they are the sampled
values:

```pycon
>>> short = go.compute_orbit(pot, w0, u.Q(jnp.linspace(0, 0.4, 41), "Gyr"))
>>> peris, times = go.pericenter(short, reduce=None, approximate=True)
>>> peris.shape
(41,)
>>> times[~jnp.isnan(times)]
Q([ 90., 270.], 'Myr')
```

### The parabola vertex

The true pericenter is rarely at a sample. The sample next to it is only the
lowest of the samples, and its value is above the true minimum by an amount that
grows with the spacing of the samples. Near a minimum $r$ is close to a
parabola, so each extremum is moved to the vertex of the parabola through it and
its two neighbours.

For a maximum at $t_1$ with neighbours at $t_0$ and $t_2$ and values $f_0$,
$f_1$ and $f_2$, the divided differences are $d_0 = (f_1 - f_0)/h_0$ and
$d_1 = (f_2 - f_1)/h_1$, with $h_0 = t_1 - t_0$ and $h_1 = t_2 - t_1$. The
parabola about $t_1$ is $f_1 + b\,(t - t_1) + a\,(t - t_1)^2$ with

$$
a = \frac{d_1 - d_0}{h_0 + h_1}, \qquad
b = \frac{d_0 h_1 + d_1 h_0}{h_0 + h_1},
$$

its vertex is at $t_1 - b/(2a)$, and its value there is $f_1 - b^2/(4a)$.
Because the formulas use divided differences, the spacing of the samples may be
uneven, and decreasing times work. If the three samples are equal then $a = 0$
and the sample is kept as it is.

With `approximate=True` this step is skipped and the sampled value and time are
used. On the 10 Myr samples above, the sampled minima are at 90 and 270 Myr,
while the vertices are at 89.05 and 267.06 Myr, and the closed-form times are
88.96 and 266.89 Myr:

```pycon
>>> peris, times = go.pericenter(short, reduce=None)
>>> times[~jnp.isnan(times)].round(1)
Q([ 89.1, 267.1], 'Myr')
```

The how-to guide gives the accuracy that the vertices reach for different
spacings of the samples, in
[Choose how finely to sample](../how-to/summarize-an-orbit.md#choose-how-finely-to-sample).

### Fixed shapes

The number of extrema depends on the orbit, and a list with a data-dependent
length cannot be traced by `jax.jit`, which needs every shape to be known before
it runs. The summaries never build such a list. They return arrays with the
shape of the samples, with the extrema at their own positions and NaN elsewhere,
and the final `reduce` is a function that ignores NaN, by default `jnp.nanmean`.
The pericenter of a batch of orbits is a plain reduction over the last axis, and
the same code works for one orbit and for many.

The cost of this choice is that `reduce=None` returns arrays with one entry per
sample even though few of them are extrema. The benefit is that the summaries
work inside `jax.jit` and `jax.vmap`, and that they are differentiable. The
samples that are not extrema receive a harmless substitute before the parabola
formulas are evaluated, so that a NaN or a repeated time in one place does not
make the gradient at another place NaN.

```pycon
>>> import jax
>>> jax.jit(go.pericenter)(orbit).round(3)
Q(4.237, 'kpc')
```

### The radius, the height and the other series

`pericenter` and `apocenter` apply the same code to the norm of the positions,
`zmax` to $|z|$ after converting the positions to Cartesian, and `eccentricity`
combines the two results as

$$
e = \frac{r_\mathrm{apo} - r_\mathrm{peri}}{r_\mathrm{apo} + r_\mathrm{peri}},
$$

so it is NaN whenever either of them is.

### The period from peak to peak

The period of a series is estimated from the times of its peaks. For the series
itself and for its negation, the code finds the interior samples that are
strictly larger than both neighbours. The mean time between consecutive peaks is
the time from the first peak to the last divided by the number of gaps, because
the intermediate times cancel. The period is the mean of this spacing for the
peaks and for the dips.

This uses the sample times of the peaks and does not refine them with a
parabola. Each end is located to one sample, so the error of the period is at
most about the sample spacing divided by the number of gaps, and it falls as the
orbit covers more periods. At least two peaks and two dips are needed, and with
fewer the period is NaN.

The period is also NaN when the oscillation is too small to count. The mean peak
value and the mean dip value must differ by at least `amplitude_threshold`,
which keeps small numerical wiggles from counting as an oscillation. The default
is 0.01 kpc.

For an orbit the function applies this to $x$, $y$ and $z$. A series that does
not oscillate, such as $z$ of a planar orbit, has no peaks and gives NaN.
