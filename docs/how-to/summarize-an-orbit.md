---
description:
  Get the pericenter, apocenter, eccentricity, maximum height and period of an
  orbit, and choose how finely to sample it.
---

# How to summarize an orbit

An integrated orbit is a list of positions and velocities at many times. This
guide reduces it to a few numbers: the pericenter, the apocenter, the
eccentricity, the maximum height above the $z = 0$ plane, and the period. The
functions are in `galax.orbits`, and each one is also a method of the orbit.

We use an orbit in a point-mass (Kepler) potential, because its pericenter,
apocenter, eccentricity and period have closed forms to compare with.

```pycon
>>> import quaxed.numpy as jnp
>>> import unxt as u
>>> import galax.coordinates as gc
>>> import galax.potential as gp
>>> import galax.orbits as go
```

## Set up an orbit with known answers

The star starts at 10 kpc with a speed of 160 km/s along $y$, which is below the
circular speed there. The start is therefore the apocenter. We integrate for 2
Gyr and keep 2001 samples, one every Myr:

```pycon
>>> pot = gp.KeplerPotential(m_tot=u.Q(1e11, "Msun"), units="galactic")
>>> w0 = gc.PhaseSpaceCoordinate(
...     q=u.Q([10.0, 0, 0], "kpc"),
...     p=u.Q([0, 160.0, 0], "km/s"),
...     t=u.Q(0.0, "Gyr"),
... )
>>> ts = u.Q(jnp.linspace(0, 2, 2001), "Gyr")
>>> orbit = go.compute_orbit(pot, w0, ts)
```

The semi-major axis is $a = (2/r_0 - v_0^2/GM)^{-1}$, and the orbit has
$r_\mathrm{peri} = 2a - r_0$, $e = r_0/a - 1$, and the period
$2\pi\sqrt{a^3/GM}$ in $r$:

```pycon
>>> GM = pot.constants["G"] * u.Q(1e11, "Msun")
>>> a = 1 / (2 / u.Q(10.0, "kpc") - u.Q(160.0, "km/s") ** 2 / GM)
>>> peri_true = (2 * a - u.Q(10.0, "kpc")).uconvert("kpc")
>>> e_true = float(10.0 / a.uconvert("kpc").value - 1)
>>> T_true = (2 * jnp.pi * jnp.sqrt(a**3 / GM)).uconvert("Myr")
>>> peri_true.round(3), round(e_true, 3), T_true.round(1)
(Q(4.237, 'kpc'), 0.405, Q(177.9, 'Myr'))
```

## Get the five summaries

Each function takes the orbit as its first argument:

```pycon
>>> go.pericenter(orbit).round(3)
Q(4.237, 'kpc')
>>> go.apocenter(orbit).round(3)
Q(10., 'kpc')
>>> go.eccentricity(orbit).round(3)
Array(0.405, dtype=float64)
```

The methods of the orbit give the same numbers:

```pycon
>>> orbit.pericenter().round(3)
Q(4.237, 'kpc')
```

The orbit is in the $xy$ plane, so its maximum height is 0. `zmax` returns the
mean of the local maxima of $|z|$:

```pycon
>>> go.zmax(orbit)
Q(0., 'kpc')
```

`estimate_period` on an orbit returns the period of $x$, $y$ and $z$ in turn.
The value for $z$ is NaN because $z$ does not oscillate:

```pycon
>>> go.estimate_period(orbit).round(1)
Q([177.9, 177.9,   nan], 'Myr')
```

For the radial period, give `estimate_period` the times and any series, here the
radius. The result has the unit of the times:

```pycon
>>> go.estimate_period(orbit.t, orbit.q.norm()).round(1)
Q(177.9, 'Myr')
```

The function ignores an oscillation whose mean peak and mean dip differ by less
than `amplitude_threshold`, which is 0.01 kpc by default. A plain array needs a
plain-number threshold, and a Quantity that is not a length needs a threshold in
its own unit.

## Get every extremum and its time

By default the pericenter is the mean of the local minima of $r$ over the orbit,
as in gala. To reduce them differently, pass a function as `reduce`. It is
called as `reduce(values, axis=-1)`, with NaN at the samples that are not
minima, so `reduce=jnp.nanmin` gives the smallest pericenter and
`reduce=jnp.nanmax` the largest apocenter.

With `reduce=None` the function returns every extremum and its time, as two
arrays with one entry per sample. Both are NaN at the samples that are not
extrema. This replaces gala's `func=None, return_times=True`. The first three
pericenters are half a radial period, then one and a half, then two and a half:

```pycon
>>> peris, times = go.pericenter(orbit, reduce=None)
>>> peris.shape, times.shape
((2001,), (2001,))
>>> times[~jnp.isnan(times)][:3].round(1)
Q([ 89. , 266.9, 444.8], 'Myr')
```

## Choose how finely to sample

The summaries are estimated from the samples, so the spacing of the samples sets
their accuracy. A local minimum of $r$ is a sample below both neighbours, and by
default each one moves to the vertex of the parabola through it and its two
neighbours. This is the `approximate=False` behaviour. With `approximate=True`
the summary uses the sampled values themselves and is cheaper, but its error
falls more slowly as the samples get closer.

With 2001 samples the samples are 1 Myr apart. The pericenter with the parabola
is within $10^{-5}$ kpc of the exact value, and without it within $10^{-3}$ kpc.
The eccentricity is within $10^{-6}$, and the radial period is within 0.1 Myr:

```pycon
>>> bool(abs(go.pericenter(orbit) - peri_true) < u.Q(1e-5, "kpc"))
True
>>> bool(abs(go.pericenter(orbit, approximate=True) - peri_true) < u.Q(1e-3, "kpc"))
True
>>> bool(abs(go.eccentricity(orbit) - e_true) < 1e-6)
True
>>> T = go.estimate_period(orbit.t, orbit.q.norm())
>>> bool(abs(T - T_true) < u.Q(0.1, "Myr"))
True
```

With 201 samples, 10 Myr apart, the same four summaries are within
$2 \times 10^{-2}$ kpc, $10^{-1}$ kpc, $2 \times 10^{-3}$ and 1 Myr:

```pycon
>>> orbit_coarse = go.compute_orbit(pot, w0, u.Q(jnp.linspace(0, 2, 201), "Gyr"))
>>> bool(abs(go.pericenter(orbit_coarse) - peri_true) < u.Q(2e-2, "kpc"))
True
>>> bool(abs(go.pericenter(orbit_coarse, approximate=True) - peri_true) < u.Q(1e-1, "kpc"))
True
>>> bool(abs(go.eccentricity(orbit_coarse) - e_true) < 2e-3)
True
>>> T = go.estimate_period(orbit_coarse.t, orbit_coarse.q.norm())
>>> bool(abs(T - T_true) < u.Q(1.0, "Myr"))
True
```

The period error comes from locating the first and last peaks to one sample, and
is spread over the number of periods in the orbit. To estimate a period well,
integrate for many periods and keep several samples per period.

## Summarize many orbits at once

Initial conditions with a batch shape give an orbit with a batch shape, and
every summary has that shape, except that `estimate_period` of an orbit adds a
trailing axis of 3, one period each for $x$, $y$ and $z$:

```pycon
>>> w0s = gc.PhaseSpaceCoordinate(
...     q=u.Q([[10.0, 0, 0]] * 3, "kpc"),
...     p=u.Q([[0, 120.0, 0], [0, 160.0, 0], [0, 190.0, 0]], "km/s"),
...     t=u.Q([0.0, 0.0, 0.0], "Gyr"),
... )
>>> orbits = go.compute_orbit(pot, w0s, ts)
>>> go.pericenter(orbits).round(2)
Q([2.01, 4.24, 7.23], 'kpc')
>>> go.eccentricity(orbits).shape
(3,)
>>> go.estimate_period(orbits).shape
(3, 3)
```

All the orbits share one array of times of shape `(T,)`. The summaries compare
with the closed form for each speed to within $2 \times 10^{-4}$ kpc:

```pycon
>>> speeds = u.Q([120.0, 160.0, 190.0], "km/s")
>>> a = 1 / (2 / u.Q(10.0, "kpc") - speeds**2 / GM)
>>> peri_each = (2 * a - u.Q(10.0, "kpc")).uconvert("kpc")
>>> bool(jnp.all(abs(go.pericenter(orbits) - peri_each) < u.Q(2e-4, "kpc")))
True
```

The summaries also work inside `jax.vmap` and `jax.jit`, so a function of the
initial conditions can return a summary. Here the function takes the speed as a
plain number in km/s and returns the pericenter in kpc:

```pycon
>>> import jax
>>> def pericenter_of(speed):
...     w = gc.PhaseSpaceCoordinate(
...         q=u.Q([10.0, 0, 0], "kpc"),
...         p=u.Q([0, speed, 0], "km/s"),
...         t=u.Q(0.0, "Gyr"),
...     )
...     return go.pericenter(go.compute_orbit(pot, w, ts)).value
...
>>> peri_vmap = jax.vmap(pericenter_of)(jnp.asarray([120.0, 160.0, 190.0]))
>>> bool(jnp.all(jnp.abs(peri_vmap - peri_each.value) < 2e-4))
True
```

## Differentiate a summary

A summary has a derivative with respect to the initial conditions. The default
orbit solver differentiates in forward mode only, so use `jax.jacfwd`, not
`jax.jacrev` or `jax.grad`, through `compute_orbit`. Here is the derivative of
the pericenter with respect to the initial speed, in kpc per km/s, against the
closed form $\mathrm{d}r_\mathrm{peri}/\mathrm{d}v_0 = 4a^2 v_0/GM$:

```pycon
>>> d_peri = jax.jacfwd(pericenter_of)(160.0)
>>> d_true = (4 * a[1] ** 2 * u.Q(160.0, "km/s") / GM).uconvert("kpc s / km")
>>> bool(abs(d_peri / d_true.value - 1) < 1e-3)
True
```

`jax.grad` works on a summary of samples you already have. Scaling every
position by $s$ scales the pericenter by $s$, so the derivative at $s = 1$ is
the pericenter:

```pycon
>>> def peri_scaled(s):
...     return go.pericenter(
...         gc.PhaseSpaceCoordinate(q=orbit.q * s, p=orbit.p, t=orbit.t)
...     ).value
...
>>> bool(abs(jax.grad(peri_scaled)(1.0) - peri_true.value) < 1e-5)
True
```

## Summarize any phase-space coordinate

The functions need positions of shape `(*batch, T)` and times of shape `(T,)`.
They do not need an `Orbit`. A `PhaseSpaceCoordinate` built from the samples
works, and so do positions in other representations, such as cylindrical ones:

```pycon
>>> import coordinax as cx
>>> w = gc.PhaseSpaceCoordinate(
...     q=cx.vconvert(cx.vecs.CylindricalPos, orbit.q),
...     p=cx.vconvert(cx.vecs.CylindricalVel, orbit.p, orbit.q),
...     t=orbit.t,
... )
>>> go.pericenter(w).round(3)
Q(4.237, 'kpc')
```

Each summary computes the radius or height it needs from the positions, so the
representation changes the answer only by round-off.

## Expect NaN when no extremum was sampled

The first and last samples never count as extrema, because they have only one
neighbour. An orbit that is too short to pass a pericenter has no local minimum
of $r$, so its pericenter and eccentricity are NaN. This orbit covers only the
first 50 Myr, while the star is falling in from the apocenter. Its apocenter is
NaN as well, because the apocenter is the first sample:

```pycon
>>> short = go.compute_orbit(pot, w0, u.Q(jnp.linspace(0, 0.05, 51), "Gyr"))
>>> go.pericenter(short)
Q(nan, 'kpc')
>>> go.eccentricity(short)
Array(nan, dtype=float64)
```

The period is NaN when the series has fewer than two peaks or two dips.

## Compare with gala

The summaries follow gala's, with these differences.

- `reduce` replaces gala's `func`, and `reduce=None` replaces
  `func=None, return_times=True`. `jnp.nanmin` replaces `np.min`, because the
  values passed to `reduce` have NaN at the samples that are not extrema.
- gala's `estimate_period(radial=True)` is
  `estimate_period(orbit.t, orbit.q.norm())`. `estimate_period(orbit)` is gala's
  `radial=False` for a Cartesian orbit, and always gives the periods of $x$, $y$
  and $z$.
- A sample equal to both neighbours counts as an extremum, so a circular orbit
  has its radius as the pericenter and apocenter, and eccentricity 0, where gala
  finds no extremum for an exactly constant radius. For an integrated circular
  orbit these hold to the integration error, which is below $10^{-5}$ kpc here:

  ```pycon
  >>> vc = jnp.sqrt(GM / u.Q(8.0, "kpc"))
  >>> w_circ = gc.PhaseSpaceCoordinate(
  ...     q=u.Q([8.0, 0, 0], "kpc"), p=u.Q([0, 1, 0], "") * vc, t=u.Q(0.0, "Gyr")
  ... )
  >>> circ = go.compute_orbit(pot, w_circ, u.Q(jnp.linspace(0, 1, 101), "Gyr"))
  >>> bool(abs(go.pericenter(circ) - u.Q(8.0, "kpc")) < u.Q(1e-5, "kpc"))
  True
  >>> bool(go.eccentricity(circ) < 1e-6)
  True
  ```

- An orbit with $z = 0$ at every sample has `zmax` 0, where gala gives NaN. This
  holds for Cartesian and cylindrical positions; other representations may leave
  round-off in $z$.
- A period is positive for an orbit integrated backwards in time, where gala's
  is negative:

  ```pycon
  >>> back = go.compute_orbit(pot, w0, u.Q(jnp.linspace(0, -2, 2001), "Gyr"))
  >>> go.estimate_period(back.t, back.q.norm()).round(1)
  Q(177.9, 'Myr')
  ```

For the details of each function, see the
[reference](../reference/api/orbits/summaries.md).
