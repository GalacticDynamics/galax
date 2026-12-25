---
description:
  Turn the measured position and velocity of the Milky Way satellite Draco into
  an orbit, then see how far its measurement errors spread the orbit's
  pericenter, apocenter and eccentricity.
---

# The orbit of Draco

Draco is a dwarf spheroidal galaxy that orbits the Milky Way. In this tutorial
we take its measured sky position, distance, proper motion (how fast it moves
across the sky) and line-of-sight velocity, move them into a frame centered on
the Milky Way, and integrate Draco's orbit 5 Gyr into the past in a model of the
Milky Way. Then we draw 128 sets of measurements from their errors, integrate
all 128 orbits in one call, and look at how much the errors spread the orbit's
pericenter, apocenter and eccentricity.

The examples turn on 64-bit floats, which
[Precision](../explanation/precision.md) explains. We start with the imports:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.random as jr
>>> import quaxed.numpy as jnp
>>> from plum import convert
>>> import unxt as u
>>> import coordinax as cx
>>> import coordinax.frames as cxf
>>> import galax.coordinates as gc
>>> import galax.orbits as go
>>> import galax.potential as gp
```

`quaxed.numpy` is `jax.numpy` for arrays that carry units, so its functions work
on quantities as well as on plain arrays.

## Draco's measured position and velocity

These are the measurements we use:

| Quantity                               | Value                   | Source                                                    |
| -------------------------------------- | ----------------------- | --------------------------------------------------------- |
| Right ascension (J2000)                | 17h 20m 12.4s           | [McConnachie 2012][mcconnachie]                           |
| Declination (J2000)                    | +57° 54′ 55″            | [McConnachie 2012][mcconnachie]                           |
| Distance                               | 76 ± 6 kpc              | [Bonanos et al. 2004][bonanos], rounded as in Sohn et al. |
| Proper motion, $\mu_\alpha \cos\delta$ | 0.0562 ± 0.0099 mas/yr  | [Sohn et al. 2017][sohn]                                  |
| Proper motion, $\mu_\delta$            | −0.1765 ± 0.0100 mas/yr | [Sohn et al. 2017][sohn]                                  |
| Line-of-sight velocity                 | −292.8 ± 0.4 km/s       | [Sohn et al. 2017][sohn]                                  |

Bonanos et al. (2004) measured a distance of 75.8 kpc from Draco's RR Lyrae
stars, with a statistical error of 0.7 kpc and a systematic error of 5.4 kpc.
Sohn et al. (2017) rounded this to 76 ± 6 kpc, and we do the same. Sohn et al.
measured the proper motion with the Hubble Space Telescope. They give it as
$(\mu_W, \mu_N) = (-0.0562, -0.1765)$ mas/yr, where $\mu_W$ points west. Right
ascension increases to the east, so $\mu_\alpha \cos\delta = -\mu_W$. Their
line-of-sight velocity comes from fitting the model of [Walker et al.
(2015a)][walker-a] to the spectroscopic data of [Walker et al. (2015b)][walker].

A `galax.coordinates.PhaseSpacePosition` holds a position, a velocity and the
frame they are measured in. Here the frame is `coordinax.frames.ICRS`, the frame
of right ascension and declination. The position is a
`coordinax.vecs.LonLatSphericalPos`, with a longitude, a latitude and a
distance. The velocity is a `coordinax.vecs.LonCosLatSphericalVel` and holds how
fast each of these changes. Its `lon_coslat` field takes
$\mu_\alpha \cos\delta$, its `lat` field takes $\mu_\delta$, and its `distance`
field takes the line-of-sight velocity:

```pycon
>>> ra = u.Q(17 + 20 / 60 + 12.4 / 3600, "hourangle")
>>> dec = u.Q(57 + 54 / 60 + 55 / 3600, "deg")
>>> draco = gc.PhaseSpacePosition(
...     q=cx.vecs.LonLatSphericalPos(lon=ra, lat=dec, distance=u.Q(76.0, "kpc")),
...     p=cx.vecs.LonCosLatSphericalVel(
...         lon_coslat=u.Q(0.0562, "mas/yr"),
...         lat=u.Q(-0.1765, "mas/yr"),
...         distance=u.Q(-292.8, "km/s"),
...     ),
...     frame=cxf.ICRS(),
... )
```

## Move Draco into the Milky Way's frame

The Milky Way model is centered on the Galactic center, so we move Draco into
the Galactocentric frame. Its $x$ axis points from the Sun toward the Galactic
center, its $y$ axis points along the Sun's motion around the Galaxy, and its
$z$ axis points toward the north Galactic pole. The transformation needs the
Sun's position and velocity. By default `coordinax.frames.Galactocentric` uses
the same values as astropy:

- The Galactic center is 8.122 kpc from the Sun ([GRAVITY Collaboration
  2018][gravity]), in the direction of Galactic longitude and latitude
  $(l, b) = (0, 0)$ ([Reid & Brunthaler 2004][reid]).
- The Sun is 20.8 pc above the Galactic midplane ([Bennett & Bovy
  2019][bennett]).
- The Sun moves at $(12.9, 245.6, 7.78)$ km/s along $x$, $y$ and $z$ relative to
  the Galactic center ([Drimmel & Poggio 2018][drimmel]).

`galax.coordinates.PhaseSpacePosition.to_frame` does the transformation. The
transformed position and velocity are still in spherical components. The orbit
integrator needs Cartesian components, so we convert the position to
`coordinax.CartesianPos3D` with `galax.coordinates.PhaseSpacePosition.vconvert`,
which converts the velocity to Cartesian components too. To print them,
`plum.convert(w0.q, u.Q)` turns the position into a quantity with $x$, $y$ and
$z$ along its last axis:

```pycon
>>> w0 = draco.to_frame(cxf.Galactocentric()).vconvert(cx.CartesianPos3D)
>>> convert(w0.q, u.Q).round(1)
Q([-4.1, 62.3, 43.3], 'kpc')
>>> convert(w0.p, u.Q).uconvert("km/s").round(1)
Q([  62.4,   10.6, -172.5], 'km / s')
```

Draco is about 76 kpc from the Galactic center, about as far as it is from the
Sun, because the Sun is only 8 kpc from the center. Draco is well above the disk
and moving mostly toward the disk's plane.

## Integrate Draco's orbit

For the Milky Way we use `galax.potential.MilkyWayPotential2022`, which has a
halo, a bulge, a nucleus and a disk:

```pycon
>>> pot = gp.MilkyWayPotential2022()
```

We integrate Draco's orbit backward for 5 Gyr and save its position and velocity
every Myr. A plain array is read in the potential's unit system, which measures
lengths in kpc and times in Myr, so the velocity goes in as kpc/Myr:

=== "Arrays"

    ```pycon
    >>> q = convert(w0.q, u.Q).ustrip("kpc")
    >>> p = convert(w0.p, u.Q).ustrip("kpc/Myr")
    >>> t = jnp.linspace(0.0, -5_000.0, 5_001)
    >>> orbit = go.compute_orbit(pot, (q, p), t)
    ```

=== "Quantities"

    ```pycon
    >>> qp = (convert(w0.q, u.Q), convert(w0.p, u.Q))
    >>> t = u.Q(jnp.linspace(0.0, -5_000.0, 5_001), "Myr")
    >>> orbit = go.compute_orbit(pot, qp, t)
    ```

=== "Coordinates"

    ```pycon
    >>> t = u.Q(jnp.linspace(0.0, -5_000.0, 5_001), "Myr")
    >>> orbit = go.compute_orbit(pot, w0, t)
    ```

A pericenter is a closest approach to the Galactic center and an apocenter a
farthest point. The orbit's eccentricity is
$(r_\text{apo} - r_\text{peri}) / (r_\text{apo} + r_\text{peri})$:

```pycon
>>> go.pericenter(orbit).round(1), go.apocenter(orbit).round(1)
(Q(45.5, 'kpc'), Q(107., 'kpc'))
>>> go.eccentricity(orbit).round(2)
Array(0.4, dtype=float64)
```

By default `galax.orbits.pericenter` returns the mean of all the pericenters in
the orbit, and `galax.orbits.apocenter` the mean of all the apocenters.
`galax.orbits.eccentricity` uses those two means.
[Summarize an orbit](../how-to/summarize-an-orbit.md) shows how to get the
smallest or largest instead. With `reduce=None`, `galax.orbits.pericenter` and
`galax.orbits.apocenter` return every pericenter or apocenter with its time, and
NaN at the other samples. We keep the times that are not NaN:

```pycon
>>> peris, t_peri = go.pericenter(orbit, reduce=None)
>>> t_peri[~jnp.isnan(t_peri)].round(0)
Q([-1646., -3678.], 'Myr')
>>> apos, t_apo = go.apocenter(orbit, reduce=None)
>>> t_apo[~jnp.isnan(t_apo)].round(0)
Q([ -629., -2662., -4695.], 'Myr')
```

Draco last passed apocenter about 0.6 Gyr ago, and pericenter about 1.6 Gyr ago.
The pericenters are about 2 Gyr apart. We plot Draco's distance from the
Galactic center against time, with a downward triangle at each pericenter and an
upward triangle at each apocenter. Matplotlib leaves out NaN points, so the
arrays go in as they are:

<!-- skip: start -->

```pycon
>>> import matplotlib.pyplot as plt
>>> fig, ax = plt.subplots(figsize=(6, 3))
>>> _ = ax.plot(orbit.t.ustrip("Gyr"), orbit.q.norm().ustrip("kpc"))
>>> _ = ax.plot(t_peri.ustrip("Gyr"), peris.ustrip("kpc"), "v", color="C1")
>>> _ = ax.plot(t_apo.ustrip("Gyr"), apos.ustrip("kpc"), "^", color="C2")
>>> _ = ax.set(xlabel="time [Gyr]", ylabel="distance from the center [kpc]")
```

<!-- skip: end -->

```python exec="on" html="on" session="draco"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import io

    import matplotlib

    matplotlib.use("agg")

    import matplotlib.pyplot as plt
    import quaxed.numpy as jnp

    import coordinax as cx
    import coordinax.frames as cxf
    import unxt as u
    import galax.coordinates as gc
    import galax.orbits as go
    import galax.potential as gp

    ra = u.Q(17 + 20 / 60 + 12.4 / 3600, "hourangle")
    dec = u.Q(57 + 54 / 60 + 55 / 3600, "deg")
    draco = gc.PhaseSpacePosition(
        q=cx.vecs.LonLatSphericalPos(lon=ra, lat=dec, distance=u.Q(76.0, "kpc")),
        p=cx.vecs.LonCosLatSphericalVel(
            lon_coslat=u.Q(0.0562, "mas/yr"),
            lat=u.Q(-0.1765, "mas/yr"),
            distance=u.Q(-292.8, "km/s"),
        ),
        frame=cxf.ICRS(),
    )
    w0 = draco.to_frame(cxf.Galactocentric()).vconvert(cx.CartesianPos3D)
    pot = gp.MilkyWayPotential2022()
    t = u.Q(jnp.linspace(0.0, -5_000.0, 5_001), "Myr")
    orbit = go.compute_orbit(pot, w0, t)
    peris, t_peri = go.pericenter(orbit, reduce=None)
    apos, t_apo = go.apocenter(orbit, reduce=None)

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(orbit.t.ustrip("Gyr"), orbit.q.norm().ustrip("kpc"))
    ax.plot(t_peri.ustrip("Gyr"), peris.ustrip("kpc"), "v", color="C1")
    ax.plot(t_apo.ustrip("Gyr"), apos.ustrip("kpc"), "^", color="C2")
    ax.set(xlabel="time [Gyr]", ylabel="distance from the center [kpc]")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

## Sample the measurement errors

Each measurement has an error, so Draco's orbit is uncertain too. To see by how
much, we draw 128 sets of measurements. We treat each error as the standard
deviation of a Gaussian and draw the distance, the two proper motions and the
line-of-sight velocity independently. The sky position is known far better than
the rest, so we keep it fixed. The random numbers come from `jax.random`, which
needs a key, and we split it into one key per measurement:

```pycon
>>> n = 128
>>> k_d, k_pmra, k_pmdec, k_v = jr.split(jr.key(42), 4)
>>> d = u.Q(76.0 + 6.0 * jr.normal(k_d, (n,)), "kpc")
>>> pm_ra = u.Q(0.0562 + 0.0099 * jr.normal(k_pmra, (n,)), "mas/yr")
>>> pm_dec = u.Q(-0.1765 + 0.0100 * jr.normal(k_pmdec, (n,)), "mas/yr")
>>> v_los = u.Q(-292.8 + 0.4 * jr.normal(k_v, (n,)), "km/s")
```

The position needs one right ascension and one declination per sample, so we
repeat them 128 times with `quaxed.numpy.full`. The rest of the code is the same
as before:

```pycon
>>> samples = gc.PhaseSpacePosition(
...     q=cx.vecs.LonLatSphericalPos(lon=jnp.full(n, ra), lat=jnp.full(n, dec), distance=d),
...     p=cx.vecs.LonCosLatSphericalVel(lon_coslat=pm_ra, lat=pm_dec, distance=v_los),
...     frame=cxf.ICRS(),
... )
>>> ws = samples.to_frame(cxf.Galactocentric()).vconvert(cx.CartesianPos3D)
```

`galax.orbits.compute_orbit` integrates a batch of starting points in one call:

=== "Arrays"

    ```pycon
    >>> qs = convert(ws.q, u.Q).ustrip("kpc")
    >>> ps = convert(ws.p, u.Q).ustrip("kpc/Myr")
    >>> t = jnp.linspace(0.0, -5_000.0, 5_001)
    >>> orbits = go.compute_orbit(pot, (qs, ps), t)
    ```

=== "Quantities"

    ```pycon
    >>> qps = (convert(ws.q, u.Q), convert(ws.p, u.Q))
    >>> t = u.Q(jnp.linspace(0.0, -5_000.0, 5_001), "Myr")
    >>> orbits = go.compute_orbit(pot, qps, t)
    ```

=== "Coordinates"

    ```pycon
    >>> t = u.Q(jnp.linspace(0.0, -5_000.0, 5_001), "Myr")
    >>> orbits = go.compute_orbit(pot, ws, t)
    ```

The summaries of a batch of orbits give one value per orbit:

```pycon
>>> orbits.shape
(128, 5001)
>>> peri = go.pericenter(orbits)
>>> apo = go.apocenter(orbits)
>>> ecc = go.eccentricity(orbits)
>>> peri.shape
(128,)
```

The 50th percentile is the median, and the 16th and 84th percentiles bound the
middle 68% of the 128 values:

```pycon
>>> pct = jnp.array([16, 50, 84])
>>> jnp.percentile(peri, pct).round(0)
Q([40., 45., 51.], 'kpc')
>>> jnp.percentile(apo, pct).round(0)
Q([ 94., 106., 121.], 'kpc')
>>> jnp.percentile(ecc, pct).round(2)
Array([0.4 , 0.4 , 0.41], dtype=float64)
```

For both the pericenter and the apocenter, the 16th and 84th percentiles lie 10
to 15% from the median. The eccentricity hardly changes, because most of the
spread in the pericenter and apocenter comes from the distance, and a sample
placed closer to us has a pericenter and an apocenter that are both smaller by
about the same fraction. Here are the histograms:

<!-- skip: start -->

```pycon
>>> fig, axes = plt.subplots(1, 3, figsize=(9, 2.5), layout="constrained")
>>> _ = axes[0].hist(peri.ustrip("kpc"), bins=20)
>>> _ = axes[0].set(xlabel="pericenter [kpc]")
>>> _ = axes[1].hist(apo.ustrip("kpc"), bins=20)
>>> _ = axes[1].set(xlabel="apocenter [kpc]")
>>> _ = axes[2].hist(ecc, bins=20)
>>> _ = axes[2].set(xlabel="eccentricity")
```

<!-- skip: end -->

```python exec="on" html="on" session="draco"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import jax.random as jr

    n = 128
    k_d, k_pmra, k_pmdec, k_v = jr.split(jr.key(42), 4)
    d = u.Q(76.0 + 6.0 * jr.normal(k_d, (n,)), "kpc")
    pm_ra = u.Q(0.0562 + 0.0099 * jr.normal(k_pmra, (n,)), "mas/yr")
    pm_dec = u.Q(-0.1765 + 0.0100 * jr.normal(k_pmdec, (n,)), "mas/yr")
    v_los = u.Q(-292.8 + 0.4 * jr.normal(k_v, (n,)), "km/s")
    samples = gc.PhaseSpacePosition(
        q=cx.vecs.LonLatSphericalPos(
            lon=jnp.full(n, ra), lat=jnp.full(n, dec), distance=d
        ),
        p=cx.vecs.LonCosLatSphericalVel(lon_coslat=pm_ra, lat=pm_dec, distance=v_los),
        frame=cxf.ICRS(),
    )
    ws = samples.to_frame(cxf.Galactocentric()).vconvert(cx.CartesianPos3D)
    orbits = go.compute_orbit(pot, ws, t)
    peri = go.pericenter(orbits)
    apo = go.apocenter(orbits)
    ecc = go.eccentricity(orbits)

    fig, axes = plt.subplots(1, 3, figsize=(9, 2.5), layout="constrained")
    axes[0].hist(peri.ustrip("kpc"), bins=20)
    axes[0].set(xlabel="pericenter [kpc]")
    axes[1].hist(apo.ustrip("kpc"), bins=20)
    axes[1].set(xlabel="apocenter [kpc]")
    axes[2].hist(ecc, bins=20)
    axes[2].set(xlabel="eccentricity")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

[Sohn et al. (2017)][sohn] integrated orbits for Draco in three Milky Way
models, with masses from 1 to $2 \times 10^{12}\ M_\odot$, and drew 10,000
samples from these errors and from the errors on the Sun's position and
velocity. They found that Draco last passed apocenter 0.4 to 0.9 Gyr ago, at 93
to 119 kpc from the center, on an orbit with eccentricity near 0.4. Our orbit
from the measured values agrees with them. Its last apocenter was 0.6 Gyr ago,
at 107 kpc, and its eccentricity is 0.4.

## Where to go from here

- [Summarize an orbit](../how-to/summarize-an-orbit.md) covers the other orbit
  summaries, such as the maximum height above the disk and the orbital period.
- [What an orbit holds](../explanation/what-an-orbit-holds.md#how-the-summaries-are-estimated)
  explains how the pericenter and apocenter are estimated from the samples.
- [Orbits in an NFW halo](orbits-in-an-nfw-halo.md) integrates a thousand orbits
  at once and plots where they went.

[mcconnachie]: https://doi.org/10.1088/0004-6256/144/1/4
[bonanos]: https://doi.org/10.1086/381073
[sohn]: https://doi.org/10.3847/1538-4357/aa917b
[walker-a]: https://doi.org/10.1088/0004-637X/808/2/108
[walker]: https://doi.org/10.1093/mnras/stv099
[reid]: https://doi.org/10.1086/424960
[gravity]: https://doi.org/10.1051/0004-6361/201833718
[bennett]: https://doi.org/10.1093/mnras/sty2813
[drimmel]: https://doi.org/10.3847/2515-5172/aaef8b
