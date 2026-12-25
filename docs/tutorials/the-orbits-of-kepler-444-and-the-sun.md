---
description:
  Integrate the orbit of the star Kepler-444 from Gaia data next to the orbit of
  the Sun, and compare them with the orbits of 100 nearby stars through their
  eccentricities and how far they rise above the disk.
---

# The orbits of Kepler-444 and the Sun

Kepler-444 is a star about 37 pc from the Sun with five planets smaller than
Earth. In this tutorial we take its position and velocity from the Gaia
satellite's third data release, move them into a frame centered on the Milky
Way, and integrate its orbit 4 Gyr into the future next to the orbit of the Sun.
Then we do the same for 100 other stars near the Sun and see where Kepler-444
and the Sun sit among them.

The examples turn on 64-bit floats, which
[Precision](../explanation/precision.md) explains. We start with the imports:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import numpy as np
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

## The Sun in the Milky Way's frame

The Galactocentric frame is centered on the Galactic center. Its $x$ axis points
from the Sun toward the Galactic center, its $y$ axis points along the Sun's
motion around the Galaxy, and its $z$ axis points toward the north Galactic
pole. `coordinax.frames.Galactocentric` places the Sun in it with astropy's
default values.
[The orbit of Draco](the-orbit-of-draco.md#move-draco-into-the-milky-ways-frame)
lists them with their sources.

`coordinax.frames.ICRS` is the frame of right ascension and declination. It is
centered on the Solar System's barycenter, the center of mass of the Solar
System. The Sun is close to the barycenter, so we put the Sun at the ICRS
origin, at rest, and move that point to the Galactocentric frame.

A `galax.coordinates.PhaseSpacePosition` holds a position, a velocity and the
frame they are measured in, and its `to_frame` method moves them to another
frame. To print them, `plum.convert(w_sun.q, u.Q)` turns the position into a
quantity with $x$, $y$ and $z$ along its last axis:

```pycon
>>> sun = gc.PhaseSpacePosition(
...     q=u.Q([0.0, 0.0, 0.0], "kpc"), p=u.Q([0.0, 0.0, 0.0], "km/s"), frame=cxf.ICRS()
... )
>>> w_sun = sun.to_frame(cxf.Galactocentric())
>>> convert(w_sun.q, u.Q).round(4)
Q([-8.122 ,  0.    ,  0.0208], 'kpc')
>>> convert(w_sun.p, u.Q).round(2)
Q([ 12.9 , 245.6 ,   7.78], 'km / s')
```

The Sun is 8.122 kpc from the Galactic center and 20.8 pc above the midplane. It
moves at 245.6 km/s along $y$, around the Galaxy.

## Kepler-444's position and velocity from Gaia

These are the measurements of Kepler-444 in Gaia's third data release ([Gaia
Collaboration, Vallenari et al. 2023][gaia-dr3]) from the Gaia mission ([Gaia
Collaboration, Prusti et al. 2016][gaia-mission]), where its source ID
is 2101486923385239808. The position is where the star was at the start of 2016,
Gaia's reference epoch:

| Quantity                               | Value                   |
| -------------------------------------- | ----------------------- |
| Right ascension                        | 289.75285°              |
| Declination                            | 41.63180°               |
| Parallax                               | 27.358 ± 0.012 mas      |
| Proper motion, $\mu_\alpha \cos\delta$ | 94.639 ± 0.013 mas/yr   |
| Proper motion, $\mu_\delta$            | −632.269 ± 0.014 mas/yr |
| Line-of-sight velocity                 | −120.78 ± 0.26 km/s     |

The parallax is the small shift in the star's position on the sky as the Earth
goes around the Sun, and the proper motion is how fast the star moves across the
sky. The distance is one over the parallax: a parallax of 1 mas is 1 kpc, so
27.358 mas is 36.55 pc. The parallax is measured to better than 0.1%, so one
over it is a good estimate of the distance.

The position is a `coordinax.vecs.LonLatSphericalPos`, with a longitude, a
latitude and a distance. The velocity is a
`coordinax.vecs.LonCosLatSphericalVel` and holds how fast each of these changes.
Its `lon_coslat` field takes $\mu_\alpha \cos\delta$, its `lat` field takes
$\mu_\delta$, and its `distance` field takes the line-of-sight velocity.

We move the star to the Galactocentric frame. The orbit integrator needs
Cartesian components, so we convert the position to `coordinax.CartesianPos3D`
with `galax.coordinates.PhaseSpacePosition.vconvert`, which converts the
velocity too. We did not need this step for the Sun, because its position was
Cartesian from the start:

```pycon
>>> star = gc.PhaseSpacePosition(
...     q=cx.vecs.LonLatSphericalPos(
...         lon=u.Q(289.75285, "deg"),
...         lat=u.Q(41.63180, "deg"),
...         distance=u.Q(1 / 27.358, "kpc"),
...     ),
...     p=cx.vecs.LonCosLatSphericalVel(
...         lon_coslat=u.Q(94.639, "mas/yr"),
...         lat=u.Q(-632.269, "mas/yr"),
...         distance=u.Q(-120.78, "km/s"),
...     ),
...     frame=cxf.ICRS(),
... )
>>> w_star = star.to_frame(cxf.Galactocentric()).vconvert(cx.CartesianPos3D)
>>> convert(w_star.q, u.Q).round(3)
Q([-8.112,  0.034,  0.029], 'kpc')
>>> convert(w_star.p, u.Q).uconvert("km/s").round(1)
Q([ 71.4, 119.4, -78.9], 'km / s')
```

Kepler-444 is close to the Sun, but it goes around the Galaxy at 119 km/s, less
than half the Sun's speed, and it has large velocities along $x$ and $z$.

## Integrate both orbits

For the Milky Way we use `galax.potential.MilkyWayPotential2022`, which has a
halo, a bulge, a nucleus and a disk:

```pycon
>>> pot = gp.MilkyWayPotential2022()
```

We stack the two starting points into one
`galax.coordinates.PhaseSpacePosition`, the Sun first:

```pycon
>>> w0 = gc.PhaseSpacePosition(
...     q=jnp.stack([convert(w_sun.q, u.Q), convert(w_star.q, u.Q)]),
...     p=jnp.stack([convert(w_sun.p, u.Q), convert(w_star.p, u.Q)]),
...     frame=cxf.Galactocentric(),
... )
```

We integrate both orbits for 4 Gyr in one call and save the positions and
velocities every Myr. A plain array is read in the potential's unit system,
which measures lengths in kpc and times in Myr, so the velocity goes in as
kpc/Myr:

=== "Arrays"

    ```pycon
    >>> q = convert(w0.q, u.Q).ustrip("kpc")
    >>> p = convert(w0.p, u.Q).ustrip("kpc/Myr")
    >>> t = jnp.linspace(0.0, 4_000.0, 4_001)
    >>> orbits = go.compute_orbit(pot, (q, p), t)
    ```

=== "Quantities"

    ```pycon
    >>> qp = (convert(w0.q, u.Q), convert(w0.p, u.Q))
    >>> t = u.Q(jnp.linspace(0.0, 4_000.0, 4_001), "Myr")
    >>> orbits = go.compute_orbit(pot, qp, t)
    ```

=== "Coordinates"

    ```pycon
    >>> t = u.Q(jnp.linspace(0.0, 4_000.0, 4_001), "Myr")
    >>> orbits = go.compute_orbit(pot, w0, t)
    ```

`orbits` holds both orbits, with the Sun at index 0 and Kepler-444 at index 1:

```pycon
>>> orbits.shape
(2, 4001)
```

We plot them from above the disk, $y$ against $x$, and from the side, $z$
against the distance from the $z$ axis, $R = \sqrt{x^2 + y^2}$:

<!-- skip: start -->

```pycon
>>> import matplotlib.pyplot as plt
>>> xyz = convert(orbits.q, u.Q).ustrip("kpc")
>>> fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
>>> for i, name in enumerate(["Sun", "Kepler-444"]):
...     x, y, z = xyz[i].T
...     _ = axes[0].plot(x, y, lw=0.5, label=name)
...     _ = axes[1].plot(jnp.hypot(x, y), z, lw=0.5, label=name)
...
>>> _ = axes[0].set(xlabel="$x$ [kpc]", ylabel="$y$ [kpc]", aspect="equal")
>>> _ = axes[1].set(xlabel="$R$ [kpc]", ylabel="$z$ [kpc]", xlim=(0, 10))
>>> _ = axes[1].legend()
```

<!-- skip: end -->

```python exec="on" html="on" session="kepler444"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import io

    import matplotlib

    matplotlib.use("agg")

    import matplotlib.pyplot as plt
    import quaxed.numpy as jnp
    from plum import convert

    import coordinax as cx
    import coordinax.frames as cxf
    import unxt as u
    import galax.coordinates as gc
    import galax.orbits as go
    import galax.potential as gp

    sun = gc.PhaseSpacePosition(
        q=u.Q([0.0, 0.0, 0.0], "kpc"), p=u.Q([0.0, 0.0, 0.0], "km/s"), frame=cxf.ICRS()
    )
    w_sun = sun.to_frame(cxf.Galactocentric())
    star = gc.PhaseSpacePosition(
        q=cx.vecs.LonLatSphericalPos(
            lon=u.Q(289.75285, "deg"),
            lat=u.Q(41.63180, "deg"),
            distance=u.Q(1 / 27.358, "kpc"),
        ),
        p=cx.vecs.LonCosLatSphericalVel(
            lon_coslat=u.Q(94.639, "mas/yr"),
            lat=u.Q(-632.269, "mas/yr"),
            distance=u.Q(-120.78, "km/s"),
        ),
        frame=cxf.ICRS(),
    )
    w_star = star.to_frame(cxf.Galactocentric()).vconvert(cx.CartesianPos3D)
    pot = gp.MilkyWayPotential2022()
    w0 = gc.PhaseSpacePosition(
        q=jnp.stack([convert(w_sun.q, u.Q), convert(w_star.q, u.Q)]),
        p=jnp.stack([convert(w_sun.p, u.Q), convert(w_star.p, u.Q)]),
        frame=cxf.Galactocentric(),
    )
    t = u.Q(jnp.linspace(0.0, 4_000.0, 4_001), "Myr")
    orbits = go.compute_orbit(pot, w0, t)

    xyz = convert(orbits.q, u.Q).ustrip("kpc")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for i, name in enumerate(["Sun", "Kepler-444"]):
        x, y, z = xyz[i].T
        axes[0].plot(x, y, lw=0.5, label=name)
        axes[1].plot(jnp.hypot(x, y), z, lw=0.5, label=name)
    axes[0].set(xlabel="$x$ [kpc]", ylabel="$y$ [kpc]", aspect="equal")
    axes[1].set(xlabel="$R$ [kpc]", ylabel="$z$ [kpc]", xlim=(0, 10))
    axes[1].legend()
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

The Sun's orbit is nearly a circle and stays close to the midplane. Kepler-444
plunges in to about 3 kpc from the center and goes well above and below the
disk.

## Compare the two orbits

Each time an orbit swings above or below the midplane, $|z|$ reaches a peak
before the star turns back. `galax.orbits.zmax` returns the mean of these peaks,
$z_\text{max}$. A pericenter is a closest approach to the Galactic center and an
apocenter a farthest point. `galax.orbits.eccentricity` returns
$(r_\text{apo} - r_\text{peri}) / (r_\text{apo} + r_\text{peri})$ from the mean
pericenter and apocenter. Each summary gives one value per orbit:

```pycon
>>> go.zmax(orbits).round(2)
Q([0.1 , 1.62], 'kpc')
>>> go.eccentricity(orbits).round(2)
Array([0.09, 0.48], dtype=float64)
>>> go.pericenter(orbits).round(1), go.apocenter(orbits).round(1)
(Q([8. , 3.1], 'kpc'), Q([9.5, 8.8], 'kpc'))
```

`galax.orbits.zmax` takes a `reduce` argument, the function that turns the peaks
into one value. It gets the heights with NaN at the samples that are not peaks,
so `reduce=jnp.nanmax` returns the highest peak instead of the mean:

```pycon
>>> go.zmax(orbits, reduce=jnp.nanmax).round(2)
Q([0.11, 2.  ], 'kpc')
```

The Sun stays within 0.11 kpc of the midplane on an orbit with eccentricity
0.09. Kepler-444's peaks average 1.6 kpc from the midplane, and the highest is 2
kpc. Its orbit has eccentricity 0.48, with a mean pericenter of 3.1 kpc and a
mean apocenter of 8.8 kpc. The star is 8.1 kpc from the center now, a little
inside its mean apocenter, and its 71 km/s along $x$ carries it toward the
Galactic center.

[Campante et al. (2015)][campante] found Kepler-444 to be 11.2 ± 1.0 Gyr old,
more than twice the age of the Sun, and poor in elements heavier than helium.
They place it in the Galaxy's thick disk, an old population of stars whose
orbits rise farther above the midplane than the Sun's. The orbit we found for
Kepler-444 also rises much farther above the midplane than the Sun's.

## Compare with 100 nearby stars

To see how unusual the two orbits are, we compare them with the orbits of 100
stars from Gaia's third data release. We drew them at random among stars that
have line-of-sight velocities, parallaxes larger than 5 mas (closer than 200 pc)
measured to better than 10%, and a renormalized unit weight error (RUWE) below
1.2, which means Gaia's model of a single star moving across the sky fits their
measurements well. The file
[`gaia-dr3-nearby-stars.csv`](https://github.com/GalacticDynamics/galax/blob/main/docs/tutorials/data/gaia-dr3-nearby-stars.csv)
holds their source IDs, right ascensions and declinations in degrees, parallaxes
in mas, proper motions in mas/yr and line-of-sight velocities in km/s. The
examples read the file from the `docs/tutorials/data` folder of the `galax`
repository, so they run from the root of a clone. If you installed `galax` from
PyPI, download the file from the link above and pass its path to `np.loadtxt`.
We read everything but the source ID:

```pycon
>>> ra, dec, plx, pmra, pmdec, rv = np.loadtxt(
...     "docs/tutorials/data/gaia-dr3-nearby-stars.csv",
...     delimiter=",",
...     usecols=range(1, 7),
...     unpack=True,
... )
>>> ra.shape
(100,)
```

A `galax.coordinates.PhaseSpacePosition` takes arrays of measurements the same
way as single values, and holds one position and velocity per star:

```pycon
>>> stars = gc.PhaseSpacePosition(
...     q=cx.vecs.LonLatSphericalPos(
...         lon=u.Q(ra, "deg"), lat=u.Q(dec, "deg"), distance=u.Q(1 / plx, "kpc")
...     ),
...     p=cx.vecs.LonCosLatSphericalVel(
...         lon_coslat=u.Q(pmra, "mas/yr"),
...         lat=u.Q(pmdec, "mas/yr"),
...         distance=u.Q(rv, "km/s"),
...     ),
...     frame=cxf.ICRS(),
... )
>>> ws = stars.to_frame(cxf.Galactocentric()).vconvert(cx.CartesianPos3D)
>>> ws.shape
(100,)
```

We integrate all 100 orbits on the same time grid:

=== "Arrays"

    ```pycon
    >>> qs = convert(ws.q, u.Q).ustrip("kpc")
    >>> ps = convert(ws.p, u.Q).ustrip("kpc/Myr")
    >>> t = jnp.linspace(0.0, 4_000.0, 4_001)
    >>> nearby = go.compute_orbit(pot, (qs, ps), t)
    ```

=== "Quantities"

    ```pycon
    >>> qps = (convert(ws.q, u.Q), convert(ws.p, u.Q))
    >>> t = u.Q(jnp.linspace(0.0, 4_000.0, 4_001), "Myr")
    >>> nearby = go.compute_orbit(pot, qps, t)
    ```

=== "Coordinates"

    ```pycon
    >>> t = u.Q(jnp.linspace(0.0, 4_000.0, 4_001), "Myr")
    >>> nearby = go.compute_orbit(pot, ws, t)
    ```

The 50th percentile is the median, and the 16th and 84th percentiles bound the
middle 68% of the 100 values:

```pycon
>>> zmax = go.zmax(nearby)
>>> ecc = go.eccentricity(nearby)
>>> pct = jnp.array([16, 50, 84])
>>> jnp.percentile(zmax, pct).round(2)
Q([0.09, 0.16, 0.36], 'kpc')
>>> jnp.percentile(ecc, pct).round(2)
Array([0.06, 0.13, 0.21], dtype=float64)
>>> zmax.max().round(2), ecc.max().round(2)
(Q(1.46, 'kpc'), Array(0.46, dtype=float64))
```

The Sun's orbit is typical of these stars. Kepler-444 has a larger
$z_\text{max}$ and a larger eccentricity than any of the 100 stars. We plot
$z_\text{max}$ against the eccentricity, with the Sun and Kepler-444 on top:

<!-- skip: start -->

```pycon
>>> fig, ax = plt.subplots(figsize=(5, 4))
>>> _ = ax.scatter(ecc, zmax.ustrip("kpc"), s=12, color="0.5", label="nearby stars")
>>> e2, z2 = go.eccentricity(orbits), go.zmax(orbits).ustrip("kpc")
>>> for i, name in enumerate(["Sun", "Kepler-444"]):
...     _ = ax.scatter(e2[i], z2[i], s=40, label=name)
...
>>> _ = ax.set(xlabel="eccentricity", ylabel="$z_{\\rm max}$ [kpc]")
>>> _ = ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
```

<!-- skip: end -->

```python exec="on" html="on" session="kepler444"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import numpy as np

    ra, dec, plx, pmra, pmdec, rv = np.loadtxt(
        "docs/tutorials/data/gaia-dr3-nearby-stars.csv",
        delimiter=",",
        usecols=range(1, 7),
        unpack=True,
    )
    stars = gc.PhaseSpacePosition(
        q=cx.vecs.LonLatSphericalPos(
            lon=u.Q(ra, "deg"), lat=u.Q(dec, "deg"), distance=u.Q(1 / plx, "kpc")
        ),
        p=cx.vecs.LonCosLatSphericalVel(
            lon_coslat=u.Q(pmra, "mas/yr"),
            lat=u.Q(pmdec, "mas/yr"),
            distance=u.Q(rv, "km/s"),
        ),
        frame=cxf.ICRS(),
    )
    ws = stars.to_frame(cxf.Galactocentric()).vconvert(cx.CartesianPos3D)
    nearby = go.compute_orbit(pot, ws, t)
    zmax = go.zmax(nearby)
    ecc = go.eccentricity(nearby)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(ecc, zmax.ustrip("kpc"), s=12, color="0.5", label="nearby stars")
    e2, z2 = go.eccentricity(orbits), go.zmax(orbits).ustrip("kpc")
    for i, name in enumerate(["Sun", "Kepler-444"]):
        ax.scatter(e2[i], z2[i], s=40, label=name)
    ax.set(xlabel="eccentricity", ylabel="$z_{\\rm max}$ [kpc]")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

## Where to go from here

- [The orbit of Draco](the-orbit-of-draco.md) integrates the orbit of a Milky
  Way satellite and samples its measurement errors.
- [Summarize an orbit](../how-to/summarize-an-orbit.md) covers the other orbit
  summaries, such as the orbital period, and how to get the smallest pericenter
  or the largest apocenter instead of the mean.
- [How the Milky Way models were fit](../explanation/how-the-milky-way-models-were-fit.md)
  explains where the parameters of `galax.potential.MilkyWayPotential2022` come
  from.

[gaia-dr3]: https://doi.org/10.1051/0004-6361/202243940
[gaia-mission]: https://doi.org/10.1051/0004-6361/201629272
[campante]: https://doi.org/10.1088/0004-637X/799/2/170
