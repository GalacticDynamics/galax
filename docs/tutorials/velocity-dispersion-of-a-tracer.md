---
description:
  Compute the radial velocity dispersion of a dark-matter halo and of the stars
  in it with the spherical Jeans equation, and the dispersion that a telescope
  would measure.
---

# The velocity dispersion of a tracer in a halo

In this tutorial we will compute how fast the particles of a dark-matter halo
move in the radial direction, at one radius and then at many. Then we will do
the same for a population of stars that sits in the halo, first with isotropic
orbits and then with orbits that change shape with radius. We will check that
the answer satisfies the Jeans equation, and at the end we will compute the
dispersion of the stars that a telescope would measure.

The examples turn on 64-bit floats, which
[Precision](../explanation/precision.md) explains. We start with the imports:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import galax.df as gdf
>>> import galax.potential as gp
```

## Build the halo

Build an NFW halo with a mass scale of $10^{12}\,M_\odot$ and a scale radius of
20 kpc:

```pycon
>>> halo = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20, "kpc"), units="galactic")
```

## The dispersion at one radius

[`radial_velocity_dispersion`](../reference/api/df/radial_velocity_dispersion.md)
takes a potential, the particles that move in it, a radius and a time. A
[`SphericalTracer`](../reference/api/df/SphericalTracer.md) describes the
particles. With no arguments it is the halo's own, on isotropic orbits:

```pycon
>>> own = gdf.SphericalTracer()
>>> sigma_r = gdf.radial_velocity_dispersion
```

Give the radius and time as bare numbers in the units of the potential, here kpc
and Myr, or as Quantities:

=== "Arrays"

    ```pycon
    >>> sigma_r(halo, own, 8.0, 0.0)
    Array(0.14198628, dtype=float64)
    ```

=== "Quantities"

    ```pycon
    >>> sigma_r(halo, own, u.Q(8.0, "kpc"), u.Q(0.0, "Gyr")).uconvert("km/s")
    Q(138.83308406, 'km / s')
    ```

With bare numbers the answer is a bare number too, in kpc/Myr. Both say that the
halo's particles at 8 kpc move in and out at about 140 km/s, as a
root-mean-square speed.

## The dispersion at many radii

Pass an array of radii to get them all in one call:

```pycon
>>> r = u.Q([1.0, 8.0, 50.0], "kpc")
>>> t = u.Q(0.0, "Gyr")
>>> sigma_r(halo, own, r, t).uconvert("km/s")
Q([ 95.02807035, 138.83308406, 130.66808079], 'km / s')
```

The dispersion rises from the centre, peaks, and then falls slowly. Plot it from
0.1 to 300 kpc:

```python exec="on" html="on" session="velocity-dispersion-of-a-tracer"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import io

    import matplotlib
    import numpy as np

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    import unxt as u

    import galax.df as gdf
    import galax.potential as gp

    def show(fig):
        buffer = io.StringIO()
        fig.savefig(buffer, format="svg", bbox_inches="tight")
        print(buffer.getvalue())
        plt.close(fig)

    halo = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20, "kpc"), units="galactic")
    sigma_r = gdf.radial_velocity_dispersion
    r = u.Q(np.geomspace(0.1, 300, 150), "kpc")
    t = u.Q(0.0, "Gyr")
    r_kpc = u.ustrip("kpc", r)

    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    sigma_halo = u.ustrip("km/s", sigma_r(halo, gdf.SphericalTracer(), r, t))
    ax.plot(r_kpc, sigma_halo, color="k")
    ax.axvline(20, color="0.7", ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("r [kpc]")
    ax.set_ylabel(r"$\sigma_r$ [km/s]")
    show(fig)
```

The dotted line marks the scale radius.

## Add a population of stars

The stars in a galaxy do not follow the halo's density. Give them a Hernquist
profile with a scale radius of 3 kpc, and make a tracer with that density:

```pycon
>>> density = gp.HernquistDensity(
...     m_tot=u.Q(5e10, "Msun"), r_s=u.Q(3, "kpc"), units="galactic"
... )
>>> stars = gdf.SphericalTracer(density)
>>> sigma_r(halo, stars, r, t).uconvert("km/s")
Q([ 62.72944784,  97.93204906, 107.66155651], 'km / s')
```

The stars move more slowly than the halo's particles at all three radii. They
are concentrated near the centre, and the Jeans equation says that a population
that falls off faster needs a smaller velocity dispersion to hold it up against
the halo's gravity. The potential is still the halo's alone: the stars are a
tracer, and their own mass does not enter. If their mass matters, include it in
the potential, as
[the spherical Jeans equation](../explanation/spherical-jeans-equation.md)
explains.

## Give the stars anisotropic orbits

So far every orbit has been isotropic. Stars that move mostly in and out have an
anisotropy $\beta$ near 1, and stars on nearly circular orbits have a negative
$\beta$. The `beta` of a tracer takes a number for a constant anisotropy:

```pycon
>>> tangential = gdf.SphericalTracer(density, beta=-0.5)
>>> sigma_r(halo, tangential, r, t).uconvert("km/s")
Q([48.73956798, 84.89252851, 96.47748758], 'km / s')
```

or a model from `galax.df.anisotropy` for one that changes with radius. The
Osipkov-Merritt model has nearly isotropic orbits well inside its anisotropy
radius and radial orbits well outside it:

```pycon
>>> om = gdf.anisotropy.OsipkovMerritt(u.Q(3.0, "kpc"))
>>> radial = gdf.SphericalTracer(density, beta=om)
>>> sigma_r(halo, radial, r, t).uconvert("km/s")
Q([ 81.3324564 , 150.64564481, 149.27060182], 'km / s')
```

Plot the three anisotropies together, with the halo for comparison:

```python exec="on" html="on" session="velocity-dispersion-of-a-tracer"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    density = gp.HernquistDensity(
        m_tot=u.Q(5e10, "Msun"), r_s=u.Q(3, "kpc"), units="galactic"
    )
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    ax.plot(r_kpc, sigma_halo, color="k", label="halo")
    for label, beta in [
        (r"stars, $\beta = 0$", 0.0),
        (r"stars, $\beta = -0.5$", -0.5),
        (
            r"stars, Osipkov-Merritt, $r_a = 3$ kpc",
            gdf.anisotropy.OsipkovMerritt(u.Q(3.0, "kpc")),
        ),
    ]:
        sigma = sigma_r(halo, gdf.SphericalTracer(density, beta=beta), r, t)
        ax.plot(r_kpc, u.ustrip("km/s", sigma), label=label)
    ax.set_xscale("log")
    ax.set_xlabel("r [kpc]")
    ax.set_ylabel(r"$\sigma_r$ [km/s]")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    show(fig)
```

Notice that the Osipkov-Merritt curve sits above the isotropic one even at 1
kpc, where the orbits are close to isotropic. The radial orbits further out push
$\sigma_r$ up at smaller radii too.

## Check the answer

For isotropic orbits the Jeans equation reads

$$
\frac{d(\nu \sigma_r^2)}{dr} = -\nu \frac{d\Phi}{dr} ,
$$

with $\nu$ the density of the stars and $\Phi$ the potential of the halo.
`radial_velocity_dispersion` can be differentiated with `jax.grad`, so check
both sides at 8 kpc. Work with bare numbers in kpc and Myr:

```pycon
>>> def nu(x):
...     return gp.density(density, jnp.array([x, 0.0, 0.0]), 0.0)
...
>>> lhs = jax.grad(lambda x: nu(x) * sigma_r(halo, stars, x, 0.0) ** 2)(8.0)
>>> rhs = -nu(8.0) * gp.gradient(halo, jnp.array([8.0, 0.0, 0.0]), 0.0)[0]
>>> bool(jnp.isclose(lhs, rhs, rtol=1e-10))
True
```

The two sides agree to better than one part in $10^{10}$.

## Look at the stars from far away

For a distant galaxy we can't measure $\sigma_r$. A spectrum gives the
velocities along our line of sight, for all the stars at one projected distance
$R$ from the centre.
[`line_of_sight_velocity_dispersion`](../reference/api/df/line_of_sight_velocity_dispersion.md)
takes the same arguments as `radial_velocity_dispersion`, with $R$ in place of
$r$:

```pycon
>>> sigma_los = gdf.line_of_sight_velocity_dispersion
>>> R = u.Q([1.0, 8.0, 50.0], "kpc")
>>> sigma_los(halo, stars, R, t).uconvert("km/s")
Q([ 70.48240803, 101.16684206, 105.22972467], 'km / s')
>>> sigma_los(halo, radial, R, t).uconvert("km/s")
Q([95.50910798, 93.25156967, 71.0000081 ], 'km / s')
```

Notice that the Osipkov-Merritt stars have the larger dispersion at 1 kpc and
the smaller one at 50 kpc. At 1 kpc their $\sigma_r$ is already the larger one,
as we saw above, and we look along some of the radial orbits. At 50 kpc we look
across most of them.

A spectrum taken through a round aperture mixes the stars at all the projected
radii inside it.
[`aperture_velocity_dispersion`](../reference/api/df/aperture_velocity_dispersion.md)
takes the radius of the aperture. Compare one of 3 kpc with one of 1000 kpc,
which holds nearly all the stars:

```pycon
>>> sigma_ap = gdf.aperture_velocity_dispersion
>>> R_ap = u.Q([3.0, 1000.0], "kpc")
>>> sigma_ap(halo, stars, R_ap, t).uconvert("km/s")
Q([74.20327794, 92.0153772 ], 'km / s')
>>> sigma_ap(halo, radial, R_ap, t).uconvert("km/s")
Q([97.95770758, 92.03785506], 'km / s')
```

In the small aperture the two populations differ by more than 20 km/s. In the
large one they agree to better than 0.1%, because the virial theorem fixes the
dispersion of the whole population whatever the shapes of its orbits.

Plot both dispersions for the three anisotropies:

```python exec="on" html="on" session="velocity-dispersion-of-a-tracer"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained", sharey=True)
    for ax, func, xlabel in [
        (axes[0], gdf.line_of_sight_velocity_dispersion, "R [kpc]"),
        (axes[1], gdf.aperture_velocity_dispersion, r"$R_{ap}$ [kpc]"),
    ]:
        for label, beta in [
            (r"$\beta = 0$", 0.0),
            (r"$\beta = -0.5$", -0.5),
            ("Osipkov-Merritt", gdf.anisotropy.OsipkovMerritt(u.Q(3.0, "kpc"))),
        ]:
            sigma = func(halo, gdf.SphericalTracer(density, beta=beta), r, t)
            ax.plot(r_kpc, u.ustrip("km/s", sigma), label=label)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("velocity dispersion [km/s]")
    axes[0].set_title("line of sight")
    axes[1].set_title("aperture")
    axes[1].legend(frameon=False)
    show(fig)
```

On the left the three curves cross near 6 kpc. On the right they come together
as the aperture grows.

## Next steps

- [How to choose an anisotropy model](../how-to/choose-an-anisotropy-model.md)
  compares the four anisotropy models and shows how to write your own.
- [The spherical Jeans equation](../explanation/spherical-jeans-equation.md)
  explains how `galax` computes these dispersions and where they are accurate.
- The [`galax.df` reference](../reference/api/df/index.md) lists every function
  and model.
