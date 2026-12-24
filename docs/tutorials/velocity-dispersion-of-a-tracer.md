---
description:
  Compute the radial velocity dispersion of a dark-matter halo and of the stars
  in it with the spherical Jeans equation.
---

# The velocity dispersion of a tracer in a halo

In this tutorial we will compute how fast the particles of a dark-matter halo
move in the radial direction, at one radius and then at many. Then we will do
the same for a population of stars that sits in the halo, first with isotropic
orbits and then with orbits that change shape with radius. At the end we will
check that the answer satisfies the Jeans equation.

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

[`radial_velocity_dispersion`](../reference/api/df/spherical_jeans/radial_velocity_dispersion.md)
takes a potential, a radius and a time. Give the radius and time as bare numbers
in the units of the potential, here kpc and Myr, or as Quantities:

```pycon
>>> sigma_r = gdf.spherical_jeans.radial_velocity_dispersion
```

=== "Arrays"

    ```pycon
    >>> sigma_r(halo, 8.0, 0.0)
    Array(0.14198628, dtype=float64)
    ```

=== "Quantities"

    ```pycon
    >>> sigma_r(halo, u.Q(8.0, "kpc"), u.Q(0.0, "Gyr")).uconvert("km/s")
    Q(138.83308406, 'km / s')
    ```

With bare numbers the answer is a bare number too, in kpc/Myr. Both say that the
halo's particles at 8 kpc move in and out at about 140 km/s, as a
root-mean-square speed. We gave no tracer density and no anisotropy, so this is
the halo's own particles on isotropic orbits.

## The dispersion at many radii

Pass an array of radii to get them all in one call:

```pycon
>>> r = u.Q([1.0, 8.0, 50.0], "kpc")
>>> t = u.Q(0.0, "Gyr")
>>> sigma_r(halo, r, t).uconvert("km/s")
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
    sigma_r = gdf.spherical_jeans.radial_velocity_dispersion
    r = u.Q(np.geomspace(0.1, 300, 150), "kpc")
    t = u.Q(0.0, "Gyr")
    r_kpc = u.ustrip("kpc", r)

    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    sigma_halo = u.ustrip("km/s", sigma_r(halo, r, t))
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
profile with a scale radius of 3 kpc, and pass it as `density`:

```pycon
>>> stars = gp.HernquistDensity(
...     m_tot=u.Q(5e10, "Msun"), r_s=u.Q(3, "kpc"), units="galactic"
... )
>>> sigma_r(halo, r, t, density=stars).uconvert("km/s")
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
$\beta$. The `beta` argument takes a number for a constant anisotropy:

```pycon
>>> sigma_r(halo, r, t, beta=-0.5, density=stars).uconvert("km/s")
Q([48.73956798, 84.89252851, 96.47748758], 'km / s')
```

or a model from `galax.df.anisotropy` for one that changes with radius. The
Osipkov-Merritt model has nearly isotropic orbits well inside its anisotropy
radius and radial orbits well outside it:

```pycon
>>> om = gdf.anisotropy.OsipkovMerritt(u.Q(3.0, "kpc"))
>>> sigma_r(halo, r, t, beta=om, density=stars).uconvert("km/s")
Q([ 81.3324564 , 150.64564481, 149.27060182], 'km / s')
```

Plot the three anisotropies together, with the halo for comparison:

```python exec="on" html="on" session="velocity-dispersion-of-a-tracer"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    stars = gp.HernquistDensity(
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
        sigma = sigma_r(halo, r, t, beta=beta, density=stars)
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
...     return gp.density(stars, jnp.array([x, 0.0, 0.0]), 0.0)
...
>>> lhs = jax.grad(lambda x: nu(x) * sigma_r(halo, x, 0.0, density=stars) ** 2)(8.0)
>>> rhs = -nu(8.0) * gp.gradient(halo, jnp.array([8.0, 0.0, 0.0]), 0.0)[0]
>>> bool(jnp.isclose(lhs, rhs, rtol=1e-10))
True
```

The two sides agree to better than one part in $10^{10}$.

## Next steps

- [How to choose an anisotropy model](../how-to/choose-an-anisotropy-model.md)
  compares the four anisotropy models and shows how to write your own.
- [The spherical Jeans equation](../explanation/spherical-jeans-equation.md)
  explains how `galax` computes $\sigma_r$ and where it is accurate.
- The [`galax.df` reference](../reference/api/df/index.md) lists every function
  and model.
