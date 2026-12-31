---
description:
  Map the mean velocity and velocity dispersion of a rotating disc in a halo as
  seen on the sky, prepare a fit, and check that the model is physical.
---

# How to predict the kinematics of an inclined disc

This guide shows how to predict what a spectrograph sees of a rotating disc of
stars: the mean velocity and the velocity dispersion along the line of sight, at
each position on the sky. It uses
[`galax.df.AxisymmetricTracer`](../reference/api/df/AxisymmetricTracer.md),
which also describes a flattened elliptical galaxy. For a spherical population
use a [`SphericalTracer`](../reference/api/df/SphericalTracer.md).

The examples turn on 64-bit floats, which
[Precision](../explanation/precision.md) explains:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import galax.df as gdf
>>> import galax.potential as gp
```

## Set up the galaxy and the stars

The potential holds all the mass, here a disc and a halo:

```pycon
>>> disc = gp.MiyamotoNagaiPotential(
...     m_tot=u.Q(5e10, "Msun"), a=u.Q(3, "kpc"), b=u.Q(0.3, "kpc"), units="galactic"
... )
>>> halo = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20, "kpc"), units="galactic")
>>> pot = gp.CompositePotential(disc=disc, halo=halo)
```

The tracer holds the density of the stars that you observe, and two numbers for
their motions. `beta_z` is above 0 where stars move more in $R$ than in $z$, and
`kappa` sets the rotation, from 0 for none to 1 for a spread that is the same in
$R$ and $\phi$:

```pycon
>>> stars = gdf.AxisymmetricTracer(disc, beta_z=0.2, kappa=1.0)
```

The density can be any galax density or potential that is symmetric about the
$z$ axis and the plane $z = 0$. The integrals reach very far out, so it must be
correct there too. Where a density is negative, or stops falling off, the
velocities can be wrong and nothing warns you. Some galax potentials have such a
density, so check yours first:

```pycon
>>> def is_safe(density):
...     r = jnp.logspace(-2, 12, 57)  # in the length unit of the density, here kpc
...     R, z = jnp.meshgrid(r, r)
...     nu = gp.density(density, jnp.stack([R, 0 * R, z], -1), 0.0)
...     nu_r = jnp.diagonal(nu) * r  # must fall: nu has to drop faster than 1/r
...     return bool((nu >= 0).all() and nu_r[-1] <= nu_r[-2])
...

>>> is_safe(disc)
True
```

The exponential discs need `positive_density=True`:

```pycon
>>> size = {"m_tot": 5e10, "h_R": 2.6, "h_z": 0.3, "units": "galactic"}
>>> is_safe(gp.MN3Sech2Potential(**size))
False
>>> is_safe(gp.MN3Sech2Potential(**size, positive_density=True))
True
```

For a flattened halo or bulge, flatten the density. `gp.flatten` flattens
whichever you give it, a potential or a density. A model that flattens the
potential, or that expands the density on a grid, often fails the check:

```pycon
>>> is_safe(gp.flatten(halo, q_z=0.8))
False
>>> is_safe(gp.flattened_gnfw_halo(1e12, 20.0, q_in=0.8, q_out=0.8, units="galactic"))
False
>>> nfw = gp.NFWDensity(m=1e12, r_s=20.0, units="galactic")
>>> is_safe(gp.flatten(nfw, q_z=0.8))
True
```

The check does not see a jump, such as the edge of `gp.HardCutoffNFWDensity`,
and the velocities are then wrong. It also passes a density that is 0 everywhere
outside the centre, such as that of `gp.KeplerPotential`, and the velocities are
then NaN. The disc of `gp.KuzminPotential` is infinitely thin and has a density
of 0 too, so in a `gp.CompositePotential` its stars are left out.

A density of your own can pass the check and give NaN, because its derivative
must also stay finite far out. For example, write $\operatorname{sech}^2(z / h)$
as `4 * jax.nn.sigmoid(2 * z / h) * jax.nn.sigmoid(-2 * z / h)`. With `jnp.cosh`
it overflows, and the velocities are NaN.

## Compute the velocities on the sky

Give positions on the sky with $x$ along the major axis, and the inclination: 0
is face-on and 90 degrees is edge-on. Bare arrays are in the units of the
potential, which are kpc, Myr and radians here:

=== "Quantities"

    ```pycon
    >>> xy = u.Q([[2.0, 0.5], [6.0, 1.0]], "kpc")
    >>> t, incl = u.Q(0.0, "Gyr"), u.Q(60, "deg")
    >>> v = gdf.projected_mean_velocity(pot, stars, xy, t, inclination=incl)
    >>> v.uconvert("km/s").round(2)
    Q([112.09, 170.36], 'km / s')
    >>> sigma = gdf.projected_velocity_dispersion(pot, stars, xy, t, inclination=incl)
    >>> sigma.uconvert("km/s").round(2)
    Q([52.09, 28.45], 'km / s')
    ```

=== "Arrays"

    ```pycon
    >>> xy = jnp.array([[2.0, 0.5], [6.0, 1.0]])
    >>> incl = jnp.deg2rad(60.0)
    >>> gdf.projected_mean_velocity(pot, stars, xy, 0.0, inclination=incl).round(4)
    Array([0.1146, 0.1742], dtype=float64)
    >>> gdf.projected_velocity_dispersion(pot, stars, xy, 0.0, inclination=incl).round(4)
    Array([0.0533, 0.0291], dtype=float64)
    ```

A positive mean velocity recedes from you. With a positive `kappa` that is the
side at positive $x$. For a disc that turns the other way use a negative
`kappa`.
[The axes on the sky](../explanation/axisymmetric-jeans-equations.md#the-axes-on-the-sky)
has a figure.

## Draw maps

Any batch of positions works, so a map is one call on a grid:

```python exec="on" source="above" html="on" session="inclined-disc"
import jax

with jax.enable_x64(True):
    import io

    import matplotlib
    import numpy as np

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    import unxt as u

    import galax.df as gdf
    import galax.potential as gp

    disc = gp.MiyamotoNagaiPotential(
        m_tot=u.Q(5e10, "Msun"),
        a=u.Q(3, "kpc"),
        b=u.Q(0.3, "kpc"),
        units="galactic",
    )
    halo = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20, "kpc"), units="galactic")
    pot = gp.CompositePotential(disc=disc, halo=halo)
    stars = gdf.AxisymmetricTracer(disc, beta_z=0.2, kappa=1.0)

    # An even number of points puts none of them on the centre
    x, y = np.meshgrid(np.linspace(-12, 12, 40), np.linspace(-8, 8, 30))
    xy = u.Q(np.stack([x, y], axis=-1), "kpc")
    t, incl = u.Q(0.0, "Gyr"), u.Q(60, "deg")
    v = gdf.projected_mean_velocity(pot, stars, xy, t, inclination=incl)
    sigma = gdf.projected_velocity_dispersion(pot, stars, xy, t, inclination=incl)

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.9), layout="constrained")
    for ax, values, cmap, label in [
        (axes[0], v, "RdBu_r", "mean velocity [km/s]"),
        (axes[1], sigma, "viridis", "dispersion [km/s]"),
    ]:
        image = ax.contourf(x, y, u.ustrip("km/s", values), levels=20, cmap=cmap)
        fig.colorbar(image, ax=ax, label=label, shrink=0.8)
        ax.set_aspect("equal")
        ax.set_xlabel("x [kpc]")
        ax.set_ylabel("y [kpc]")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
    plt.close(fig)
```

At the centre itself, `xy = (0, 0)`, both functions give NaN.

The memory grows with the number of positions, by less than 0.2 MB for each one
at the default `order`. For a map with tens of thousands of positions, work
through it in pieces:

```pycon
>>> xs, ys = jnp.meshgrid(jnp.linspace(-12, 12, 6), jnp.linspace(-8, 8, 4))
>>> grid = jnp.stack([xs, ys], axis=-1).reshape(-1, 2)
>>> def mean(xy):
...     return gdf.projected_mean_velocity(
...         pot, stars, xy, 0.0, inclination=jnp.deg2rad(60.0)
...     )
...
>>> jax.lax.map(mean, grid, batch_size=8).shape
(24,)
```

## Prepare a fit to a measured map

Fit in two steps. First compare the measured
$V_{\rm rms} = \sqrt{\sigma^2 + v^2}$ with the dispersion of a tracer that does
not rotate, which is the same quantity in the model. It depends on the mass, the
inclination and `beta_z`, and not on `kappa`:

```pycon
>>> def v_rms(params):
...     disc = gp.MiyamotoNagaiPotential(
...         m_tot=jnp.exp(params["ln_m"]), a=3.0, b=0.3, units="galactic"
...     )
...     pot = gp.CompositePotential(disc=disc, halo=halo)
...     stars = gdf.AxisymmetricTracer(disc, beta_z=params["beta_z"])
...     xy = jnp.array([[2.0, 0.5], [6.0, 1.0]])
...     return gdf.projected_velocity_dispersion(
...         pot, stars, xy, 0.0, inclination=params["inclination"]
...     )
...
>>> params = {"ln_m": jnp.log(5e10), "beta_z": 0.2, "inclination": jnp.deg2rad(60.0)}
>>> v_rms(params).round(4)
Array([0.1264, 0.1766], dtype=float64)
>>> gradient = jax.jacfwd(v_rms)(params)
>>> gradient["ln_m"].round(4)
Array([0.038 , 0.0424], dtype=float64)
```

Use `jax.jacfwd` here, or `jax.grad` of a single number such as $\chi^2$. The
memory of `jax.jacrev` grows with the square of the number of positions. Keep to
float64, as above: in float32 a gradient can be NaN.

Then keep those parameters and fit `kappa` to the measured mean velocity, which
is proportional to it.

!!! warning

    Don't use gradients of the mean velocity, or of the dispersion with `kappa`
    other than 0, in anything but `kappa`. They can be wrong for `beta_z > 0`, and
    for any `beta_z` if the tracer has a rounder part, such as a bulge. A higher
    `order` does not cure it.
    [How accurate it is](../explanation/axisymmetric-jeans-equations.md#how-accurate-it-is)
    explains why.

## Look at the motions inside the galaxy

[`mean_velocity`](../reference/api/df/mean_velocity.md) and
[`velocity_dispersion_tensor`](../reference/api/df/velocity_dispersion_tensor.md)
give the motions at a point, in Cartesian components with $z$ the symmetry axis:

=== "Quantities"

    ```pycon
    >>> q = u.Q([0.0, 8.0, 0.0], "kpc")
    >>> gdf.mean_velocity(pot, stars, q, u.Q(0.0, "Gyr")).uconvert("km/s").round(2)
    Q([-217.31,    0.  ,    0.  ], 'km / s')
    ```

=== "Arrays"

    ```pycon
    >>> gdf.mean_velocity(pot, stars, jnp.array([0.0, 8.0, 0.0]), 0.0).round(4)
    Array([-0.2222,  0.    ,  0.    ], dtype=float64)
    ```

=== "Coordinates"

    ```pycon
    >>> import coordinax as cx
    >>> q = cx.CartesianPos3D.from_([0.0, 8.0, 0.0], "kpc")
    >>> gdf.mean_velocity(pot, stars, q, u.Q(0.0, "Gyr")).uconvert("km/s").round(2)
    Q([-217.31,    0.  ,    0.  ], 'km / s')
    ```

## Check that the model is physical

The Jeans equations can ask for a negative variance, and a map does not show
where. So compute the smallest eigenvalue of the dispersion tensor over the part
of the galaxy that you care about. Because of the symmetry, positions in the
plane $y = 0$ with $x, z > 0$ are enough:

```pycon
>>> def smallest_variance(beta_z, kappa):
...     stars = gdf.AxisymmetricTracer(disc, beta_z=beta_z, kappa=kappa)
...     R, z = jnp.meshgrid(jnp.linspace(0.1, 15, 30), jnp.linspace(0, 3, 20))
...     q = jnp.stack([R, 0 * R, z], axis=-1)
...     tensor = gdf.velocity_dispersion_tensor(pot, stars, q, 0.0)
...     return jnp.linalg.eigvalsh(tensor).min()
...
>>> bool(smallest_variance(beta_z=0.2, kappa=1.0) > 0)
True
>>> bool(smallest_variance(beta_z=0.2, kappa=1.1) > 0)
False
```

A negative value means that no population of stars moves that way. Use a smaller
`beta_z` or a `kappa` closer to 0.
[When the model breaks down](../explanation/axisymmetric-jeans-equations.md#when-the-model-breaks-down)
says which cases to expect.
