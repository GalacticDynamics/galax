---
description:
  Pick a velocity anisotropy model for the spherical Jeans equation in galax.df,
  write your own, and check that a distribution function exists.
---

# How to choose an anisotropy model

This guide shows how to give a
[`galax.df.SphericalTracer`](../reference/api/df/SphericalTracer.md) a velocity
anisotropy, which of the models in `galax.df.anisotropy` fits which orbit
structure, and how to write a model of your own. The examples compute
[`galax.df.radial_velocity_dispersion`](../reference/api/df/radial_velocity_dispersion.md).
The other
[velocity dispersions](../reference/api/df/index.md#velocity-dispersions) take
the same tracer.

The anisotropy is

$$
\beta(r) = 1 - \frac{\sigma_\theta^2 + \sigma_\phi^2}{2 \sigma_r^2} .
$$

It is 0 where the orbits are isotropic, 1 where they are purely radial, and
negative where they are tangentially biased. Every model must keep
$\beta \leq 1$.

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

The examples use stars with a Hernquist profile in a Hernquist halo:

```pycon
>>> pot = gp.HernquistPotential(
...     m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"), units="galactic"
... )
>>> density = gp.HernquistDensity(
...     m_tot=u.Q(1e9, "Msun"), r_s=u.Q(2, "kpc"), units="galactic"
... )
>>> r = u.Q([1.0, 5.0], "kpc")
>>> t = u.Q(0.0, "Gyr")
>>> sigma_r = gdf.radial_velocity_dispersion
```

## The models

| Model                                                                                        | $\beta(r)$                                                         | Use it for                                                                |
| -------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------- |
| [`Constant(beta)`](../reference/api/df/anisotropy/Constant.md)                               | $\beta$                                                            | the same orbit structure at every radius                                  |
| [`OsipkovMerritt(r_a)`](../reference/api/df/anisotropy/OsipkovMerritt.md)                    | $\dfrac{r^2}{r^2 + r_a^2}$                                         | isotropic inside $r_a$, radial outside                                    |
| [`Cuddeford(beta_0, r_a)`](../reference/api/df/anisotropy/Cuddeford.md)                      | $\dfrac{\beta_0 r_a^2 + r^2}{r_a^2 + r^2}$                         | $\beta_0$ inside $r_a$, radial outside                                    |
| [`BaesVanHese(beta_0, beta_inf, r_a, delta)`](../reference/api/df/anisotropy/BaesVanHese.md) | $\dfrac{\beta_0 + \beta_\infty x}{1 + x}$, $x = (r/r_a)^{2\delta}$ | $\beta_0$ inside $r_a$, $\beta_\infty$ outside, with a sharpness $\delta$ |

`OsipkovMerritt` is `Cuddeford` with $\beta_0 = 0$, and `Cuddeford` is
`BaesVanHese` with $\beta_\infty = 1$ and $\delta = 1$. Pick the simplest one
that has the freedom you need.

## Use a constant anisotropy

A number gives a constant anisotropy. Here the orbits are tangentially biased:

```pycon
>>> stars = gdf.SphericalTracer(density, beta=-0.5)
>>> sigma_r(pot, stars, r, t).uconvert("km/s")
Q([118.94867941, 153.64411022], 'km / s')
```

`beta=gdf.anisotropy.Constant(-0.5)` gives the same.

The default is `beta=0.0`, isotropic orbits:

```pycon
>>> sigma_r(pot, gdf.SphericalTracer(density), r, t).uconvert("km/s")
Q([146.73445604, 175.328317  ], 'km / s')
```

## Let the anisotropy change with radius

Give the radii of a model as Quantities in any length unit, or as bare numbers
in the units of the potential:

=== "Arrays"

    ```pycon
    >>> om = gdf.anisotropy.OsipkovMerritt(2.0)
    ```

=== "Quantities"

    ```pycon
    >>> om = gdf.anisotropy.OsipkovMerritt(u.Q(2000.0, "pc"))
    ```

```pycon
>>> sigma_r(pot, gdf.SphericalTracer(density, beta=om), r, t).uconvert("km/s")
Q([193.67281107, 254.45591366], 'km / s')
```

With $r_a = 2$ kpc, $\beta$ is 0.2 at 1 kpc and 0.86 at 5 kpc. The radial orbits
outside raise $\sigma_r$ above the isotropic value at both radii.

For a centre that is not isotropic, with radial outskirts, the simplest model is
`Cuddeford`. For an outer anisotropy below 1 it is `BaesVanHese`:

```pycon
>>> cud = gdf.anisotropy.Cuddeford(beta_0=-0.3, r_a=u.Q(2.0, "kpc"))
>>> bvh = gdf.anisotropy.BaesVanHese(
...     beta_0=-0.3, beta_inf=0.5, r_a=u.Q(2.0, "kpc"), delta=2.0
... )
```

`gdf.anisotropy.beta` gives $\beta(r)$ for any model:

```pycon
>>> gdf.anisotropy.beta(bvh, r)
Array([-0.25294118,  0.4800312 ], dtype=float64)
```

The plot shows the $\sigma_r$ each of the four models gives, and the dotted line
marks $r_a = 2$ kpc:

```python exec="on" html="on" session="choose-an-anisotropy-model"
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

    pot = gp.HernquistPotential(
        m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"), units="galactic"
    )
    density = gp.HernquistDensity(
        m_tot=u.Q(1e9, "Msun"), r_s=u.Q(2, "kpc"), units="galactic"
    )
    r_a = u.Q(2.0, "kpc")
    models = {
        "Constant(-0.5)": gdf.anisotropy.Constant(-0.5),
        "OsipkovMerritt": gdf.anisotropy.OsipkovMerritt(r_a),
        "Cuddeford": gdf.anisotropy.Cuddeford(beta_0=-0.3, r_a=r_a),
        "BaesVanHese": gdf.anisotropy.BaesVanHese(
            beta_0=-0.3, beta_inf=0.5, r_a=r_a, delta=2.0
        ),
    }
    r = u.Q(np.geomspace(0.1, 50, 100), "kpc")
    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    for name, model in models.items():
        stars = gdf.SphericalTracer(density, beta=model)
        sigma = gdf.radial_velocity_dispersion(pot, stars, r, u.Q(0.0, "Gyr"))
        ax.plot(u.ustrip("kpc", r), u.ustrip("km/s", sigma), label=name)
    ax.axvline(u.ustrip("kpc", r_a), color="0.7", ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("r [kpc]")
    ax.set_ylabel(r"$\sigma_r$ [km/s]")
    ax.legend(frameon=False)
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
    plt.close(fig)
```

The [anisotropy reference](../reference/api/df/anisotropy.md) plots $\beta(r)$
for the three models that change with radius, with the same parameters.

## Check the anisotropy at the centre and far out

The Jeans equation gives a $\sigma_r$ for any $\beta(r)$, but not every pair of
tracer and anisotropy comes from a non-negative distribution function, and the
integral converges only if $\beta$ stays low enough far out.
[The spherical Jeans equation](../explanation/spherical-jeans-equation.md)
explains both limits. For the examples here they mean:

- The Hernquist tracer rises as $r^{-1}$ at the centre of a halo whose potential
  is finite there, so its central anisotropy can be at most 0.5. A tracer with a
  core, such as a Plummer sphere, needs $\beta(0) \leq 0$.
- The Hernquist tracer falls as $r^{-4}$ in a halo that is Keplerian far out, so
  the integral converges for every model here. A tracer with an $r^{-2}$ outer
  profile in a potential with a flat rotation curve needs $\beta_\infty < 1$, so
  `OsipkovMerritt` and `Cuddeford`, which are radial at large radii, give an
  infinite $\sigma_r$ for it. Use `BaesVanHese` with a smaller `beta_inf` there.

For a constant, Osipkov-Merritt or Cuddeford model you can test the distribution
function of Cuddeford (1991). A
[`CuddefordProblem`](../reference/api/df/CuddefordProblem.md) asks for it, and
[`galax.df.solve`](../reference/api/df/solve.md) finds it for a central
anisotropy from $-1/2$ to below 1. Read `is_physical` to see whether it is
non-negative:

```pycon
>>> method = gdf.Eddington(r_min=u.Q(0.01, "kpc"), r_max=u.Q(1e3, "kpc"))
>>> def is_physical(beta):
...     stars = gdf.SphericalTracer(density, beta=beta)
...     problem = gdf.CuddefordProblem(pot, stars, t)
...     return bool(gdf.solve(problem, method).is_physical)
...
>>> is_physical(0.5), is_physical(0.8)
(True, False)
>>> is_physical(gdf.anisotropy.OsipkovMerritt(u.Q(2.0, "kpc")))
True
```

[Jeans models and distribution functions](../explanation/jeans-models-and-distribution-functions.md)
explains what the answer means. The test covers the radii from `r_min` to
`r_max`, so use a small `r_min`: a central anisotropy just above the limit shows
up only very close to the centre. If the answer is `False`, check that a higher
`order` agrees.

## Batch and differentiate the parameters

The parameters of a model can be traced, so `jax.vmap` and `jax.grad` work
through them. With bare arrays the result is in the velocity unit of the
potential, kpc/Myr here:

```pycon
>>> def sigma_at_5kpc(r_a):
...     stars = gdf.SphericalTracer(density, beta=gdf.anisotropy.OsipkovMerritt(r_a))
...     return sigma_r(pot, stars, 5.0, 0.0)
...
>>> jax.vmap(sigma_at_5kpc)(jnp.array([1.0, 2.0, 4.0]))
Array([0.26800482, 0.26023516, 0.23939835], dtype=float64)
>>> jax.grad(sigma_at_5kpc)(2.0)
Array(-0.00942652, dtype=float64, weak_type=True)
```

The constructors check their parameters, such as $r_a > 0$ and $\beta_0 \leq 1$,
only when the values are concrete. Under `jax.jit` and `jax.vmap` they can't, so
keep a fit's parameters inside their ranges yourself.

## Write your own model

A model gives $\beta(r)$ and the logarithm of the integrating factor
$g(r) = \exp \int 2 \beta(r) / r \, dr$, both in closed form. Only differences
of $\ln g$ are used, so any additive constant will do. For example,
$\beta(r) = \beta_\infty r / (r + r_a)$ has
$\ln g = 2 \beta_\infty \ln(r + r_a)$. Subclass
[`AbstractAnisotropy`](../reference/api/df/anisotropy/AbstractAnisotropy.md) and
register both functions for the new class:

```pycon
>>> from typing import Any
>>> class Ramp(gdf.anisotropy.AbstractAnisotropy):
...     beta_inf: float
...     r_a: Any  # a Quantity or a number
...
>>> @gdf.anisotropy.beta.dispatch
... def _(model: Ramp, r, /):
...     return model.beta_inf * r / (r + model.r_a)
...
>>> @gdf.anisotropy.log_jeans_factor.dispatch
... def _(model: Ramp, r, /):
...     return 2 * model.beta_inf * jnp.log(r + model.r_a)
...
```

The velocity dispersions convert the length Quantities (the radii) in any model
to bare numbers in the units of the potential before they call `beta` and
`log_jeans_factor`, so those only see bare arrays there. Give other parameters
as numbers:

```pycon
>>> ramp = Ramp(beta_inf=0.5, r_a=u.Q(2.0, "kpc"))
>>> sigma_r(pot, gdf.SphericalTracer(density, beta=ramp), r, t).uconvert("km/s")
Q([165.88039247, 199.41236782], 'km / s')
```

Check that $d \ln g / dr = 2 \beta / r$ for your model before you use it:

```pycon
>>> ramp = Ramp(beta_inf=0.5, r_a=2.0)
>>> dlng = jax.grad(lambda x: gdf.anisotropy.log_jeans_factor(ramp, x))(3.0)
>>> bool(jnp.isclose(dlng, 2 * gdf.anisotropy.beta(ramp, 3.0) / 3.0))
True
```
