---
description:
  Pick a velocity anisotropy model for the spherical Jeans equation in galax.df,
  and write your own.
---

# How to choose an anisotropy model

This guide shows how to pass a velocity anisotropy to
`galax.df.spherical_jeans.radial_velocity_dispersion`, which of the models in
`galax.df.anisotropy` fits which orbit structure, and how to write a model of
your own.

The anisotropy is

$$
\beta(r) = 1 - \frac{\sigma_\theta^2 + \sigma_\phi^2}{2 \sigma_r^2} .
$$

It is 0 where the orbits are isotropic, 1 where they are purely radial, and
negative where they are tangentially biased. Every model must keep
$\beta \leq 1$.

```pycon
>>> import jax
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import galax.df as gdf
>>> import galax.potential as gp
```

The examples use a tracer with a Plummer profile in a Hernquist halo:

```pycon
>>> pot = gp.HernquistPotential(
...     m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"), units="galactic"
... )
>>> tracer = gp.PlummerDensity(m_tot=u.Q(1e9, "Msun"), r_s=u.Q(2, "kpc"), units="galactic")
>>> r = u.Q([1.0, 5.0], "kpc")
>>> t = u.Q(0.0, "Gyr")
>>> sigma_r = gdf.spherical_jeans.radial_velocity_dispersion
```

## The models

| Model                                       | $\beta(r)$                                                         | Use it for                                                                |
| ------------------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------- |
| `Constant(beta)`                            | $\beta$                                                            | the same orbit structure at every radius                                  |
| `OsipkovMerritt(r_a)`                       | $\dfrac{r^2}{r^2 + r_a^2}$                                         | isotropic inside $r_a$, radial outside                                    |
| `Cuddeford(beta_0, r_a)`                    | $\dfrac{\beta_0 r_a^2 + r^2}{r_a^2 + r^2}$                         | $\beta_0$ inside $r_a$, radial outside                                    |
| `BaesVanHese(beta_0, beta_inf, r_a, delta)` | $\dfrac{\beta_0 + \beta_\infty x}{1 + x}$, $x = (r/r_a)^{2\delta}$ | $\beta_0$ inside $r_a$, $\beta_\infty$ outside, with a sharpness $\delta$ |

`OsipkovMerritt` is `Cuddeford` with $\beta_0 = 0$, and `Cuddeford` is
`BaesVanHese` with $\beta_\infty = 1$ and $\delta = 1$. Pick the simplest one
that has the freedom you need.

## Use a constant anisotropy

A number is a constant anisotropy, the same as `Constant`:

```pycon
>>> sigma_r(pot, r, t, beta=0.5, density=tracer).uconvert("km/s")
Q([218.30054057, 169.16979936], 'km / s')
>>> sigma_r(pot, r, t, beta=gdf.anisotropy.Constant(0.5), density=tracer).uconvert("km/s")
Q([218.30054057, 169.16979936], 'km / s')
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
>>> sigma_r(pot, r, t, beta=om, density=tracer).uconvert("km/s")
Q([205.89866691, 192.31902113], 'km / s')
```

The orbits are close to isotropic at 1 kpc and mostly radial at 5 kpc, so
$\sigma_r$ there is higher than with a constant $\beta = 0.5$.

A centre that is not isotropic needs `Cuddeford`, and an outer anisotropy below
1 needs `BaesVanHese`:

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

The plot shows $\beta(r)$ for the four models and the $\sigma_r$ each gives:

```python exec="on" html="on" session="choose-an-anisotropy-model"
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


pot = gp.HernquistPotential(
    m_tot=u.Q(1e12, "Msun"), r_s=u.Q(10, "kpc"), units="galactic"
)
tracer = gp.PlummerDensity(m_tot=u.Q(1e9, "Msun"), r_s=u.Q(2, "kpc"), units="galactic")
r_a = u.Q(2.0, "kpc")
models = {
    "Constant(0.5)": gdf.anisotropy.Constant(0.5),
    "OsipkovMerritt": gdf.anisotropy.OsipkovMerritt(r_a),
    "Cuddeford": gdf.anisotropy.Cuddeford(beta_0=-0.3, r_a=r_a),
    "BaesVanHese": gdf.anisotropy.BaesVanHese(
        beta_0=-0.3, beta_inf=0.5, r_a=r_a, delta=2.0
    ),
}
r = u.Q(np.geomspace(0.1, 50, 100), "kpc")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
for name, model in models.items():
    ax1.plot(r.value, gdf.anisotropy.beta(model, r), label=name)
    sigma = gdf.spherical_jeans.radial_velocity_dispersion(
        pot, r, u.Q(0.0, "Gyr"), beta=model, density=tracer
    )
    ax2.plot(r.value, u.ustrip("km/s", sigma))
for ax in (ax1, ax2):
    ax.set_xscale("log")
    ax.set_xlabel("r [kpc]")
    ax.axvline(r_a.value, color="0.7", ls=":")
ax1.set_ylabel(r"$\beta(r)$")
ax2.set_ylabel(r"$\sigma_r$ [km/s]")
ax1.legend(frameon=False)
show(fig)
```

## Mind the outer anisotropy

The Jeans integral runs out to infinity. For a tracer whose density falls as
$r^{-\gamma}$ in a potential with a flat rotation curve, it converges only if
the outer anisotropy stays below $\gamma / 2$. A tracer with an $r^{-2}$ outer
profile, for example, needs $\beta_\infty < 1$, so `OsipkovMerritt` and
`Cuddeford`, which are radial at large radii, give an infinite $\sigma_r$ for
it. Use `BaesVanHese` with a smaller `beta_inf` there.

## Fit the parameters

The parameters of a model can be traced, so `jax.vmap` and `jax.grad` work
through them. With bare arrays the result is in the velocity unit of the
potential, kpc/Myr here:

```pycon
>>> def sigma_at_5kpc(r_a):
...     model = gdf.anisotropy.OsipkovMerritt(r_a)
...     return sigma_r(pot, 5.0, 0.0, beta=model, density=tracer)
...
>>> jax.vmap(sigma_at_5kpc)(jnp.array([1.0, 2.0, 4.0]))
Array([0.20112976, 0.196687  , 0.18493947], dtype=float64)
>>> jax.grad(sigma_at_5kpc)(2.0)
Array(-0.00537086, dtype=float64, weak_type=True)
```

The constructors check their parameters, such as $r_a > 0$ and $\beta_0 \leq 1$,
only when the values are concrete. Under `jax.jit`, `jax.vmap` or `jax.grad`
they can't, so keep a fit's parameters inside their ranges yourself.

## Write your own model

A model gives $\beta(r)$ and the logarithm of the integrating factor
$g(r) = \exp \int 2 \beta(r) / r \, dr$, both in closed form. Only differences
of $\ln g$ are used, so any additive constant will do. For example,
$\beta(r) = \beta_\infty r / (r + r_a)$ has
$\ln g = 2 \beta_\infty \ln(r + r_a)$. Subclass `AbstractAnisotropy` and
register both functions for the new class:

```pycon
>>> class Ramp(gdf.anisotropy.AbstractAnisotropy):
...     beta_inf: float
...     r_a: float
...
>>> @gdf.anisotropy.beta.dispatch
... def beta(model: Ramp, r, /):
...     return model.beta_inf * r / (r + model.r_a)
...
>>> @gdf.anisotropy.log_jeans_factor.dispatch
... def log_jeans_factor(model: Ramp, r, /):
...     return 2 * model.beta_inf * jnp.log(r + model.r_a)
...
```

`radial_velocity_dispersion` converts the Quantities in any model to bare
numbers in the units of the potential before it calls these functions, so they
only see bare arrays:

```pycon
>>> ramp = Ramp(beta_inf=0.5, r_a=u.Q(2.0, "kpc"))
>>> sigma_r(pot, r, t, beta=ramp, density=tracer).uconvert("km/s")
Q([183.86398379, 163.78378198], 'km / s')
```

Check that $d \ln g / dr = 2 \beta / r$ for your model before you use it:

```pycon
>>> ramp = Ramp(beta_inf=0.5, r_a=2.0)
>>> dlng = jax.grad(lambda x: gdf.anisotropy.log_jeans_factor(ramp, x))(3.0)
>>> bool(jnp.isclose(dlng, 2 * gdf.anisotropy.beta(ramp, 3.0) / 3.0))
True
```
