---
description:
  Put numpyro priors on any parameter of a galax potential, including parts of
  time-dependent parameters, constants, transformed potentials and potentials
  inside other objects.
---

# How to put a prior on any parameter

This guide shows how to sample parameters of a galax potential inside a
[numpyro](https://num.pyro.ai) model with
[`gnp.sample`][galax.interop.numpyro.sample]. It needs the `interop-numpyro`
extra of `galax`. The
[reference page](../reference/api/interop/numpyro/index.md) gives the full rules
for paths and units.

For these examples:

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import numpyro
>>> import numpyro.distributions as dist
>>> from numpyro import handlers
>>> import unxt as u
>>> import galax.potential as gp
>>> import galax.interop.numpyro as gnp
```

We look at what a model does by running it once with a fixed seed and recording
its sample sites:

```pycon
>>> def run(model):
...     with handlers.trace() as trace:
...         out = handlers.seed(model, rng_seed=0)()
...     return out, list(trace)
...
```

## A parameter of a potential

Name the parameter by its path and give a distribution. `gnp.sample` returns a
new potential with that parameter drawn, and adds one sample site named
`"<name>/<path>"`:

```pycon
>>> mw = gp.MilkyWayPotential2022()
>>> def model():
...     return gnp.sample("mw", mw, {"halo.m": dist.LogNormal(jnp.log(5e11), 0.3)})
...
>>> pot, sites = run(model)
>>> sites
['mw/halo.m']
>>> type(pot["halo"].m).__name__
'Constant'
```

The prior can be bare numbers or quantities. A bare prior is read in the
potential's unit system, here kpc for a length. A prior in quantities is
converted to that unit system, so both give the same draw:

=== "Arrays"

    ```pycon
    >>> def model():
    ...     return gnp.sample("mw", mw, {"halo.r_s": dist.Normal(15.0, 1.0)})
    ...
    >>> pot, _ = run(model)
    >>> pot["halo"].r_s(u.Q(0, "Myr")).round(4)
    Q(13.5991, 'kpc')
    ```

=== "Quantities"

    ```pycon
    >>> def model():
    ...     prior = dist.Normal(u.Q(15_000.0, "pc"), u.Q(1_000.0, "pc"))
    ...     return gnp.sample("mw", mw, {"halo.r_s": prior})
    ...
    >>> pot, _ = run(model)
    >>> pot["halo"].r_s(u.Q(0, "Myr")).round(4)
    Q(13.5991, 'kpc')
    ```

Either way the sample site holds a bare number in kpc, so MCMC output is always
in the potential's own units.

## Several parameters, or a joint prior

A mapping with several paths gives one site each. For a joint prior, pass a
function instead. It makes its own sample sites and returns the values by path:

```pycon
>>> def prior():
...     mean = jnp.array([5e11, 15.0])
...     cov = jnp.array([[1e22, 2e10], [2e10, 1.0]])
...     m, r_s = numpyro.sample("m_rs", dist.MultivariateNormal(mean, cov))
...     return {"halo.m": m, "halo.r_s": r_s}
...
>>> pot, sites = run(lambda: gnp.sample("mw", mw, prior))
>>> sites
['mw/m_rs', 'mw/halo.m', 'mw/halo.r_s']
```

The function's own site is `"mw/m_rs"`. `gnp.sample` also records each value it
returns by its path, as a `numpyro.deterministic` site, so the MCMC output has
`"mw/halo.m"` and `"mw/halo.r_s"` and
[`gnp.from_draws`][galax.interop.numpyro.from_draws] can rebuild the potential
from them. For the same reason, the function's own sites cannot be named like a
path of the tree. `gnp.sample` does not convert the function's own sites, so
give them bare priors, or wrap a function whose sites use quantities in
`unitful` from `unxts.interop.numpyro`, as in `unitful(prior, "galactic")`. To
fix a value, condition the function's own site, here `"mw/m_rs"`; conditioning
`"mw/halo.m"` does nothing, because a deterministic site is computed, not drawn.

## A part of a time-dependent parameter

A path can go on into a parameter. Here the mass grows linearly in time, and we
sample only its slope:

```pycon
>>> m = gp.params.Linear(slope=u.Q(1e9, "Msun/Gyr"), point_value=u.Q(1e12, "Msun"))
>>> pot = gp.KeplerPotential(m_tot=m, units="galactic")
>>> def model():
...     return gnp.sample("p", pot, {"m_tot.slope": dist.Normal(1e6, 1e5)})
...
>>> new, sites = run(model)
>>> sites
['p/m_tot.slope']
>>> type(new.m_tot).__name__
'Linear'
```

The slope is read in the unit system's mass per time, Msun/Myr, so the prior's
mean of $10^6$ is the slope we started from, $10^9\,M_\odot/\mathrm{Gyr}$.

## The gravitational constant

Every potential carries `constants["G"]`. On a composite that has its own
`constants`, such as `gp.MilkyWayPotential2022`, the path `"constants.G"` writes
the draw into the composite and every component, so they agree. A path through
one component changes only that one:

```pycon
>>> G = u.ustrip("kpc3 / (Msun Myr2)", mw.constants["G"])
>>> def model():
...     return gnp.sample("mw", mw, {"constants.G": dist.Normal(G, 1e-3 * G)})
...
>>> new, _ = run(model)
>>> bool(new["disk"].constants["G"] == new.constants["G"])
True
```

## A transformed potential

Parameters of a transformed potential are reached the same way. A potential
flattened by `galax.potential.FlattenedInThePotential` has the flattening `q_z`,
and the potential it wraps under `base_potential`:

```pycon
>>> flat = gp.FlattenedInThePotential(
...     gp.HernquistPotential(1e12, 10.0, units="galactic"), q_z=0.8
... )
>>> def model():
...     prior = {
...         "q_z": dist.Uniform(0.5, 1.0),
...         "base_potential.r_s": dist.Normal(10.0, 1.0),
...     }
...     return gnp.sample("flat", flat, prior)
...
>>> _, sites = run(model)
>>> sites
['flat/q_z', 'flat/base_potential.r_s']
```

## A potential inside another object

`gnp.sample` works on any tree, such as a dict that holds a potential next to
other model parameters. A path into the potential is read in the potential's
unit system. A bare array outside it stays bare:

```pycon
>>> tree = {"pot": mw, "sigma": jnp.asarray(0.1)}
>>> def model():
...     prior = {
...         "pot.halo.m": dist.LogNormal(jnp.log(5e11), 0.3),
...         "sigma": dist.HalfNormal(0.1),
...     }
...     return gnp.sample("fit", tree, prior)
...
>>> new, sites = run(model)
>>> sites
['fit/pot.halo.m', 'fit/sigma']
```

A quantity in a tree with no unit system needs one, or a prior on it raises an
error that names the path. Give the unit system with `units=`:

```pycon
>>> tree = {"d": u.Q(8_000.0, "pc")}
>>> def model():
...     return gnp.sample("t", tree, {"d": dist.Normal(8.0, 0.5)}, units="galactic")
...
>>> new, _ = run(model)
>>> new["d"].unit
Unit("kpc")
```

## Fix or hide a parameter

The sites are ordinary numpyro sites, so numpyro's handlers work on them:

```pycon
>>> def model():
...     return gnp.sample("mw", mw, {"halo.m": dist.LogNormal(jnp.log(5e11), 0.3)})
...
>>> pot, _ = run(handlers.condition(model, {"mw/halo.m": 6e11}))
>>> pot["halo"].m(u.Q(0, "Myr"))
Q(6.e+11, 'solMass')
```

A conditioned site is not drawn, so it is missing from the MCMC output, and
[`gnp.from_draws`][galax.interop.numpyro.from_draws] puts back the tree's own
value for it. To keep the conditioned value, add it to the draws, or set it in
the tree you pass.

`numpyro.handlers.block` hides a site from handlers outside it, such as an outer
trace:

```pycon
>>> pot, sites = run(handlers.block(model, hide=["mw/halo.m"]))
>>> sites
[]
```
