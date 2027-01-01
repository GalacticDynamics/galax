---
description:
  Fit the mass and scale radius of an NFW halo to the orbits of two stars with
  numpyro, then draw orbits from the posterior.
---

# Fit a potential with numpyro

In this tutorial we fit the mass and scale radius of a dark matter halo to the
positions of two stars, using [numpyro](https://num.pyro.ai) and
[`galax.interop.numpyro`](../reference/api/interop/numpyro/index.md). We make
the data ourselves from a known halo, so we can check that the fit finds it
again. Then we turn the posterior draws into potentials and integrate orbits in
them.

You need the `interop-numpyro` extra of `galax`, and matplotlib for the figures.

```pycon
>>> import diffrax as dfx
>>> import equinox as eqx
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import numpyro
>>> import numpyro.distributions as dist
>>> from numpyro.infer import MCMC, NUTS, init_to_median
>>> import unxt as u
>>> import galax.orbits as go
>>> import galax.potential as gp
>>> import galax.interop.numpyro as gnp
```

## Make the data

The true halo is an NFW profile with a scale radius of 15 kpc and a mass scale
$m = 4\pi\rho_s r_s^3$ of $10^{12}\,M_\odot$. The mass scale is not the total
mass, which for an NFW profile grows without limit. One star starts at 8 kpc and
one at 30 kpc, so together they feel the mass inside two radii, which pins down
both parameters. We record each star's $x$ and $y$ every 50 Myr for 400 Myr.

```pycon
>>> true = gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")
>>> q0 = jnp.array([[8.0, 0, 0], [30.0, 0, 0]])  # kpc
>>> p0 = jnp.array([[0.0, 0.2, 0], [0.0, 0.15, 0]])  # kpc/Myr
>>> ts = jnp.linspace(0.0, 400.0, 9)  # Myr
```

Orbits inside a likelihood need reverse-mode gradients, so we pass a
checkpointed adjoint
([how to use an orbit in a likelihood](../how-to/use-an-orbit-in-a-likelihood.md)
explains this and the other rules):

```pycon
>>> solver = go.OrbitSolver(adjoint=dfx.RecursiveCheckpointAdjoint())
>>> def xy(pot, ts=ts):
...     orbit = go.compute_orbit(pot, (q0, p0), ts, solver=solver)
...     return jnp.stack([u.ustrip("kpc", orbit.q.x), u.ustrip("kpc", orbit.q.y)], -1)
...
```

We add Gaussian noise of 0.5 kpc to the true positions:

```pycon
>>> sigma = 0.5
>>> clean = xy(true)
>>> data = clean + sigma * jax.random.normal(jax.random.PRNGKey(1), clean.shape)
>>> data.shape
(2, 9, 2)
```

## Write the model

The model starts from a halo with the wrong parameters and samples its mass and
scale radius with [`gnp.sample`][galax.interop.numpyro.sample]. The priors are
uniform and bounded, so the sampler never tries a halo so dense that the orbit
solver runs out of steps. A prior can be given in bare numbers, read in the
halo's unit system (Msun and kpc), or in quantities:

```pycon
>>> start = gp.NFWPotential(m=8e11, r_s=10.0, units="galactic")
```

=== "Arrays"

    ```pycon
    >>> prior = {"m": dist.Uniform(3e11, 3e12), "r_s": dist.Uniform(5.0, 40.0)}
    ```

=== "Quantities"

    ```pycon
    >>> prior = {
    ...     "m": dist.Uniform(u.Q(3e11, "Msun"), u.Q(3e12, "Msun")),
    ...     "r_s": dist.Uniform(u.Q(5.0, "kpc"), u.Q(40.0, "kpc")),
    ... }
    ```

```pycon
>>> def model(data):
...     halo = gnp.sample("halo", start, prior)
...     numpyro.sample("xy", dist.Normal(xy(halo), sigma), obs=data)
...
```

## Sample

We run NUTS from the middle of the prior. The chain here is short, to keep the
page quick; a real fit would run several longer chains and check that they
agree.

```pycon
>>> mcmc = MCMC(
...     NUTS(model, init_strategy=init_to_median),
...     num_warmup=100,
...     num_samples=100,
...     progress_bar=False,
... )
>>> mcmc.run(jax.random.PRNGKey(0), data)
>>> draws = mcmc.get_samples()
>>> sorted(draws)
['halo/m', 'halo/r_s']
```

The draws are bare numbers in the halo's units. Their means land close to the
true values:

```pycon
>>> m, r_s = draws["halo/m"], draws["halo/r_s"]
>>> bool(abs(m.mean() / 1e12 - 1) < 0.1), bool(abs(r_s.mean() / 15 - 1) < 0.1)
(True, True)
```

The mass scale and scale radius are correlated: a larger scale radius with a
larger mass scale puts about the same mass inside the stars' orbits.

```python exec="on" html="on" session="fit-numpyro"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import io

    import diffrax as dfx
    import jax.numpy as jnp
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS, init_to_median

    import unxt as u
    import galax.interop.numpyro as gnp
    import galax.orbits as go
    import galax.potential as gp

    true = gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")
    q0 = jnp.array([[8.0, 0, 0], [30.0, 0, 0]])
    p0 = jnp.array([[0.0, 0.2, 0], [0.0, 0.15, 0]])
    ts = jnp.linspace(0.0, 400.0, 9)
    solver = go.OrbitSolver(adjoint=dfx.RecursiveCheckpointAdjoint())

    def xy(pot, ts=ts):
        orbit = go.compute_orbit(pot, (q0, p0), ts, solver=solver)
        return jnp.stack([u.ustrip("kpc", orbit.q.x), u.ustrip("kpc", orbit.q.y)], -1)

    sigma = 0.5
    clean = xy(true)
    data = clean + sigma * jax.random.normal(jax.random.PRNGKey(1), clean.shape)
    start = gp.NFWPotential(m=8e11, r_s=10.0, units="galactic")
    prior = {"m": dist.Uniform(3e11, 3e12), "r_s": dist.Uniform(5.0, 40.0)}

    def model(data):
        halo = gnp.sample("halo", start, prior)
        numpyro.sample("xy", dist.Normal(xy(halo), sigma), obs=data)

    mcmc = MCMC(
        NUTS(model, init_strategy=init_to_median),
        num_warmup=100,
        num_samples=100,
        progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(0), data)
    draws = mcmc.get_samples()

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.scatter(
        draws["halo/r_s"],
        draws["halo/m"] / 1e12,
        s=6,
        alpha=0.6,
        label="posterior draws",
    )
    ax.scatter([15.0], [1.0], marker="*", s=150, color="k", label="true halo")
    ax.set_xlabel(r"$r_s$ [kpc]")
    ax.set_ylabel(r"$m$ [$10^{12}\,M_\odot$]")
    ax.legend(frameon=False)
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

## Draw orbits from the posterior

[`gnp.from_draws`][galax.interop.numpyro.from_draws] turns the draws into one
potential whose parameters each have a leading axis of 100 draws. We map the
orbit function over that axis with `equinox.filter_vmap`, over a longer time:

```pycon
>>> halos = gnp.from_draws(start, draws, name="halo")
>>> halos.m.value.shape
(100,)
>>> long_ts = jnp.linspace(0.0, 1_000.0, 201)
>>> orbits = eqx.filter_vmap(lambda h: xy(h, long_ts))(halos)
>>> orbits.shape
(100, 2, 201, 2)
```

The orbits drawn from the posterior spread around the true orbits after the 400
Myr of data, because past that time nothing in the data holds them to the true
ones. Over the whole 1 Gyr, most of the drawn orbits of each star stay within 3
kpc of its true orbit. The check below asks that at least half do. Here `gap` is
each drawn orbit's largest distance from the true one:

```pycon
>>> gap = jnp.linalg.norm(orbits - xy(true, long_ts), axis=-1).max(axis=-1)  # kpc
>>> bool(jnp.all(jnp.median(gap, axis=0) < 3))
True
```

The figure shows every fifth draw.

```python exec="on" html="on" session="fit-numpyro"
with jax.enable_x64(True):
    import equinox as eqx

    halos = gnp.from_draws(start, draws, name="halo")
    some = jax.tree.map(lambda a: a[::5] if eqx.is_array(a) else a, halos)
    long_ts = jnp.linspace(0.0, 1_000.0, 201)
    orbits = eqx.filter_vmap(lambda h: xy(h, long_ts))(some)
    truth = xy(true, long_ts)

    fig, ax = plt.subplots(figsize=(5, 5))
    for orbit in orbits:
        for star in orbit:
            ax.plot(star[:, 0], star[:, 1], color="C0", alpha=0.3, lw=1.5)
    for star in truth:
        ax.plot(star[:, 0], star[:, 1], "k--", lw=0.8, label="true halo")
    for star in data:
        ax.plot(star[:, 0], star[:, 1], "o", color="C1", ms=3, label="data")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::2], labels[::2], frameon=False, loc="upper right")
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ [kpc]")
    ax.set_ylabel("$y$ [kpc]")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

## Where next

- [How to put a prior on any parameter](../how-to/put-a-prior-on-any-parameter.md)
  shows paths into composites, time-dependent parameters and transformed
  potentials.
- [How to use an orbit in a likelihood](../how-to/use-an-orbit-in-a-likelihood.md)
  covers failed solves, fixed steps and running several chains.
- [Priors beside the model](../explanation/priors-beside-the-model.md) explains
  why the priors live next to the potential and not inside it.
