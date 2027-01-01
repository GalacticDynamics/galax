---
description:
  Integrate orbits inside a numpyro likelihood so that gradients are right and a
  failed solve is rejected instead of returning a wrong value.
---

# How to use an orbit in a likelihood

This guide shows how to integrate an orbit inside a
[numpyro](https://num.pyro.ai) model so that NUTS gets correct gradients and a
failed solve cannot slip through. The parameters are sampled with
[`gnp.sample`][galax.interop.numpyro.sample], as in
[how to put a prior on any parameter](put-a-prior-on-any-parameter.md).

For these examples:

```pycon
>>> import diffrax as dfx
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import numpyro
>>> import numpyro.distributions as dist
>>> from numpyro.infer.util import log_density
>>> import galax.integrate as gi
>>> import galax.orbits as go
>>> import galax.potential as gp
>>> import galax.interop.numpyro as gnp
```

## Pass a checkpointed adjoint

The default `galax.orbits.OrbitSolver` differentiates in forward mode, which
`jax.grad` and NUTS cannot use. Pass `diffrax.RecursiveCheckpointAdjoint` so
reverse-mode gradients work:

```pycon
>>> solver = go.OrbitSolver(adjoint=dfx.RecursiveCheckpointAdjoint())
```

## Reject a failed solve

A solve can fail, most often when it runs out of steps because the sampler tried
an extreme parameter. With the default `throw=True` the failure raises, which
stops a whole MCMC run. With `throw=False` diffrax returns whatever it had, and
the likelihood would use it. So pass `throw=False`, check the solution's
`result`, and give a failed solve zero probability.
`galax.integrate.integrate_field` returns the diffrax solution, which holds the
`result`:

```pycon
>>> halo = gp.NFWPotential(m=1e12, r_s=15.0, units="galactic")
>>> y0 = (jnp.array([10.0, 0, 0]), jnp.array([0.0, 0.15, 0]))  # kpc, kpc/Myr
>>> ts = jnp.linspace(0.0, 500.0, 6)  # Myr

>>> def orbit_x(pot, max_steps=4096):
...     soln = gi.integrate_field(
...         go.HamiltonianField(pot),
...         y0,
...         ts,
...         solver=solver,
...         throw=False,
...         max_steps=max_steps,
...     )
...     ok = soln.result == dfx.RESULTS.successful
...     return soln.ys[0][:, 0], ok
...

>>> def model(x_obs, max_steps=4096):
...     pot = gnp.sample("halo", halo, {"m": dist.LogNormal(jnp.log(1e12), 0.2)})
...     x, ok = orbit_x(pot, max_steps)
...     numpyro.factor("solve_ok", jnp.where(ok, 0.0, -jnp.inf))
...     x = jnp.where(ok, x, 0.0)  # keep the Normal valid; the factor rejects it
...     numpyro.sample("x", dist.Normal(x, 0.1), obs=x_obs)
...
```

The observations here are the orbit itself. A solve that runs out of steps now
gives a log density of minus infinity, which NUTS rejects:

```pycon
>>> x_obs, _ = orbit_x(halo)
>>> params = {"halo/m": 1.1e12}
>>> bool(jnp.isfinite(log_density(model, (x_obs,), {}, params)[0]))
True
>>> log_density(model, (x_obs, 4), {}, params)[0]
Array(-inf, dtype=float64)
```

The gradient is finite where the solve succeeds:

```pycon
>>> logp = lambda m: log_density(model, (x_obs,), {}, {"halo/m": m})[0]
>>> bool(jnp.isfinite(jax.grad(logp)(1.1e12)))
True
```

## Use `StepTo` for fixed steps

For fixed steps, give the step times with `diffrax.StepTo`, not
`diffrax.ConstantStepSize`. With constant steps, `RecursiveCheckpointAdjoint`
can give gradients a few percent off (2.2% in the issue's example) when the
saved times fall on step ends
([diffrax#788](https://github.com/patrick-kidger/diffrax/issues/788)):

```pycon
>>> fixed = go.OrbitSolver(
...     solver=dfx.Dopri8(),
...     stepsize_controller=dfx.StepTo(ts=jnp.linspace(0.0, 500.0, 201)),
...     adjoint=dfx.RecursiveCheckpointAdjoint(),
... )
>>> soln = gi.integrate_field(go.HamiltonianField(halo), y0, ts, solver=fixed)
>>> soln.ys[0].shape
(6, 3)
```

## Run the sampler

Pass the data, and anything large, as arguments of the model rather than closing
over them, and set `jit_model_args=True`, so a new data set of the same size
does not recompile the model. Run several chains started apart and compare them;
one chain can settle in one mode and miss another. Start each chain from a draw
of the prior with `init_to_sample`. NUTS's default start is a uniform draw
between -2 and 2 in the unconstrained space, which for the log-normal prior on
the mass here means a mass between about 0.1 and 7 $M_\odot$. From there every
chain can climb into the same wrong mode and agree on it:

<!-- skip: start -->

```pycon
>>> from numpyro.infer import MCMC, NUTS, init_to_sample
>>> mcmc = MCMC(
...     NUTS(model, init_strategy=init_to_sample),
...     num_warmup=500,
...     num_samples=500,
...     num_chains=4,
...     chain_method="sequential",
...     jit_model_args=True,
... )
>>> mcmc.run(jax.random.PRNGKey(0), x_obs)
>>> mcmc.print_summary()
```

<!-- skip: end -->

`chain_method="vectorized"` runs the chains together on one device, and
`"parallel"` runs one per device.

## Check a potential solved from a density

A potential solved from a density with `galax.potential.solve` and
`galax.potential.PhiBVP` uses quadrature of a fixed order. It has no failed
state, so nothing tells you when the order is too low for a parameter the
sampler tries. Check it once, before sampling, at a higher order over the range
of your prior:

```pycon
>>> import unxt as u
>>> def phi(q, order):
...     rho = gp.HernquistDensity(
...         m_tot=u.Q(1e12, "Msun"), r_s=u.Q(5, "kpc"), units="galactic"
...     )
...     src = gp.TransformedDensity(rho, gp.ops.ZStretch(q))
...     pot = gp.solve(gp.PhiBVP(src), gp.solvers.EllipsoidalQuadrature(order=order))
...     return pot.potential(u.Q([8.0, 0.0, 1.0], "kpc"), u.Q(0.0, "Myr"))
...
>>> rel = [abs(1 - phi(q, 16) / phi(q, 32)) for q in (0.3, 0.6, 1.0)]
>>> bool(max(rel) < 1e-6)
True
```

If the difference is larger than your data can tell apart, raise `order` in the
model.
