---
description:
  What a Jeans model and a distribution function each give, when to use which,
  when a distribution function exists, and why galax.df integrates on fixed
  grids.
---

# Jeans models and distribution functions

`galax.df` has two ways to model a tracer population in equilibrium in a
potential that is spherical or, for the Jeans equations, axisymmetric. One
solves the Jeans equations for the velocity dispersions. The other finds a
distribution function, the density $f$ of the tracer in positions and
velocities. For a spherical population both start from the same three things: a
potential $\Phi(r)$, and a tracer density $\nu(r)$ and velocity anisotropy
$\beta(r)$, which a [`SphericalTracer`](../reference/api/df/SphericalTracer.md)
holds. This page compares the two for that case, and
[the axisymmetric Jeans equations](axisymmetric-jeans-equations.md) have a page
of their own.

Given the potential and the tracer, the velocity dispersions solve the Jeans
equation. For a distribution function you put the two in a
[`CuddefordProblem`](../reference/api/df/CuddefordProblem.md), and
[`galax.df.solve`](../reference/api/df/solve.md) solves it with
[`Eddington`](../reference/api/df/Eddington.md). The radial and tangential
dispersions also take the result in place of the tracer.

## What each one gives

The Jeans equation is an average of the collisionless Boltzmann equation over
velocity. It gives the second moments of the velocities at each radius, and it
says nothing about the shape of the velocity distribution.

A distribution function gives the whole velocity distribution at every point.
Its integrals over velocity are the density and the dispersions, so it contains
what the Jeans equation gives. In the same potential,
[`galax.df.radial_velocity_dispersion`](../reference/api/df/radial_velocity_dispersion.md)
returns the same $\sigma_r$ for a tracer and for a distribution function of it,
up to the error of the table that holds the distribution function.

By Jeans' theorem the distribution function of a steady state depends on
position and velocity only through integrals of motion (Binney & Tremaine 2008).
In a spherical potential those are the energy $E$ and the angular momentum $L$,
if the tracer has no preferred direction.

## When to use which

| You want                                             | Use                       |
| ---------------------------------------------------- | ------------------------- |
| $\sigma_r$, $\sigma_{\rm los}$ or an aperture value  | the Jeans equation        |
| `BaesVanHese`, or an anisotropy model of your own    | the Jeans equation        |
| A central anisotropy below $-1/2$                    | the Jeans equation        |
| A potential with infinite depth, such as logarithmic | the Jeans equation        |
| Float32                                              | the Jeans equation        |
| A flattened or rotating population                   | the Jeans equations       |
| The value of $f$ for a star's position and velocity  | the distribution function |
| To show that a model can exist                       | the distribution function |

The Jeans equation is cheaper and takes any $\beta(r)$. Its weakness is that it
gives an answer for models that can't exist.

## How the inversion works

If $f$ depends only on $E$, the orbits are isotropic and the density determines
$f$. Write $\Psi(r) = \Phi(\infty) - \Phi(r)$ for the depth of the potential.
The density is an integral of $f(E)$ over velocity, which is an Abel integral in
$\Psi$, and Eddington (1916) inverted it: $f$ is an integral of
$d^2\nu/d\Psi^2$.

Osipkov (1979) and Merritt (1985) found that the same inversion works when $f$
depends on $Q = -E - L^2 / (2 r_a^2)$. Orbits are then isotropic well inside
$r_a$ and radial well outside it. Cuddeford (1991) added a factor
$L^{-2\beta_0}$, which sets the anisotropy at the centre:

$$
f(E, L) = L^{-2\beta_0} f_Q(Q) , \qquad
\beta(r) = \frac{\beta_0 + r^2 / r_a^2}{1 + r^2 / r_a^2} .
$$

The constant anisotropies are the limit of infinite $r_a$, so `galax` uses this
one formula for every case. `BaesVanHese` can have an outer anisotropy that
these models can't, so a `CuddefordProblem` rejects it.

The form $L^{-2\beta_0} f_Q(Q)$ is a choice, and it is part of the problem. A
density and $\beta(r)$ don't determine $f(E, L)$: in a given potential they fix
the second moments of the velocity at each radius, and many distribution
functions share those. With this form, and $f = 0$ at $Q \leq 0$, there is at
most one.

## When a distribution function exists

The inversion always returns a function, but $f$ is a density of stars and can't
be negative. If $f_Q$ is negative anywhere, no distribution function of that
form has the density you asked for.
[`SphericalDF.is_physical`](../reference/api/df/SphericalDF.md) says whether
$f_Q$ is non-negative at every node of the table. The table starts at `r_min`,
and $f_Q$ often goes negative only near the centre, so use a small `r_min` for
this test.

The figure shows $f_Q$ for two isotropic tracers with a scale radius of 2 kpc in
a Hernquist halo with a scale radius of 10 kpc. The Hernquist tracer has a cusp
and its $f_Q$ is positive everywhere. The Plummer tracer has a core, and its
$f_Q$ goes negative for the most bound stars, so no $f(E)$ gives that tracer in
that halo. The Jeans equation still gives a $\sigma_r$ for it.

```python exec="on" html="on" session="explanation-jeans-and-df"
import jax

# The inversion needs 64-bit floats.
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
    r_s = u.Q(2, "kpc")
    method = gdf.Eddington(r_min=u.Q(0.1, "kpc"), r_max=u.Q(1e3, "kpc"))
    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    for label, density in [
        ("Hernquist tracer", gp.HernquistDensity(1e9, r_s, units="galactic")),
        ("Plummer tracer", gp.PlummerDensity(1e9, r_s, units="galactic")),
    ]:
        stars = gdf.SphericalTracer(density)
        problem = gdf.CuddefordProblem(pot, stars, u.Q(0.0, "Gyr"))
        df = gdf.solve(problem, method)
        ax.plot(df.psi / df.psi[0], df.f / np.interp(5, df.r, df.f), label=label)
    ax.axhline(0, color="0.7", lw=0.8)
    ax.set_xlim(0.3, 1)
    ax.set_ylim(-20, 60)
    ax.set_xlabel(r"$Q \, / \, \Psi(0.1~\mathrm{kpc})$")
    ax.set_ylabel(r"$f_Q \, / \, f_Q(\Psi(5~\mathrm{kpc}))$")
    ax.legend(frameon=False)
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
    plt.close(fig)
```

Radial orbits are another reason. They all pass close to the centre, so they
pile up into a cusp there, and a tracer whose own cusp is shallower can't have
them.
[The spherical Jeans equation](spherical-jeans-equation.md#what-the-answer-does-not-tell-you)
gives the condition. In an Osipkov-Merritt model the centre is isotropic, and a
small $r_a$ can make $f_Q$ negative at intermediate radii instead. A positive
$f_Q$ says nothing about whether the model is stable.

$f$ also depends on the potential, so a distribution function made for one
potential is wrong in another. A `SphericalDF` does not store its potential, and
the functions that use it can't detect a mismatch while they run under
`jax.jit`. [`check_potential`](../reference/api/df/check_potential.md) compares
the two outside `jax.jit`.

## Why the integrals use fixed grids

Adaptive quadrature decides at run time how many points it needs. That is a loop
whose length depends on the data, which is slow on a GPU, runs a whole
`jax.vmap` batch at the pace of its worst element, and makes reverse-mode
gradients harder. `galax.df` uses Gauss-Legendre rules of fixed order instead,
so the cost is the same for every input and the gradients are those of the sum.

A fixed rule needs a smooth integrand on a finite range, and the integrals here
have neither.

The range is infinite, because the inversion runs from $r$ outwards. As for the
Jeans integral, `galax` maps it onto $0 \leq s < 1$, here with
$r' = r (1 - s)^{-3}$. The nodes sit at fixed multiples of $r$, so one rule
covers a density over many decades.

The integrand is singular. The Abel integral has a factor
$(Q - \Psi)^{\beta_0 - 1/2}$, which is infinite at one end for $\beta_0 < 1/2$.
`galax` puts the singular power into the weights of the rule, which leaves a
smooth function to integrate. The same rule then works for every $\beta_0$ from
$-1/2$ to below 1, and $f$ is differentiable with respect to $\beta_0$.

The second derivatives of the density come from automatic differentiation, so
there is no step size to choose.

[`Eddington`](../reference/api/df/Eddington.md) does this once for each node of
a table that is evenly spaced in $\ln r$, and later calls interpolate the table.
Its reference gives the accuracy that the tests hold. Three choices are yours:

- `r_min` and `r_max` set the range of the table. Beyond it $f_Q$ continues as a
  power law in $Q$. Far outside a galaxy that is close to the truth for a tracer
  that is a power law there. It is wrong at the centre, so the results inside
  `r_min` are not usable. The stars at a radius come from orbits that reach much
  further out, so `r_max` has to be large even if you only need small radii: at
  least 100 times the scale radii of the potential, the tracer and the
  anisotropy. If a dispersion from the distribution function differs from the
  Jeans one, raise `r_max` first.
- `n_grid` sets the error between nodes.
- `order` sets the error at the nodes. The default is enough from $10^{-3}$ to
  $10^3$ scale radii in the tested models. Raise it for a smaller `r_min`, where
  the default can be far off, make $f_Q$ negative or give NaN. If `is_physical`
  is false, check that a higher `order` agrees.

The inversion needs float64. The density and its derivatives at the last nodes
leave the range of float32, and `galax.df.solve` raises an error if
`jax_enable_x64` is off. Turn it on with
`jax.config.update("jax_enable_x64", True)` before you make any arrays.

## References

- Binney, J., & Tremaine, S. 2008, Galactic Dynamics, 2nd ed. (Princeton
  University Press)
- Cuddeford, P. 1991, MNRAS, 253, 414
- Eddington, A. S. 1916, MNRAS, 76, 572
- Merritt, D. 1985, AJ, 90, 1027
- Osipkov, L. P. 1979, Pis'ma v Astronomicheskii Zhurnal, 5, 77
