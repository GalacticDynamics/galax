---
description:
  How galax.df solves the spherical Jeans equation and projects the solution on
  the sky, when it converges, and how accurate it is.
---

# The spherical Jeans equation

For a [`galax.df.SphericalTracer`](../reference/api/df/SphericalTracer.md) in a
spherical potential,
[`galax.df.radial_velocity_dispersion`](../reference/api/df/radial_velocity_dispersion.md)
gives the radial velocity dispersion $\sigma_r$, and
[`projected_velocity_dispersion`](../reference/api/df/projected_velocity_dispersion.md)
and
[`aperture_velocity_dispersion`](../reference/api/df/aperture_velocity_dispersion.md)
give what an observer measures. This page explains the equation they solve, what
the answer does and does not tell you, and where the quadrature is accurate. For
a flattened or rotating population see
[the axisymmetric Jeans equations](axisymmetric-jeans-equations.md).

## The equation

A spherical, steady-state tracer of density $\nu(r)$ with velocity anisotropy
$\beta(r)$, in a potential $\Phi(r)$, obeys the spherical Jeans equation (Binney
& Tremaine 2008):

$$
\frac{d(\nu \sigma_r^2)}{dr} + \frac{2 \beta}{r} \nu \sigma_r^2
    = -\nu \frac{d\Phi}{dr} .
$$

It is a first-order linear equation for $\nu \sigma_r^2$. Multiplying by the
integrating factor $g(r) = \exp \int 2 \beta(r) / r \, dr$ turns the left side
into $d(g \nu \sigma_r^2)/dr$. With $g \nu \sigma_r^2 \to 0$ at infinity, the
solution is

$$
\sigma_r^2(r) = \frac{1}{g(r) \nu(r)}
    \int_r^\infty g(r') \nu(r') \frac{d\Phi}{dr'} \, dr' .
$$

Two things drop out. The normalization of $\nu$ cancels, so a density of any
total mass gives the same $\sigma_r$. And $g$ enters only as the ratio
$g(r') / g(r)$, so an additive constant in $\ln g$ cancels too. Each model in
`galax.df.anisotropy` gives $\ln g$ in closed form through `log_jeans_factor`,
which saves a second, nested integral. For a constant $\beta$,
$g(r) = r^{2\beta}$.

The tracer and the potential are separate. The potential is the total one, from
all the mass, and the tracer can be any population in it: the potential's own
density for a `SphericalTracer` without one, or stars, globular clusters or
satellites. The normalization of the tracer's density does not enter, so if its
mass matters, include it in the potential.

## What an observer measures

For most galaxies we only measure velocities along the line of sight, for all
the tracers at one projected radius $R$. At a radius $r$ along that line, the
radial direction makes an angle with the line of sight, and the velocity
ellipsoid is seen from that angle. The squared dispersion is the average along
the line, weighted by the tracer's density (Binney & Mamon 1982):

$$
\Sigma(R) \, \sigma_{\rm los}^2(R) = 2 \int_R^\infty
    \left( 1 - \beta(r) \frac{R^2}{r^2} \right)
    \frac{\nu(r) \, \sigma_r^2(r) \, r}{\sqrt{r^2 - R^2}} \, dr ,
$$

with $\Sigma(R)$ the tracer's surface density. Averaging $\sigma_{\rm los}^2$
over a disk of radius $R_{\rm ap}$, weighted by $\Sigma$, gives the square of
the dispersion in an aperture.

The anisotropy enters twice, through $\sigma_r$ and through the factor
$1 - \beta R^2 / r^2$. A larger $\beta$ raises the first and lowers the second.

One measured profile $\sigma_{\rm los}(R)$ can't fix both the mass profile and
the anisotropy profile: different pairs of them give the same
$\sigma_{\rm los}(R)$. This is the mass-anisotropy degeneracy (Binney & Mamon
1982).

A large enough aperture removes the anisotropy, for a tracer whose density falls
off faster than $r^{-3}$ in a potential whose rotation curve is flat or falling
far out. The virial theorem ties the total kinetic energy of the tracer to
$\int \nu \, r \, d\Phi/dr \, d^3r$, and in a spherical system each direction
carries a third of it, so the dispersion of the whole population does not depend
on $\beta$.

## What the answer does not tell you

The Jeans equation gives a $\sigma_r$ for any $\nu$, $\Phi$ and $\beta(r)$ for
which its integral converges. It does not say whether a distribution function
exists that has that density and anisotropy and is non-negative everywhere in
phase space.

One necessary condition is at the centre, proven for a wide class of models. In
a potential that is finite at the centre, such as the Hernquist and NFW halos in
these docs, a tracer whose density rises as $r^{-\gamma_0}$ needs
$\beta(0) \leq \gamma_0 / 2$ (An & Evans 2006). A cored tracer, with
$\gamma_0 = 0$, can't have radially biased orbits at its centre. Around a
central point mass, such as a black hole, the bound is different: for
$\beta(0) \leq 1/2$ it is $\gamma_0 \geq \beta(0) + 1/2$.

The condition is not sufficient, and the potential matters too: a cored tracer
can meet it with isotropic orbits, and the $f(E)$ with its density can still go
negative.
[Jeans models and distribution functions](jeans-models-and-distribution-functions.md#when-a-distribution-function-exists)
shows one.

The Jeans equation does not check this for you. For a constant, Osipkov-Merritt
or Cuddeford anisotropy, a
[`CuddefordProblem`](../reference/api/df/CuddefordProblem.md) asks for a
distribution function of the Cuddeford (1991) form. With a central value from
$-1/2$ to below 1, [`galax.df.solve`](../reference/api/df/solve.md) finds it,
and the result says whether it is non-negative. If it is negative, a
distribution function of another form may still exist.

## When the integrals converge

The integral for $\sigma_r$ runs to infinity, so it converges only if
$g \nu \, d\Phi/dr$ falls off fast enough. Far out, $g \propto r^{2\beta}$ with
$\beta$ the outer anisotropy. For a tracer $\nu \propto r^{-\gamma}$:

- In a potential with a flat rotation curve, $d\Phi/dr \propto 1/r$, the
  integrand falls as $r^{2\beta - \gamma - 1}$, and the integral converges only
  for $\beta < \gamma / 2$.
- In a Keplerian potential, outside all the mass, $d\Phi/dr \propto 1/r^2$, and
  it converges only for $\beta < (\gamma + 1) / 2$.

The projected dispersions also divide by the surface density, which is finite
only for $\gamma > 1$. In these two potentials that is the only extra condition
at large radii.

Models that are radial far out, `OsipkovMerritt` and `Cuddeford`, have
$\beta \to 1$. With a flat rotation curve they need $\gamma > 2$. At or beyond
the limit $\sigma_r$ is infinite, and the quadrature gives a finite number that
grows with `order` instead of converging. When the outer anisotropy is reached
only far outside $r$ that growth can be too small to notice, so check the
condition directly.

An aperture contains the centre too. There the tracer's density must be
shallower than $r^{-3}$, or the light in the aperture is infinite, and
$\nu \, d\Phi/dr$ must be shallower than $r^{-4}$, or the dispersion is. Around
a central point mass the second condition needs a density shallower than
$r^{-2}$. Near these limits the default order is not accurate. At or beyond them
the result has no meaning, and it can still look converged as the order rises,
so check the conditions directly.

## How galax computes the integral

`galax` maps $[r, \infty)$ onto $s \in [0, 1)$ with $r' = r (1 - s)^{-4}$ and
integrates over $s$ with a Gauss-Legendre rule of fixed order, 96 by default. A
fixed rule has no data-dependent loop, so the function works under `jax.jit`,
`jax.vmap` and `jax.grad`, and its gradients are those of the quadrature sum.

The map scales with $r$, so the nodes sit at the same multiples of $r$ at every
radius. That has two consequences.

- At radii far inside the tracer's or the potential's scale radius, few nodes
  land near the scale radius, where the integrand changes, and the error grows.
  A sharp change in $\beta$ far outside $r$ has the same problem.
- Near the convergence limit the integrand falls off slowly, and a higher order
  brings the error down only slowly.

A tracer with a sharp edge, such as `HardCutoffNFWDensity`, cuts the integrand
off between two nodes, and there too the error falls only slowly with the order.

The projections have a second integral, over the line of sight. Swapping the
order of the two leaves an outer integral over $\nu \, d\Phi/dr$ and an inner
one that involves only the anisotropy (Mamon & Łokas 2005 give the inner one in
closed form for some models). `galax` does the inner one with a rule of the same
order, so it works for any model, and the density and the potential are
evaluated only at the outer nodes. The substitution $r' = R \cosh w$ removes the
inverse square root at $r = R$. The integral over an aperture is done in closed
form.

In the tested cases with a smooth $\beta$, each a Hernquist or Plummer model in
its own potential, the default order holds $\sigma_r$ to a relative error below
$10^{-10}$ from $10^{-3}$ to $10^3$ scale radii. Further in it can take a higher
order: a Plummer model at $10^{-5}$ scale radii misses it at the default and
meets it with order 256. A sharp change in $\beta$ far outside $r$ can need a
higher order inside that range too: a `BaesVanHese` with $\delta = 5$ at
$10^{-3}$ scale radii meets it with order 256. The projected dispersions of an
isotropic Plummer model meet the same bound over the same range. An aperture
much larger than that also needs a higher order: at $10^4$ scale radii the error
is below $10^{-6}$ at the default and below $10^{-10}$ with order 256.

## Float32

The last node of the default rule for $\sigma_r$ is at
$r' \approx 2 \times 10^{15} r$, and about half that for the projections, so the
density and the potential's gradient must stay finite that far out, and their
derivatives too for gradients. In float32 some do not. The reference therefore
recommends the default order in float32, because a higher order moves the last
node further out, and float64 for gradients. It names some densities that fail,
and the [precision page](precision.md) explains how `galax` picks the dtype of a
result.

## References

- An, J., & Evans, N. W. 2006, ApJ, 642, 752
- Binney, J., & Mamon, G. A. 1982, MNRAS, 200, 361
- Binney, J., & Tremaine, S. 2008, Galactic Dynamics, 2nd ed. (Princeton
  University Press)
- Cuddeford, P. 1991, MNRAS, 253, 414
- Mamon, G. A., & Łokas, E. L. 2005, MNRAS, 363, 705
