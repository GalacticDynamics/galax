---
description:
  What the far-field and tidal expansions of galax.potential.ops are, where each
  converges, and their limits.
---

# Tidal and far-field expansions

`galax.potential.ops` has two operators that replace a mass by a series:
[`FarField`][galax.potential.ops.FarField] and `TidalExpansion`. Each series is
cheaper to evaluate than the mass it replaces, and each is accurate only in part
of space. This page describes what the two series are, where they converge, and
what they leave out. For the steps, see
[How to add a far field](../how-to/add-a-far-field.md) and
[How to add a tidal field](../how-to/add-a-tidal-field.md).

## Two series for a potential

Where there is no mass, the potential obeys Laplace's equation,
$\nabla^2 \Phi = 0$. About a centre $c$, with $r = |x - c|$, its solutions are
the solid harmonics: the regular ones, $r^l Y_l^m$, which grow with $r$, and the
irregular ones, $r^{-(l+1)} Y_l^m$, which fall with $r$.

- The mass inside a sphere about $c$ gives, outside the sphere, a sum of
  irregular harmonics. That is the far field, and `FarField` computes it.
- The mass outside a sphere about $c$ gives, inside the sphere, a sum of regular
  harmonics. That is the tidal field of the outside mass, and
  `TidalExpansion.to_multipole` stores it.
- In a shell with mass on both sides, the field is the sum of the two. The class
  `galax.potential.MultipolePotential` holds both sets of coefficients in one
  potential.

Both series have zero density wherever they converge, so neither carries any
mass there. Each is added to the potential of the mass that was not expanded,
for example `host + far`. The potential is linear in the mass, so the sum is the
field of both.

## The far field

The far field of a mass inside the radius $a$ about $c$ is

$$
\Phi(x) = -G \sum_{l=0}^{\infty} \sum_{m=-l}^{l} \frac{4\pi}{2l+1}
    \frac{A_{lm}^* Y_l^m(\widehat{x - c})}{|x - c|^{l+1}},
\qquad
A_{lm} = \int \rho(x')\, |x' - c|^l\, Y_l^m(\widehat{x' - c})\, d^3x'.
$$

The moments $A_{lm}$ are numbers, computed once. Evaluating the expansion then
costs the same for any source, which is why it is cheaper than a source whose
potential is an integral, such as a flattened or triaxial model.

### Where it converges

The series converges outside the sphere that holds all the mass, $r > a$. For
positive masses, the degrees above $l_\max$ add up to at most

$$
\frac{(a / r)^{l_\max + 1}}{1 - a / r}
$$

of the monopole, because each degree of $1/|x - x'|$ is bounded by
$(r'/r)^l / r$. So the error falls by a factor $a / r$ for each degree you add,
and it falls fastest far from the mass. galax's tests check this bound. For 40
particles within 4.8 kpc of their centre, `l_max=6` matches the direct sum to a
relative $10^{-6}$ at five random points, all beyond 45 kpc, where the bound
gives $1.8 \times 10^{-7}$.

Inside $a$ the series does not converge, and it diverges at the centre. Adding
degrees there makes the result worse.

### From a density

`FarField(source, l_max=..., r_max=...)` computes the moments from the source's
density inside `r_max`, by quadrature: Gauss-Legendre in $\ln r$ and a grid in
angle. This has three limits.

1. The mass beyond `r_max` is left out. For a source with a finite extent, put
   `r_max` outside it. For an unbounded profile, such as NFW or Hernquist, the
   result is the field of the profile truncated at `r_max`, and it differs from
   the full profile's potential by the field of the mass left out. A Plummer
   sphere of scale radius $b$ has a fraction $1.5\,(b/r)^2$ of its mass beyond
   $r \gg b$, so `r_max=1000 b` leaves out $1.5 \times 10^{-6}$ of it.
2. The quadrature must resolve the density. The radial nodes start at $10^{-6}$
   `r_max`. For an NFW cusp with `r_max` up to 100 scale radii, the mass left
   out inside that is below $2 \times 10^{-9}$ of the mass inside `r_max`. The
   angular grid must resolve the source's thinnest layer: a layer of
   half-thickness $b$ needs `n_theta` several times `r_max / b`. A sharp edge
   needs more radial nodes.
3. A point mass has no density away from its centre, so the quadrature finds no
   mass. Use
   [`FarField.from_particles`][galax.potential.ops.FarField.from_particles] for
   point masses, which sums the moments directly.

The moments are taken from the density at one time, `t`. A source that changes
with time needs a new `FarField` at each time it changes.

### From particles

`FarField.from_particles` sums $A_{lm} = \sum_i m_i |x_i - c|^l Y_l^m$ over the
particles. The sum is exact, so the only error is the truncation at `l_max`.
That makes it a good check of an expansion from a density, and a way to replace
the direct sum over an N-body snapshot, which costs $N$ evaluations per point,
by $(l_\max + 1)^2$ terms.

## The tidal expansion

`TidalExpansion` is the Taylor polynomial of a potential about a point $c$, to
degree `l_max`. It converges inside the distance from $c$ to the potential's
nearest singularity, which is the host's centre for a cusp or a point mass. Its
terms of degree 2 are the tidal tensor. The polynomial includes the effect of
the host's own mass near $c$: at degree 2 its Hessian has the trace
$4\pi G \rho(c)$, by Poisson's equation.

`TidalExpansion.to_multipole` stores the same field as regular solid harmonics,
which keep only the harmonic part of each degree. It leaves out the host's
density near $c$, so it matches the Taylor polynomial only where that density is
zero. [How to add a tidal field](../how-to/add-a-tidal-field.md) shows the size
of that difference for an NFW halo and how to put the degree-2 trace back.

The degrees 0 and 1 are a constant and a uniform pull. Which of them to keep
depends on whether you integrate in a frame that falls with $c$, so
`TidalExpansion` takes `l_min` without a default.

## How these differ from a multipole solve

`galax.potential.MultipoleProfilePotential` solves Poisson's equation for a
density, degree by degree, on a grid of radii. At each radius it uses the mass
inside and the mass outside, so it is the potential of the whole density, inside
the mass too. The operators on this page each keep one side: `FarField` the mass
inside a sphere, and the tidal series the mass outside it. They are cheaper, and
they are correct only where that side is the whole story.
