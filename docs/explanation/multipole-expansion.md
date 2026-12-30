---
description:
  How galax expands the potential of a density in spherical harmonics, what
  limits its accuracy, and where it differs from Agama's Multipole.
---

# The multipole expansion

`galax.potential.MultipoleProfilePotential` gives the potential of an arbitrary
density. It expands the density in spherical harmonics, solves Poisson's
equation for each term on a grid of radii, and interpolates the result. This
page explains why it is built that way, what limits its accuracy inside and
outside the grid, what it costs, and where it differs from the `Multipole`
potential of Agama, which it follows closely. The examples switch on 64-bit
floats, which [Precision](precision.md) explains.

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import galax.potential as gp
```

## Why spherical harmonics

Poisson's equation, $\nabla^2 \Phi = 4\pi G \rho$, separates in spherical
coordinates. Write the density and the potential as sums over the real spherical
harmonics $Y_{lm}$,

$$
\rho(\mathbf{x}) = \sum_{l=0}^{l_\max} \sum_{m=-l}^{l} \rho_{lm}(r)\, Y_{lm}(\hat{\mathbf{x}}),
\qquad
\Phi(\mathbf{x}) = \sum_{l=0}^{l_\max} \sum_{m=-l}^{l} \Phi_{lm}(r)\, Y_{lm}(\hat{\mathbf{x}}).
$$

Then each $(l, m)$ term is a problem in one variable, the radius, and its
solution is

$$
\Phi_{lm}(r) = -\frac{4\pi G}{2l+1} \left[
    r^{-(l+1)} \int_0^r \rho_{lm}(r')\, r'^{\,l+2}\, dr'
    + r^{l} \int_r^\infty \rho_{lm}(r')\, r'^{\,1-l}\, dr'
\right].
$$

The first integral comes from the mass inside $r$ and the second from the mass
outside it, each weighted for degree $l$. So at every radius the expansion uses
the whole density, and it is the potential of real mass, inside the mass as well
as outside it. This is what separates it from
`galax.potential.MultipolePotential`, whose coefficients are constants
multiplying $r^l$ or $r^{-(l+1)}$. Those solid harmonics have zero density
wherever they converge, so they describe a field where there is no mass;
[Tidal and far-field expansions](tidal-and-far-field-expansions.md) covers them.

## From a density to the radial profiles

`MultipoleProfilePotential.from_density` builds the expansion in three steps:
project the density onto the harmonics, solve the radial integrals for each
mode, and store the profiles at the knots of a radial grid.

### Projection

At each radius the coefficient is the integral
$\rho_{lm}(r) = \int \rho(r, \hat{\mathbf{x}})\, Y_{lm}(\hat{\mathbf{x}})\, d\Omega$.
It is computed on a grid on the sphere: Gauss-Legendre nodes in $\cos\theta$ and
uniform points in $\phi$. By default there are $2 l_\max + 2$ nodes in
$\cos\theta$ and $4 l_\max + 2$ in $\phi$, about twice the minimum that is exact
for a density with no power above $l_\max$. The extra nodes are there because
real densities are not band-limited. A flattened halo has power at every $l$,
and under the minimal rule that power folds back into the modes that are kept.
For a $q = 0.4$ flattened NFW at $l_\max = 8$ the docstring of
`galax.potential.harmonic.default_angular_resolution` measures this aliasing as
$9.5 \times 10^{-4}$ of the potential with the minimal rule and
$1.3 \times 10^{-6}$ with the default. `n_theta` and `n_phi` change it.

### The radial grid

The profiles are stored at `n_r` knots spaced evenly in $\ln r$ from `r_min` to
`r_max`. Log spacing gives every decade of radius the same number of knots,
which suits densities that change by orders of magnitude from the centre
outward.

### The two integrals

The integrals run from 0 to infinity, and the grid does not. The solve covers
the gap with a power law in $\rho_{lm}$, fitted to three knots at each end of
the grid, and checks that the integral it adds converges. That model cannot
follow a profile that curves near the end of the grid, and its error does not
shrink as `n_r` grows. So the build pads the grid before it solves. It adds
knots beyond each end, out to twice the span of `[r_min, r_max]` on each side in
$\ln r$ (at most 128 knots a side), solves on the padded grid, and keeps only
the knots that were asked for. The power-law tail is then far from the radii
that are returned, and its error barely reaches them.

Between knots the density is sampled again at five Gauss-Legendre nodes per
interval in $\ln r$. The integrals are then quadrature of the density itself
rather than of an interpolant of it, and they reach round-off for a smooth
profile at low $l$. This needs the density at radii between knots, which is why
it happens in the builder, the one place that can call the density anywhere.

### The derivatives from the same integrals

Write $I_\mathrm{in}(r)$ and $I_\mathrm{out}(r)$ for the two integrals. When
$\Phi_{lm}$ is differentiated in $\ln r$, the terms that come from
differentiating the integrals themselves are equal and opposite, both
proportional to $\rho_{lm} r^2$, so they cancel. In the second derivative they
add instead, and give Poisson's equation:

$$
\begin{aligned}
\frac{d\Phi_{lm}}{d\ln r} &= -\frac{4\pi G}{2l+1}
  \left[ -(l+1)\, r^{-(l+1)} I_\mathrm{in} + l\, r^{l} I_\mathrm{out} \right], \\
\frac{d^2\Phi_{lm}}{d\ln r^2} &= -\frac{4\pi G}{2l+1}
  \left[ (l+1)^2\, r^{-(l+1)} I_\mathrm{in} + l^2\, r^{l} I_\mathrm{out} \right]
  + 4\pi G\, \rho_{lm}\, r^2 .
\end{aligned}
$$

So the solve returns the value and two log-derivatives of every profile at every
knot, exactly, from the integrals it has already formed.

## Interpolating in radius

With three numbers per knot, each profile is interpolated by the quintic Hermite
polynomial in $\ln r$: on each interval, the polynomial of degree five that
matches the value, the first and the second log-derivative at both ends. The
result is smooth to the second derivative and needs no spline fit, because the
derivatives are already known. On a Hernquist monopole over $[0.05, 20]$ with
128 knots, the docstring of the quintic evaluator measures $3 \times 10^{-13}$
against $5.3 \times 10^{-8}$ for the cubic basis that uses the first derivatives
alone.

At a position, the potential is the sum $\sum_{lm} \Phi_{lm}(r) Y_{lm}$. The
harmonics are computed from the Cartesian unit vector rather than from
$(\theta, \phi)$, so the potential and its gradient are differentiable on the
$z$ axis, where $\phi$ is undefined. The gradient is the chain rule through
$\ln r$ and the unit vector, not a separate formula.

Because the stored profiles are plain arrays, they are ordinary parameters of
the potential. That is what lets `from_density` build an expansion of a density
that changes with time: given a 1-D array `t`, it builds one expansion at each
time and interpolates the coefficients between them.
[How to expand a density in multipoles](../how-to/expand-a-density-in-multipoles.md#expand-a-source-that-changes-in-time)
shows how.

## Outside the grid

The spline is defined only between the first and the last knot. Continuing its
edge polynomial grows without bound and, for a bound system, changes sign
somewhere outside the grid, which gives a repulsive force. Instead each mode
continues as a power law,

$$
\Phi_{lm}(r) = P_1\, x^{v} + B\, \frac{x^{s} - x^{v}}{s - v}, \qquad x = r / r_1 ,
$$

where $r_1$ is the end knot and $P_1 = \Phi_{lm}(r_1)$. The exponent $v$ is $l$
inward and $-(l+1)$ outward: the two solid harmonics, which are what is left
when there is no mass beyond the end of the grid. The second term carries the
mass that is there, with $s$ set by the slope of the density,
$\rho \sim r^{s-2}$. The slope $s$ is chosen so that the power law passes
through the profile at the next knot in (within the limits below), and $B$ is
chosen so that its slope at $r_1$ equals the spline's. The join is therefore
continuous in value and in force. When $s = v$, as for the outer monopole of an
$r^{-3}$ halo such as NFW, the quotient becomes $x^v \ln x$, and the code
evaluates both cases with one expression.

The slope is kept inside physical limits. Inward $s$ lies in $[-1, 8]$, so the
density rises no faster than $r^{-3}$. Outward $s$ lies in $[-8, 0]$, so the
tail stays bounded. Below the upper end the density falls faster than $r^{-2}$
and the potential goes to zero at large radius. Where the boundary data do not
fix a slope, the inward fallback is a constant-density core and the outward one
an $r^{-4}$ fall-off. Inward, the slope of each $l > 0$ mode is also kept at or
above the monopole's.

The figure shows what this gives for a Hernquist sphere of scale radius 2 kpc,
expanded on $[0.1, 100]$ kpc with 128 knots. Inside the grid, the grey band, the
error is below $10^{-12}$. Outside, it is the error of one power law per mode:
below $4 \times 10^{-4}$ out to 100 times `r_max`, and between $10^{-3}$ and
$2.5 \times 10^{-3}$ at a tenth to a hundredth of `r_min`.

```python exec="on" html="on" session="multipole"
import jax

# The doctests run with 64-bit floats; so do the figures.
with jax.enable_x64(True):
    import io
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    import numpy as np

    import quaxed.numpy as jnp
    import unxt as u
    import galax.potential as gp

    hern = gp.HernquistPotential(
        m_tot=u.Q(1e11, "Msun"), r_s=u.Q(2.0, "kpc"), units="galactic"
    )
    expansion = gp.MultipoleProfilePotential.from_potential(
        hern, r_min=u.Q(0.1, "kpc"), r_max=u.Q(100.0, "kpc"), n_r=128, l_max=0
    )
    r = np.geomspace(1e-3, 1e4, 300)
    x = jnp.stack([r, np.zeros_like(r), np.zeros_like(r)], axis=-1)
    err = np.abs(expansion._potential(x, 0.0) / hern._potential(x, 0.0) - 1)

    fig, ax = plt.subplots(figsize=(5.5, 3.4), layout="constrained")
    ax.axvspan(0.1, 100.0, color="0.9", label="grid")
    ax.loglog(r, np.maximum(err, 1e-17), color="C0")
    ax.set(
        xlabel="r [kpc]",
        ylabel="relative error in the potential",
        ylim=(1e-17, 1),
        title="Hernquist sphere, n_r = 128, l_max = 0",
    )
    ax.legend(loc="upper center")
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight")
    print(buffer.getvalue())
```

At the centre the inward power law is evaluated on a clamped $\ln r$, so the
potential is finite, here 0.3% from the true value, and the gradient is exactly
zero, the value that symmetry gives at the centre:

```pycon
>>> hern = gp.HernquistPotential(
...     m_tot=u.Q(1e11, "Msun"), r_s=u.Q(2.0, "kpc"), units="galactic"
... )
>>> expansion = gp.MultipoleProfilePotential.from_potential(
...     hern, r_min=u.Q(0.1, "kpc"), r_max=u.Q(100.0, "kpc"), n_r=128, l_max=0
... )
>>> origin = jnp.zeros(3)
>>> expansion.potential(origin, 0.0).round(4), hern.potential(origin, 0.0).round(4)
(Array(-0.2255, dtype=float64), Array(-0.2249, dtype=float64))
>>> expansion.gradient(origin, 0.0)
Array([0., 0., 0.], dtype=float64)
```

The density is not continued the way the potential is. Outside the grid the
splined part of each density profile is held at its value at the nearest end,
and only the inner power law fitted to the monopole carries on, clipped so that
it cannot overflow. The density there is not the density of the source, and
beyond `r_max` it can turn negative and be many orders of magnitude off. So
`r_min` and `r_max` should bracket every radius where you need the density, as
[the how-to](../how-to/expand-a-density-in-multipoles.md#choose-the-radial-grid)
says.

## Symmetry

A symmetry of the density makes some modes vanish, and the build skips them. The
modes kept for each `SpatialSymmetry`, as
[`lm_keys`][galax.potential.harmonic.lm_keys] lists them, are:

| Symmetry                | Modes kept                     |
| ----------------------- | ------------------------------ |
| `NONE`                  | every $(l, m)$                 |
| `ZREFLECTION`           | $l + m$ even                   |
| `PLANE_REFLECTION`      | $l$ even, $m$ even and $\ge 0$ |
| `ZROTATION`             | $m = 0$                        |
| `ZROTATION_ZREFLECTION` | $m = 0$, $l$ even              |
| `SPHERICAL`             | $l = m = 0$                    |

At $l_\max = 8$ that is the difference between 81 modes and a handful:

```pycon
>>> for s in gp.SpatialSymmetry:
...     print(s.value, len(gp.harmonic.lm_keys(8, s)))
...
none 81
spherical 1
zrotation 9
zrotation_zreflection 5
plane_reflection 15
zreflection 45
```

Fewer modes make the build and every evaluation cheaper, and lose nothing when
the density has the symmetry. The build never infers a symmetry from parameter
values, because that works only for concrete numbers and would silently fall
back to `NONE` under `jax.jit`, so the same call would build a different
expansion when traced.

## What limits the accuracy

### The truncation at $l_\max$

The Agama paper (§2.1) notes that for systems not too far from spherical
$l_\max$ can be as small as 4 to 8, while strongly flattened systems need many
more terms. A flattened density has power at every $l$, and the error falls as
$l_\max$ rises. Take a Hernquist density of scale radius 2 kpc, flattened to an
axis ratio of 0.5 along $z$ with [`ZStretch`][galax.potential.ops.ZStretch],
expanded on $[0.1, 100]$ kpc with 128 knots, and compare it with an ellipsoidal
quadrature of the same density. Along the plane, the $z$ axis and the line $30°$
above the plane, between 1 and 8 kpc, the largest relative error in the
potential is:

| $l_\max$ | modes | error              |
| -------- | ----- | ------------------ |
| 0        | 1     | 0.3                |
| 2        | 2     | $1.6\times10^{-2}$ |
| 4        | 3     | $2.6\times10^{-3}$ |
| 8        | 5     | $1.7\times10^{-4}$ |
| 16       | 9     | $1.1\times10^{-6}$ |

The figure in
[How to expand a density in multipoles](../how-to/expand-a-density-in-multipoles.md#choose-l_max)
follows only the $30°$ line, where the error is smaller than in the plane or on
the axis.

For a strongly flattened component such as a disk, the Agama paper (§2.3)
prefers an expansion in azimuthal harmonics on a grid in $(R, z)$. In `galax`
that is
[`CylindricalBasisPotential`][galax.potential.CylindricalBasisPotential].

### The angular grid

With the default rule the aliasing described under Projection falls quickly as
$l_\max$ rises: for the flattened NFW of that docstring it is $2 \times 10^{-2}$
at $l_\max = 2$, $8.2 \times 10^{-4}$ at 4 and $1.3 \times 10^{-6}$ at 8. A
density with fine angular structure may need larger `n_theta` and `n_phi`, which
cost build time and nothing at evaluation.

### The number of knots

For a Hernquist sphere over five decades in radius, the docstring of
`from_density` gives a relative error of $7 \times 10^{-10}$ at `n_r = 64`,
$2.1 \times 10^{-13}$ at 256, and round-off from 512, the default. The error
grows with $l$ at fixed `n_r`, since the integrands carry $r^{l+2}$. The
docstring of `_GL_NODES` in `multipole_profile/build.py` gives, for a
$\rho \propto r^{-1.5}$ profile at `n_r = 128`, an error of
$5.6 \times 10^{-16}$ at $l = 4$ and $8.8 \times 10^{-15}$ at $l = 8$.

### Float32

`galax` runs in float32 unless 64-bit floats are switched on. The solve forms
powers of the radius across the padded grid, and float32 cannot hold the full
padding for a grid wider than about 7.6 decades. The build then caps the
padding, warns, and keeps more of the boundary tail model. A steep inner cusp
can also overflow float32 in the padded region; the build zeroes those samples
and models the band below them as a power law, which is exact for a cusp but
would treat a core far below `r_min` as a cusp. The Notes of the `from_density`
docstring describe the second case and its size. Building in float64 avoids
them.

## What it costs

The build is paid once. The density is evaluated on the angular grid at every
knot of the padded grid and at five nodes in every interval between them. The
padding is capped at 128 knots a side, so the padded grid has $n_r + 256$ knots
for large `n_r` instead of $5 n_r$, and the build time is close to flat in
`n_r`. The number of modes, $(l_\max + 1)^2$ with no symmetry, sets the size of
the projection and of the radial solve.

Evaluation depends mostly on the number of positions. Each one needs the
harmonics up to $l_\max$, one search for its interval of the radial grid, and
one quintic polynomial per mode. The docstring of `from_density` measures 675 µs
at `n_r = 64` against 871 µs at `n_r = 4096` for $10^4$ positions, so resolution
is nearly free when evaluating. An expansion built on a time grid costs about
2.3 times as much to evaluate at $10^5$ positions, and much less extra at the
small batches of an orbit integration.

## Where it differs from Agama

Agama's `Multipole` potential (Vasiliev 2019, §2.1 and §2.3) uses the same
approach: the same expansion and Green's-function integrals (its equation 5),
radial profiles on a grid equally spaced in $\log r$, and quintic interpolation
from derivatives computed at the grid points. `galax` follows it closely. The
asymptotic power law above follows Agama's `PowerLawMultipole` and
`computeExtrapolationCoefs`, and `SpatialSymmetry` takes its vocabulary from
Agama's `SymmetryType`. If you use these potentials, please cite Agama alongside
`galax`; [Citation and attribution](../about/citation.md) gives the reference,
what was ported, and the license.

The two codes are not bit-compatible, by design:

- Both codes sample the density at Gauss-Legendre nodes inside each radial
  interval, Agama ten per interval in $r$ and `galax` five in $\ln r$. Agama
  integrates the density itself in to the origin and out to infinity
  (`computePotentialCoefsFromSource` in `src/potential_multipole.cpp`). `galax`
  integrates over a padded grid and models the density beyond it as a power law,
  so that model sits outside the radii that are returned.
- At the join to the power law, `galax` fixes the amplitude $B$ from the
  spline's slope at the end knot, so value and slope match to round-off whatever
  slope $s$ the fit returns. Agama's `computeExtrapolationCoefs`
  (`src/potential_multipole.cpp`) also fixes both amplitudes from the end value
  and slope, but in a form that cancels when $s$ is close to $v$; `galax` writes
  the second term as a divided difference, which stays accurate there. Where the
  boundary data do not fix a slope, Agama drops the second term and keeps the
  bare solid harmonic, which matches the value but not the slope, so the force
  has a step at the end of the grid. `galax` uses the fallback slope instead.
- Where the fitted slope falls outside the limits above, `galax` pins it to the
  nearer limit. In `computeExtrapolationCoefs`, Agama's only fixed limit
  replaces an outward slope of 0 or more with the $r^{-4}$ fallback.
- For the inner monopole Agama first tries a fit with an extra $Q x^2$ term for
  a constant-density core. `MultipoleProfilePotential` uses only the
  three-parameter form.
- Agama limits the slope of each $l > 0$ mode by the monopole's on both sides.
  `galax` keeps the inward limit and drops the outward one.
- The inner and outer power laws share one evaluation path in `galax`, which
  picks the coefficients of the side a radius falls on and evaluates one power
  law.
- For the angular part with $l_\max > 2$, Agama converts the expansion for each
  $m$ into a 2-D spline in $(r, \theta)$, which its paper says is more efficient
  than evaluating Legendre polynomials when $l_\max > 2$. `galax` evaluates the
  harmonics at each position from its unit vector and sums the modes.
- The Agama paper describes grids of a few tens of points per dimension. `galax`
  defaults to `n_r = 512` and `l_max = 8`, and the number of knots costs little
  at evaluation, as the section on cost shows.
- In `galax` the build and the evaluation are JAX functions. `r_min`, `r_max`
  and the parameters of the density can be traced, so an expansion can be built
  inside `jax.jit` and differentiated with respect to them. A time grid builds
  one expansion per time in a single call.

The `galax` test suite compares the two codes, when Agama is installed and the
tests run with `--run-agama`, for a Hernquist density that is spherical, oblate
or triaxial, expanded over $[0.01, 300]$ kpc with 128 radial knots. The
potential and its gradient agree to $10^{-8}$ relative for the spherical case
and to $10^{-6}$ for the flattened ones at $l_\max = 8$, at points between 0.1
and 50 kpc. Against the closed form of a Hernquist sphere over $[0.05, 20]$ kpc,
the `galax` tests require agreement to better than $10^{-13}$.

## See also

- [How to expand a density in multipoles](../how-to/expand-a-density-in-multipoles.md)
  gives the steps and the options.

## References

Vasiliev, E. 2019, _AGAMA: action-based galaxy modelling architecture_, MNRAS,
482, 1525. [arXiv:1802.08239](https://arxiv.org/abs/1802.08239)
