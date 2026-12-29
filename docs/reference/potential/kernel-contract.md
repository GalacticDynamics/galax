# Per-potential function modules

Many built-in potentials have a module of plain functions next to their class,
listed under [The modules](#the-modules). The module is named for the class in
lower case, without `Potential`, so `PlummerPotential` has
`galax.potential.plummer`. The functions compute the same quantities as the
class methods. They take bare arrays instead of quantities, so they can be used
inside a `jax.jit` or `jax.vmap` of your own code. This page calls these
functions kernels, and "function" and "kernel" mean the same thing here.

For these examples:

```pycon
>>> import jax
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import galax.potential as gp
```

## The contract

A kernel takes the parameters `p` first, then the position. `p` is the
dictionary returned by `pot.params(t)`, evaluated at the time of interest.
Kernels work on one point at a time, so `r` and `t` are scalars and `xyz` has
shape `(3,)`. To evaluate many points, use `jax.vmap`.

| Module          | Functions                                                                                | Arguments     |
| --------------- | ---------------------------------------------------------------------------------------- | ------------- |
| Spherical       | `potential`, `density`, `laplacian`, `mass_enclosed`, `dpotential_dr`, `d2potential_dr2` | `(p, r)`      |
| Spherical       | `gradient`, `hessian`                                                                    | `(p, xyz)`    |
| Non-spherical   | `potential`, `density`, `laplacian`, `gradient`, `hessian`                               | `(p, xyz)`    |
| Monari 2016 bar | the non-spherical functions                                                              | `(p, xyz, t)` |

Positions and parameters are bare arrays in the unit system of the potential,
and the caller keeps track of the units (see [Units](#units) below). A module
may export more than these functions, for example `mass_total` or `rho0_of_m`.

The potentials of `axisymmetricgaussian`, `triaxialgaussian` and `triaxialnfw`
are integrals that are evaluated by Gauss-Legendre quadrature, so their
`potential`, `gradient` and `hessian` take the keyword-only argument
`integration_order` after the positional ones: the order of the rule, 50 by
default, or for `triaxialnfw` the order on each of the 13 panels of its graded
rule, 16 by default. It is a static argument of `jax.jit`: each new value
compiles again, and it must be a Python integer, not a traced value. The class
passes its own `integration_order` field. `density` and `laplacian` do not need
it.

The potentials of `mn3exponential` and `mn3sech2` take the keyword-only argument
`positive_density` (default `False`) the same way, for all five functions; it
chooses the fit tables, and the class passes its own `positive_density` field.
It is static under `jax.jit`.

`galax.potential.plummer.potential` is a different function from
`galax.potential.potential`. The first takes `(p, r)` and returns a number. The
second is dispatched on the potential and takes `(pot, xyz, t)` with units.

The class methods `potential` and `density` call the module functions of the
same name, except for the density of `TriaxialHernquistPotential`, which the
module builds by autodiff and the class takes from the base class, and for
`NullPotential`, all of whose methods return zeros of the shape of the input
directly, written for a batch of points. The class `potential` of
`PlummerPotential`, `IsochronePotential`, `LogarithmicPotential`,
`GaussianPotential` and `StoneOstriker15Potential` calls a private module
function of $r^2$ instead, so that its derivatives of every order are finite at
the origin. It equals the module `potential` to round-off. The class `gradient`,
`hessian` and `laplacian` come from the base class, from the class potential and
density (the `laplacian` as $4 \pi G$ times the density for the classes that use
`LaplacianFromDensityMixin`, and otherwise as the trace of the Hessian). Two
classes override them and call the module function: `ZhaoPotential` for all
three and `gNFWPotential` for the `gradient`. For `HarmonicOscillatorPotential`,
`HenonHeilesPotential` and `UniformAccelerationPotential` the module `laplacian`
is a hand-written closed form and the class `laplacian` is the base-class trace
of the Hessian. A test checks that every class method agrees with the module
function under `jax.vmap`.

At the origin the spherical functions follow one rule. The `gradient` is
exactly 0. The `hessian` is `laplacian(p, 0) / 3` times the identity, which is
$\Phi''(0)$ times the identity for a cored profile. For a cusp the diagonal is
`+inf` and the off-diagonal entries are 0. It is never NaN inside the
`laplacian`'s note, in any dtype; see [Units](#units). The functions of `r`
expect `r > 0`, and several of them return NaN at exactly `r = 0`. The class
method `pot.hessian` at exactly the origin keeps its older values and can differ
from the module function, except for `ZhaoPotential`, whose class methods call
the module functions, and the five classes above whose potential is written in
$r^2$, whose class `hessian` there equals the module function to round-off. For
the second derivative at the origin, call the `hessian`, not `jax.jacfwd` of the
`gradient`: that is 0 at the origin, because the gradient is set to 0 there. The
non-spherical functions have no such rule, so evaluate them away from the
origin.

### Quadrature order

`integration_order` trades accuracy for time. The tables give, for each value,
the largest relative error of the potential, gradient and Hessian in float64
that we measured from $10^{-3}$ to $10^4\,r_s$, rounded up, against the closed
form or a 40-digit mpmath integral. The errors are test tolerances at $10^{-3}$,
$0.1$ and $10^4\,r_s$. The time is that of the potential, the gradient and the
Hessian on one CPU core in float64, as a multiple of that of the plain order-50
rule of earlier versions, rounded up from measurements on a busy machine; the
default rows come from more runs than the others. The operation counts, from XLA
over a batch of positions, are the steadier comparison. For `triaxialnfw` the
Hessian has a dash in place of a time.

For `triaxialnfw` the error does not depend on the axis ratios (we measured the
spherical model, (0.5, 0.3) and (0.2, 0.1)), and from 6 to 16 nodes per panel it
is largest far out. Its operation counts grow in proportion to the number of
nodes.

| `integration_order` | nodes | error | time        | operations    |
| ------------------- | ----- | ----- | ----------- | ------------- |
| 4                   | 52    | 4e-4  | 1, 1, -     | 0.9, 1.0, 0.4 |
| 6                   | 78    | 8e-6  | 1.5, 1.5, - | 1.4, 1.5, 0.6 |
| 8                   | 104   | 2e-7  | 2, 2, -     | 1.9, 2.0, 0.8 |
| 10                  | 130   | 3e-9  | 2, 2.5, -   | 2.4, 2.5, 1.0 |
| 12                  | 156   | 6e-11 | 2, 3, -     | 2.8, 2.9, 1.2 |
| 14                  | 182   | 2e-12 | 2.5, 4, -   | 3.2, 3.4, 1.4 |
| 16 (default)        | 208   | 3e-14 | 3.5, 4, -   | 3.7, 3.9, 1.6 |
| 20                  | 260   | 2e-15 | 4, 5, -     | 4.6, 4.9, 2.0 |

For `triaxialgaussian` and `axisymmetricgaussian` a strongly flattened model
needs many more nodes, and its error is largest inside about $0.1\,r_s$. From
order 40 up the first error column is round-off. The operation count of the
potential grows in proportion to the order; those of the gradient and the
Hessian jump between orders 30 and 40. In both timing runs the gradient at order
30 was slower than at 40.
[How to choose the quadrature order of a Gaussian potential](../../how-to/choose-a-quadrature-order.md)
shows how to check an order on your own model.

| `integration_order` | error, spherical and (0.5, 0.3) | error, (0.2, 0.1) | time        | operations    |
| ------------------- | ------------------------------- | ----------------- | ----------- | ------------- |
| 10                  | 6e-3                            | 0.3               | 0.5, 1, 0.5 | 0.4, 0.3, 0.3 |
| 20                  | 7e-7                            | 4e-2              | 1, 1.5, 1   | 0.7, 0.6, 0.5 |
| 30                  | 1e-10                           | 4e-3              | 1, 2.5, 1   | 1.0, 0.8, 0.8 |
| 40                  | 4e-14                           | 3e-4              | 1.5, 1.5, 1 | 1.4, 1.6, 1.3 |
| 50 (default)        | 4e-14                           | 2e-5              | 3, 2, 1.5   | 1.7, 1.9, 1.6 |
| 64                  | 4e-14                           | 3e-7              | 2.5, 2, 2   | 2.2, 2.4, 2.0 |
| 80                  | 4e-14                           | 3e-9              | 2.5, 2, 2   | 2.8, 3.0, 2.5 |
| 100                 | 1e-13                           | 2e-11             | 3, 3, 2.5   | 3.5, 3.8, 3.1 |

## An example

Build a Plummer potential and take its parameters at $t = 0$:

```pycon
>>> pot = gp.PlummerPotential(
...     m_tot=u.Q(1e11, "Msun"), r_s=u.Q(5.0, "kpc"), units="galactic"
... )
>>> p = pot.params(0.0)
>>> sorted(p)
['G', 'm_tot', 'r_s']
```

The kernel evaluates one radius, in kpc, and returns the potential in
$\mathrm{kpc}^2/\mathrm{Myr}^2$:

```pycon
>>> phi = gp.plummer.potential(p, 2.0)
>>> phi.shape
()
```

`jax.vmap` maps it over an array of radii. `p` is shared, so its axis is `None`:

```pycon
>>> r = jnp.array([1.0, 2.0, 4.0])
>>> phis = jax.vmap(gp.plummer.potential, in_axes=(None, 0))(p, r)
>>> phis.shape
(3,)
```

These match the potential of the class evaluated on the same points on the x
axis:

```pycon
>>> xyz = u.Q(jnp.stack([r, 0 * r, 0 * r], axis=-1), "kpc")
>>> bool(jnp.allclose(phis, pot.potential(xyz, 0.0).value))
True
```

## Units

The module functions take bare arrays in the unit system of the potential,
`pot.units`, so that they stay cheap under `jit`, `vmap` and `grad`.
`pot.params(t)` returns the parameters, and `G`, in that system. For the
galactic potential above the numbers are in kpc, Myr and Msun:

```pycon
>>> float(p["r_s"])
5.0
>>> round(float(p["G"]) * 1e12, 3)
4.499
```

Pass positions and times in the same system. A position in pc given to this
potential would be read as kpc, and nothing checks it, so all the numbers need
to come from one unit system. `pot.params(t, ustrip=False)` returns the same
values as quantities, which is useful for inspection:

```pycon
>>> str(pot.params(0.0, ustrip=False)["m_tot"].unit)
'solMass'
```

If you build `p` by hand, pick one unit system and put `G` in it as well. For
dimensionless N-body units that means `G = 1` and masses and lengths in those
units.

The class methods take quantities and coordinate objects and convert for you, so
use them when the inputs carry units. The module functions are for code that
already holds arrays in one system, such as integrators, fits and N-body
kernels.

Each kernel's return annotation carries a `gp.precision.Powers` note with the
highest powers of a length, a mass and any other unit the kernel forms.
Plummer's `potential` returns
`Annotated[gt.FloatSz0, Powers(length=2, mass=2)]`. A mass counts as `G m`. In
float32 the kernel matches float64 to 2e-4 of the largest entry at each point,
and its result is a normal float32 number, when

- every parameter with a unit is a normal float32 number,
- `G` is between 1e-13 and 1e3, which covers galactic, SI, cgs and N-body units,
- `k_L L + k_M M + k_O O <= B`.

Here `L`, `M` and `O` are the largest `|log10|` of the lengths and radii, of
`G m`, and of the other values with a unit, the `k` are the note's powers, and
`B = gp.precision.dtype_bound(dtype)` is 35 for float32. So the lengths and
masses share one budget. The tests check every note at the edge of its budget,
along 8 directions of lengths and `G m`, over radii from 0.01 to 1 and from 1 to
100 scale lengths, with `G` galactic and at both ends of its range. A narrower
range of radii leaves room for more extreme parameters, so each end is checked
on its own. A potential with more than one length is also checked with its other
lengths at 0.12 to 8 times its first, and the MN3 discs up to `h_z = 0.3 h_R`,
inside the range they are fitted for. A kernel that already loses float32
accuracy at that shape in the potential's own units is left out of that check.

A note describes what a change of units does. Changing units scales every length
by one factor and every `G m` by another, so ratios such as `r / r_s` stay the
same. Ratios far outside 0.01 to 100, such as `r / r_s = 1e8`, can lose float32
accuracy in any unit system. So can the `d2potential_dr2` of NFW and
HardCutoffNFW inside about 0.006 `r_s`, where the relative error grows toward
the centre. So can a few kernels inside that range: the `d2potential_dr2` of
Zhao with `gamma = 1` near the centre, Long-Murali's `density` and `laplacian`
from a few `a` off the bar's long axis for `b = 0.24 a` and `c = 0.14 a`, in
most directions off by order 1 or more by 100 `a`, and at other distances for
other shapes, the rotating bar of Monari et al. at large `Omega t`, and the
`density` of the Gaussian potentials and of PowerLawCutoff far out, where their
`exp` factor underflows float32 before the result does. These densities fall off
like a Gaussian in `r`, which the note does not count, so near the edge of the
budget their `density` and `laplacian` leave float32's range a few scale radii
out. The match is relative, so it can also fail where a result crosses zero, as
the logarithmic potential does at `r^2 + r_s^2 = 1`. The `gradient` of Burkert,
of `GaussianPotential` and of StoneOstriker15 loses accuracy at radii around
1e-18 and below, where the small offset that keeps the norm differentiable at
the origin is no longer small.

The tests also check the kernels at the corners of the budget, where the lengths
or `G m` take all of it, with the parameters passed as arguments of the jitted
function. When the parameters are constants closed over by `jit`, XLA can fold
the arithmetic into another order, and at a corner a result can overflow.
Plummer's `density` does this with `G = 1e-13`.

An axis ratio has no unit, so the notes don't count it. The kernels form
`z / q`, so a small `q` acts like a longer length and a large `q` like a shorter
one. So `fits_dtype` also checks `r_min` and `r_max` stretched by the axis
ratios: it divides `r_min`, and multiplies `r_max`, by the product of
`max(q, 1 / q)` over the ratios. For the flattened Gaussians the scale radii of
the losses above are measured in `z / q`, so with a small `q` they start closer
in along `z`. The triaxial Hernquist's `density` and `laplacian` lose accuracy
in any unit system when an axis ratio is 10 or more. Its density is the trace of
its Hessian, and the terms of that trace cancel in float32 there.

A mass of 1e12 Msun in kg is beyond the largest float32 number, so a galaxy-mass
potential needs units such as galactic in float32. `gp.precision.fits_dtype`
checks the parameters of a potential and a range of radii against the notes of
its kernels, and says why a kernel doesn't fit:

```pycon
>>> nfw = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20.0, "kpc"), units="galactic")
>>> set(gp.precision.fits_dtype(nfw, jnp.float32, 0.2, 2e3).values())
{None}
>>> nfw_si = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20.0, "kpc"), units="si")
>>> gp.precision.fits_dtype(nfw_si, jnp.float32, 3e16, 1e17)["potential"]
'm = 2.0e+42 (mass) is not a normal float32 number'
```

A very small NFW goes the other way. In galactic units its lengths and `G m`
together are over the budget, and in SI they fit:

```pycon
>>> tiny = gp.NFWPotential(m=u.Q(1e-20, "Msun"), r_s=u.Q(1e-9, "pc"), units="galactic")
>>> gp.precision.fits_dtype(tiny, jnp.float32, 1e-14, 1e-10)["potential"]
'2 * 14.0 (r_min = 1.0e-14) + 2 * 31.3 (G * m = 4.5e-32) = 90.7 is over 35'
>>> tiny_si = gp.NFWPotential(m=u.Q(1e-20, "Msun"), r_s=u.Q(1e-9, "pc"), units="si")
>>> set(gp.precision.fits_dtype(tiny_si, jnp.float32, 3e5, 3e8).values())
{None}
```

`fits_dtype` skips a radius of 0, so with `r_min = 0` it checks no radius
between the origin and `r_max`: pass the smallest nonzero radius you evaluate,
and an `r_min` of 0.1 scale lengths or less if you evaluate at the origin. At
exactly the origin a spherical `hessian` is `laplacian(p, 0) / 3`, so there it
needs the `laplacian`'s note, not its own: outside that note float32 can give
`inf`, 0 or NaN there. `fits_dtype` skips a parameter other than `G` of exactly
0 too. With JAX's x64 off the potential stores its values in float32, so a
parameter that underflowed reads as 0: build the potential with x64 on to check
it. A result that is already too small for float32 in your units comes out as 0.
The notes describe the module functions. The class methods compute `r` from
`xyz` and take derivatives of the class potential, so near the edge of a note
they can lose range first.

`fits_dtype` also checks float64, with a budget of 305, but the tests check the
notes in float32 only. In float64 some kernels lose accuracy near the edge of
that budget while `fits_dtype` says they fit. Among them are the `hessian` of
Miyamoto-Nagai, the MN3 discs, Kuzmin, Kuzmin-Kutuzov, Satoh and Gaussian at
large lengths, the `potential` of Miyamoto-Nagai, the MN3 discs, Kuzmin, Satoh,
the triaxial Hernquist, Lee-Suto and Long-Murali at small lengths, and the
`gradient` of Burkert, Gaussian and StoneOstriker15 at small lengths and of
Gaussian and StoneOstriker15 at large lengths. No test covers float64 near the
edge of its budget, so there may be others. In float32 the disc, triaxial and
bar kernels in this list compute in a power-of-two length unit near their scale
length, which keeps their terms in float32's range.

## The modules

The table of [kernel modules](../api/potential/index.md#kernel-modules) on the
`galax.potential` page links each module to its page once that page exists.

### Spherical

`burkert`, `gaussian`, `gnfw`, `hardcutoffnfw`, `hernquist`, `isochrone`,
`jaffe`, `kepler`, `logarithmic`, `nfw`, `null`, `plummer`, `powerlawcutoff`,
`stoneostriker15`, `zhao`.

### Non-spherical

`axisymmetricgaussian`, `harmonicoscillator`, `henonheiles`, `kuzmin`,
`kuzminkutuzov`, `leesutotriaxialnfw`, `lmj09logarithmic`, `longmuralibar`,
`miyamotonagai`, `mn3exponential`, `mn3sech2`, `monarietal2016bar`, `satoh`,
`triaxialgaussian`, `triaxialhernquist`, `triaxialnfw`, `uniformacceleration`.

### Classes without a module

Some other built-in classes have no module yet. The three multipole expansions,
`MultipoleInnerPotential`, `MultipoleOuterPotential` and `MultipolePotential`,
have none by design: they are used through the classes,
`gp.MultipoleInnerPotential` and the others. Every term of an expansion is a
solid harmonic, so each potential solves Laplace's equation and its density is
exactly zero. The classes describe a field. They carry no mass that produces it,
and `density` and `laplacian` return zero.

The inner expansion, with terms that grow as $s^l$ with $s = r / r_s$, is the
field in a region that is produced by mass outside the region. For a distant
perturber its $l = 2$ terms are the tidal field, its $l = 1$ terms a uniform
acceleration and its $l = 0$ term a constant. The outer expansion, with terms
that fall as $s^{-(l+1)}$, is the field outside a bounded source, with the
monopole, the dipole and the higher moments of the source as its
$l = 0, 1, 2, \ldots$ terms. The combined class holds both and describes the
shell between the mass inside it and the mass outside it. Both parts are
expansions about the origin of the coordinate frame. The coefficient tables are
dimensionless arrays of shape `(l_max + 1, l_max + 1)`, and the class checks
that shape when it is built.

To use an expansion, add it to a host potential that carries the mass. The sum
is a `CompositePotential`. If the host already carries the monopole of the
source, leave the $l = 0$ outer coefficient zero, or the monopole is counted
twice. The coefficients usually come from the perturber's own potential,
expanded about the region of interest. Describing the perturber through its own
potential is generally the better formalism, and these classes hold the
resulting expansion. For example, a host with an inner quadrupole:

```pycon
>>> import numpy as np
>>> host = gp.HernquistPotential(
...     m_tot=u.Q(1e12, "Msun"), r_s=u.Q(15, "kpc"), units="galactic"
... )
>>> S = np.zeros((3, 3))
>>> S[2, 0] = 1.0
>>> tide = gp.MultipoleInnerPotential(
...     m_tot=u.Q(1e11, "Msun"),
...     r_s=u.Q(50, "kpc"),
...     l_max=2,
...     Slm=S,
...     Tlm=np.zeros((3, 3)),
...     units="galactic",
... )
>>> pot = host + tide
>>> type(pot).__name__
'CompositePotential'
```
