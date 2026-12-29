---
description:
  Expand a host's potential about a satellite with TidalExpansion, and choose
  the frame, the degrees and the tabulation.
---

# How to add a tidal field

[`galax.potential.ops.TidalExpansion`][galax.potential.ops.TidalExpansion]
replaces a potential, near a point, by its Taylor polynomial about that point.
Use it to run a satellite or star cluster in its own frame under its host's
tide, to switch individual degrees of an external field on and off, or to
tabulate an expensive host along an orbit.
[A star cluster in its host's tide](../tutorials/star-cluster-in-a-tide.md)
walks through a full example.

For these examples:

```pycon
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import galax.potential as gp
>>> t = u.Q(0.0, "Myr")
```

## Choose `l_min` for your frame

Degree 0 of the expansion is a constant and degree 1 is the host's uniform pull
at the centre. Which of them you keep depends on the frame you integrate in, so
`l_min` has no default.

- In a frame that falls freely with the centre, such as a satellite's own frame,
  use `l_min=2`. The frame's acceleration cancels the uniform pull, so keeping
  degree 1 would count it twice.
- In the host's inertial frame, use `l_min=1`. Bodies near the centre need the
  uniform pull to move along with it.
- Use `l_min=0` to keep the constant as well, so that the expansion tends to the
  host's potential as `l_max` grows, inside the distance given under
  [Choose `l_max`](#choose-l_max).

## Use a fixed or a moving centre

A fixed centre is a position, as a bare array read in the host's units or as a
quantity:

```pycon
>>> host = gp.NFWPotential(m=u.Q(1e12, "Msun"), r_s=u.Q(20.0, "kpc"), units="galactic")
```

=== "Arrays"

    ```pycon
    >>> tide = gp.ops.TidalExpansion(host, center=jnp.array([20.0, 0, 0]), l_max=2, l_min=2)
    ```

=== "Quantities"

    ```pycon
    >>> tide = gp.ops.TidalExpansion(host, center=u.Q([20.0, 0, 0], "kpc"), l_max=2, l_min=2)
    ```

A moving centre is a length parameter of time. To follow a saved orbit, build a
[`galax.potential.params.TimeDependentTranslationParameter`][galax.potential.params.TimeDependentTranslationParameter]
from the times and positions:

```pycon
>>> ts = u.Q([0.0, 10.0, 20.0, 30.0], "Myr")
>>> path = u.Q([[20.0, 0, 0], [19.9, 2.0, 0], [19.6, 4.0, 0], [19.1, 5.9, 0]], "kpc")
>>> center = gp.params.TimeDependentTranslationParameter.from_(ts, path, units=host.units)
>>> moving = gp.ops.TidalExpansion(host, center=center, l_max=2, l_min=2)
```

The centre is only defined between the first and last time. Outside them it is
NaN, and so is the expansion.

## Put the tide in the satellite's frame

The expansion is evaluated in the host's frame, at a position $x$, as a
polynomial in $x - c(t)$. To use offsets $d = x - c(t)$ instead, shift it by
$-c(t)$. For a fixed centre, negate the position:

```pycon
>>> c = u.Q([20.0, 0, 0], "kpc")
>>> local = gp.TranslatedPotential(tide, translation=-c)
```

For a moving centre, build a second parameter from the negated path:

```pycon
>>> minus = gp.params.TimeDependentTranslationParameter.from_(ts, -path, units=host.units)
>>> local_moving = gp.TranslatedPotential(moving, translation=minus)
```

Then add the satellite's own potential, for example `cluster + local_moving`,
and integrate in that frame.

## Choose `l_max`

Each degree is smaller than the one before by about the satellite's size over
its distance from the host's nearest singularity. For a point mass, a cusp or a
kink at the centre, such as NFW or Burkert, that is the host's centre. For a
core written in $r^2$ with core radius $b$, such as Plummer or isochrone, it is
$\sqrt{R^2 + b^2}$ at a distance $R$ from the centre. The expansion converges
only inside that distance, and outside it adding degrees makes it worse. A
practical check is to integrate with `l_max` and `l_max + 1` and compare. For a
star cluster in a galaxy, `l_max=2`, the tidal tensor, is usually enough, and
`l_max=3` is a cheap check.

The cost grows as about $2^{l_\max}$ evaluations of the host for every
evaluation of the expansion.

## Tabulate the tide along an orbit

`to_multipole` evaluates the host only at the times you give it. It stores the
tide as the coefficients of an inner multipole expansion, interpolated in time
with a cubic, and returns it translated to the centre, in the host's frame:

```pycon
>>> table = moving.to_multipole(ts)
>>> local_table = gp.TranslatedPotential(table, translation=minus)
```

Between the saved times the coefficients are interpolated, so save often enough
to follow the orbit. Outside the saved range the coefficients are held at their
end values, so keep the integration inside it. The tide is NaN there only where
the centre is.

## Keep the host's mass at the centre

`TidalExpansion` itself is the exact Taylor polynomial, including the host's
mass near the centre. At degree 2 its Hessian is the host's full Hessian, whose
trace is $4\pi G\rho(c)$ by Poisson's equation. The table from `to_multipole`
keeps only the harmonic part of each degree, so at degree 2 it drops that trace.
For this NFW halo, with the centre at its scale radius, that changes the radial
tidal term, the Hessian's $xx$ entry here, by about 60%:

```pycon
>>> fixed_table = tide.to_multipole(t)
>>> H_full = tide.hessian(c, t).ustrip("1 / Myr2")
>>> H_table = fixed_table.hessian(c, t).ustrip("1 / Myr2")
>>> round(float(abs(H_table[0, 0] / H_full[0, 0] - 1)), 2)
0.61
```

A host halo has density everywhere, so check $4\pi G\rho(c)$ against the tidal
terms before using the table.

To put the trace back at degree 2, add a uniform-density sphere with the host's
density at the centre: a
[`galax.potential.HarmonicOscillatorPotential`][galax.potential.HarmonicOscillatorPotential]
with $\omega^2 = 4\pi G\rho(c)/3$, centred on $c$. The tidal tensor already
holds the traceless part, so this restores the full Hessian:

```pycon
>>> G = host.constants["G"].ustrip("kpc3 / (Msun Myr2)")
>>> rho = host.density(c, t).ustrip("Msun / kpc3")
>>> omega = u.Q(jnp.sqrt(4 * jnp.pi * G * rho / 3), "1 / Myr")
>>> sphere = gp.TranslatedPotential(
...     gp.HarmonicOscillatorPotential(omega=omega, units="galactic"), translation=c
... )
>>> both = gp.CompositePotential(table=fixed_table, sphere=sphere)
>>> full_hessian = both.hessian(c, t).ustrip("1 / Myr2")
>>> bool(jnp.allclose(full_hessian, H_full, rtol=1e-10))
True
```

The degrees above 2 have their own local-mass terms, which this does not add.
For those, or for a moving centre where $\rho(c(t))$ changes along the orbit,
use the lazy operator itself.
