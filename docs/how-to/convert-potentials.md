---
description:
  Convert a galax potential to a gala or galpy potential and back, check that
  the two agree at a point, and see what does not convert.
---

# How to convert potentials to and from gala and galpy

If you have a model in [gala](https://gala.adrian.pw) or
[galpy](https://docs.galpy.org), or you want to hand a galax model to code that
uses one of them, convert it with
[`convert_potential`][galax.potential.io.convert_potential]. This guide converts
a galax potential to gala and to galpy, checks that the result agrees at a
point, converts it back, and shows what does not convert. The first argument of
`convert_potential` names the library to convert to, `gp.io.GalaLibrary`,
`gp.io.GalpyLibrary` or `gp.io.GalaxLibrary`, and the second is the potential.

Install the converters with the `interop-gala` and `interop-galpy` extras:

```bash
pip install "galax[interop-gala,interop-galpy]"
```

You do not import the converters yourself. Importing `galax.potential` finds the
installed ones and registers them. The examples switch on 64-bit floats, which
[Precision](../explanation/precision.md) explains.

```pycon
>>> import jax
>>> jax.config.update("jax_enable_x64", True)
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import coordinax as cx
>>> import astropy.units as apyu
>>> import galpy.potential as gpy
>>> import galax.potential as gp
```

The examples convert a disk plus a halo:

```pycon
>>> disk = gp.MiyamotoNagaiPotential(
...     m_tot=u.Q(6e10, "Msun"), a=u.Q(3.0, "kpc"), b=u.Q(0.3, "kpc"), units="galactic"
... )
>>> halo = gp.NFWPotential(m=u.Q(6e11, "Msun"), r_s=u.Q(16.0, "kpc"), units="galactic")
>>> pot = gp.CompositePotential(disk=disk, halo=halo)
>>> x, t = u.Q([8.0, 0, 1.0], "kpc"), u.Q(0.0, "Myr")
```

## Convert to gala

Pass `gp.io.GalaLibrary`. A `CompositePotential` becomes a gala
`CompositePotential` with the same component names, and each component keeps the
galax potential's unit system:

```pycon
>>> gala_pot = gp.io.convert_potential(gp.io.GalaLibrary, pot)
>>> gala_pot
<CompositePotential disk,halo>
>>> gala_pot["halo"]
<NFWPotential: m=6.00e+11 solMass, r_s=16.00 kpc, a=1.00 , b=1.00 , c=1.00  (kpc,Myr,solMass,rad)>
```

gala takes positions as astropy quantities and returns astropy quantities. To
compare with galax, turn gala's answer into a `unxt` quantity with `u.Q.from_`:

```pycon
>>> u.Q.from_(gala_pot.energy([8.0, 0, 1.0] * apyu.kpc)).round(5)
Q([-0.16672], 'kpc2 / Myr2')
>>> pot.potential(x, t).round(5)
Q(-0.16672, 'kpc2 / Myr2')
```

## Convert to galpy

Pass `gp.io.GalpyLibrary`. galpy has no composite class and sums a list of
potentials instead, so a `CompositePotential` becomes a list and the component
names are dropped:

```pycon
>>> galpy_pot = gp.io.convert_potential(gp.io.GalpyLibrary, pot)
>>> [type(p).__name__ for p in galpy_pot]
['MiyamotoNagaiPotential', 'NFWPotential']
```

galpy works in cylindrical coordinates $(R, z)$ and scales its natural units by
the distance `ro` and speed `vo` from its configuration, 8 kpc and 220 km/s by
default. Pass the position as astropy quantities. With `quantity=False` galpy
returns a plain float in km²/s², whatever your galpy configuration says about
astropy output:

```pycon
>>> phi = gpy.evaluatePotentials(galpy_pot, 8.0 * apyu.kpc, 1.0 * apyu.kpc, quantity=False)
>>> round(float(phi), 1)
-159397.4
>>> pot.potential(x, t).uconvert("km2 / s2").round(1)
Q(-159397.4, 'km2 / s2')
```

## Convert back to galax

Pass `gp.io.GalaxLibrary` and a gala or galpy potential. From gala, the result
keeps the component names and gala's unit system:

```pycon
>>> from_gala = gp.io.convert_potential(gp.io.GalaxLibrary, gala_pot)
>>> list(from_gala)
['disk', 'halo']
```

From galpy, a list becomes a `CompositePotential` with components `pot_0`,
`pot_1` and so on, in the `"galactic"` unit system:

```pycon
>>> from_galpy = gp.io.convert_potential(gp.io.GalaxLibrary, galpy_pot)
>>> list(from_galpy)
['pot_0', 'pot_1']
```

Both are ordinary galax potentials, and they agree with the one you started
from:

=== "Arrays"

    ```pycon
    >>> xa = jnp.array([8.0, 0, 1.0])
    >>> from_gala.potential(xa, 0.0).round(5), from_galpy.potential(xa, 0.0).round(5)
    (Array(-0.16672, dtype=float64), Array(-0.16672, dtype=float64))
    ```

    An array is read in the potential's unit system, so this is in kpc²/Myr².

=== "Quantities"

    ```pycon
    >>> from_gala.potential(x, t).round(5), from_galpy.potential(x, t).round(5)
    (Q(-0.16672, 'kpc2 / Myr2'), Q(-0.16672, 'kpc2 / Myr2'))
    ```

=== "Coordinates"

    ```pycon
    >>> xc = cx.CartesianPos3D.from_([8.0, 0, 1.0], "kpc")
    >>> from_gala.potential(xc, t).round(5), from_galpy.potential(xc, t).round(5)
    (Q(-0.16672, 'kpc2 / Myr2'), Q(-0.16672, 'kpc2 / Myr2'))
    ```

Check every model you convert at a point like this. The two libraries define
some parameters differently, for example galpy's `amp`, and a check at one
position catches a wrong factor.

## Check which classes convert

These galax classes convert in both directions and give the right values:

- gala: `BurkertPotential`, `HarmonicOscillatorPotential`, `HernquistPotential`,
  `IsochronePotential`, `JaffePotential`, `KeplerPotential`, `KuzminPotential`,
  `LongMuraliBarPotential`, `LogarithmicPotential`, `LMJ09LogarithmicPotential`
  (gala's flattened `LogarithmicPotential`), `MiyamotoNagaiPotential`,
  `MN3ExponentialPotential` and `MN3Sech2Potential`, `MultipoleInnerPotential`
  and `MultipoleOuterPotential`, `NFWPotential`, `LeeSutoTriaxialNFWPotential`,
  `NullPotential`, `PlummerPotential`, `PowerLawCutoffPotential`,
  `SatohPotential`, `SCFPotential`, `StoneOstriker15Potential`, the Milky Way
  models `MilkyWayPotential`, `MilkyWayPotential2022`, `BovyMWPotential2014` and
  `LM10Potential`, `CompositePotential`, and a `TransformedPotential` that only
  translates and rotates. `PowerLawCutoffPotential`, `SCFPotential`,
  `MultipoleInnerPotential`, `MultipoleOuterPotential` and `BovyMWPotential2014`
  need a gala built with GSL. A `HarmonicOscillatorPotential` with a scalar
  `omega` becomes gala's one-dimensional oscillator, which takes the radius
  rather than a 3-D position. A gala `NFWPotential` with `a`, `b` or `c` other
  than 1 comes back as a spherical `NFWPotential`, with no error. A gala
  `LM10Potential` whose halo is spherical ($q_1 = q_2 = q_3 = 1$, $\phi = 0$)
  raises a `TypeError` on the way back to galax.
- galpy: `BurkertPotential`, `IsochronePotential`, `JaffePotential`,
  `KuzminPotential` (galpy's `KuzminDiskPotential`), `MiyamotoNagaiPotential`,
  `NFWPotential`, `PlummerPotential`, and `CompositePotential` as a list.

The [potential reference](../reference/api/potential/index.md) describes each
class.

## Convert a moved or rotated potential to gala

gala gives every potential an `origin` and a rotation matrix `R`. A galax
`TransformedPotential` built from fixed translations and `coordinax` rotations
converts to them, and so does the potential that `gp.translate` returns for a
fixed translation. A translation that moves in time raises a `TypeError`. A gala
potential with an `origin` or `R` converts back to a `TransformedPotential`.
Here the halo moves 1 kpc along $x$:

```pycon
>>> shift = cx.ops.GalileanSpatialTranslation.from_([1.0, 0, 0], "kpc")
>>> moved = gp.TransformedPotential(halo, shift)
>>> gala_moved = gp.io.convert_potential(gp.io.GalaLibrary, moved)
>>> gala_moved.origin
array([1., 0., 0.])
>>> type(gp.io.convert_potential(gp.io.GalaxLibrary, gala_moved)).__name__
'TransformedPotential'
```

galax has no galpy converter for a `TransformedPotential`, so it does not
convert to galpy.
[Composites and transforms](../reference/api/potential/composites-and-transforms.md)
lists the transformed potentials.

## Know what does not convert

### Time-dependent parameters

The gala and galpy converters take only fixed parameters, so a galax potential
with a time-dependent parameter does not convert. The gala converters for the
four Milky Way models skip this check: a time-dependent parameter there usually
raises an astropy `UnitConversionError`, and one that accepts a bare number as
the time is read at $t = 0$. Give them constant parameters before you convert
them. Here the mass grows with time:

```pycon
>>> growing = gp.PlummerPotential(
...     m_tot=gp.params.Linear(slope=u.Q(1e10, "Msun/Gyr"), point_value=u.Q(1e11, "Msun")),
...     r_s=u.Q(1.0, "kpc"),
...     units="galactic",
... )
```

For gala you get a `TypeError`:

```pycon
>>> gp.io.convert_potential(gp.io.GalaLibrary, growing)
Traceback (most recent call last):
...
TypeError: Gala does not support time-dependent parameters.
```

For galpy you get an `EquinoxTracetimeError` with a matching message:

```pycon
>>> gp.io.convert_potential(gp.io.GalpyLibrary, growing)
Traceback (most recent call last):
...
equinox._errors.EquinoxTracetimeError: Galpy does not support time-dependent parameters...
```

To convert such a model, build a copy with the parameter fixed at the time you
want, for example
`gp.PlummerPotential(m_tot=growing.m_tot(t), r_s=growing.r_s(t), units="galactic")`.

### A class that is not in a library's list

A class missing from a library's list above has no converter for that library
known to give the right values. Most such classes raise an error that names the
class: a `NotImplementedError` for gala, and plum's `NotFoundLookupError` for
galpy. Others raise a different error or convert with wrong values, which is one
more reason to check every converted model at a point.
[`TriaxialHernquistPotential`][galax.potential.TriaxialHernquistPotential] has
none in gala or galpy:

```pycon
>>> tri = gp.TriaxialHernquistPotential(
...     m_tot=u.Q(1e10, "Msun"), r_s=u.Q(1.0, "kpc"), q1=1.0, q2=0.8, units="galactic"
... )
>>> gp.io.convert_potential(gp.io.GalaLibrary, tri)
Traceback (most recent call last):
...
NotImplementedError: ...'TriaxialHernquistPotential'...
>>> gp.io.convert_potential(gp.io.GalpyLibrary, tri)
Traceback (most recent call last):
...
plum._resolver.NotFoundLookupError: ...
```

The same happens in the other direction for a gala or galpy class that galax
does not have.
