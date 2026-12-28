# galax.interop.astropy

Astropy interoperability for [galax](https://github.com/GalacticDynamics/galax):
conversions between `astropy.units.Quantity` / `astropy.coordinates` objects and
galax's phase-space, potential and orbit types.

Installed by default with `galax`, since `astropy` is a required dependency. It
registers itself through entry points, so importing it by hand is never needed:

```python
import galax.potential as gp  # astropy conversions already available
```

## Scope

`galax` is built around JAX arrays and `unxt` quantities. Astropy support is a
convenience, and it is never allowed to cost anything inside compiled code. In
general, astropy objects are not a supported input type of the public API. Most
functions in `galax.fields`, `galax.orbits`, `galax.streams.cluster` and
`galax.dynamics` that take a time do accept it as an astropy quantity.

For potentials, the registered conversions cover the positional forms
`pot.potential(q, t)`, `pot.gradient(q, t)`, `pot.density(q, t)` and
`pot.hessian(q, t)` with astropy `Quantity` or `CartesianRepresentation`
arguments. Two forms are not covered, because they pass through `jax.jit`, which
turns astropy arguments into plain arrays before `plum` dispatches:

- `t` passed as a keyword, as in `pot.density(q, t=t)`;
- calling the potential, as in `pot(q, t)`.

These do not raise. They treat the numbers as being in the potential's unit
system, so a time given in `Gyr` is read as `Myr` and the result has no units.
Convert the input first, which works everywhere:

```python
import astropy.units as apyu
import unxt as u

import galax.potential as gp

pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
q = u.Q.from_(apyu.Quantity([8.0, 0.0, 0.0], "kpc"))
t = u.Q.from_(apyu.Quantity(1.0, "Gyr"))
pot.density(q, t=t)
```

Install on its own with:

```sh
pip install galax.interop.astropy
```
