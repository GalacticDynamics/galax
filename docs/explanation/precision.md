---
description:
  How galax follows the dtype of its inputs, and when float32 is not enough.
---

# Precision

`galax` follows the precision of its inputs. With `jax_enable_x64` on, float32
positions and times give float32 results, and float64 inputs give float64. A
potential that holds a strongly typed float64 array (a NumPy float64 parameter,
or a `u.Q([1.5, 0, 0], "kpc")` built from a list of floats), or a float64 time,
promotes the result to float64, as in JAX. Python numbers are weakly typed and
do not promote, and neither does a weakly typed array such as `jnp.array(0)`. A
strongly typed integer array time, such as one from `jnp.arange`, becomes the
default float type (float64 with `jax_enable_x64` on), so it promotes.

The default `G` is weakly typed too, so it takes the dtype of what it meets.
With float64 positions and parameters given as float32 arrays, `G * m` is
rounded to float32, which moves a result by about 5e-8 relative (float64
parameters and float64 positions are unchanged).

Orbits follow the precision of the initial conditions and the times too: a
float32 orbit needs float32 arrays for them. A time given as a Python number or
a list (`ts`, or the end time) is made float64 by diffrax and promotes the orbit
to float64. The default `galax.orbits.OrbitSolver` asks for
`rtol = atol = 1e-8`, which is below the round-off of float32 (about 1e-7), so
its step-size controller can take very many steps, or reach `max_steps`, for a
float32 orbit. Use float64 initial conditions, or a looser controller:

```python
import diffrax
import galax.orbits as go

solver = go.OrbitSolver(stepsize_controller=diffrax.PIDController(rtol=1e-5, atol=1e-5))
```

N-body fields from `galax.nbody` solve in float32 too. With equal steps, mind
the times: near 13000 Myr, neighbouring float32 numbers are 0.001 Myr apart. So
steps of 0.01 Myr come out uneven there, and much shorter ones raise an error.
If the forces do not depend on time, start at zero. If they do, use float64.

Float32 is usually fine in `galax`'s default units (kpc, Myr and Msun). In SI or
CGS units, masses such as `1e41` kg are outside the range of float32, so the
potential functions overflow or underflow and return zero or NaN. Use float64
inputs with those unit systems.

To check a potential and a range of radii before you run in float32, use
`gp.precision.fits_dtype`. The
[Units section of the kernel contract](../reference/potential/kernel-contract.md#units)
says what it checks and where it stops holding.
