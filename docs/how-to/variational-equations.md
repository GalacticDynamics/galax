# How to compute variational equations and Lyapunov exponents

A small change $\delta w$ to an orbit's initial phase-space position grows or
shrinks along the orbit. To first order it follows the variational equations

$$
\frac{d\,\delta w}{dt} = J(t)\,\delta w,
\qquad
J = \begin{pmatrix} 0 & I \\ \partial a/\partial x & \partial a/\partial v \end{pmatrix},
$$

where $a$ is the acceleration and $J$ is evaluated along the orbit. The
state-transition matrix $M(t) = \partial w(t) / \partial w_0$ solves the same
equations with $M = I$ at the start. `galax` integrates these deviations
together with the orbit, under the same solver and the same error control. It
takes the Jacobian from the field with automatic differentiation, so every
potential works without extra code, and so does a single-particle field you
write with a velocity-dependent force, such as a drag. N-body fields are not
supported yet.

For these examples:

```pycon
>>> import jax.numpy as jnp
>>> import unxt as u
>>> import galax.coordinates as gc
>>> import galax.potential as gp
>>> import galax.dynamics as gd

>>> pot = gp.MilkyWayPotential()
>>> w0 = gc.PhaseSpaceCoordinate(
...     q=u.Q([8.0, 0, 0.5], "kpc"), p=u.Q([10, 220, 20], "km/s"), t=u.Q(0, "Myr")
... )
>>> ts = u.Q(jnp.linspace(0, 500, 6), "Myr")
```

## The state-transition matrix

`galax.dynamics.orbit.compute_variational` returns the orbit and the matrix at
each output time:

```pycon
>>> orbit, M = gd.orbit.compute_variational(pot, w0, ts)
>>> M.shape
(6, 6, 6)
```

The last two axes are the rows and columns of $M$. Both are in Cartesian order
$(x, y, z, v_x, v_y, v_z)$ and in the potential's unit system, here kpc and
kpc/Myr. $M$ starts as the identity:

```pycon
>>> bool(jnp.allclose(M[0], jnp.eye(6)))
True
```

For a conservative force the flow preserves phase-space volume, so $\det M = 1$
at every time:

```pycon
>>> bool(jnp.allclose(jnp.linalg.det(M), 1.0, atol=1e-6))
True
```

Column $j$ of $M(t)$ is how the orbit at time $t$ moves when we nudge the $j$-th
initial coordinate. For example, to first order a star started 0.01 kpc further
out in $x$ is displaced at 500 Myr by

```pycon
>>> dw = M[-1] @ jnp.array([0.01, 0, 0, 0, 0, 0])
>>> dw.shape
(6,)
```

The matrix is relative to `w0` at its own time `w0.t`, even when the output
times start later. Integrating backward in time works the same way.

The step-size control covers the deviations as well as the orbit, so it picks
different steps than `galax.dynamics.orbit.compute_orbit`, and the returned
orbit can differ from it slightly at the same tolerances. On a chaotic orbit $M$
grows exponentially, and over a long enough time it overflows. With an adaptive
solver that shows up as diffrax's "maximum number of solver steps" error, which
a larger `max_steps` does not fix. A constant-step solver returns NaN without an
error. For long chaotic runs we use `galax.dynamics.orbit.compute_lyapunov`
instead.

## Deviation vectors

Often we only care about a few directions. `dw0` takes them as the columns of a
`(6, k)` array, and the result has one column per direction:

```pycon
>>> dw0 = jnp.array([[1.0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1.0, 0]]).T
>>> _, D = gd.orbit.compute_variational(pot, w0, ts, dw0=dw0)
>>> D.shape
(6, 6, 2)
>>> bool(jnp.allclose(D, M @ dw0, atol=1e-6))
True
```

## Symplectic solvers

With a symplectic solver the deviations go through the same drift and kick steps
as the orbit. The result is the exact tangent map of the integrator, so at the
end of each step $\det M = 1$ to rounding error. Here every output time is a
multiple of `dt0`, so every one lands on a step:

```pycon
>>> import diffrax as dfx
>>> import galax.integrate as gi
>>> solver = gd.OrbitSolver(gi.Leapfrog(), stepsize_controller=dfx.ConstantStepSize())
>>> _, M = gd.orbit.compute_variational(pot, w0, ts, solver=solver, dt0=0.5)
>>> bool(jnp.allclose(jnp.linalg.det(M), 1.0, atol=1e-10))
True
```

Between steps the solver interpolates the state linearly, and the interpolated
$M$ is not exactly symplectic. To check symplecticity, we choose output times on
the step grid.

## Lyapunov exponents

`galax.dynamics.orbit.compute_lyapunov` integrates `k` deviation vectors,
re-orthonormalizes them at `n_renorm` evenly spaced times, and returns running
estimates of the exponents. `k=1` gives the largest exponent and `k=6` gives the
full spectrum:

```pycon
>>> t_i, lam = gd.orbit.compute_lyapunov(pot, w0, u.Q(2, "Gyr"), n_renorm=20, k=6)
>>> lam.shape
(20, 6)
```

The exponents are in the inverse of the potential's time unit. For a
conservative force they add up to zero, because $\det M = 1$:

```pycon
>>> bool(jnp.abs(lam[-1].sum()) < 1e-6)
True
```

For a regular orbit like this one the estimates keep falling toward zero, as
roughly $\ln t / t$. For a chaotic orbit the largest one levels off at a
positive value. The renormalization keeps the deviations from overflowing, which
is why we use this function rather than the raw state-transition matrix over
long times. Each interval still has to be short enough. If the largest exponent
times the interval length nears 700, the deviations overflow within it. For more
than one exponent the limit is much tighter. The QR step can only recover a
smaller exponent while the gap between it and the largest one, times the
interval length, stays well below about 36, the logarithm of one over
double-precision rounding. Past that the smaller exponents come out wrong and
nothing warns us, so we choose `n_renorm` with this in mind.

## Derivatives with respect to potential parameters

The variational equations give derivatives with respect to the initial
conditions. For derivatives with respect to the parameters of a potential, we
differentiate `galax.dynamics.orbit.compute_orbit` directly with
[`jax.jacfwd`][jax.jacfwd].
