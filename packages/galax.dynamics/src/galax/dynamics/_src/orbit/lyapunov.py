"""Lyapunov exponents from the variational equations.

This is private API.

"""

__all__ = ["compute_lyapunov"]

import operator

from jaxtyping import Array, Float
from typing import Any

import diffrax as dfx
import equinox as eqx
import jax

import diffraxtra as dfxtra
import quaxed.numpy as jnp
import unxt as u
from unxt.quantity import AllowValue

import galax.coordinates as gc
import galax.potential as gp
from .variational import _prepare, _solve_augmented
from galax.orbits import AbstractOrbitField
from galax.orbits.utils import parse_to_t_y


def compute_lyapunov(
    field: AbstractOrbitField | gp.AbstractPotential,
    w0: gc.AbstractPhaseSpaceCoordinate,
    t1: Any,
    /,
    *,
    n_renorm: int,
    k: int = 1,
    solver: dfxtra.AbstractDiffEqSolver | dfx.AbstractSolver | None = None,
    dt0: Any = None,
) -> tuple[Float[Array, "*batch n_renorm"], Float[Array, "*batch n_renorm k"]]:
    r"""Compute running estimates of the Lyapunov exponents of an orbit.

    We integrate ``k`` deviation vectors with the variational equations,
    orthonormalize them by a QR decomposition at ``n_renorm`` evenly spaced
    times between ``w0.t`` and ``t1``, and add up the logarithms of the
    diagonal of :math:`R`. Dividing by the elapsed time gives the running
    estimate :math:`\lambda_j(t_i)`. With ``k=1`` this is the largest exponent;
    with ``k=6`` it is the full spectrum.

    Each interval :math:`\Delta t` must be short. For the largest exponent,
    :math:`\lambda_1 \Delta t` near 700 makes the deviations overflow in
    double precision. An adaptive solver then stops with diffrax's "maximum
    number of solver steps" error, which a larger ``max_steps`` does not fix,
    and a constant-step solver returns NaN without an error. For ``k > 1`` the
    limit is much tighter: the QR step recovers the smaller exponents only
    while :math:`(\lambda_1 - \lambda_k) \Delta t` stays well below
    :math:`\ln(1/\epsilon) \approx 36`, and beyond that they come out wrong
    with no error. In both cases use a larger ``n_renorm``.

    The deviation norm mixes positions and velocities in the field's units.
    The limit does not depend on that choice. With a constant-step solver the
    renormalization interval should be a multiple of ``dt0``. For ``t1``
    before ``w0.t`` we divide by the elapsed time's magnitude, so the result is
    the spectrum of the backward flow.

    Parameters
    ----------
    field
        A single-particle orbit field. A potential is wrapped in a
        `galax.dynamics.fields.HamiltonianField`. N-body fields are not
        supported.
    w0
        The initial phase-space coordinate, with any batch shape.
    t1
        The final time. A `unxt.Quantity` is converted to the field's units.
    n_renorm
        The number of renormalization intervals, an integer of at least 1.
    k
        The number of exponents, an integer from 1 to 6.
    solver
        The solver. A diffrax scheme runs with the other settings of
        `galax.integrate.default_solver`, which is the default.
    dt0
        Initial step size, needed for constant-step solvers. A plain number is
        in the field's time unit, and a `unxt.Quantity` is converted. Only its
        size is used; the direction of integration sets its sign.

    Returns
    -------
    ts
        The renormalization times, shape ``(*batch, n_renorm)``, in the field's
        time unit.
    lam
        The running estimates, shape ``(*batch, n_renorm, k)``, in the field's
        inverse time unit.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> import galax.coordinates as gc
    >>> import galax.potential as gp
    >>> import galax.dynamics as gd

    A harmonic oscillator is regular, so its exponents tend to zero:

    >>> pot = gp.HarmonicOscillatorPotential(omega=u.Q(0.1, "1/Myr"),
    ...                                      units="galactic")
    >>> w0 = gc.PhaseSpaceCoordinate(q=u.Q([1.0, 0, 0], "kpc"),
    ...                              p=u.Q([0, 0.1, 0], "kpc/Myr"),
    ...                              t=u.Q(0, "Myr"))
    >>> ts, lam = gd.orbit.compute_lyapunov(pot, w0, u.Q(1, "Gyr"),
    ...                                     n_renorm=10, k=6)
    >>> lam.shape
    (10, 6)
    >>> bool(jnp.all(jnp.abs(lam[-1]) < 1e-2))
    True

    """
    # Check and convert the integer arguments before tracing: under
    # `eqx.filter_jit` an array integer would be traced, but `k` and `n_renorm`
    # set array shapes, so they must be Python ints.
    k, n_renorm = _as_int(k, "k"), _as_int(n_renorm, "n_renorm")
    if not 1 <= k <= 6:
        msg = f"k must be between 1 and 6, got {k}."
        raise ValueError(msg)
    if n_renorm < 1:
        msg = f"n_renorm must be at least 1, got {n_renorm}."
        raise ValueError(msg)
    return _compute_lyapunov(
        field, w0, t1, n_renorm=n_renorm, k=k, solver=solver, dt0=dt0
    )


def _as_int(value: Any, name: str, /) -> int:
    """Return ``value`` as a Python int, or raise a clear TypeError."""
    try:
        return operator.index(value)
    except TypeError as err:
        msg = f"{name} must be an integer, got {value!r}."
        raise TypeError(msg) from err


@eqx.filter_jit
def _compute_lyapunov(
    field: AbstractOrbitField | gp.AbstractPotential,
    w0: gc.AbstractPhaseSpaceCoordinate,
    t1: Any,
    /,
    *,
    n_renorm: int,
    k: int,
    solver: dfxtra.AbstractDiffEqSolver | dfx.AbstractSolver | None,
    dt0: Any,
) -> tuple[Float[Array, "*batch n_renorm"], Float[Array, "*batch n_renorm k"]]:
    """Run `compute_lyapunov` with checked integer arguments."""
    thefield, solver, units, dt0 = _prepare(field, solver, dt0)
    t1 = u.ustrip(AllowValue, units["time"], t1)
    q0 = jnp.linalg.qr(jnp.ones((6, k)) + jnp.eye(6, k))[0]

    t0, (x0, v0) = parse_to_t_y(None, w0, ustrip=units)
    batch = x0.shape[:-1]
    t0 = jnp.broadcast_to(t0, batch).reshape(-1)
    x0, v0 = x0.reshape(-1, 3), v0.reshape(-1, 3)
    q0 = q0.astype(x0.dtype)  # the tangent basis has the state's dtype

    def single(t0: Any, x0: Any, v0: Any) -> Any:
        t0 = eqx.error_if(t0, t0 == t1, "t1 must differ from w0.t")
        tis = jnp.linspace(t0, t1, n_renorm + 1)

        def interval(carry: Any, tt: Any) -> Any:
            x, v, q = carry
            y0 = ((x, q[:3]), (v, q[3:]))
            (xs, dxs), (vs, dvs) = _solve_augmented(
                thefield, solver, tt[0], tt[1], y0, dfx.SaveAt(t1=True), dt0
            )
            q, r = jnp.linalg.qr(jnp.concat([dxs[-1], dvs[-1]], axis=0))
            # The carry keeps its dtype, also with a float64 `t1`.
            new = (xs[-1].astype(x.dtype), vs[-1].astype(v.dtype), q.astype(q0.dtype))
            return new, jnp.log(jnp.abs(jnp.diag(r)))

        _, logr = jax.lax.scan(interval, (x0, v0, q0), (tis[:-1], tis[1:]))
        lam = jnp.cumsum(logr, axis=0) / jnp.abs(tis[1:] - t0)[:, None]
        return tis[1:], lam

    ts, lam = jax.vmap(single)(t0, x0, v0)
    return ts.reshape(*batch, n_renorm), lam.reshape(*batch, n_renorm, k)
