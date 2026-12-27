"""Leapfrog (velocity Verlet) solver for diffrax.

diffrax has no second-order symplectic solver (`diffrax.LeapfrogMidpoint` is a
second-order multistep method, not a symplectic one). patrick-kidger/diffrax#303 adds
one (Störmer-Verlet) but has stalled, so galax implements it here.
"""

__all__ = ["Leapfrog"]

from collections.abc import Callable
from jaxtyping import ArrayLike, Float, PyTree
from typing import Any, ClassVar, NamedTuple, TypeAlias

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
from diffrax import (
    RESULTS,
    AbstractAdaptiveSolver,
    AbstractTerm,
    LocalLinearInterpolation,
)
from equinox.internal import ω  # noqa: PLC2403

# diffrax doesn't publicly export these; they're type hints only (no runtime
# behavior depends on them), so redeclare as `Any` rather than importing
# diffrax's private `_custom_types` module.
VF: TypeAlias = Any
Args: TypeAlias = Any
BoolScalarLike: TypeAlias = Any
DenseInfo: TypeAlias = Any
RealScalarLike: TypeAlias = Any

_ErrorEstimate: TypeAlias = tuple[Any, Any]


class _EstimateState(NamedTuple):
    """The solver state with the error estimate on."""

    a0: VF  # the force at the step start
    a_prev: VF  # the force at the previous accepted step's start
    k: RealScalarLike  # that step's control (0: no previous step)


# Without the error estimate, the state is the force at the step start alone.
_State: TypeAlias = _EstimateState | VF
_SolverState: TypeAlias = _State | None

Ya: TypeAlias = PyTree[Float[ArrayLike, "?*y"], " Y"]
Yb: TypeAlias = PyTree[Float[ArrayLike, "?*y"], " Y"]


class Leapfrog(AbstractAdaptiveSolver):  # type: ignore[misc]
    """Leapfrog (velocity Verlet) symplectic integrator.

    This is a 2nd order symplectic integration method, also known as
    kick-drift-kick leapfrog or velocity Verlet. Like `diffrax.SemiImplicitEuler`
    it takes two terms and a state ``y = (q, p)``, the first term giving ``dq/dt``
    from ``p`` and the second ``dp/dt`` from ``q``.

    Assuming that:

        q0, p0 = y0

    and:

        f, g = terms

    This method computes the next step as:

        p_half = p0 + h/2 * g(t0, q0)
        q1 = q0 + h * f(t0, p_half)
        p1 = p_half + h/2 * g(t1, q1)

    Each step reuses the previous step's end force ``g(t1, q1)``, so it costs one
    evaluation of ``g``. After a jump in ``jump_ts`` the force is evaluated
    afresh. When resuming a solve from a saved ``solver_state`` after an event or
    a change to ``y``, pass ``made_jump=jnp.array(True)``: with
    ``ConstantStepSize`` a Python ``True`` stays static, so every step would
    evaluate the force afresh. The solver state is the force at the step start,
    the force at the previous accepted step's start and that step's control
    (the first alone with ``error_estimate=False``).

    Each step also estimates its local error, at no extra evaluation of ``g``,
    so it works with an adaptive controller such as `diffrax.PIDController`.
    With ``a = g(t, q)`` along the path and step ``h``, the local errors are, to
    leading order,

        q1 - q(t1) = -h**3/6 f'(p) da/dt
        p1 - p(t1) = h**3/12 d2a/dt2

    with ``f'(p)`` the derivative of ``f`` (1 when ``dq/dt = p``). For a
    nonlinear ``f`` the ``q`` error has a further term in its second
    derivative, which the estimate leaves out.

    The estimate takes ``da/dt`` from ``(a1 - a0) / h`` and ``d2a/dt2`` from a
    second difference with the force at the previous accepted step's start, so
    `error_order` is 3. On the first step, after a jump, and after a step of
    zero length or the other direction, there is no previous force, and the
    estimate of the ``p`` error is ``h/2 (a1 - a0)``, the difference from an
    explicit Euler step. For small ``h`` that is larger than the true error, so
    the controller takes a shorter step than it needs after a restart. With
    `diffrax.ConstantStepSize` nothing reads the estimate, and the states are
    those of the plain step above. But the solver state holds one more force
    than the plain step needs, and a gradient through a checkpointed adjoint
    such as `diffrax.RecursiveCheckpointAdjoint` stores it at every checkpoint.
    With ``error_estimate=False`` the solver keeps only the plain step's force
    and returns no estimate, so an adaptive controller raises. galax's solves
    with fixed steps turn the estimate off (see
    `galax.fields.utils.drop_unread_estimate`). With `diffrax.diffeqsolve`, or
    a `diffraxtra.DiffEqSolver` called on terms instead of a field, pass
    ``error_estimate=False`` yourself for fixed steps.

    With adaptive steps the step size depends on the state, so the solve is no
    longer symplectic: the energy error grows with time instead of staying
    bounded. Use fixed steps when the energy over a long integration matters;
    the how-to guide "How to choose Leapfrog's steps adaptively" compares the
    two.
    Between steps the solution is interpolated linearly, which adds an error of
    order ``h**2`` to saves between steps;
    ``diffrax.ClipStepSizeController(step_ts=ts)`` puts a step on each save time.

    Examples
    --------
    A harmonic oscillator, ``dq/dt = p`` and ``dp/dt = -q``, over one period:

    >>> import diffrax as dfx
    >>> import jax.numpy as jnp
    >>> import galax.fields as gf

    >>> terms = (dfx.ODETerm(lambda t, p, args: p), dfx.ODETerm(lambda t, q, args: -q))
    >>> sol = dfx.diffeqsolve(terms, gf.Leapfrog(), t0=0.0, t1=2 * jnp.pi, dt0=0.01,
    ...                       y0=(jnp.array(1.0), jnp.array(0.0)))
    >>> q1, p1 = sol.ys
    >>> bool(jnp.allclose(q1, 1.0, atol=1e-4)), bool(jnp.allclose(p1, 0.0, atol=1e-2))
    (True, True)

    The same orbit with steps chosen to a tolerance:

    >>> sol = dfx.diffeqsolve(terms, gf.Leapfrog(), t0=0.0, t1=2 * jnp.pi, dt0=0.01,
    ...                       y0=(jnp.array(1.0), jnp.array(0.0)),
    ...                       stepsize_controller=dfx.PIDController(rtol=1e-6,
    ...                                                             atol=1e-6))
    >>> q1, p1 = sol.ys
    >>> bool(jnp.allclose(q1, 1.0, atol=1e-4)), bool(jnp.allclose(p1, 0.0, atol=1e-2))
    (True, True)

    """

    #: Whether to estimate the local error (see above). Without it the solver
    #: state is the force alone, and an adaptive controller raises.
    error_estimate: bool = eqx.field(default=True, static=True, kw_only=True)

    term_structure: ClassVar = (AbstractTerm, AbstractTerm)
    interpolation_cls: ClassVar[Callable[..., LocalLinearInterpolation]] = (
        LocalLinearInterpolation
    )

    def order(self, _: Any) -> int:
        return 2

    def error_order(self, _: Any) -> int:
        return 3

    def init(
        self,
        terms: tuple[AbstractTerm, AbstractTerm],
        t0: RealScalarLike,
        t1: RealScalarLike,
        y0: tuple[Ya, Yb],
        args: Args,
    ) -> _State:
        _, g = terms
        a0 = g.vf(t0, y0[0], args)
        if not self.error_estimate:
            return a0
        c = g.contr(t0, t1)  # floating: a later step stores its control here
        return _EstimateState(a0, a0, jnp.zeros_like(c, jnp.result_type(c, 0.0)))

    def step(
        self,
        terms: tuple[AbstractTerm, AbstractTerm],
        t0: RealScalarLike,
        t1: RealScalarLike,
        y0: tuple[Ya, Yb],
        args: Args,
        solver_state: _SolverState,
        made_jump: BoolScalarLike,
    ) -> tuple[tuple[Ya, Yb], _ErrorEstimate | None, DenseInfo, _State, RESULTS]:
        f, g = terms
        q0, p0 = y0

        # Force at (t0, q0): stored from the last step, or afresh if none.
        # `made_jump` is a static False unless jumps are possible or the caller
        # passed a Python bool.
        if solver_state is None:
            solver_state = self.init(terms, t0, t1, y0, args)
        elif isinstance(solver_state, _EstimateState) != bool(self.error_estimate):
            # A state saved with the other setting: a step with one controller,
            # resumed with another, or passed between diffrax and a galax solve.
            other = not self.error_estimate
            msg = (
                f"Leapfrog(error_estimate={self.error_estimate}) got a solver "
                f"state saved by Leapfrog(error_estimate={other}). galax's solves "
                "with fixed steps turn the estimate off and its adaptive solves "
                "keep it. Save and resume with the same stepsize controller, give "
                "your own diffrax call the setting the galax solve uses (False for "
                "fixed steps), or start the solve afresh."
            )
            raise ValueError(msg)
        if self.error_estimate:
            a0, a_prev, k = solver_state
        else:
            a0 = solver_state
        if made_jump is not False:
            # `unvmap_any`: under vmap, only evaluate if some lane jumped; then
            # every lane takes the fresh force (equal to the stored one when the
            # state is consistent).
            a0 = jax.lax.cond(
                eqxi.unvmap_any(made_jump), lambda: g.vf(t0, q0, args), lambda: a0
            )
            if self.error_estimate:
                k = jnp.where(made_jump, 0, k)  # the previous force is stale

        # Use the terms' control, not ``t1 - t0``: for ``t1 < t0`` diffrax
        # flips time and wraps the terms, and only ``contr`` carries the sign
        # back (GalacticDynamics/galax#963).
        cf, cg = f.contr(t0, t1), g.contr(t0, t1)
        half_cg = (0.5 * cg**ω).ω

        p_half = (p0**ω + g.prod(a0, half_cg) ** ω).ω
        q1 = (q0**ω + f.vf_prod(t0, p_half, args, cf) ** ω).ω
        a1 = g.vf(t1, q1, args)
        p1 = (p_half**ω + g.prod(a1, half_cg) ** ω).ω

        y1 = (q1, p1)
        dense_info = {"y0": y0, "y1": y1}
        if not self.error_estimate:
            return y1, None, dense_info, a1, RESULTS.successful

        # Leading-order local error (class docstring), from the forces at hand.
        # Products go through `g.prod`, which knows how a control (one per
        # orbit, say) broadcasts over the state.
        h = cg
        da = (a1**ω - a0**ω).ω
        # The q error goes through f's derivative, for dq/dt = f(p) other than p.
        _, df = jax.jvp(lambda p: f.vf(t0, p, args), (p_half,), (g.prod(da, -h / 6),))
        q_err = f.prod(df, cf)
        has_prev = h * k > 0  # a previous step of the same direction
        # Safe denominator where there's no previous step, so gradients stay finite.
        coeff = h**2 / jnp.where(has_prev, 6 * (h + k), 1)
        c_da = jnp.where(has_prev, coeff, 0.5 * h)
        c_prev = jnp.where(has_prev, coeff * h / jnp.where(has_prev, k, 1), 0)
        p_err = (g.prod(da, c_da) ** ω - g.prod((a0**ω - a_prev**ω).ω, c_prev) ** ω).ω

        # The control in the stored one's dtype: a state built at a time of
        # another dtype (`OrbitSolver.init` at float32) keeps its structure.
        state = _EstimateState(a1, a0, jnp.asarray(h, jnp.result_type(k)))
        return y1, (q_err, p_err), dense_info, state, RESULTS.successful

    def func(
        self,
        terms: tuple[AbstractTerm, AbstractTerm],
        t0: RealScalarLike,
        y0: tuple[Ya, Yb],
        args: Args,
    ) -> VF:
        f, g = terms
        q0, p0 = y0
        qdot = f.vf(t0, p0, args)
        pdot = g.vf(t0, q0, args)
        return qdot, pdot


Leapfrog.__init__.__doc__ = """**Arguments:**

- `error_estimate`: whether to estimate the local error, for adaptive steps.
"""
