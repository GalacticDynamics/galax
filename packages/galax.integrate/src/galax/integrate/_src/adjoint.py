"""The adjoint of the default solver.

This is private API.

"""

__all__ = ["ForwardOrDirect"]

from typing import Any, final

import diffrax as dfx
import equinox as eqx
import jax


@final
class ForwardOrDirect(dfx.AbstractAdjoint):  # type: ignore[misc]
    """Solve as `diffrax.ForwardMode`, differentiate as `diffrax.DirectAdjoint`.

    So `jax.jacfwd` and `jax.grad` both work, and a solve without derivatives is
    as fast as with `ForwardMode`.
    """

    def loop(self, **kw: Any) -> Any:
        """Run the solve."""
        # The rest stays constant, so that the compiler can simplify it.
        traced, rest = eqx.partition(kw, lambda x: isinstance(x, jax.core.Tracer))

        def convert(adjoint: dfx.AbstractAdjoint, /) -> Any:
            # A derivative rule sees only its arguments: this makes the traced
            # values that a field or an event closes over part of the function.
            run = lambda kw: adjoint.loop(**eqx.combine(kw, rest))
            return eqx.filter_closure_convert(run, traced)

        return _solve(convert(dfx.ForwardMode()), convert(dfx.DirectAdjoint()), traced)


@eqx.filter_custom_jvp
def _solve(forward: Any, direct: Any, traced: Any, /) -> Any:
    del direct
    return forward(traced)


@_solve.def_jvp  # type: ignore[misc]
def _solve_jvp(primals: Any, tangents: Any) -> Any:
    solve = lambda direct, traced: direct(traced)
    return eqx.filter_jvp(solve, primals[1:], tangents[1:])
