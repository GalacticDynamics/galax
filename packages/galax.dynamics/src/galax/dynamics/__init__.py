""":mod:`galax.dynamics`."""

__all__ = [
    # Modules
    "fields",
    "nbody",
    "orbit",
    "plot",
    "streams",
    "examples",
    "integrate",  # TODO: deprecate
    # fields
    "AbstractField",
    "AbstractOrbitField",
    "HamiltonianField",
    "NBodyField",
    # solver
    "AbstractSolver",
    "SolveState",
    "integrate_field",
    # orbit
    "compute_orbit",
    "evaluate_orbit",  # TODO: deprecate
    "Orbit",
    "OrbitSolver",
    # functions
    "specific_angular_momentum",
    "angular_speed",
    "parse_time_specification",
    # ========================
    # Diffraxtra compat
    "DiffEqSolver",
]


from typing import TYPE_CHECKING

from diffraxtra import DiffEqSolver

from . import examples, fields, integrate, nbody, plot
from .fields import AbstractField, AbstractOrbitField, HamiltonianField, NBodyField
from .integrate import evaluate_orbit
from .orbit import AbstractSolver, Orbit, OrbitSolver, compute_orbit
from .setup_package import load_interop_plugins
from galax import streams  # noqa: ICN001
from galax.integrate import SolveState, integrate_field, parse_time_specification
from galax.orbits import angular_speed, specific_angular_momentum

# isort: split
from ._src import experimental  # noqa: F401

# Interoperability with third-party libraries. Importing a registered module is
# what performs its `plum` dispatch registration; entry points let separately
# installed distributions extend `galax.dynamics` without it knowing they exist.
load_interop_plugins("galax.dynamics.interop")

del load_interop_plugins


if not TYPE_CHECKING:  # so type checkers still flag unknown attributes

    def __getattr__(name: str) -> object:
        """Serve the deprecated ``omega`` alias of `angular_speed`."""
        if name != "omega":
            msg = f"module {__name__!r} has no attribute {name!r}"
            raise AttributeError(msg)

        import warnings

        warnings.warn(
            "`omega` is deprecated; use `angular_speed`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return angular_speed
