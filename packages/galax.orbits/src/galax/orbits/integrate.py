""":mod:`galax.orbits.integrate`."""

__all__ = [
    "evaluate_orbit",
    "Integrator",
    "PhaseSpaceInterpolation",
    "parse_time_specification",
    "InterpolatedPhaseSpaceCoordinate",
]

from typing import TYPE_CHECKING

from ._src.interp import PhaseSpaceInterpolation
from ._src.legacy import (
    Integrator,
    InterpolatedPhaseSpaceCoordinate,
    evaluate_orbit,
)
from galax.integrate import parse_time_specification

if not TYPE_CHECKING:  # so type checkers still flag unknown attributes

    def __getattr__(name: str) -> object:
        """Serve the deprecated ``default_integrator``."""
        if name != "default_integrator":
            msg = f"module {__name__!r} has no attribute {name!r}"
            raise AttributeError(msg)

        import warnings

        warnings.warn(
            "`default_integrator` is deprecated; use `OrbitSolver`.",
            DeprecationWarning,
            stacklevel=2,
        )
        with warnings.catch_warnings():  # one warning, not two
            warnings.simplefilter("ignore", DeprecationWarning)
            return Integrator()
