""":mod:`galax.orbits`."""

__all__ = [
    "AbstractOrbit",
    "AbstractOrbitField",
    "HamiltonianField",
    "Orbit",
    "OrbitProblem",
    "OrbitSolver",
    "PhaseSpaceInterpolation",
    "angular_speed",
    "apocenter",
    "circulation",
    "compute_orbit",
    "eccentricity",
    "estimate_period",
    "pericenter",
    "shared_time_out_axes",
    "solve",
    "specific_angular_momentum",
    "zmax",
]

from typing import TYPE_CHECKING

from ._src.api import circulation, compute_orbit
from ._src.base import AbstractOrbit
from ._src.field_base import AbstractOrbitField
from ._src.field_hamiltonian import HamiltonianField
from ._src.interp import PhaseSpaceInterpolation
from ._src.kinematics import angular_speed, specific_angular_momentum
from ._src.orbit import Orbit, shared_time_out_axes
from ._src.solve import OrbitProblem, solve
from ._src.solver import OrbitSolver
from ._src.summary import apocenter, eccentricity, estimate_period, pericenter, zmax
from .setup_package import load_interop_plugins

# Register by import
# isort: split
from . import integrate  # noqa: F401
from ._src import (  # noqa: F401
    circulation as _circulation,
    compute,
    register_dfx,
    register_kinematics,
)
from ._src.plot_helper import ProxyAbstractOrbit

# Register the experimental `integrate_orbit` dispatches
# isort: split
from . import experimental  # noqa: F401

ProxyAbstractOrbit.deliver(AbstractOrbit)

# Interoperability with third-party libraries. Importing a registered module is
# what performs its `plum` dispatch registration; entry points let separately
# installed distributions extend `galax.orbits` without it knowing they exist.
load_interop_plugins("galax.orbits.interop")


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


# Cleanup
del ProxyAbstractOrbit, load_interop_plugins
