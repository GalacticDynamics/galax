"""`galax.simulation`: simulations of galaxies, clusters and streams.

A simulation is configuration only. Everything that can change between runs,
such as masses, positions and times, is an argument of its methods.
"""

__all__ = ["AbstractSimulation", "Info", "Path", "Plan", "Result", "Span"]

from ._src.base import AbstractSimulation, Info, Path, Result, Span
from ._src.plan import Plan
