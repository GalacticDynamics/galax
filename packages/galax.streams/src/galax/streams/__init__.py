""":mod:`galax.streams`."""

__all__ = ["MockStream", "MockStreamArm", "cluster", "spray", "legacy"]

from . import cluster, legacy, spray
from ._src.mockstream import MockStream, MockStreamArm
