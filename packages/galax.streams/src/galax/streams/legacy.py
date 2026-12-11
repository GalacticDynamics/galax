""":mod:`galax.streams.legacy`.

The old stream simulators. They stay until `galax.streams.spray` has been
benchmarked against them, and are then removed.
"""

__all__ = [
    "MockStreamGenerator",
    "AbstractStreamDF",
    "FardalStreamDF",
    "ChenStreamDF",
    "ProgenitorMassCallable",
    "ConstantMassProtenitor",
    "StreamSimulator",
]

from ._src.legacy.mockstream import MockStreamGenerator
from ._src.legacy.mockstream.df import (
    AbstractStreamDF,
    ChenStreamDF,
    ConstantMassProtenitor,
    FardalStreamDF,
    ProgenitorMassCallable,
)
from ._src.legacy.stream import StreamSimulator
