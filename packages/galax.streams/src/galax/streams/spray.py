""":mod:`galax.streams.spray`."""

__all__ = [
    # Simulator
    "SpraySimulator",
    "SprayResult",
    "to_mockstream",
    # Modes
    "WholeStream",
    "PerParticle",
    "Copies",
    "SharedTrack",
    # Release schedules
    "Uniform",
    "Times",
    # Release models
    "AbstractKinematicDF",
    "Fardal2015DF",
    "Chen2024DF",
    "sample_releases",
]

from ._src.spray.df import (
    AbstractKinematicDF,
    Chen2024DF,
    Fardal2015DF,
    sample_releases,
)
from ._src.spray.schedule import Times, Uniform
from ._src.spray.simulator import (
    Copies,
    PerParticle,
    SharedTrack,
    SprayResult,
    SpraySimulator,
    WholeStream,
    to_mockstream,
)
