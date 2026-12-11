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

from ._src.spray import (
    AbstractKinematicDF,
    Chen2024DF,
    Copies,
    Fardal2015DF,
    PerParticle,
    SharedTrack,
    SprayResult,
    SpraySimulator,
    Times,
    Uniform,
    WholeStream,
    sample_releases,
    to_mockstream,
)
