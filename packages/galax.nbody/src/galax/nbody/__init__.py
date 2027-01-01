"""`galax.nbody`."""

__all__ = [
    "NBodyField",
    "RigidBodyField",
    "ChandrasekharFriction",
    "moving_potential",
    "Component",
    "System",
    "Particles",
    "DirectSum",
    "PallasDirectSum",
    "BarnesHut",
    "PlummerKernel",
    "NewtonianKernel",
    "PlummerP1Kernel",
    "PlummerP2Kernel",
    "SplineKernel",
    "AbstractSofteningKernel",
    "AbstractForceBackend",
    "Sources",
    "Targets",
    "AbstractGradPolicy",
    "Autodiff",
    "StopGrad",
    "NoGrad",
    "total_energy",
    "evolve",
    "check_timestep",
]

from ._src import solve as _solve  # noqa: F401  # adds to `galax.integrate.solve`
from ._src.backend import AbstractForceBackend
from ._src.barnes_hut import BarnesHut
from ._src.diagnostics import total_energy
from ._src.direct import DirectSum
from ._src.evolve import check_timestep, evolve
from ._src.field import NBodyField
from ._src.gradpolicy import AbstractGradPolicy, Autodiff, NoGrad, StopGrad
from ._src.kernels import (
    AbstractSofteningKernel,
    NewtonianKernel,
    PlummerKernel,
    PlummerP1Kernel,
    PlummerP2Kernel,
    SplineKernel,
)
from ._src.moving import moving_potential
from ._src.pallas_direct import PallasDirectSum
from ._src.particles import Sources, Targets
from ._src.rigid import ChandrasekharFriction, RigidBodyField
from ._src.system import Component, Particles, System
