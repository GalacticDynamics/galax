"""Experimental orbit integration."""

__all__ = ["SymplecticSolverT", "integrate_orbit"]

from typing import TypeAlias

import diffrax as dfx

import galax.integrate as gi
from .integrate import integrate_orbit

SymplecticSolverT: TypeAlias = gi.Leapfrog | dfx.SemiImplicitEuler
