"""The matplotlib interop distribution registers itself."""

import subprocess
import sys
from importlib.metadata import entry_points

import pytest


@pytest.mark.parametrize(
    ("group", "value"),
    [
        ("galax.potential.interop", "galax.interop.matplotlib.potential"),
        ("galax.orbits.interop", "galax.interop.matplotlib.orbit"),
    ],
)
def test_declares_its_entry_points(group: str, value: str) -> None:
    """Note the two groups point at *different* modules."""
    eps = {ep.name: ep.value for ep in entry_points(group=group)}
    assert eps.get("matplotlib") == value, f"{group} wrong matplotlib target"


def test_does_not_extend_coordinates() -> None:
    """Matplotlib plots potentials and orbits; it adds no coordinate frames."""
    eps = {ep.name for ep in entry_points(group="galax.coordinates.interop")}
    assert "matplotlib" not in eps


def test_orbit_plot_without_galax_dynamics() -> None:
    """`import galax.orbits` alone registers `Orbit.plot`.

    Runs in a fresh interpreter: this test session has usually imported
    `galax.dynamics` already, which would hide a missing registration.
    """
    code = """
import sys

import matplotlib

matplotlib.use("agg")

import unxt as u
import galax.coordinates as gc
import galax.orbits as go
import galax.potential as gp

pot = gp.KeplerPotential(m_tot=u.Q(1e12, "Msun"), units="galactic")
w0 = gc.PhaseSpacePosition(q=u.Q([8.0, 0, 0], "kpc"), p=u.Q([0, 220.0, 0], "km/s"))
orbit = go.compute_orbit(pot, w0, u.Q([0.0, 10.0], "Myr"))
orbit.plot(x="x", y="y")
assert "galax.dynamics" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603
