"""Make ``summary_gala_refs.npz``: gala's orbit summaries of one sampled orbit.

Run with gala from PyPI, outside the galax environment:

    uvx --python 3.12 --with gala --with numpy python make_summary_gala_refs.py

The orbit is a closed-form rosette with a vertical oscillation, so the test can
rebuild the same samples without gala. ``test_summary.py`` defines the same
``samples``.
"""

import pathlib

import astropy.units as u
import gala
import gala.dynamics as gd
import numpy as np


def samples():
    t = np.linspace(0.0, 100.0, 1001)  # Myr
    R = 8 + 2 * np.cos(1.3 * t)
    phi = 0.7 * t
    z = 1.5 * np.sin(2.1 * t + 0.3)
    return t, np.stack([R * np.cos(phi), R * np.sin(phi), z], axis=-1)  # kpc


t, q = samples()
p = np.gradient(q, t, axis=0)
orbit = gd.Orbit(pos=q.T * u.kpc, vel=p.T * u.kpc / u.Myr, t=t * u.Myr)
peris, peri_times = orbit.pericenter(func=None, return_times=True)
period = orbit.estimate_period()
np.savez(
    pathlib.Path(__file__).parent / "summary_gala_refs.npz",
    gala_version=gala.__version__,
    pericenter=orbit.pericenter().value,
    apocenter=orbit.apocenter().value,
    zmax=orbit.zmax().value,
    eccentricity=orbit.eccentricity(),
    pericenter_approx=orbit.pericenter(approximate=True).value,
    apocenter_approx=orbit.apocenter(approximate=True).value,
    zmax_approx=orbit.zmax(approximate=True).value,
    peris=peris.value,
    peri_times=peri_times.value,
    period=np.array([period[c][0].value for c in ("x", "y", "z")]),
)
