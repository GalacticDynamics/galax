"""Compare loaded expansions with pyEXP itself.

pyEXP is not a dependency of galax, so these tests skip unless it is
installed. They run pyEXP in a separate interpreter (`_pyexp_reference.py`),
because pyEXP's OpenMP runtime and gala's abort when loaded into one process.
"""

import importlib.util
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import galax.potential as gp
from galax.interop.expcode import load_spherical

if importlib.util.find_spec("pyEXP") is None:
    pytest.skip("pyEXP is not installed", allow_module_level=True)

TIMES = (0.0, 2.0)  # as in _pyexp_reference.py
# (scale, pyEXP setUnits rows): G = 1 in kpc and 1e10 Msun, and a pyEXP user's
# kpc, Msun and km/s, where G = 4.30091e-6.
RUNS = {
    "G=1": (
        1.0,
        [
            ["length", "kpc", 1],
            ["mass", "Msun", 1e10],
            ["time", "Myr", 4.71483],
            ["G", "none", 1],
        ],
    ),
    "kms": (
        2.0,
        [
            ["length", "kpc", 1],
            ["mass", "Msun", 1],
            ["velocity", "km/s", 1],
            ["G", "mixed", 4.30091e-6],
        ],
    ),
}

# Largest difference over the sample, relative to the largest value on it.
# EXP's side dominates: it interpolates the basis linearly in xi
# (`SLGridSph::get_pot`) and takes forces from a 3-point derivative
# (`SLGridSph::get_force`). Measured at most 5.6e-6 and 2.7e-4 over both runs
# and both snapshots, rounded up; the wrong
# sign for the centre or the force would give differences of order 1.
POT_TOL, ACC_TOL = 1e-5, 5e-4


@pytest.fixture(scope="module", params=list(RUNS))
def run(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> pathlib.Path:
    scale, units = RUNS[request.param]
    d = tmp_path_factory.mktemp("pyexp")
    rng = np.random.default_rng(2)
    r = np.geomspace(0.05 * scale, 20 * scale, 500)
    v = rng.normal(size=(500, 3))
    np.save(d / "points.npy", r[:, None] * v / np.linalg.norm(v, axis=1)[:, None])
    script = pathlib.Path(__file__).with_name("_pyexp_reference.py")
    args = [sys.executable, str(script), str(d), str(scale), json.dumps(units)]
    subprocess.run(args, check=True)  # noqa: S603
    return d


@pytest.mark.parametrize("i", range(len(TIMES)))
def test_matches_pyexp(run: pathlib.Path, i: int) -> None:
    """Potential and acceleration agree with pyEXP at each snapshot.

    The second snapshot has a moved centre, so this also checks its sign, and
    the runs differ in `scale` and $G$.
    """
    pot = load_spherical(
        cache=run / "cache.h5", model=run / "model.txt", coefs=run / "coefs.h5"
    )
    xyz = np.load(run / "points.npy")
    ref = np.load(run / "fields.npz")
    phi = np.asarray(gp.potential(pot, xyz, TIMES[i]))
    acc = np.asarray(gp.acceleration(pot, xyz, TIMES[i]))
    exp_phi, exp_acc = ref["pot"][i], ref["acc"][i]
    assert np.max(np.abs(phi - exp_phi)) <= POT_TOL * np.max(np.abs(exp_phi))
    assert np.max(np.abs(acc - exp_acc)) <= ACC_TOL * np.max(np.abs(exp_acc))
