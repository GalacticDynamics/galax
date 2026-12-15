"""Compare loaded expansions with pyEXP itself.

pyEXP is not a dependency of galax, so these tests skip unless it is
installed. They run pyEXP in a separate interpreter (`_pyexp_reference.py`),
because pyEXP's OpenMP runtime and gala's abort when loaded into one process.
"""

import importlib.util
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

# Largest difference over the sample, relative to the largest value on it.
# EXP's side dominates: it interpolates the basis linearly in xi
# (`SLGridSph::get_pot`) and takes forces from a 3-point derivative
# (`SLGridSph::get_force`). Measured 5.3e-6 and 2.4e-4, rounded up; the wrong
# sign for the centre or the force would give differences of order 1.
POT_TOL, ACC_TOL = 1e-5, 5e-4


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    d = tmp_path_factory.mktemp("pyexp")
    rng = np.random.default_rng(2)
    r = np.geomspace(0.05, 20, 500)
    v = rng.normal(size=(500, 3))
    np.save(d / "points.npy", r[:, None] * v / np.linalg.norm(v, axis=1)[:, None])
    script = pathlib.Path(__file__).with_name("_pyexp_reference.py")
    subprocess.run([sys.executable, str(script), str(d)], check=True)  # noqa: S603
    return d


@pytest.mark.parametrize("i", range(len(TIMES)))
def test_matches_pyexp(run: pathlib.Path, i: int) -> None:
    """Potential and acceleration agree with pyEXP at each snapshot.

    The second snapshot has a moved centre, so this also checks its sign.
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
