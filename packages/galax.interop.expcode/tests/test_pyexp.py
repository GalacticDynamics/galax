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
from galax.interop.expcode import load_cylindrical, load_spherical

if importlib.util.find_spec("pyEXP") is None:
    pytest.skip("pyEXP is not installed", allow_module_level=True)

TIMES = (0.0, 2.0)  # as in _pyexp_reference.py
# pyEXP setUnits rows: G = 1 in kpc and 1e10 Msun, and a pyEXP user's kpc, Msun
# and km/s, where G = 4.30091e-6.
G1 = [
    ["length", "kpc", 1],
    ["mass", "Msun", 1e10],
    ["time", "Myr", 4.71483],
    ["G", "none", 1],
]
KMS = [
    ["length", "kpc", 1],
    ["mass", "Msun", 1],
    ["velocity", "km/s", 1],
    ["G", "mixed", 4.30091e-6],
]


def make_run(d: pathlib.Path, kind: str, scale: float, units: list) -> pathlib.Path:
    """Run pyEXP in ``d``: a basis of `kind`, its coefficients and its fields."""
    rng = np.random.default_rng(2)
    r = np.geomspace(0.05 * scale, (20 if kind == "sphere" else 10) * scale, 500)
    v = rng.normal(size=(500, 3))
    np.save(d / "points.npy", r[:, None] * v / np.linalg.norm(v, axis=1)[:, None])
    script = pathlib.Path(__file__).with_name("_pyexp_reference.py")
    args = [sys.executable, str(script), str(d), kind, str(scale), json.dumps(units)]
    # EXP looks for a model disk's Python file in the working directory.
    subprocess.run(args, check=True, cwd=d)  # noqa: S603
    return d


def largest_differences(pot, run: pathlib.Path, i: int) -> tuple[float, np.ndarray]:
    """Largest differences from pyEXP over the sample, relative to its largest value.

    For the potential, and for each component of the acceleration.
    """
    xyz = np.load(run / "points.npy")
    ref = np.load(run / "fields.npz")
    exp_phi, exp_acc = ref["pot"][i], ref["acc"][i]
    dphi = np.abs(np.asarray(gp.potential(pot, xyz, TIMES[i])) - exp_phi)
    dacc = np.abs(np.asarray(gp.acceleration(pot, xyz, TIMES[i])) - exp_acc)
    return dphi.max() / np.abs(exp_phi).max(), dacc.max(0) / np.abs(exp_acc).max()


# ---------------------------------------------------------------------------
# Spherical

# EXP's side dominates: it interpolates the basis linearly in xi
# (`SLGridSph::get_pot`) and takes forces from a 3-point derivative
# (`SLGridSph::get_force`). Measured below 6e-6 and 3e-4 over both runs and
# both snapshots, rounded up; the wrong sign for the centre or the force would
# give differences of order 1.
POT_TOL, ACC_TOL = 1e-5, 5e-4


@pytest.fixture(scope="module", params=[(1.0, G1), (2.0, KMS)], ids=["G=1", "kms"])
def sphere(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> pathlib.Path:
    return make_run(tmp_path_factory.mktemp("sphere"), "sphere", *request.param)


@pytest.mark.parametrize("i", range(len(TIMES)))
def test_sphere_matches_pyexp(sphere: pathlib.Path, i: int) -> None:
    """Potential and acceleration agree with pyEXP at each snapshot.

    The second snapshot has a moved centre, so this also checks its sign, and
    the runs differ in `scale` and $G$.
    """
    pot = load_spherical(
        cache=sphere / "cache.h5", model=sphere / "model.txt", coefs=sphere / "coefs.h5"
    )
    dphi, dacc = largest_differences(pot, sphere, i)
    assert dphi <= POT_TOL
    assert dacc.max() <= ACC_TOL


# ---------------------------------------------------------------------------
# Cylindrical

# EXP interpolates its potential and force tables bilinearly, on a 128 x 128 grid
# here, so its side dominates again. Measured below 3e-4 and 6e-3 over both runs
# and both snapshots, rounded up.
DISK_POT_TOL, DISK_ACC_TOL = 5e-4, 1e-2


@pytest.fixture(
    scope="module",
    params=[("disk", 1.0, G1), ("elliptical-disk", 2.0, KMS)],
    ids=["G=1", "kms-elliptical"],
)
def disk(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[pathlib.Path, int]:
    """Return a pyEXP disk, and how many components of its acceleration are right.

    With unequal sine and cosine tables pyEXP's own z-force is wrong, and
    `_pyexp_reference.disk` cannot correct it.
    """
    d = make_run(tmp_path_factory.mktemp("disk"), *request.param)
    return d, 3 if request.param[0] == "disk" else 2


@pytest.mark.parametrize("i", range(len(TIMES)))
def test_disk_matches_pyexp(disk: tuple[pathlib.Path, int], i: int) -> None:
    """As for the sphere, with equal and unequal cosine and sine tables."""
    d, n_acc = disk
    pot = load_cylindrical(cache=d / "cache.h5", coefs=d / "coefs.h5")
    dphi, dacc = largest_differences(pot, d, i)
    assert dphi <= DISK_POT_TOL
    assert dacc[:n_acc].max() <= DISK_ACC_TOL
