"""Make an EXP expansion with pyEXP and evaluate it.

Run as ``python _pyexp_reference.py <dir> <kind> <scale> <units>`` by
``test_pyexp.py``, with ``<kind>`` a key of ``KINDS`` and ``<units>`` a JSON list
of pyEXP ``setUnits`` rows. It runs in its own interpreter because pyEXP and gala
each load their own OpenMP runtime, which aborts when both are in one process.
Only h5py, numpy and pyEXP are imported.

In ``<dir>`` it writes the basis cache EXP makes (``cache.h5``; for a sphere
from a Hernquist model, ``model.txt``), coefficients from a seeded
non-axisymmetric particle set at two times, the second with a moved centre
(``coefs.h5``), and EXP's potential and acceleration at the points in
``points.npy`` for each snapshot (``fields.npz``).
"""

import json
import pathlib
import sys

import h5py
import numpy as np
import pyEXP

LMAX, NMAX = 4, 8  # LMAX is a disk's mmax
N = 20_000
TIMES = (0.0, 2.0)
CENTERS = np.array([[0.0, 0.0, 0.0], [0.3, -0.2, 0.1]])

SPHERE = """
id: sphereSL
parameters:
  numr: 400
  rmin: 0.001
  rmax: 1000.0
  Lmax: {lmax}
  nmax: {nmax}
  rmapping: 1.0
  scale: {scale}
  modelname: {d}/model.txt
  cachename: {d}/cache.h5
"""


def sphere(d: pathlib.Path, scale: float, rng: np.random.Generator):
    """Return an ``SLGridSph`` basis and a triaxial Hernquist particle set."""
    r = np.geomspace(1e-4, 1e4, 2000)
    rows = np.stack(
        [r, 1 / (2 * np.pi * r * (1 + r) ** 3), r**2 / (1 + r) ** 2, -1 / (1 + r)], -1
    )
    with (d / "model.txt").open("w") as f:
        f.write("! Hernquist, G = M = a = 1\n# r rho M Phi\n")
        f.write(f"{len(r)}\n")
        np.savetxt(f, rows)

    config = SPHERE.format(lmax=LMAX, nmax=NMAX, scale=scale, d=d)
    basis = pyEXP.basis.Basis.factory(config)
    s = np.sqrt(rng.uniform(size=N))
    v = rng.normal(size=(3, N))
    pos = (
        s
        / (1 - s)
        * v
        / np.linalg.norm(v, axis=0)
        * [[scale], [0.7 * scale], [0.5 * scale]]
    )
    return basis, pos


DISK = """
id: cylinder
parameters:
  acyl: {scale}
  hcyl: {height}
  rcylmax: 20.0
  mmax: {mmax}
  nmax: {nmax}
  ncylodd: 3
  lmaxfid: 16
  nmaxfid: 16
  ncylr: 500
  ncylnx: 128
  ncylny: 128
  {model}
  cachename: {d}/cache.h5
"""

ELLIPTICAL_DISK = """
import math

def disk_density(R, z, phi):
    s = R * math.hypot(math.cos(phi), 2 * math.sin(phi)) / {scale}
    return math.exp(-s - abs(z) / {height}) / {scale}**3
"""


def disk(d: pathlib.Path, scale: float, rng: np.random.Generator, *, elliptical: bool):
    """Return an ``EmpCylSL`` basis and a barred, tilted disk of particles.

    With one azimuthal node (``pnum``, EXP's default) the sine tables equal the
    cosine ones. With more nodes and an elliptical model disk they differ.
    """
    height = 0.1 * scale
    model = "pnum: 1"
    if elliptical:
        code = ELLIPTICAL_DISK.format(scale=scale, height=height)
        (d / "elliptical_disk.py").write_text(code)
        sys.path.insert(0, str(d))
        model = "pnum: 8\n  dtype: python\n  pyname: elliptical_disk"
    config = DISK.format(
        scale=scale, height=height, mmax=LMAX, nmax=NMAX, model=model, d=d
    )
    basis = pyEXP.basis.Basis.factory(config)
    if not elliptical:
        # Up to v7.10.1 a serial EXP stores the R-force in the sine z-force tables
        # (`EmpCylSL::compute_even_odd`). They should be the cosine ones here.
        with h5py.File(d / "cache.h5", "r+") as f:
            for m in range(1, LMAX + 1):
                for n in range(NMAX):
                    z = f[f"Cosine/{m}/{n}/zforceC"][()]
                    f[f"Sine/{m}/{n}/zforceS"][...] = z
        basis = pyEXP.basis.Basis.factory(config)
    R = scale * rng.gamma(2.0, size=N)
    phi = rng.uniform(0, 2 * np.pi, N)
    x, y = R * np.cos(phi), 0.6 * R * np.sin(phi)
    z = height * rng.normal(size=N) + 0.05 * x
    return basis, np.stack([x + 0.3 * y, y, z])


KINDS = {
    "sphere": sphere,
    "disk": lambda *a: disk(*a, elliptical=False),
    "elliptical-disk": lambda *a: disk(*a, elliptical=True),
}


def main(
    d: pathlib.Path, kind: str, scale: float, units: list[tuple[str, str, float]]
) -> None:
    basis, pos = KINDS[kind](d, scale, np.random.default_rng(1))
    mass = np.full(N, 1 / N)

    structs = [
        basis.createFromArray(mass, (1 + i / 5) * pos + ctr[:, None], t, ctr)
        for i, (t, ctr) in enumerate(zip(TIMES, CENTERS, strict=True))
    ]
    coefs = pyEXP.coefs.Coefs.makecoefs(structs[0], "component")
    for c in structs:
        coefs.add(c)
    coefs.setUnits([tuple(row) for row in units])
    coefs.WriteH5Coefs(str(d / "coefs.h5"))

    x, y, z = np.load(d / "points.npy").T
    pot, acc = [], []
    for c in structs:
        basis.set_coefs(c)
        # getFieldsOrigin shifts by the centre like getAccel; the potential is
        # index 5 ("potl").
        pot.append([basis.getFieldsOrigin(*p)[5] for p in zip(x, y, z, strict=True)])
        a = np.array(basis.getAccel(x, y, z))
        if kind != "sphere":
            # Up to v7.10.1 `Cylindrical::computeAccel` adds the torque -dPhi/dphi
            # as if it were the azimuthal force; divide it by R, as the N-body
            # code does.
            dx, dy = x - c.getCoefCenter()[0], y - c.getCoefCenter()[1]
            R = np.hypot(dx, dy)
            e_phi = np.stack([-dy, dx], -1) / R[:, None]
            torque = np.sum(a[:, :2] * e_phi, -1)
            a[:, :2] += (torque / R - torque)[:, None] * e_phi
        acc.append(a)
    np.savez(d / "fields.npz", pot=np.array(pot), acc=np.array(acc))


if __name__ == "__main__":
    main(
        pathlib.Path(sys.argv[1]),
        sys.argv[2],
        float(sys.argv[3]),
        json.loads(sys.argv[4]),
    )
