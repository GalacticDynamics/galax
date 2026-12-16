"""Make an EXP spherical expansion with pyEXP and evaluate it.

Run as ``python _pyexp_reference.py <dir> <scale> <units>`` by
``test_pyexp.py``, with ``<units>`` a JSON list of pyEXP ``setUnits`` rows. It runs in
its own interpreter because pyEXP and gala each load their own OpenMP runtime,
which aborts when both are in one process. Only numpy and pyEXP are imported.

In ``<dir>`` it writes a Hernquist model (``model.txt``), the basis cache EXP
makes from it (``cache.h5``), coefficients from a seeded triaxial particle set
at two times, the second with a moved centre (``coefs.h5``), and EXP's
potential and acceleration at the points in ``points.npy`` for each snapshot
(``fields.npz``).
"""

import json
import pathlib
import sys

import numpy as np
import pyEXP

LMAX, NMAX = 4, 8
TIMES = (0.0, 2.0)
CENTERS = np.array([[0.0, 0.0, 0.0], [0.3, -0.2, 0.1]])


def main(d: pathlib.Path, scale: float, units: list[tuple[str, str, float]]) -> None:
    r = np.geomspace(1e-4, 1e4, 2000)
    rows = np.stack(
        [r, 1 / (2 * np.pi * r * (1 + r) ** 3), r**2 / (1 + r) ** 2, -1 / (1 + r)], -1
    )
    with (d / "model.txt").open("w") as f:
        f.write("! Hernquist, G = M = a = 1\n# r rho M Phi\n")
        f.write(f"{len(r)}\n")
        np.savetxt(f, rows)

    basis = pyEXP.basis.Basis.factory(f"""
id: sphereSL
parameters:
  numr: 400
  rmin: 0.001
  rmax: 1000.0
  Lmax: {LMAX}
  nmax: {NMAX}
  rmapping: 1.0
  scale: {scale}
  modelname: {d / "model.txt"}
  cachename: {d / "cache.h5"}
""")

    rng = np.random.default_rng(1)
    n = 20_000
    s = np.sqrt(rng.uniform(size=n))
    v = rng.normal(size=(3, n))
    pos = (
        s
        / (1 - s)
        * v
        / np.linalg.norm(v, axis=0)
        * [[scale], [0.7 * scale], [0.5 * scale]]
    )
    mass = np.full(n, 1 / n)

    structs = [
        basis.createFromArray(mass, (1 + i / 5) * pos + ctr[:, None], t, ctr)
        for i, (t, ctr) in enumerate(zip(TIMES, CENTERS, strict=True))
    ]
    coefs = pyEXP.coefs.Coefs.makecoefs(structs[0], "halo")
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
        acc.append(basis.getAccel(x, y, z))
    np.savez(d / "fields.npz", pot=np.array(pot), acc=np.array(acc))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), float(sys.argv[2]), json.loads(sys.argv[3]))
