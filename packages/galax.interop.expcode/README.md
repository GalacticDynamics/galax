# galax.interop.expcode

Load [EXP](https://github.com/EXP-code/EXP) basis-function expansions as
[galax](https://github.com/GalacticDynamics/galax) potentials. EXP's basis
caches and coefficient files are read with `h5py`, and the result is an ordinary
galax potential, evaluated in JAX. pyEXP is not needed.

```sh
pip install "galax[interop-expcode]"   # or: pip install galax.interop.expcode
```

```py
import unxt as u
import galax.interop.expcode as gxe

files = dict(cache="halo_cache.h5", model="halo_model.txt", coefs="halo_coefs.h5")

# Coefficients that record their units, as pyEXP writes them after setUnits:
halo = gxe.load_spherical(**files)

# Coefficients from EXP's N-body code, which records no length or mass scale:
units = gxe.exp_units(files["coefs"], length=u.Q(1, "kpc"), mass=u.Q(1e10, "Msun"))
halo = gxe.load_spherical(**files, units=units)

# A disk needs no model file:
disk = gxe.load_cylindrical(cache="disk_cache.h5", coefs="disk_coefs.h5", units=units)
```

See the [galax documentation](https://galax.readthedocs.io) for usage: the
how-to guide "How to load an EXP expansion".
