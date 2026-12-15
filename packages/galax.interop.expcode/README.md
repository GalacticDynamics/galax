# galax.interop.expcode

Load [EXP](https://github.com/EXP-code/EXP) basis-function expansions as
[galax](https://github.com/GalacticDynamics/galax) potentials. EXP's basis
caches and coefficient files are read with `h5py`, and the result is an ordinary
galax potential, evaluated in JAX. pyEXP is not needed.

```sh
pip install "galax[interop-expcode]"   # or: pip install galax.interop.expcode
```

```python
import galax.interop.expcode as gxe

units = gxe.exp_units("halo_coefs.h5", length=u.Q(1, "kpc"), mass=u.Q(1e10, "Msun"))
halo = gxe.load_spherical(
    cache="halo_cache.h5", model="halo_model.txt", coefs="halo_coefs.h5", units=units
)
```
