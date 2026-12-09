# Arraydiff reference data

`test_koposov_{potential,gradient,density}_reference` in
`../test_doi_10_1093_mnras_stad551.py` diff the Koposov et al. (2023) halo's
potential, gradient and density against
`doi_10_1093_mnras_stad551/<test name>.txt` here, to catch drift. The physics is
checked analytically in the other tests of that file.

The model is the Table 2 oblate halo (`m_nfw=11.22e11 Msun`, `r_s=16.1 kpc`,
`q=0.55`, `gamma=1.27`, `beta=2.97`, `l_max=8`) with the tilted axis
`[0.25, 0.45, 0.85]`, at the five points `X` of the test file, in galactic units
(kpc2 / Myr2, kpc / Myr2, Msun / kpc3). The files were generated at galax commit
`1ddf358d` in float64, and the tolerance (`rtol=1e-5, atol=0`) is the rounded-up
bound on their 6 significant figures.

To regenerate, from the repository root (see `../../builtin/reference/README.md`
for why `-o filterwarnings=` is needed):

```console
uv run --frozen pytest \
  packages/galax.potential/tests/unit/potential/papers/test_doi_10_1093_mnras_stad551.py \
  -k reference -n 0 -o filterwarnings= \
  --arraydiff-generate-path=packages/galax.potential/tests/unit/potential/papers/reference/doi_10_1093_mnras_stad551
```
