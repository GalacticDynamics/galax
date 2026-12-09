# Arraydiff reference data

`test_koposov_{potential,gradient,density}_reference` in
`../test_doi_10_1093_mnras_stad551.py` return the Koposov et al. (2023) halo's
potential, gradient and density as arrays, and `@pytest.mark.array_compare`
(from `pytest-arraydiff`) diffs them against
`doi_10_1093_mnras_stad551/<test name>.txt` here. They guard against drift. The
physics (Poisson against the closed-form density, the NFW limit, the axis
symmetries) is checked analytically in the other tests of that file.

The model is the Table 2 oblate halo (`m_nfw=11.22e11 Msun`, `r_s=16.1 kpc`,
`q=0.55`, `gamma=1.27`, `beta=2.97`, `l_max=8`) with the tilted axis
`[0.25, 0.45, 0.85]`, at the five points `X` of the test file. The arrays are in
the halo's galactic units (kpc2 / Myr2, kpc / Myr2, Msun / kpc3).

## Provenance

Generated at galax commit `1ddf358d` (galax#1102) with jax 0.8.0, numpy 2.3.5
and pytest-arraydiff 0.6.1, in float64 (the test suite enables x64) on CPU with
`XLA_FLAGS=--xla_cpu_multi_thread_eigen=false`.

## Tolerance

The files hold 6 significant figures (the plugin's `%g` text format), so the
round trip alone costs up to 5e-6 relative. The marker uses `rtol=1e-5, atol=0`,
the rounded-up bound. No element is near zero, so no `atol` is needed.

## Regenerating

Only do this after a change that is meant to move the numbers, and say why in
the PR. Run from the repository root, one `reference_dir` at a time:

```console
XLA_FLAGS=--xla_cpu_multi_thread_eigen=false uv run --frozen pytest \
  packages/galax.potential/tests/unit/potential/papers/test_doi_10_1093_mnras_stad551.py \
  -k reference -n 0 -o filterwarnings= \
  --arraydiff-generate-path=packages/galax.potential/tests/unit/potential/papers/reference/doi_10_1093_mnras_stad551
```

`-o filterwarnings=` is needed because the plugin skips the test after writing
the file, which the repository's `filterwarnings = ["error"]` turns into a
failure. See `../../builtin/reference/README.md` for the details, then update
the commit and versions above.
