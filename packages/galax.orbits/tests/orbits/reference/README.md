# Arraydiff reference data

`test_{summaries,pericenters,period}_reference` in `../test_summary.py` diff
galax's orbit summaries of the rosette in that file against
`summary/<test name>.txt` here, to catch drift on every PR. The files hold
galax's own output at 6 significant figures (the default `%g` text format), so
the tolerance is `rtol=1e-5`.

The values are checked against gala by `test_matches_gala*` in the same file.
gala is not a test dependency, so those tests skip unless it is installed. Run
them locally with

```console
uv run --frozen --with gala pytest packages/galax.orbits/tests/orbits/test_summary.py -k gala
```

To regenerate the reference files, from the repository root (see
`packages/galax.potential/tests/unit/potential/builtin/reference/README.md` for
why `-o filterwarnings=` is needed):

```console
uv run --frozen pytest packages/galax.orbits/tests/orbits/test_summary.py \
  -k reference -n 0 -o filterwarnings= \
  --arraydiff-generate-path=packages/galax.orbits/tests/orbits/reference/summary
```
