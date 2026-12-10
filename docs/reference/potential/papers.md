# Potentials from papers

`galax.potential.papers` holds potentials set up as in a published paper. Each
function is named for the paper's DOI: every character that is not a letter or
digit becomes `_`, and the name starts with `doi_`. The function's docstring
describes the paper's model and the parameters it takes.

| Function                    | Paper                                                                                                                                                                      | Returns                                                                                                               |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `doi_10_1093_mnras_stad551` | Koposov, Erkal, Li et al. 2023, MNRAS 521, 4936 ([doi:10.1093/mnras/stad551](https://doi.org/10.1093/mnras/stad551), [arXiv:2211.04495](https://arxiv.org/abs/2211.04495)) | A `TransformedPotential` of `flattened_gnfw_halo`, the paper's Milky Way dark-matter halo with a tilted symmetry axis |
