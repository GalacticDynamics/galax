---
description: Install galax from PyPI or from a clone of the repository.
---

# How to install galax

## With `pip`

To install the latest release from PyPI, use:

```bash
python -m pip install galax
```

The release on PyPI is older than the code on GitHub. The current code is split
into several distributions (`galax.potential`, `galax.orbits`, ...), which are
not on PyPI yet, so install it from source as below.

## From source

Clone the repository from [GitHub](https://github.com/GalacticDynamics/galax)
using `git`:

```bash
git clone https://github.com/GalacticDynamics/galax.git
cd galax
```

Then install it, and the distributions it is made of, with
[uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

`pip` cannot do this step, because it does not read uv's workspace sources, so
it looks for the distributions on PyPI and does not find them.

## Python dependencies

Explicit version requirements are specified in the project
[pyproject.toml](https://github.com/GalacticDynamics/galax/blob/main/pyproject.toml).
uv installs and enforces these versions.

### Optional

Some features need optional extras:

| Extra             | Adds                            |
| ----------------- | ------------------------------- |
| `interop-gala`    | conversions to and from `gala`  |
| `interop-galpy`   | conversions to and from `galpy` |
| `interop-all`     | both of the above               |
| `plot-matplotlib` | plotting with `matplotlib`      |
| `plot-all`        | all plotting backends           |
| `all`             | all of the above                |

With uv, add them with `--extra`, for example `uv sync --extra plot-matplotlib`.
