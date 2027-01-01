# Releasing galax

galax ships as several distributions from one repository. Each has its own
version, its own git tag and its own CD workflow, so any one can be released
alone — but the usual case is a coordinated release of all of them.

## Distributions

| distribution               | tag prefix                   | directory                           |
| -------------------------- | ---------------------------- | ----------------------------------- |
| `galax`                    | `v`                          | repository root                     |
| `galax.actionangle`        | `galax-actionangle-v`        | `packages/galax.actionangle`        |
| `galax.coordinates`        | `galax-coordinates-v`        | `packages/galax.coordinates`        |
| `galax.df`                 | `galax-df-v`                 | `packages/galax.df`                 |
| `galax.dynamics`           | `galax-dynamics-v`           | `packages/galax.dynamics`           |
| `galax.integrate`          | `galax-integrate-v`          | `packages/galax.integrate`          |
| `galax.interop.astropy`    | `galax-interop-astropy-v`    | `packages/galax.interop.astropy`    |
| `galax.interop.expcode`    | `galax-interop-expcode-v`    | `packages/galax.interop.expcode`    |
| `galax.interop.gala`       | `galax-interop-gala-v`       | `packages/galax.interop.gala`       |
| `galax.interop.galpy`      | `galax-interop-galpy-v`      | `packages/galax.interop.galpy`      |
| `galax.interop.matplotlib` | `galax-interop-matplotlib-v` | `packages/galax.interop.matplotlib` |
| `galax.interop.numpyro`    | `galax-interop-numpyro-v`    | `packages/galax.interop.numpyro`    |
| `galax.nbody`              | `galax-nbody-v`              | `packages/galax.nbody`              |
| `galax.orbits`             | `galax-orbits-v`             | `packages/galax.orbits`             |
| `galax.potential`          | `galax-potential-v`          | `packages/galax.potential`          |
| `galax.streams`            | `galax-streams-v`            | `packages/galax.streams`            |

## Release lines

Two branches release independently, and they do **not** share machinery:

| line     | branch            | distributions | how CD fires                  |
| -------- | ----------------- | ------------- | ----------------------------- |
| `v0.1.x` | `versions/v0.1.x` | one (`galax`) | publish a GitHub release      |
| `v0.2.x` | `main`            | sixteen       | the coordinated fan-out below |

`versions/v0.1.x` has one package and no per-package CD workflows, no
`create-package-tags.yml` and no copy of this file. To release from it, tag a
commit on that branch and publish a GitHub release for the tag. Pushing the tag
alone does nothing. Everything below describes `main` only.

## Coordinated release

1. Check `main` is green.
2. Push the coordinator tag: `git tag v0.2.0 && git push upstream v0.2.0`.
3. `create-package-tags.yml` creates and pushes each package's tag, such as
   `galax-df-v0.2.0`, then starts each package's CD workflow with
   `gh workflow run`.
4. Each run builds and inspects its package. Check that all of them started and
   passed.
5. Publish the GitHub release for the coordinator tag. This makes `cd.yml`
   publish `galax` itself to PyPI, so don't do it before the other distributions
   are there (see "What does not work yet").

In the release notes, link
[How to upgrade from galax v0.1](docs/how-to/upgrade-from-v0.1.md). A change
that breaks code written for v0.1 gets a line on that page, not in this file.

## Single-package release

Push only that package's tag:

```sh
git tag galax-interop-gala-v0.2.1
git push upstream galax-interop-gala-v0.2.1
```

The remote must be the one pointing at `GalacticDynamics/galax`. In a direct
clone that is `origin`; in a fork-based checkout `origin` is the fork, and a
release tag pushed there builds nothing.

A tag with a mistyped prefix starts no run, or starts another package's, so
check that the right one started. `validate_tag.py` fails the build if the
version is malformed.

Don't publish a GitHub release for a package tag. `cd.yml` runs on every
published release and would try to publish the root `galax`.

## What does not work yet

- **The per-package CD workflows build; they do not publish.** Publishing needs
  thirty-two trusted publishers (sixteen distributions, each on PyPI and
  TestPyPI), which only the repository owner can create. That is deliberately
  out of scope for the split itself.
- **The coordinator fan-out's dispatch step is untested.** Tags pushed with
  `GITHUB_TOKEN` don't start workflows, so the fan-out starts each CD run with
  `gh workflow run`. The first time, check that every run started.
- **The fan-out can't run twice for one version.** It stops at the first tag
  that exists. If it fails partway, push the missing package tags by hand, and
  start a missing run with `gh workflow run <workflow> --ref <tag>`. When
  publishing is enabled, make sure a run started twice doesn't try to publish
  the same version again.
- **A CD run started by hand on a branch does not validate the tag.** Start it
  on the tag.
- **The root `galax` does not list `galax.df` yet.** A plain `pip install galax`
  gets it through `galax.dynamics`. Publish `galax.df` no later than
  `galax.dynamics`, and add it to the root's dependencies after its first
  release.

## Trusted publishers

**Each distribution needs its own trusted publisher on both PyPI and TestPyPI,
keyed to its own workflow filename.** Thirty-two configurations. A publisher
registered against the wrong filename fails with `invalid-publisher` at publish
time, after the tag exists — so verify one end to end on TestPyPI before tagging
the rest.

| distribution               | workflow filename                 |
| -------------------------- | --------------------------------- |
| `galax`                    | `cd.yml`                          |
| `galax.actionangle`        | `cd-galax-actionangle.yml`        |
| `galax.coordinates`        | `cd-galax-coordinates.yml`        |
| `galax.df`                 | `cd-galax-df.yml`                 |
| `galax.dynamics`           | `cd-galax-dynamics.yml`           |
| `galax.integrate`          | `cd-galax-integrate.yml`          |
| `galax.interop.astropy`    | `cd-galax-interop-astropy.yml`    |
| `galax.interop.expcode`    | `cd-galax-interop-expcode.yml`    |
| `galax.interop.gala`       | `cd-galax-interop-gala.yml`       |
| `galax.interop.galpy`      | `cd-galax-interop-galpy.yml`      |
| `galax.interop.matplotlib` | `cd-galax-interop-matplotlib.yml` |
| `galax.interop.numpyro`    | `cd-galax-interop-numpyro.yml`    |
| `galax.nbody`              | `cd-galax-nbody.yml`              |
| `galax.orbits`             | `cd-galax-orbits.yml`             |
| `galax.potential`          | `cd-galax-potential.yml`          |
| `galax.streams`            | `cd-galax-streams.yml`            |

Each `cd-galax-*.yml` also needs a publish job, like the ones in `cd.yml`.

## Version floors

Distributions depend on each other with floors only, no upper bounds. The
interop packages have the floor `>0.0.3` and the others have none yet. **Give
every one the new version as its floor in the first coordinated release**, and
raise a floor again when a package starts to use something newly added.

## Adding a distribution

1. Add it to the two tables above.
2. Give it a CD workflow, copied from another package's, that calls
   `validate_tag.py` with its name.
3. Create its trusted publishers on PyPI and TestPyPI.
4. Check that its tag glob can't match the root's `v[0-9]*`, and that neither it
   nor an existing package's glob is a prefix of the other. Nothing checks this
   automatically.
