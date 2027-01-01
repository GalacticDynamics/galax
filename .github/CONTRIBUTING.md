# Contributing to galax

We welcome contributions from anyone via pull requests on
[GitHub](https://github.com/GalacticDynamics/galax). If you don't feel
comfortable modifying or adding functionality, we also welcome feature requests
and bug reports as
[GitHub issues](https://github.com/GalacticDynamics/galax/issues).

See the
[Scientific Python Developer Guide](https://learn.scientific-python.org/development/)
for best practices in developing scientific packages.

## Setting up

Clone the repository and install `galax`, all fifteen of its distributions and
the development tools with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/GalacticDynamics/galax.git
cd galax
uv sync --extra all
```

`uv sync` installs the `dev` dependency group, which includes the test and docs
dependencies. `--extra all` adds the interop and plotting distributions, and
with them `gala` and `galpy`. A later `uv sync` without `--extra all` removes
them again. [How to install galax](../docs/how-to/install.md) says why `pip`
cannot install a clone.

The commit checks (formatting, linting, the code graph and more) run with
[prek](https://github.com/j178/prek), a faster `pre-commit`. Install its hook
once:

```bash
uv run prek install
```

and run every check on every file with `uv run prek run -a`.

## Running the tests

The tests run with [pytest](https://docs.pytest.org/). The doctests, in the
docstrings and in the docs pages, run under pytest too, through
[Sybil](https://sybil.readthedocs.io/).

Run all the tests, the way CI does on `main`:

```bash
uv run pytest packages docs tests/repo tests/unit tests/integration
```

Or run one file, or one distribution:

```bash
uv run pytest packages/galax.potential
```

### What CI runs on a pull request

A pull request tests the packages its changes can affect: the ones it touches
and every package built on them. A change in `galax.potential` also tests
`galax.streams`, and a change in `galax.streams` leaves out the tests of
`galax.potential`. The hierarchy comes from the `dependencies` in each
`packages/*/pyproject.toml`, so declaring them is all a new package needs. A
package that another one's tests ask for, or that plugs into it through an entry
point, counts as well. To see what your branch selects, with `upstream` naming
the main repository:

```bash
python .github/scripts/affected_packages.py "$(git merge-base upstream/main HEAD)"
```

The docs pages and `tests/` run on every pull request that is ready for review,
whatever it changes. A draft runs only the formatting, smoke and repository
checks.

Every package is tested when a pull request changes a file outside `packages/`
that they may share, such as `uv.lock`, the root `conftest.py` or a workflow.
Pushes to `main` always test everything. To do that on a pull request, add the
`full-ci` label, which also adds the macOS and Windows jobs.

### Runtime type checking

`galax` annotates its functions with
[jaxtyping](https://docs.kidger.site/jaxtyping/) array types, and
[beartype](https://beartype.readthedocs.io/) can check those annotations as the
code runs, including array shapes. It is switched on from outside `galax`, by
wrapping the first import of `galax` in jaxtyping's import hook:

```python
from jaxtyping import install_import_hook

with install_import_hook("galax", "beartype.beartype"):
    import galax.potential as gp
```

Only modules imported inside the `with` block are checked, so the hook has to
come before any other import of `galax`. To run the tests this way, pass the
same two names to pytest:

```bash
uv run pytest --jaxtyping-packages=galax,beartype.beartype
```

`beartype.claw.beartype_package("galax")` is not a substitute. Today
`galax.coordinates`, and every distribution that imports it, fails to import
under it at one line in `galax.coordinates`, where it breaks plum's `.dispatch`
decorator on class methods, which may hide further problems. It also does not
check array dimensions that must agree across arguments, which jaxtyping's hook
does.

Some calls do fail under the hook today, for example in `galax.potential`, so
expect failures from the full test suite. A failure like that can point at a
wrong annotation, or at a wrong call, and is worth reporting.

### Comparison libraries

Parts of the suite cross-check `galax` against other dynamics packages.
[Setting up](#setting-up) installs `gala` and `galpy`. Tests needing them are
skipped when they are absent, so a bare checkout still passes -- a green run
does **not** mean they were exercised.

`agama` is deliberately _not_ in any dependency list and has to be built by
hand. It is useful for accuracy work on the multipole expansion, where it is the
natural reference. Four things make the usual `pip install agama` fail:

1. Its build imports `numpy` at setup time, which build isolation hides. Install
   `numpy`, `setuptools` and `wheel` first and pass `--no-build-isolation`.
1. It links against `libpython`. Standalone interpreters (uv's, for instance)
   often ship no linkable library, and the build dies with `symbol(s) not found`
   naming `_Py_Initialize`. Its own error message blames an x86_64 interpreter
   on Apple silicon, which is usually wrong -- check `platform.machine()` before
   believing it. A Homebrew Python has a linkable `libpython`.
1. It requires GSL. If GSL came from Homebrew, the compiler probe will not find
   it on its own; put the Homebrew prefix on `CPATH` and `LIBRARY_PATH`.
1. Its `setup.py` asks interactive yes/no questions when a library is missing.
   `pip` gives it no stdin, so it fails with
   `ValueError: No valid response (y/n) was provided` rather than saying what it
   wanted. Build from the unpacked sdist instead, where answers can be piped in.

One more does not fail the build but aborts the test run: agama links against
Homebrew's OpenMP runtime, and galpy's wheel bundles its own. With both loaded
the process dies with
`OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized`.
Build agama without OpenMP -- the comparisons do not need threads -- by hiding
`brew` from `PATH` so its setup cannot find `libomp`, and answer `Y` to
"continue without OpenMP".

Putting those together, from a virtual environment on a Python that has a
linkable `libpython` (on macOS, a Homebrew Python):

```bash
pip install numpy setuptools wheel
pip download --no-deps --no-binary :all: --no-build-isolation agama
tar xzf agama-*.tar.gz && cd agama-*/
printf 'Y\nN\nN\nN\n' | env PATH=/usr/bin:/bin \
    CPATH=<gsl-prefix>/include LIBRARY_PATH=<gsl-prefix>/lib \
    "$VIRTUAL_ENV/bin/python" setup.py build
```

That leaves an importable `agama` package under `build/lib.*`; put that
directory on `PYTHONPATH`. The `N`s decline the optional downloads (Eigen,
CVXOPT, UNSIO), which are not needed for these comparisons.

The agama module is linked against the libpython it was built with, so run the
tests from an environment on that same interpreter. With uv, a second
environment outside the checkout keeps the project's own untouched:

```bash
UV_PROJECT_ENVIRONMENT=<agama venv> uv sync --locked \
    --python <that python> --extra interop-all --group test-all
```

#### Running the agama tests

The agama comparisons carry the `agama` marker and are skipped unless
`--run-agama` is passed -- locally and in CI, whatever `-m` says:

```bash
PYTHONPATH=<agama build dir> UV_PROJECT_ENVIRONMENT=<agama venv> \
    uv run --no-sync pytest --run-agama -m agama \
    packages/galax.potential packages/galax.dynamics \
    packages/galax.actionangle -ra
```

With the flag they still skip, with the reason `requires agama`, when agama is
not importable, so check the `-ra` summary: a green run where they all skipped
compared nothing. The units and precision points below are handled by the tests'
agama fixtures.

Three things to get right when comparing against agama:

- **Units.** `agama.setUnits(mass=1, length=1, velocity=1)` does _not_ give
  $G = 1$; it means one solar mass, one kiloparsec and one km/s, so
  $G \approx 4.3 \times 10^{-6}$. Omit `setUnits` entirely for N-body units with
  $G = 1$. Getting this wrong scales every potential by ~2e5, which looks like a
  catastrophic disagreement rather than a units bug.
- **Precision.** `galax` follows the
  [precision of its inputs](../docs/explanation/precision.md) while agama is
  float64, so a comparison that does not enable x64 measures the dtype, not the
  algorithm. For shallow cusps the float32 floor is ~1e-7, which is one ulp.
  Likewise `agama.orbit` stores trajectories as float32 unless given
  `dtype="float64"`, which caps an orbit comparison at ~5e-8.
- **G.** agama's gravitational constant exceeds astropy's (CODATA 2018) by
  1.49e-10 relative, so closed forms agree to ~1.5e-10, not to machine
  precision. A constant 1.49e-10 offset is this, not a formula difference. Over
  many orbital periods it also drifts the phase (~5e-8 after 20), so orbit
  comparisons give the two libraries the same $GM$.

`agama.Potential(type='Dehnen', ...)` restricts $\gamma$ to $[0, 2]$. For
steeper inner slopes use `type='Spheroid'` with `alpha=1, beta=4`, which is the
same profile with $\gamma$ unrestricted.

## Writing the docs

The documentation is built by [Zensical](https://zensical.org). Its
[mkdocstrings](https://mkdocstrings.github.io/python/) plugin resolves the links
into other projects' API docs, and the API reference pages will come from the
docstrings through it as each package's pages are added. The configuration is
`zensical.toml` at the root of the repository, and the pages are the Markdown
files under `docs/`.

### Building the docs

[Setting up](#setting-up) installs what the docs need. Build the site into
`site/`, failing on any warning, as CI does:

```bash
uv run zensical build --strict
```

`--strict` does not catch a figure block that raises: its traceback goes into
the page. CI also fails when the built site contains one, with
`! grep -rl "&lt;code block:" site/`.

Or serve it at <http://localhost:8000>, rebuilding as you edit:

```bash
uv run zensical serve
```

`uv run nox -s docs` runs the same build, and `uv run nox -s docs -- --serve`
serves it.

To run only the examples in the pages, use `uv run pytest docs`.

### How the docs are organised

The docs follow [Diátaxis](https://diataxis.fr). Every page does one of four
jobs:

| Section                                     | Serves        | Answers                   | The reader is                    |
| ------------------------------------------- | ------------- | ------------------------- | -------------------------------- |
| [Tutorials](../docs/tutorials/index.md)     | learning      | "Can you teach me to...?" | new, following along             |
| [How-to guides](../docs/how-to/index.md)    | a task        | "How do I...?"            | at work, with a goal             |
| [Explanation](../docs/explanation/index.md) | understanding | "Why...?"                 | thinking, away from the keyboard |
| [Reference](../docs/reference/index.md)     | information   | "What is...?"             | at work, looking one thing up    |

Pages about the project rather than about using `galax`, such as the citation
and the authors, go in [About](../docs/about/index.md). Guides for contributors
go in this file.

To decide where a section goes, ask two questions of it. Does it tell the reader
what to do, or what to know? And is the reader studying, or working? To do and
studying is a tutorial, to do and working is a how-to guide, to know and working
is reference, and to know and studying is explanation. If two sections of a page
give different answers, split the page in two.

### Where a new feature's docs go

A PR that adds or changes a public name ships, in the same PR:

- a Markdown docstring with numpy sections and a runnable `Examples` section;
- its API page and its row in its area's table (see
  [API reference pages](#api-reference-pages));
- a line on the package hub, `reference/api/<package>/index.md`, if it adds a
  new area or module;
- an update to every existing page that states behaviour the PR changes.

A PR to a package that is not yet in `docs/reference/api/pages.toml` skips the
API page, the area row and the hub line. They come with the PR that adds the
package to that file.

The tutorial, how-to guide or explanation that the feature needs can come in a
docs PR after the code PR. The code PR adds that page to the "Not yet written"
list of its section's landing page and of the package hub, and the docs PR must
merge before the next release. A new package ships its hub in its first PR.

Every package has these pages:

| Page                                                                                                                     | Required                                                                                                          |
| ------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| the hub, `reference/api/<package>/index.md`: what the package is for, links to all its pages, its "Not yet written" list | always                                                                                                            |
| a page for every public class and function, and an area page for every public area                                       | always; the object pages and the area tables are generated                                                        |
| a runnable `Examples` section in every public docstring                                                                  | always                                                                                                            |
| a tutorial that uses the package's main entry point                                                                      | for the packages a new reader reaches for directly: potential, orbits, streams, actionangle, nbody, df, integrate |
| a how-to guide for each task worth naming                                                                                | for every package with a task a user would search for                                                             |
| explanation of the package's conventions and limits (units, frames, signs, accuracy, what it does not do)                | when the package has any that a user could get wrong                                                              |

The landing pages of the tutorials, how-to, explanation and reference sections
have a "Not yet written" list. When you write one of those pages, take it off
the list, and add the page to `nav` in `zensical.toml`.

### API reference pages

`scripts/gen_api_pages.py` writes one page per public object, and the table on
each area page, from the map in `docs/reference/api/pages.toml`. When you add a
public name, add it to its area in that file, run

```bash
uv run --extra interop-expcode --extra interop-numpyro python scripts/gen_api_pages.py
```

and commit the pages it writes. `tests/repo/test_api_pages.py` fails if a public
name is in no area or a page is out of date; without the `interop-expcode` and
`interop-numpyro` extras it skips that check. An object gets its page once its
docstrings have no reST left and every object it links to has a page; until then
its area table lists it as code. Write each area page's introduction by hand,
above the table markers; the script only rewrites the table. Object pages and
kernel-module pages are not in `nav`; area pages and the hub are, so add a new
area page to `nav` in `zensical.toml`. A public submodule whose objects should
each get a page, like `galax.potential.params`, goes in the package's `modules`
list in `docs/reference/api/pages.toml`; any other public submodule is a kernel
module and gets one page.

A new function in `galax.potential.papers` also gets a row in
[Potentials from papers](../docs/reference/potential/papers.md). A new kernel
module gets its own module docstring; the rules that all kernel modules share
stay in the
[kernel module contract](../docs/reference/potential/kernel-contract.md).

### Rules for every page

- Keep each page to one of the four kinds, and let the title show which: a
  how-to guide's title starts with "How to".
- Give each fact one home. If a value, a default or an explanation already has a
  page, link to it instead of repeating it.
- Make the examples runnable. Write them as ` ```pycon ` blocks with `>>>`
  prompts, and paste the output from a real run. Sybil runs them with the tests.
  To skip a statement, put it in a block of its own with `<!-- skip: next -->`
  on the line before; the marker skips one `>>>` statement, not the whole block.
- Make figures from code. A ` ```python exec="on" html="on" ` block runs when
  the site is built (with
  [markdown-exec](https://pawamoy.github.io/markdown-exec/)) and puts what it
  prints into the page, for example a matplotlib figure saved as SVG. Sybil does
  not collect these blocks, so they need no skip marker.
- Write math as `$...$` inline, and as `$$` on its own lines for a display
  equation.
- Link pages with relative `.md` paths, and objects with autorefs:
  ``[`NFWPotential`][galax.potential.NFWPotential]``. A link that does not
  resolve fails the strict build. Until an object has its API page, write it as
  code, `` `galax.potential.NFWPotential` ``.
- Write tutorials and explanation for the newest reader first: someone who knows
  some Python and physics but is new to galactic dynamics or to `galax`. How-to
  guides and reference can assume the basics.
- Write plain sentences. Keep them short, with one idea each, and put a
  condition before the instruction it applies to ("If the orbit is unbound,
  ..."). Where a fact is not known, write `TODO(verify)` rather than guess.
- Use one word for each meaning, the one in the
  [glossary](../docs/reference/glossary.md) where it has one, and one symbol for
  each quantity.
- Give every tutorial plots. Each step that passes an input to `galax` shows it
  three ways, in content tabs: Arrays, Quantities and Coordinates. All three
  must run.
- Write quantities as `u.Q`, never `u.Quantity`.
- Do not add "adapted from gala" credit lines.
- Quote a runtime or an error only if you measured it. Give it as a bound or a
  test tolerance rather than the number from one run, and say how you measured
  it. A number from a paper cites the paper.
- When you move or rename a page, search the repository for its old path and
  update the links.

### Docstrings

Docstrings are Markdown, with numpy-style sections (`Parameters`, `Returns`,
`Examples`, ...), and follow the page rules above. Use `!!! note` for notes. A
docstring that contains a backslash is a raw string, `r"""..."""`. Some packages
still have reST docstrings; they move to Markdown package by package. Every
source file that still has reST markup is listed in
`tests/repo/rest_docstring_files.txt`, and the list only shrinks:
`tests/repo/test_docstring_markup.py` fails on reST in a file that is not on the
list, and on a listed file that has none left. Write new files in Markdown. To
convert a file, rewrite its reST by hand and remove its line; the test then
names the file until no reST is left in it. A file that moves or is renamed
keeps its line under its new path.

## The code graph

`graphify-out/graph.json` is a
[graphify](https://github.com/Graphify-Labs/graphify) map of this repository:
its symbols and the relationships between them. AI assistants query it instead
of grepping, and you can too. Extraction is local tree-sitter parsing -- no
model call, and nothing leaves your machine -- and every edge is marked
`EXTRACTED` (explicit in the source) or `INFERRED` (resolved by graphify), so
you can tell what was read from what was deduced.

It indexes the library source only: the `src/` tree of each of the fifteen
distributions. **Tests are not indexed.** They were the largest part of the
graph, and `packages/<dist>/tests` mirrors `packages/<dist>/src`, so grep finds
them; the cost is that graphify's "which tests cover this symbol" lookups find
nothing. Docs, benchmarks, scripts, configuration and any new top-level folder
are out too (`.graphifyignore` is an allowlist).

The graph is committed, and the commit checks rebuild it **on Linux**; the same
hook registers the merge driver that lets two branches which both changed the
graph merge cleanly. On macOS and Windows the hook leaves the graph alone,
because graphify builds a slightly different graph on each operating system and
the weekly job, which runs on Linux, would rewrite it back. So the committed
graph is current to the last Linux build, and the weekly job catches up what was
committed elsewhere. The first hook run in a clone (a commit, or
`uv run prek run graphify-update`) registers it, so there is nothing to set up
beforehand. To query it, install the pinned release:

```bash
uv tool install --python 3.12 "graphifyy==0.9.127"
```

Then query it:

```bash
graphify query "how is a potential's gradient computed"  # a scoped subgraph for a question
graphify explain "AbstractPotential"                     # one symbol and its neighbours
graphify path "NFWPotential" "AbstractPotential"         # how two things connect
```

Day to day:

- On Linux the rebuild runs with your other commit checks. Like a formatter, it
  rebuilds and stops the commit; `git add graphify-out/graph.json` and commit
  again. On macOS and Windows it registers the merge driver and does not
  rebuild. If you rebuild there to query current code, run
  `git restore graphify-out/graph.json` before you commit, so your platform's
  form of the graph does not land.
- Commit without rebuilding: `SKIP=graphify-update git commit ...`. A clone that
  only ever commits that way never registers the merge driver; register it by
  hand:

  ```bash
  PY="$(sed -n '1s/^#!//p' "$(command -v graphify)")"
  git config merge.graphify.name "graphify graph.json union merge"
  git config merge.graphify.driver "\"$PY\" -m graphify merge-driver %O %A %B"
  ```

- A conflict in `graph.json` from a merge or rebase before this clone's first
  commit means the merge driver was not registered yet (the hook does it): run
  the three `git config` lines above, then redo the merge.
- If the graph ever conflicts in a merge, rebuild rather than edit it:
  `rm graphify-out/graph.json && PYTHONHASHSEED=0 graphify update . --force && git add graphify-out/graph.json`
  (POSIX shell).
- A changed `graph.json` in a pull request is generated output. It is one line,
  collapsed by GitHub, and is not reviewed.
- The weekly job runs on Linux and brings the graph up to date with commits made
  on macOS or Windows, where the hook does not rebuild; merge the pull request
  it opens. Each distribution generates a gitignored `_version.py` under
  `packages/*/src` when it is installed, and graphify skips gitignored files, so
  a working Linux checkout normally rebuilds the same graph as a fresh clone. If
  yours does not, look for an untracked file that is not ignored with
  `git ls-files --others --exclude-standard -- '*.py' '*.pyi'`.
