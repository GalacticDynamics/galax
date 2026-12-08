See the [Scientific Python Developer Guide][spc-dev-intro] for a detailed
description of best practices for developing scientific packages.

[spc-dev-intro]: https://learn.scientific-python.org/development/

# Quick development

The fastest way to start with development is to use nox. If you don't have nox,
you can use `pipx run nox` to run it without installing, or `pipx install nox`.
If you don't have pipx (pip for applications), then you can install with
`pip install pipx` (the only case were installing an application with regular
pip is reasonable). If you use macOS, then pipx and nox are both in brew, use
`brew install pipx nox`.

To use, run `nox`. This will lint and test using every installed version of
Python on your system, skipping ones that are not installed. You can also run
specific jobs:

```console
$ nox -s lint  # Lint only
$ nox -s tests  # Python tests
$ nox -s docs -- --serve  # Build and serve the docs
$ nox -s build  # Make an SDist and wheel
```

Nox handles everything for you, including setting up an temporary virtual
environment for each run.

# Setting up a development environment manually

You can set up a development environment by running:

```bash
python3 -m venv .venv
source ./.venv/bin/activate
pip install -v -e .[dev]
```

If you have the
[Python Launcher for Unix](https://github.com/brettcannon/python-launcher), you
can instead do:

```bash
py -m venv .venv
py -m install -v -e .[dev]
```

# Post setup

You should prepare pre-commit, which will help you by checking that commits pass
required checks:

```bash
pip install pre-commit # or brew install pre-commit on macOS
pre-commit install # Will install a pre-commit hook into the git repo
```

You can also/alternatively run `pre-commit run` (changes only) or
`pre-commit run --all-files` to check even without installing the hook.

# Testing

Use pytest to run the unit checks:

```bash
pytest
```

# Coverage

Use pytest-cov to generate coverage reports:

```bash
pytest --cov=galax
```

# Building docs

You can build the docs using:

```bash
nox -s docs
```

You can see a preview with:

```bash
nox -s docs -- --serve
```

# Pre-commit

This project uses pre-commit for all style checking. While you can run it with
nox, this is such an important tool that it deserves to be installed on its own.
Install pre-commit and run:

```bash
pre-commit run -a
```

to check all files.

# The code graph

`graphify-out/graph.json` is a
[graphify](https://github.com/Graphify-Labs/graphify) map of this repository:
its symbols and the relationships between them. AI assistants query it instead
of grepping, and you can too. Extraction is local tree-sitter parsing — no model
call, and nothing leaves your machine — and every edge is marked `EXTRACTED`
(explicit in the source) or `INFERRED` (resolved by graphify), so you can tell
what was read from what was deduced.

It indexes the library source only: the `src/` tree of each of the eleven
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
`pre-commit run graphify-update`) registers it, so there is nothing to set up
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
- If a rebuild is ever refused because the graph would shrink — you deleted code
  — use `GRAPHIFY_FORCE=1 git commit ...`. It usually just shrinks and says
  nothing.
- If the graph ever conflicts in a merge, rebuild rather than edit it:
  `rm graphify-out/graph.json && PYTHONHASHSEED=0 graphify update . --force && git add graphify-out/graph.json`
  (POSIX shell).
- A changed `graph.json` in a pull request is generated output. It is one line,
  collapsed by GitHub, and is not reviewed.
- The weekly job runs on Linux and brings the graph up to date with commits made
  on macOS or Windows, where the hook does not rebuild; merge the pull request
  it opens. Each distribution generates a gitignored `_version.py` under
  `packages/*/src` when it is installed, and graphify skips gitignored files, so
  a working Linux checkout normally rebuilds the same graph as a fresh clone; if
  yours does not, look for an untracked file that is not ignored with
  `git ls-files --others --exclude-standard -- '*.py' '*.pyi'`.
