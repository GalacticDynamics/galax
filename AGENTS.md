# Agent guidance for galax

galax is a monorepo: thirteen distributions under `packages/`, each with its own
`src/galax/...` and `tests/`. See [CONTRIBUTING.md](.github/CONTRIBUTING.md) for
how to set up a development environment, run the tests and build the docs.

## Code graph

This repository has a committed graphify knowledge graph at
`graphify-out/graph.json`: every symbol, the links between them, the
architectural hubs, and which subsystem each symbol belongs to. It is built from
the source by tree-sitter, so it is as current as the last commit.

Querying it is cheaper and more accurate than grepping. The rules:

- For any question about this codebase, query the graph **before** your first
  grep, glob or source-file read:

  - `graphify query "<question>"` — a scoped subgraph for a plain-language
    question
  - `graphify explain "<symbol>"` — one symbol and its neighbours
  - `graphify path "<A>" "<B>"` — how two things connect
  - `graphify-out/GRAPH_REPORT.md` — hubs and subsystems, for broad architecture
    review only

  Read source files for the lines a query has already located, not to find them.

- Put this rule in every subagent prompt you write that explores the code. A
  subagent that greps from scratch undoes the point of the graph.
- The graph covers the library source and nothing else: `.graphifyignore` is an
  allowlist of `packages/*/src`. **Tests are not indexed**, so the graph cannot
  say which tests cover a symbol: grep or glob for tests
  (`packages/<dist>/tests` mirrors `packages/<dist>/src`). Benchmarks, scripts,
  docs, READMEs, `pyproject.toml`, CI configuration and anything new at the
  repository root are not in it either. Query the graph for everything under
  `packages/*/src`.
- After changing code, refresh it: `PYTHONHASHSEED=0 graphify update . --force`
  — tree-sitter only, no model call, no network. `--force` keeps your rebuild
  equal to the one the commit hook and CI produce; without it the rebuild is
  incremental and drifts.
- The committed graph is built on **Linux**. On Linux, the commit hook refreshes
  it and you commit the result. On macOS or Windows the hook does not rebuild,
  and a rebuild you run is for querying only: graphify builds a slightly
  different graph there, so committing it would be rewritten by the weekly Linux
  job. Run `git restore graphify-out/graph.json` before you stage, and do not
  stage it. The committed graph then lags code that changed since the last Linux
  build; the weekly job brings it up to date.
- Ignore `built_at_commit` in the graph, and `GRAPH_REPORT.md`'s "built from
  commit … compare to check if the graph is stale". `update` leaves that field
  alone when nothing changed and sets it to the current HEAD whenever it
  rebuilds, so it names whichever commit last rebuilt the graph and is not a
  staleness signal. Do not rebuild on the strength of it.
- Use the pinned release, the one in `.pre-commit-config.yaml`, so your rebuild
  clusters the same way the hook does:
  `uvx --python 3.12 --from graphifyy==0.9.127 graphify ...`.
- `graphify-out/graph.json` is generated. Do not read it directly, do not review
  it in a diff, and do not hand-resolve a conflict in it: rebuild it instead.
- On Linux, a rebuild that rewrites the graph in this checkout is unexpected:
  each distribution's gitignored `_version.py` does not move it, because
  graphify skips gitignored files. An untracked file that git does not ignore
  has landed under `packages/*/src` (find it with
  `git ls-files --others --exclude-standard -- '*.py' '*.pyi'`); delete it, or
  stage the result and commit. It is not a reason to skip the hook.
- Skip the graph only when the task is about the graph tooling itself being
  stale or wrong, or when asked to. An uncommitted or just-rebuilt graph file is
  normal and is not a reason to skip it.
