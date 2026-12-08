.. include:: references.txt

*****************
How to contribute
*****************

We welcome contributions from anyone via pull requests on `GitHub
<https://github.com/GalacticDynamics/galax>`_. If you don't feel comfortable modifying or
adding functionality, we also welcome feature requests and bug reports as
`GitHub issues <https://github.com/GalacticDynamics/galax/issues>`_.

Developer documentation
=======================

.. toctree::
    :maxdepth: 1

    testing
    docs

The code graph
==============

``graphify-out/graph.json`` is a `graphify <https://github.com/Graphify-Labs/graphify>`_ map of
this repository: its symbols and the relationships between them. AI assistants query it instead of
grepping, and you can too. Extraction is local tree-sitter parsing -- no model call, and nothing
leaves your machine -- and every edge is marked ``EXTRACTED`` (explicit in the source) or
``INFERRED`` (resolved by graphify), so you can tell what was read from what was deduced.

It indexes the library source only: the ``src/`` tree of each of the eleven distributions. **Tests
are not indexed.** They were the largest part of the graph, and ``packages/<dist>/tests`` mirrors
``packages/<dist>/src``, so grep finds them; the cost is that graphify's "which tests cover this
symbol" lookups find nothing. Docs, benchmarks, scripts, configuration and any new top-level folder
are out too (``.graphifyignore`` is an allowlist).

The graph is committed, and the commit checks rebuild it **on Linux**; the same hook registers the
merge driver that lets two branches which both changed the graph merge cleanly. On macOS and Windows
the hook leaves the graph alone, because graphify builds a slightly different graph on each operating
system and the weekly job, which runs on Linux, would rewrite it back. So the committed graph is
current to the last Linux build, and the weekly job catches up what was committed elsewhere. The first
hook run in a clone (a
commit, or ``pre-commit run graphify-update``) registers it, so there is nothing to set up
beforehand. To query it, install the pinned release:

.. code-block:: bash

    uv tool install --python 3.12 "graphifyy==0.9.127"

Then query it:

.. code-block:: bash

    graphify query "how is a potential's gradient computed"  # a scoped subgraph for a question
    graphify explain "AbstractPotential"                     # one symbol and its neighbours
    graphify path "NFWPotential" "AbstractPotential"         # how two things connect

Day to day:

- On Linux the rebuild runs with your other commit checks. Like a formatter, it rebuilds and stops
  the commit; ``git add graphify-out/graph.json`` and commit again. On macOS and Windows it registers
  the merge driver and does not rebuild. If you rebuild there to query current code, run
  ``git restore graphify-out/graph.json`` before you commit, so your platform's form of the graph
  does not land.
- Commit without rebuilding: ``SKIP=graphify-update git commit ...``. A clone that only ever
  commits that way never registers the merge driver; register it by hand:

  .. code-block:: bash

      PY="$(sed -n '1s/^#!//p' "$(command -v graphify)")"
      git config merge.graphify.name "graphify graph.json union merge"
      git config merge.graphify.driver "\"$PY\" -m graphify merge-driver %O %A %B"

- A conflict in ``graph.json`` from a merge or rebase before this clone's first commit means the
  merge driver was not registered yet (the hook does it): run the three ``git config`` lines above,
  then redo the merge.
- If a rebuild is ever refused because the graph would shrink -- you deleted code -- use
  ``GRAPHIFY_FORCE=1 git commit ...``. It usually just shrinks and says nothing.
- If the graph ever conflicts in a merge, rebuild rather than edit it:
  ``rm graphify-out/graph.json && PYTHONHASHSEED=0 graphify update . --force && git add
  graphify-out/graph.json`` (POSIX shell).
- A changed ``graph.json`` in a pull request is generated output. It is one line, collapsed by
  GitHub, and is not reviewed.
- The weekly job runs on Linux and brings the graph up to date with commits made on macOS or Windows,
  where the hook does not rebuild; merge the pull request it opens. Each distribution generates a
  gitignored ``_version.py`` under ``packages/*/src`` when it is installed, and graphify skips
  gitignored files, so a working Linux checkout normally rebuilds the same graph as a fresh clone. If
  yours does not, look for an untracked file that is not ignored with
  ``git ls-files --others --exclude-standard -- '*.py' '*.pyi'``.
