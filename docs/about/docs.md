---
description: How to build the galax docs, and where a new feature's docs go.
---

# Writing the docs

The documentation is built by [Zensical](https://zensical.org). Its
[mkdocstrings](https://mkdocstrings.github.io/python/) plugin resolves the links
into other projects' API docs, and the API reference pages will come from the
docstrings through it as each package's pages are added. The configuration is
`zensical.toml` at the root of the repository, and the pages are the Markdown
files under `docs/`.

## Building the docs

Install the docs dependencies with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --group docs --extra plot-matplotlib
```

Build the site into `site/`, failing on any warning, as CI does:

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

`nox -s docs` runs the same build, and `nox -s docs -- --serve` serves it.

The code examples in the pages are tested with the rest of the tests (see
[Running the tests](testing.md)):

```bash
uv run pytest docs
```

## How the docs are organised

The docs follow [Diátaxis](https://diataxis.fr). Every page does one of four
jobs:

| Section                                | Serves        | Answers                   | The reader is                    |
| -------------------------------------- | ------------- | ------------------------- | -------------------------------- |
| [Tutorials](../tutorials/index.md)     | learning      | "Can you teach me to...?" | new, following along             |
| [How-to guides](../how-to/index.md)    | a task        | "How do I...?"            | at work, with a goal             |
| [Explanation](../explanation/index.md) | understanding | "Why...?"                 | thinking, away from the keyboard |
| [Reference](../reference/index.md)     | information   | "What is...?"             | at work, looking one thing up    |

Pages about the project rather than about using `galax`, such as this one, go in
[About](index.md).

To decide where a section goes, ask two questions of it. Does it tell the reader
what to do, or what to know? And is the reader studying, or working? To do and
studying is a tutorial, to do and working is a how-to guide, to know and working
is reference, and to know and studying is explanation. If two sections of a page
give different answers, split the page in two.

## Where a new feature's docs go

| You are adding                                            | Tutorial                                | How-to guide                                         | Explanation                                         | Reference                                                                                                              |
| --------------------------------------------------------- | --------------------------------------- | ---------------------------------------------------- | --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| a public function, class or module                        | only if it is a new reader's first step | `how-to/<task>.md` when there is a task worth naming | `explanation/<topic>.md` for the why and the limits | its docstring, and a page under `reference/api/<package>/` for a new public module                                     |
| a potential from a paper (`galax.potential.papers.doi_*`) |                                         |                                                      |                                                     | a row in [Potentials from papers](../reference/potential/papers.md), and the function's docstring                      |
| a potential kernel module                                 |                                         |                                                      |                                                     | its module docstring; the shared rules stay in the [kernel module contract](../reference/potential/kernel-contract.md) |

The landing pages of the tutorials, how-to, explanation and reference sections
have a "Not yet written" list. When you write one of those pages, take it off
the list, and add the page to `nav` in `zensical.toml`.

## Rules for every page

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
  resolve fails the strict build. Until a package has API pages, write its
  objects as code, `` `galax.potential.NFWPotential` ``.
- Write tutorials and explanation for the newest reader first: someone who knows
  some Python and physics but is new to galactic dynamics or to `galax`. How-to
  guides and reference can assume the basics.
- Write plain sentences. Keep them short, with one idea each, and put a
  condition before the instruction it applies to ("If the orbit is unbound,
  ..."). Where a fact is not known, write `TODO(verify)` rather than guess.
- Use one word for each meaning, the one in the
  [glossary](../reference/glossary.md) where it has one, and one symbol for each
  quantity.
- Quote a runtime or an error only if you measured it. Give it as a bound or a
  test tolerance rather than the number from one run, and say how you measured
  it. A number from a paper cites the paper.
- A page adapted from gala's documentation ends with a line that names and links
  the gala page it came from.
- When you move or rename a page, search the repository for its old path and
  update the links.

## Docstrings

Docstrings are Markdown, with numpy-style sections (`Parameters`, `Returns`,
`Examples`, ...), and follow the page rules above. Use `!!! note` for notes. A
docstring that contains a backslash is a raw string, `r"""..."""`. Some packages
still have reST docstrings; they move to Markdown package by package, and their
API pages are added then.
