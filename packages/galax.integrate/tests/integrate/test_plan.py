"""Tests of the order in which a simulation runs its groups."""

import itertools
import json
import re

import numpy as np
import pytest

import galax.integrate as gi

GAL = {"mw": ("lmc", "sgr"), "lmc": ("mw", "sgr"), "sgr": ("mw", "lmc")}
NEEDS = {
    "gd1": ("mw", "lmc", "sgr", "pert"),
    "gcs": ("mw", "lmc"),
    "pert": ("mw", "lmc", "sgr"),
    **GAL,
}
#: The error for something that is not a list of names, without or with the
#: type-checking hook.
NAMES = "(expected names, |Type-check error)"


def lagged() -> gi.Plan:
    """Return a plan that cuts the loop between the MW, the LMC and Sgr."""
    return gi.Plan(
        [("mw", "lmc"), ("sgr",)], lag={("mw", "sgr"), ("lmc", "sgr")}, segments=200
    )


def test_default_order() -> None:
    """Groups that feel each other share a stage, after the stages they need."""
    stages = (("mw", "lmc", "sgr"), ("pert",), ("gd1",), ("gcs",))
    assert gi.Plan.from_graph(NEEDS).stages == stages


def test_names_in_a_stage_keep_the_order_of_the_graph() -> None:
    """A loop is listed as in `needs`, not in the order it was walked."""
    needs = {"a": ("c",), "b": ("a",), "c": ("b",)}
    assert gi.Plan.from_graph(needs).stages == (("a", "b", "c"),)


def test_order_is_static_and_hashable() -> None:
    """The same graph gives the same plan, which can be a static field."""
    needs = {"gcs": ("mw", "lmc"), "mw": ("lmc",), "lmc": ("mw",)}
    plan = gi.Plan.from_graph(needs)
    assert plan.stages == (("mw", "lmc"), ("gcs",))
    assert hash(plan) == hash(gi.Plan.from_graph(dict(needs)))


def test_the_order_of_what_a_group_needs_does_not_matter() -> None:
    """Otherwise a set would give another plan in another process."""
    a = gi.Plan.from_graph({"gcs": ("mw", "lmc"), "mw": (), "lmc": ()})
    b = gi.Plan.from_graph({"gcs": ("lmc", "mw", "mw"), "mw": (), "lmc": ()})
    assert a.stages == (("mw",), ("lmc",), ("gcs",))
    assert a.needs[0] == ("gcs", ("lmc", "mw"))
    assert a == b


def test_a_graph_may_hold_iterators() -> None:
    """A generator can be read only once, and must not lose dependencies."""

    def graph() -> dict:
        return {"gcs": (n for n in ["mw"]), "mw": ()}

    assert gi.Plan.from_graph(graph()).stages == (("mw",), ("gcs",))
    with pytest.raises(ValueError, match="'gcs' needs 'mw'"):
        gi.Plan([("gcs",), ("mw",)]).check(graph())


def test_a_long_chain_of_groups() -> None:
    """The depth of the graph is not limited by Python's recursion limit."""
    names = [f"g{i}" for i in range(1100)]
    needs = {name: (below,) for name, below in itertools.pairwise(names)}
    plan = gi.Plan.from_graph({**needs, names[-1]: ()})
    assert plan.stages == tuple((name,) for name in reversed(names))


@pytest.mark.parametrize("external", [("mw",), {"mw"}])
def test_external_names_are_not_staged(external) -> None:
    """An external name is already done, so it needs no stage."""
    plan = gi.Plan.from_graph({"gcs": ("mw",)}, external=external)
    assert plan.stages == (("gcs",),)


@pytest.mark.parametrize("external", [("mw",), "mw"])
def test_a_simulated_name_cannot_be_external(external) -> None:
    """A name has one source. A string is not a list of names here either."""
    with pytest.raises(ValueError, match="'mw'"):
        gi.Plan.from_graph({"mw": (), "gcs": ("mw",)}, external=external)


@pytest.mark.parametrize(
    ("needs", "match"),
    [
        ({"gcs": ("m31",)}, "m31"),
        ({"gcs": "mw", "mw": ()}, "'mw'"),  # a string instead of a tuple
        # the last one would win, as in a dict
        ([("mw", ()), ("gcs", ("mw",)), ("gcs", ())], "'gcs' is given twice"),
    ],
)
def test_bad_graphs_raise(needs, match) -> None:
    """A name that is nowhere in the graph is an error, not a new group."""
    with pytest.raises(ValueError, match=match):
        gi.Plan.from_graph(needs)


def test_a_malformed_pair_is_named() -> None:
    """The type-checking hook looks at one pair at random, so it may miss this one."""
    with pytest.raises(
        (ValueError, TypeError), match="element #1 has|Type-check error"
    ):
        gi.Plan.from_graph([("mw", ()), ("gcs",)])


@pytest.mark.parametrize(
    ("stages", "match"),
    [
        # needs a later stage
        ([("gcs",), ("mw", "lmc", "sgr"), ("pert",), ("gd1",)], "gcs.*lmc"),
        # splits a loop
        ([("mw", "lmc"), ("sgr",), ("pert",), ("gd1",), ("gcs",)], "sgr"),
        # leaves one out
        ([("mw", "lmc", "sgr"), ("pert",), ("gd1",)], "gcs"),
        # lists one twice
        ([("mw", "lmc", "sgr", "mw"), ("pert",), ("gd1",), ("gcs",)], "mw"),
        # names an unknown group
        ([("mw", "lmc", "sgr"), ("pert",), ("gd1",), ("gcs",), ("m31",)], "m31"),
    ],
)
def test_bad_plans_raise(stages, match) -> None:
    """A plan written by hand must fit the graph."""
    with pytest.raises(ValueError, match=match):
        gi.Plan(stages).check(NEEDS)


def test_a_stage_must_not_be_a_string() -> None:
    """`["mw"]` would otherwise mean the groups "m" and "w"."""
    with pytest.raises(ValueError, match="'mw'"):
        gi.Plan(["mw"])


def test_a_stage_must_not_be_a_set() -> None:
    """Its order would change from one process to the next."""
    with pytest.raises(ValueError, match="order"):
        gi.Plan([{"mw", "lmc"}])


def test_a_stage_must_not_be_empty() -> None:
    """There would be nothing to solve in it."""
    with pytest.raises(ValueError, match="empty"):
        gi.Plan([("mw",), ()])


def test_segments_must_be_an_integer() -> None:
    """A NumPy integer is one, and is saved as one."""
    lag = [("mw", "sgr")]
    plan = gi.Plan([("mw",), ("sgr",)], lag=lag, segments=np.int64(3))
    assert type(plan.segments) is int
    with pytest.raises(TypeError):
        gi.Plan([("mw",), ("sgr",)], lag=lag, segments=2.5)


def test_one_stage_for_everything_is_allowed() -> None:
    """Solving everything together needs no order."""
    gi.Plan([tuple(NEEDS)]).check(NEEDS)


def test_lag_cuts_a_loop() -> None:
    """A lagged pair may need a later stage; the others still may not."""
    lagged().check(GAL)
    only_mw = gi.Plan([("mw", "lmc"), ("sgr",)], lag={("mw", "sgr")}, segments=200)
    with pytest.raises(ValueError, match="'lmc' needs 'sgr'"):
        only_mw.check(GAL)


@pytest.mark.parametrize(
    "kw",
    [
        {"lag": {("mw", "sgr")}},
        {"lag": {("mw", "sgr")}, "segments": 0},
        {"segments": 200},
        {"segments": 0},
    ],
)
def test_lag_and_segments_go_together(kw) -> None:
    """Each one means nothing without the other."""
    with pytest.raises(ValueError, match="segments"):
        gi.Plan([("mw", "lmc"), ("sgr",)], **kw)


@pytest.mark.parametrize(
    ("pair", "match"),
    [
        (("mw", "sgr", "lmc"), "target, source"),
        ({"mw", "sgr"}, "order"),  # a set has none
    ],
)
def test_a_lag_is_a_pair(pair, match) -> None:
    """Anything but a target and a source, in that order, is an error."""
    with pytest.raises(ValueError, match=match):
        gi.Plan([("mw",), ("sgr",)], lag=[pair], segments=10)


def test_a_lag_must_be_in_the_graph() -> None:
    """A lagged pair written the wrong way round is an error."""
    plan = gi.Plan([("mw",), ("gcs",)], lag={("mw", "gcs")}, segments=10)
    with pytest.raises(ValueError, match=re.escape("('mw', 'gcs')")):
        plan.check({"mw": (), "gcs": ("mw",)})


@pytest.mark.parametrize(
    "plan",
    [gi.Plan.from_graph(NEEDS), lagged()],
    ids=["from_graph", "lagged"],
)
def test_save_and_load(plan, tmp_path) -> None:
    """A loaded plan is the saved one, and works in its place as a dict key."""
    plan.save(tmp_path / "plan.json")
    # Files of version 2 hold the graph as a JSON object.
    data = json.loads((tmp_path / "plan.json").read_bytes())
    assert isinstance(data["needs"], dict | None)
    loaded = gi.Plan.load(tmp_path / "plan.json")
    assert loaded == plan
    assert hash(loaded) == hash(plan)


def test_plans_that_differ_are_unequal() -> None:
    """`jax.jit` compares static fields, so every field must count."""
    a = lagged()
    b = gi.Plan(a.stages, lag=a.lag, segments=100)
    assert a != b
    # The lagged pairs have no order, and naming one twice changes nothing.
    assert a == gi.Plan(a.stages, lag=[*a.lag[::-1], a.lag[0]], segments=200)
    assert gi.Plan([("mw",), ("gcs",)]) != gi.Plan([("gcs",), ("mw",)])


def test_a_plan_can_be_rebuilt_from_its_fields() -> None:
    """For example to merge two stages and keep the graph."""
    a = gi.Plan.from_graph(NEEDS)
    b = gi.Plan([tuple(NEEDS)], needs=a.needs)
    assert b.needs == a.needs


def test_loading_into_a_different_graph_raises(tmp_path) -> None:
    """A plan made for one graph is refused by another."""
    gi.Plan.from_graph(NEEDS).save(tmp_path / "plan.json")
    plan = gi.Plan.load(tmp_path / "plan.json")
    plan.check({k: NEEDS[k][::-1] for k in reversed(NEEDS)})  # order is free
    with pytest.raises(ValueError, match="gcs"):
        plan.check({**NEEDS, "gcs": ("mw",)})


def test_unknown_file_version_raises(tmp_path) -> None:
    """A file from a later galax is not read as if it were today's format."""
    (tmp_path / "plan.json").write_text('{"version": 99, "stages": []}')
    with pytest.raises(ValueError, match="99"):
        gi.Plan.load(tmp_path / "plan.json")


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "Expecting value"),
        pytest.param("[" * 100_000, "", id="nested too deeply"),
        ("[]", "JSON object, got list"),
        ('{"stages": []}', "version None"),
        ('{"version": true, "stages": []}', "version True"),
        ('{"version": "2", "stages": []}', "version '2'"),
        ('{"version": 2}', "stages"),
        ('{"version": 2, "stages": [], "stage": []}', "'stage'"),
        ('{"version": 2, "stages": null}', "`stages` cannot be None"),
        ('{"version": 2, "stages": {}}', "`stages` cannot be {}"),
        ('{"version": 2, "stages": [], "lag": {}}', "`lag` cannot be {}"),
        ('{"version": 2, "stages": [], "segments": "3"}', "`segments` cannot be '3'"),
        ('{"version": 2, "stages": [], "segments": true}', "`segments` cannot be True"),
        ('{"version": 2, "stages": [], "needs": []}', r"`needs` cannot be \[\]"),
        ('{"version": 2, "stages": [["mw", 1]]}', "1"),
        (
            '{"version": 2, "stages": [], "needs": {"mw": null}}',
            f"{NAMES}.*None",
        ),
        ('{"version": 2, "stages": [{"mw": 1}]}', "(names in order|Type-check error)"),
        ('{"version": 2, "stages": [], "needs": {"mw": {"lmc": 1}}}', NAMES),
        ('{"version": 2, "stages": [], "needs": {"a": [], "a": []}}', "'a' is given"),
    ],
)
def test_malformed_files_raise(text, match, tmp_path) -> None:
    """The error names the file and what is wrong in it."""
    (tmp_path / "plan.json").write_text(text)
    with pytest.raises(ValueError, match=rf"(?s)plan\.json: .*{match}"):
        gi.Plan.load(tmp_path / "plan.json")
