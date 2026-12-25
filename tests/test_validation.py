import numpy as np
import pandas as pd
import pytest

from surveyguard.validation import RuleConfigurationError, validate


def rule(kind, variable="answer", **fields):
    return {"id": kind, "type": kind, "variable": variable, "description": kind, **fields}


def run(data, *rules):
    return validate(data, {"rules": list(rules)})


def test_range_bounds_and_invalid_numeric_values():
    data = pd.DataFrame({"answer": [0, 1, 2, 3, 1.5, "2", True, np.inf, None]})
    result = run(data, rule("range", min=0, min_inclusive=False, max=2, integer=True))
    assert result["checks"].status.tolist() == [
        "failed", "passed", "passed", "failed", "failed", "failed", "failed", "failed", "unevaluable",
    ]
    assert result["summary"].iloc[0][["passed", "failed", "not_applicable", "unevaluable"]].tolist() == [
        2, 6, 0, 1,
    ]


def test_categories_presence_and_position_references():
    data = pd.DataFrame({"answer": ["yes", "other", None, "", True, 1]}, index=[7] * 6)
    original = data.copy(deep=True)
    checks = run(data, rule("categories", values=["yes", True]), rule("required"))["checks"]
    assert checks.status.tolist() == [
        "passed", "failed", "unevaluable", "failed", "passed", "failed",
        "passed", "passed", "failed", "passed", "passed", "passed",
    ]
    assert checks.row_position.tolist() == list(range(6)) * 2
    assert checks.observed_value.iloc[0] == "yes"
    pd.testing.assert_frame_equal(data, original)


def test_conditional_required_and_skip():
    data = pd.DataFrame({"answer": [None, 4, None, 4, None, 4],
                         "eligible": [True, True, False, False, None, None]})
    when = {"column": "eligible", "op": "eq", "value": True}
    checks = run(data, rule("conditional_required", when=when), rule("skip", when=when))["checks"]
    assert checks.status.tolist() == [
        "failed", "passed", "not_applicable", "not_applicable", "unevaluable", "unevaluable",
        "not_applicable", "not_applicable", "passed", "failed", "unevaluable", "unevaluable",
    ]


def test_logic_cross_field_and_three_valued_combinations():
    data = pd.DataFrame({
        "answer": [2, 0, None, None, 2, "2"], "floor": [1] * 6,
        "active": [True, True, False, None, None, True],
    })
    comparison = {"column": "answer", "op": "ge", "other_column": "floor"}
    active = {"column": "active", "op": "eq", "value": True}
    result = run(data, rule("logic", **{"assert": {"and": [active, comparison]}}))
    assert result["checks"].status.tolist() == [
        "passed", "failed", "failed", "unevaluable", "unevaluable", "unevaluable",
    ]
    result = run(data, rule("logic", **{"assert": {"or": [active, comparison]}}))
    assert result["checks"].status.tolist() == [
        "passed", "passed", "unevaluable", "unevaluable", "passed", "passed",
    ]
    result = run(data, rule("logic", when=active, **{"assert": comparison}))
    assert result["checks"].status.tolist() == [
        "passed", "failed", "not_applicable", "unevaluable", "unevaluable", "unevaluable",
    ]


def test_presence_operator_can_make_missingness_explicit():
    data = pd.DataFrame({"answer": [None, "x"]})
    result = run(data, rule("logic", **{"assert": {"column": "answer", "op": "is_missing"}}))
    assert result["checks"].status.tolist() == ["passed", "failed"]


def test_composite_groups_flag_all_observed_members_when_values_disagree():
    data = pd.DataFrame({
        "site": [1, 1, 1, 1, 2, 2, None, 3],
        "home": ["a", "a", "a", "b", "a", "a", "a", "a"],
        "answer": ["x", "y", None, "x", "z", "z", "x", None],
    }, index=[4] * 8)
    result = run(data, rule("group_consistency", group_by=["site", "home"]))
    assert result["checks"].status.tolist() == [
        "failed", "failed", "unevaluable", "unevaluable",
        "passed", "passed", "unevaluable", "unevaluable",
    ]


@pytest.mark.parametrize("bad_rule", [
    rule("range", min=10, max=1),
    rule("range", min=True),
    rule("categories", values=[]),
    rule("skip"),
    rule("logic", **{"assert": {"column": "answer", "op": "evaluate", "value": "x"}}),
    rule("logic", **{"assert": {"or": []}}),
    rule("logic", **{"assert": {"column": "answer", "op": "lt", "other_column": "unknown"}}),
    rule("required", variable="unknown"),
    rule("group_consistency", group_by=["unknown"]),
    rule("group_consistency", group_by=["answer"]),
])
def test_malformed_rules_raise_configuration_error(bad_rule):
    with pytest.raises(RuleConfigurationError, match="Rule at position 0"):
        run(pd.DataFrame({"answer": [1]}), bad_rule)


def test_duplicate_rule_ids_and_empty_data():
    empty = pd.DataFrame({"answer": pd.Series(dtype=float)})
    result = run(empty, rule("required"))
    assert result["checks"].empty
    assert result["summary"].iloc[0][["passed", "failed", "not_applicable", "unevaluable"]].tolist() == [
        0, 0, 0, 0,
    ]
    assert run(empty)["summary"].empty
    with pytest.raises(RuleConfigurationError, match="unique"):
        run(empty, rule("required"), rule("required"))
