import pandas as pd
import pytest

from surveyguard.anonymization import generalize


def test_interval_boundaries_and_unmatched():
    data = pd.DataFrame({"x": [0, 10, 20, None, -1]}, index=[1] * 5)
    rule = {"type": "interval", "variable": "x", "boundaries": [0, 10, 20], "labels": ["a", "b"]}
    with pytest.raises(ValueError, match="unmatched"):
        generalize(data, {"rules": [rule]})
    result = generalize(data, {"rules": [{**rule, "unmatched": "keep"}]})
    assert result["data"].x.iloc[[0, 1, 2, 4]].tolist() == ["a", "b", "b", -1]
    assert result["data"].x.isna().sum() == 1
    assert result["audit"].row_positions.item() == (0, 1, 2)
    assert data.x.iloc[0] == 0 and result["data"].index.equals(data.index)


def test_mapping_hierarchy_coding_and_removal():
    data = pd.DataFrame({"id": [1, 2], "child": ["a", "b"], "parent": ["p", "p"],
                         "label": ["a", None], "top": [4, 8], "bottom": [1, 3], "extra": [0, 0]})
    result = generalize(data, {
        "direct_identifiers": ["id"], "remove_columns": ["extra"], "rules": [
            {"type": "geography", "variable": "child", "hierarchy_column": "parent"},
            {"type": "recode", "variable": "label", "mapping": [["a", "merged"]]},
            {"type": "top_code", "variable": "top", "limit": 6},
            {"type": "bottom_code", "variable": "bottom", "limit": 2},
        ],
    })
    out = result["data"]
    assert out.child.tolist() == ["p", "p"]
    assert out.top.tolist() == [4, 6] and out.bottom.tolist() == [2, 3]
    assert out.label.iloc[0] == "merged" and pd.isna(out.label.iloc[1])
    assert set(out.columns) == set(data.columns) - {"id", "extra"}
    assert result["audit"].changed_cells.tolist() == [2, 1, 1, 1, 2, 2]


@pytest.mark.parametrize("rule", [
    {"type": "interval", "boundaries": [0, 0], "labels": ["a"]},
    {"type": "recode", "mapping": [[1, "a"], [1, "b"]]},
    {"type": "geography", "hierarchy_column": "parent"},
    {"type": "top_code", "limit": True},
])
def test_invalid_generalization(rule):
    data = pd.DataFrame({"x": [1, 1], "parent": ["a", "b"]})
    with pytest.raises(ValueError):
        generalize(data, {"rules": [{"variable": "x", **rule}]})


def test_suppression_merges_classes_and_preserves_existing_missingness():
    from surveyguard.anonymization import suppress_cells

    data = pd.DataFrame({"site": ["a"] * 3 + ["b"] * 2,
                         "group": ["x", "y", None, "z", "z"], "other": range(5)})
    config = {"quasi_identifiers": ["site", "group"], "k": 2, "eligible": ["group"],
              "protected": ["site"], "max_cells": 1}
    result = suppress_cells(data, config)
    assert result["mask"].group.tolist() == [True, False, False, False, False]
    assert result["data"].other.equals(data.other)
    assert result["summary"]["below_k_after"] == 1
    assert result["summary"]["stopping_reason"] == "cell_budget_exhausted"
    assert result["by_variable"].set_index("variable").loc["group", "missing_after"] == 2
    pd.testing.assert_frame_equal(result["data"], suppress_cells(data, config)["data"])
    assert data.group.iloc[0] == "x"


def test_suppression_limits_protection_and_impossible_targets():
    from surveyguard.anonymization import suppress_cells

    data = pd.DataFrame({"x": ["a", "b"], "y": [1, 1]})
    config = {"quasi_identifiers": ["x", "y"], "k": 2, "eligible": ["x"], "max_cells": 2}
    assert suppress_cells(data, config)["summary"]["target_met"]
    for change, reason in [
        ({"max_cells": 0}, "cell_budget_exhausted"),
        ({"per_variable_limits": {"x": 1}}, "no_feasible_improving_move"),
        ({"max_iterations": 0}, "iteration_limit"),
        ({"k": 3}, "k_exceeds_sample"),
    ]:
        result = suppress_cells(data, {**config, **change})
        assert result["summary"]["stopping_reason"] == reason
        assert not result["mask"].to_numpy().any()
    with pytest.raises(ValueError, match="protected"):
        suppress_cells(data, {**config, "protected": ["x"]})


def test_suppression_cost_breaks_competing_moves():
    from surveyguard.anonymization import suppress_cells

    data = pd.DataFrame({"x": ["a", "b", "a"], "y": [1, 1, 2]})
    config = {"quasi_identifiers": ["x", "y"], "k": 2, "eligible": ["x", "y"], "max_cells": 2}
    result = suppress_cells(data, {**config, "costs": {"x": 3, "y": 1}})
    assert result["audit"].variable.tolist() == ["y", "y"]
    assert result["summary"]["below_k_after"] == 1


def test_workflow_candidate_audits_and_assessment_only():
    from surveyguard.anonymization import anonymization_workflow

    data = pd.DataFrame({"id": [1, 2, 3], "x": ["a", "b", "c"], "sensitive": ["m", "n", "m"]})
    config = {"quasi_identifiers": ["x"], "direct_identifiers": ["id"], "k": 2,
              "suppression": {"eligible": ["x"], "max_cells": 2},
              "sensitive": {"attributes": ["sensitive"], "l": 2, "concentration_threshold": .8}}
    result = anonymization_workflow(data, config)
    assert result["status"]["candidate_status"] == "incomplete_candidate"
    assert result["candidate"].columns.tolist() == ["x", "sensitive"]
    assert len(result["candidate"]) == len(data)
    assert result["internal"]["suppression"]["mask"].x.sum() == 2
    assert result["internal"]["sensitive_before"]["exact_pattern"]["summary"].below_l_records.item() == 3
    assert result["candidate"].sensitive.equals(data.sensitive)
    only = anonymization_workflow(data, {**config, "assessment_only": True})
    assert only["candidate"] is None and only["internal"]["suppression"] is None
    assert only["status"]["below_k"] == 3


def test_workflow_target_met_after_global_generalization():
    from surveyguard.anonymization import anonymization_workflow

    data = pd.DataFrame({"id": ["A", "B"], "age": [22, 23], "sensitive": ["x", "y"]})
    result = anonymization_workflow(data, {
        "quasi_identifiers": ["age"], "direct_identifiers": ["id"], "k": 2,
        "generalization": {"rules": [{"type": "interval", "variable": "age",
                                      "boundaries": [20, 30], "labels": ["20s"]}]},
        "sensitive": {"attributes": ["sensitive"], "l": 2, "concentration_threshold": .8},
    })
    assert result["status"]["candidate_status"] == "exact_pattern_target_met"
    assert result["candidate"].age.tolist() == ["20s", "20s"]
    assert result["internal"]["sensitive_after"]["exact_pattern"]["summary"].below_l_records.item() == 0
    assert data.age.tolist() == [22, 23]
