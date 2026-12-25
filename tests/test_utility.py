import json

import numpy as np
import pandas as pd
import pytest

from surveyguard.analysis import (
    contingency_table,
    correlations,
    descriptive_statistics,
    linear_regression,
    run_analysis,
    subgroup_statistics,
)
from surveyguard.utility import compare_utility


def test_descriptive_uses_finite_values_and_leaves_input_intact():
    data = pd.DataFrame({"x": [1, 2, 3, np.inf, None]}, index=[4] * 5)
    before = data.copy(deep=True)
    result = descriptive_statistics(data, ["x"]).set_index("statistic")
    assert result.loc["mean", "estimate"] == 2
    assert result.loc["std", "estimate"] == 1
    assert result.n_used.unique().tolist() == [3]
    assert result.estimation.unique().tolist() == ["unweighted"]
    pd.testing.assert_frame_equal(before, data)


def test_subgroup_excludes_missing_keys_and_uses_variable_counts():
    data = pd.DataFrame({"site": ["A", "A", "B", None], "x": [2, None, 6, 100]})
    result = subgroup_statistics(data, ["x"], ["site"])
    means = result[result.statistic.eq("mean")]
    assert means.key.tolist() == [("A", "x"), ("B", "x")]
    assert means.estimate.tolist() == [2, 6]
    assert means.n_rows.tolist() == [2, 1]
    assert means.n_used.tolist() == [1, 1]


def test_pairwise_correlations_and_tied_ranks():
    data = pd.DataFrame({"x": [1, 1, 2, 3], "y": [5, 5, 0, None], "z": [2] * 4})
    result = correlations(data, ["x", "y", "z"], method="spearman")
    assert result.n_used.tolist() == [3, 4, 3]
    assert result.estimate.iloc[0] == pytest.approx(-1)
    assert result.status.tolist() == ["ok", "undefined", "undefined"]
    assert correlations(data, ["x", "y"]).estimate.item() == pytest.approx(-1)


def test_contingency_keeps_configured_zero_cells_and_denominators():
    data = pd.DataFrame({"row": ["A", "A", "B", None], "col": ["x", "y", "x", "x"]})
    result = contingency_table(data, "row", "col", ["A", "B", "C"], ["x", "y"])
    cell = result[result.key.map(lambda key: key == ("A", "x"))].set_index("statistic")
    assert cell.loc["count", "estimate"] == 1
    assert cell.loc["percent", "estimate"] == pytest.approx(100 / 3)
    assert cell.loc["row_percent", "estimate"] == 50
    assert cell.loc["column_percent", "estimate"] == 50
    absent = result[result.key.map(lambda key: key == ("C", "x"))].set_index("statistic")
    assert absent.loc["count", "estimate"] == 0
    assert absent.loc["row_percent", "status"] == "undefined"


def test_ols_fixed_reference_and_rank_loss():
    data = pd.DataFrame({"x": [0, 1, 0, 1, 2], "g": ["A", "A", "B", "B", None],
                         "y": [2, 5, 7, 10, 1]})
    result = linear_regression(data, "y", ["x"], {"g": ["A", "B"]})
    assert result.estimate.tolist() == pytest.approx([2, 3, 5, 1])
    assert result.n_used.tolist() == [4] * 4
    reversed_reference = linear_regression(data, "y", ["x"], {"g": ["B", "A"]})
    assert reversed_reference.estimate.tolist() == pytest.approx([7, 3, -5, 1])
    singular = linear_regression(data.iloc[:2], "y", categorical={"g": ["A", "B"]})
    assert singular.status.unique().tolist() == ["rank_deficient"]


def test_json_conditions_and_utility_unavailable_groups():
    before = pd.DataFrame({"g": ["a", "b", "a", "a"], "eligible": [True, True, False, None],
                           "x": [0, 5, 10, 100]})
    after = before.assign(g=["a", None, "a", "a"], x=[1, 5, 10, 100])
    spec = json.loads(json.dumps({"id": "means", "type": "subgroup",
                                 "parameters": {"columns": ["x"], "group_by": ["g"]},
                                 "when": {"column": "eligible", "op": "eq", "value": True}}))
    single = run_analysis(before, spec)
    assert single.eligible_rows.unique().tolist() == [2]
    assert single.unknown_applicability.unique().tolist() == [1]
    table = compare_utility(before, after, [spec]).query("statistic == 'mean'")
    assert table.change.iloc[0] == 1
    assert pd.isna(table.relative_change_percent.iloc[0])
    assert table.status_after.iloc[1] == "key_absent"
    assert pd.isna(table.change.iloc[1])


def test_empty_and_incompatible_configurations():
    empty = pd.DataFrame({"x": pd.Series(dtype=float)})
    assert descriptive_statistics(empty, ["x"]).status.eq("undefined").all()
    assert linear_regression(empty, "x").status.eq("insufficient_rows").all()
    with pytest.raises(ValueError, match="numerical"):
        descriptive_statistics(pd.DataFrame({"x": ["1"]}), ["x"])
    spec = {"id": "d", "type": "descriptive", "parameters": {"columns": ["x"]}}
    with pytest.raises(ValueError, match="unique"):
        compare_utility(empty, empty, [spec, spec])
