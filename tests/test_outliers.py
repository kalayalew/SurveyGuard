import numpy as np
import pandas as pd
import pytest

from surveyguard.outliers import detect_outliers
from surveyguard.validation import RuleConfigurationError


def test_iqr_fences_and_configurable_threshold():
    data = pd.DataFrame({"x": [1, 2, 3, 4, 7]}, index=[3] * 5)
    result = detect_outliers(data, ["x"])
    findings = result["findings"]
    assert findings.row_position.tolist() == list(range(5))
    assert findings.lower_bound.tolist() == [-1.0] * 5
    assert findings.upper_bound.tolist() == [7.0] * 5
    assert findings.status.tolist() == ["assessed"] * 5
    assert detect_outliers(data, ["x"], threshold=1)["findings"].status.iloc[-1] == "flagged"


def test_modified_z_score_uses_unscaled_mad():
    data = pd.DataFrame({"x": [0, 1, 2, 3, 20]})
    result = detect_outliers(data, ["x"], method="mad")
    findings = result["findings"]
    assert findings.threshold.tolist() == [3.5] * 5
    assert findings.score.iloc[-1] == pytest.approx(0.6744897501960817 * 18)
    assert findings.status.tolist() == ["assessed"] * 4 + ["flagged"]


def test_standard_z_score_uses_sample_sd():
    data = pd.DataFrame({"x": [-1] * 5 + [1] * 5 + [100]})
    result = detect_outliers(data, ["x"], method="zscore")
    findings = result["findings"]
    expected_score = (100 - data.x.mean()) / data.x.std(ddof=1)
    assert findings.threshold.tolist() == [3.0] * 11
    assert findings.score.iloc[-1] == pytest.approx(expected_score)
    assert findings.status.iloc[-1] == "flagged"
    assert detect_outliers(data, ["x"], method="zscore", threshold=4)["summary"].flagged.item() == 0


def test_composite_groups_and_missing_keys():
    data = pd.DataFrame({
        "site": ["a"] * 5 + ["b"] * 5 + ["a", "a"],
        "wave": [1] * 10 + [2, None],
        "x": [1, 2, 3, 4, 20, 100, 101, 102, 103, 104, 10, 1000],
    })
    result = detect_outliers(data, ["x"], group_by=["site", "wave"])
    assert result["findings"].group.iloc[0] == ("a", 1)
    assert result["findings"].loc[lambda f: f.status.eq("flagged"), "row_position"].tolist() == [4]
    assert result["findings"].reason.iloc[-2:].tolist() == [
        "insufficient_observations", "missing_group",
    ]
    summary = result["summary"]
    assert summary.assessed.tolist() == [5, 5, 0, 0]
    assert summary.excluded.tolist() == [0, 0, 0, 1]
    assert summary.unevaluable.tolist() == [0, 0, 1, 0]


def test_log_transform_preserves_observed_values_and_filters_invalid_inputs():
    data = pd.DataFrame({"x": [1, 2, 4, 8, 16, 0, -1, np.inf, None, "2", True]})
    original = data.copy(deep=True)
    result = detect_outliers(data, ["x"], log_transform=True)
    findings = result["findings"]
    assert findings.analysis_value.iloc[:5].tolist() == pytest.approx(np.log([1, 2, 4, 8, 16]))
    assert findings.observed_value.iloc[:7].tolist() == [1, 2, 4, 8, 16, 0, -1]
    assert findings.reason.iloc[5:].tolist() == [
        "nonpositive_for_log", "nonpositive_for_log", "nonfinite_value",
        "missing_value", "non_numeric", "non_numeric",
    ]
    assert findings.upper_bound.iloc[0] == pytest.approx(np.log(64))
    assert result["summary"].excluded.item() == 6
    pd.testing.assert_frame_equal(data, original)


def test_applicability_true_false_and_unknown():
    data = pd.DataFrame({"x": [1, 2, 3, 4, 1000, np.nan], "applies": [True] * 4 + [False, None]})
    when = {"column": "applies", "op": "eq", "value": True}
    result = detect_outliers(data, ["x"], when=when)
    assert result["findings"].reason.iloc[4:].tolist() == ["inapplicable", "unknown_applicability"]
    summary = result["summary"].iloc[0]
    assert summary[["assessed", "excluded", "unevaluable", "flagged"]].tolist() == [4, 1, 1, 0]
    with pytest.raises(RuleConfigurationError):
        detect_outliers(data, ["x"], when={"column": "unknown", "op": "is_present"})


@pytest.mark.parametrize("method,values", [
    ("iqr", [1, 1, 1, 1, 10]),
    ("mad", [1, 1, 2, 1, 10]),
    ("zscore", [0.1] * 5),
])
def test_zero_spread_is_unevaluable_without_fallback(method, values):
    result = detect_outliers(pd.DataFrame({"x": values}), ["x"], method=method)
    assert result["findings"].reason.unique().tolist() == ["zero_spread"]
    assert result["summary"].unevaluable.item() == 5


def test_small_samples_empty_input_and_numerical_overflow():
    data = pd.DataFrame({"x": [1, 2, 3]})
    assert detect_outliers(data, ["x"])["summary"].unevaluable.item() == 3
    assert detect_outliers(data, ["x"], min_observations=3)["summary"].assessed.item() == 3
    empty = detect_outliers(data.iloc[:0], ["x"])
    assert empty["findings"].empty
    assert empty["summary"].observations.item() == 0
    extreme = pd.DataFrame({"x": [-1e308, -1e307, 1e307, 1e308]})
    result = detect_outliers(extreme, ["x"], method="zscore")
    assert result["findings"].reason.unique().tolist() == ["nonfinite_statistics"]


@pytest.mark.parametrize("settings", [
    {"method": "other"}, {"threshold": 0}, {"threshold": np.inf},
    {"min_observations": 1}, {"min_observations": 2.5}, {"log_transform": "yes"},
])
def test_invalid_parameters(settings):
    with pytest.raises(ValueError):
        detect_outliers(pd.DataFrame({"x": [1]}), ["x"], **settings)
