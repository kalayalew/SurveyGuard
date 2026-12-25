import pandas as pd
import pytest

from surveyguard.disclosure_risk import (
    assess_k_anonymity,
    identify_equivalence_classes,
    qi_sensitivity,
    suggest_identifying_variables,
    wildcard_compatibility,
)


def test_class_sizes_uniqueness_and_reciprocal_risk():
    data = pd.DataFrame({"geo": ["a", "a", "a", "b", "b", "a"],
                         "age": [35, 35, 35, 40, 40, 40]}, index=[9] * 6)
    original = data.copy(deep=True)
    result = assess_k_anonymity(data, ["geo", "age"], 3)
    records, summary = result["records"], result["summary"].iloc[0]
    assert records.row_position.tolist() == list(range(6))
    assert records.class_size.tolist() == [3, 3, 3, 2, 2, 1]
    assert records.sample_risk_proxy.tolist() == pytest.approx([1 / 3] * 3 + [0.5] * 2 + [1])
    assert summary[["class_count", "sample_unique_count", "below_k_count"]].tolist() == [3, 1, 3]
    assert summary.sample_unique_percent == pytest.approx(100 / 6)
    assert summary.below_k_percent == 50
    assert summary.average_sample_risk_proxy == 0.5
    assert summary.maximum_sample_risk_proxy == 1
    assert result["distribution"].to_dict("records") == [
        {"class_size": 1, "class_count": 1, "record_count": 1},
        {"class_size": 2, "class_count": 1, "record_count": 2},
        {"class_size": 3, "class_count": 1, "record_count": 3},
    ]
    assert result["classes"].representative_row_position.tolist() == [0, 3, 5]
    pd.testing.assert_frame_equal(data, original)


def test_k_boundary():
    data = pd.DataFrame({"group": ["a", "a", "b", "b", "b"]})
    result = assess_k_anonymity(data, ["group"], k=2)["summary"].iloc[0]
    assert result.below_k_count == 0 and result.meets_k_among_assessed
    result = assess_k_anonymity(data, ["group"], k=6)["summary"].iloc[0]
    assert result.below_k_percent == 100 and not result.meets_k_among_assessed


def test_missing_patterns_and_complete_case_denominators():
    data = pd.DataFrame({"key": pd.Series([1, "1", None, pd.NA, 1], dtype=object),
                         "flag": ["a", "a", "a", "a", None]})
    exact = assess_k_anonymity(data, ["key", "flag"], 2)
    assert exact["records"].class_size.tolist() == [1, 1, 2, 2, 1]
    assert exact["summary"].incomplete_records.item() == 3
    assert exact["summary"].sample_unique_percent.item() == 60
    complete = assess_k_anonymity(data, ["key", "flag"], 2, missing="complete_case")
    assert complete["records"].assessed.tolist() == [True, True, False, False, False]
    assert complete["records"].loc[2:, "sample_risk_proxy"].isna().all()
    assert complete["summary"].sample_unique_percent.item() == 100
    assert complete["summary"].excluded_records.item() == 3


def test_constant_and_entirely_missing_qis():
    data = pd.DataFrame({"always": [10, 10], "empty": [None, None]})
    assert identify_equivalence_classes(data, ["always", "empty"])["records"].class_size.tolist() == [2, 2]
    result = assess_k_anonymity(data, ["empty"], 2, missing="complete_case")["summary"].iloc[0]
    assert result.assessed_records == 0 and result.incomplete_records == 2
    assert pd.isna(result.below_k_percent) and pd.isna(result.average_sample_risk_proxy)
    assert result.meets_k_among_assessed is None


def test_sensitivity_explicit_sets_and_leave_one_out():
    data = pd.DataFrame({"geo": ["a", "a", "b", "b"], "age": [20, 21, 20, 21]})
    result = qi_sensitivity(data, [["geo"], ["geo", "age"]], [2, 3], leave_one_out=True)
    summary = result["summary"]
    assert summary.k.tolist() == [2, 3] * 3
    assert summary.sample_unique_count.tolist() == [0, 0, 4, 4, 0, 0]
    assert set(result["leave_one_out"].removed_variable) == {"age", "geo"}
    assert result["distribution"].record_count.sum() == 12


def test_wildcard_compatibility_is_not_transitive():
    data = pd.DataFrame({"x": ["a", None, "b", "a", None], "y": [1, 1, 1, 2, None]})
    result = wildcard_compatibility(data, ["x", "y"])
    assert result["records"].compatibility_count_including_self.tolist() == [3, 4, 3, 2, 5]
    assert result["summary"].missingness_patterns.item() == 3
    assert "class_size" not in result["records"]
    assert "sample_risk_proxy" not in result["records"]


def test_suggestions_distinguish_name_pattern_and_value_signals():
    data = pd.DataFrame({
        "respondentId": ["A0001", "A0002", "A0003"],
        "age": [40, 40, 41],
        "measurement": [1.25, 7.5, 1.5],
        "empty": [None, None, None],
    })
    result = suggest_identifying_variables(data).set_index("variable")
    assert result.loc["respondentId", "suggestion"] == "review_as_possible_direct_identifier"
    assert "identifier_like_text_pattern" in result.loc["respondentId", "reasons"]
    assert result.loc["age", "reasons"] == ("quasi_identifier_name_hint",)
    assert result.loc["measurement", "reasons"] == ("high_sample_uniqueness",)
    assert result.loc["empty", "suggestion"] == "no_heuristic_signal"


@pytest.mark.parametrize("k", [0, -1, 1.0, True, "2"])
def test_invalid_k(k):
    with pytest.raises(ValueError, match="positive integer"):
        assess_k_anonymity(pd.DataFrame({"x": [1]}), ["x"], k)


def test_invalid_configurations_and_empty_data():
    empty = pd.DataFrame({"x": pd.Series(dtype="float64")})
    with pytest.raises(KeyError, match="Unknown columns"):
        identify_equivalence_classes(empty, ["unknown"])
    with pytest.raises(ValueError, match="select"):
        identify_equivalence_classes(empty, [])
    with pytest.raises(ValueError, match="repeated labels"):
        identify_equivalence_classes(empty, ["x", "x"])
    with pytest.raises(ValueError, match="missing must be"):
        identify_equivalence_classes(empty, ["x"], missing="wildcard")
    with pytest.raises(ValueError, match="one QI subset"):
        qi_sensitivity(empty, [], [2])
    result = assess_k_anonymity(empty, ["x"], 2)
    assert result["classes"].empty and result["records"].empty and result["distribution"].empty
    assert result["summary"].assessed_records.item() == 0
    assert pd.isna(result["summary"].sample_unique_percent.item())
    assert wildcard_compatibility(empty, ["x"])["records"].empty


def test_post_comparison_uses_common_positions_and_distinct_missing_policies():
    from surveyguard.disclosure_risk import compare_disclosure_risk

    before = pd.DataFrame({"x": [10, 11, 20, None]})
    after = pd.DataFrame({"band": ["a", "a", None, None]})
    mask = pd.DataFrame({"band": [False, False, True, False]})
    result = compare_disclosure_risk(before, after, {"x": "band"}, 2, suppression_mask=mask)
    report = result["summary"].set_index(["cohort", "missing_policy", "stage"])
    assert report.loc[("available", "exact_pattern", "transformed"), "below_k_count"] == 0
    assert report.loc[("available", "complete_case", "transformed"), "assessed_records"] == 2
    assert report.loc[("common_complete", "complete_case", "original"), "assessed_records"] == 2
    assert result["missingness"].suppressed_cells.item() == 1
    records = result["compatibility"]["records"]
    assert records.compatibility_count_including_self.tolist() == [3, 3, 4, 2]
    assert records.visible_pattern_size.tolist() == [2, 2, 1, 1]
    with pytest.raises(ValueError, match="original missing"):
        compare_disclosure_risk(before, after, {"x": "band"}, 2,
                                suppression_mask=pd.DataFrame({"band": [False, False, False, True]}))


def test_unchanged_comparison_and_unpaired_samples():
    from surveyguard.disclosure_risk import compare_disclosure_risk

    data = pd.DataFrame({"x": ["a", "a", "b"]})
    same = compare_disclosure_risk(data, data, {"x": "x"}, 2)["summary"]
    assert same.below_k_count.tolist() == [1] * 8
    with pytest.raises(ValueError, match="same rows"):
        compare_disclosure_risk(data, data.iloc[:2], {"x": "x"}, 2)
    unequal = compare_disclosure_risk(data, data.iloc[:2], {"x": "x"}, 2, paired=False)
    assert unequal["summary"].total_records.tolist() == [3, 2, 3, 2]


@pytest.mark.parametrize("mask", [
    pd.DataFrame({"x": [True, False]}), pd.DataFrame({"x": [0, 0]}),
    pd.DataFrame({"x": [False, False]}, index=[1, 2]),
])
def test_suppression_diagnostic_rejects_invalid_masks(mask):
    from surveyguard.disclosure_risk import suppression_compatibility

    with pytest.raises(ValueError, match="mask"):
        suppression_compatibility(pd.DataFrame({"x": [1, None]}), ["x"], mask, 2)


def test_sensitive_homogeneity_diversity_and_missing_values():
    from surveyguard.disclosure_risk import assess_sensitive_attributes

    data = pd.DataFrame({"qi": ["a"] * 3 + ["b"] * 3 + ["c"] * 2,
                         "attribute": ["yes", "yes", None, "yes", "no", None, None, None]})
    result = assess_sensitive_attributes(data, ["qi"], ["attribute"], l=2, concentration_threshold=.5)
    classes, s = result["classes"], result["summary"].iloc[0]
    assert classes.distinct_categories.iloc[:2].tolist() == [1, 2]
    assert classes.max_concentration.iloc[:2].tolist() == [1., .5]
    assert classes.below_l.iloc[:2].tolist() == [True, False]
    assert classes.above_concentration.iloc[:2].tolist() == [True, False]
    assert pd.isna(classes.below_l.iloc[2])
    assert s.evaluable_records == 6 and s.unevaluable_records == 2
    assert s.missing_sensitive_records == 4 and s.observed_sensitive_records == 4
    assert s.below_l_records == 3 and s.below_l_percent == 50


def test_sensitive_types_empty_and_configuration():
    from surveyguard.disclosure_risk import assess_sensitive_attributes

    data = pd.DataFrame({"qi": ["a", "a"], "x": [1.5, 2.5]})
    with pytest.raises(ValueError, match="categorize"):
        assess_sensitive_attributes(data, ["qi"], ["x"], l=2, concentration_threshold=.75)
    categorized = data.astype({"x": "category"})
    assert assess_sensitive_attributes(categorized, ["qi"], ["x"], l=2,
                                       concentration_threshold=.75)["summary"].below_l_records.item() == 0
    with pytest.raises(ValueError, match="separately"):
        assess_sensitive_attributes(data, ["qi"], ["qi"], l=2, concentration_threshold=.75)
    with pytest.raises(ValueError, match="threshold"):
        assess_sensitive_attributes(data, ["qi"], ["x"], l=2, concentration_threshold=0)
    result = assess_sensitive_attributes(data.iloc[:0], ["qi"], ["x"], l=2, concentration_threshold=1)
    assert result["classes"].empty
    assert pd.isna(result["summary"].below_l_percent.item())
