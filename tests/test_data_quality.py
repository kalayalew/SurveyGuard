import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from surveyguard import data_quality as dq


def test_dimensions_missingness_and_distinct_counts():
    data = pd.DataFrame({
        "mixed": pd.Series([1, "1", pd.NA, ""], dtype=object),
        "constant": ["x", None, "x", None],
        "blank": [None] * 4,
    })
    assert dq.dataset_dimensions(data) == {"rows": 4, "columns": 3}
    assert dq.missing_values(data).missing_count.to_dict() == {"mixed": 1, "constant": 2, "blank": 4}
    assert dq.missing_values(data).missing_percent.tolist() == [25, 50, 100]
    assert dq.distinct_values(data).distinct_count.tolist() == [3, 1, 0]
    assert dq.constant_variables(data).index.tolist() == ["constant"]
    assert dq.entirely_missing_variables(data).index.tolist() == ["blank"]


def test_inference_separates_storage_from_analytical_type():
    data = pd.DataFrame({
        "codes": [1.0, 2.0, np.nan],
        "counts": pd.array([1, 2, 3], dtype="Int64"),
        "measurement": [0.1, 0.2, 0.2],
        "flag": pd.array([True, None, False], dtype="boolean"),
        "declared_category": pd.Categorical([3, 4, 5]),
        "date": pd.date_range("2020-01-01", periods=3),
        "mixed": [1, "one", None],
        "blank": pd.array([None] * 3, dtype="Int64"),
    })
    result = dq.infer_variable_types(data, categorical_max_distinct=2)
    assert result.loc["codes"].tolist() == ["float64", "floating", "categorical"]
    assert result.analytical_type.tolist() == [
        "categorical", "numeric_discrete", "numeric_continuous", "boolean",
        "categorical", "temporal", "mixed_or_other", "unknown",
    ]
    assert dq.infer_variable_types(data, 0).loc["codes", "analytical_type"] == "numeric_discrete"


def test_exact_duplicates_use_all_fields_and_row_positions():
    data = pd.DataFrame({
        "key": [1, 1, 1, 2, 2, 1],
        "value": pd.array([None, np.nan, pd.NA, "a", "a", "different"], dtype=object),
    }, index=["same"] * 6)
    result = dq.exact_duplicates(data)
    assert (result["group_count"], result["involved_count"], result["excess_count"]) == (2, 5, 3)
    assert result["groups"].row_positions.tolist() == [(0, 1, 2), (3, 4)]


def test_composite_identifier_groups_exclude_incomplete_keys():
    data = pd.DataFrame({
        "site": ["a", "a", "b", "a", "a", None, "b"],
        "number": [1, 1, 1, None, None, 1, 2],
        "value": range(7),
    }, index=range(20, 27))
    result = dq.duplicate_identifiers(data, ["site", "number"])
    assert result["identifier_columns"] == ["site", "number"]
    assert (result["group_count"], result["involved_count"], result["excess_count"]) == (1, 2, 1)
    assert result["groups"].row_positions.tolist() == [(0, 1)]
    assert result["missing_identifier_count"] == 3
    assert result["missing_identifier_positions"] == [3, 4, 5]
    assert dq.duplicate_identifiers(data, ["number"])["groups"].row_positions.tolist() == [(0, 1, 2, 5)]


def test_numerical_statistics_finite_values_and_column_selection():
    data = pd.DataFrame({
        "measurement": [1.25, 2.25, 3.25, np.inf, np.nan],
        "code": [1, 2, 1, 1, 2],
        "blank": pd.array([None] * 5, dtype="Float64"),
    })
    result = dq.numerical_statistics(data)
    assert result.index.tolist() == ["measurement"]
    assert result.loc["measurement"].to_dict() == {
        "count": 3, "nonfinite_count": 1, "mean": 2.25, "std": 1,
        "min": 1.25, "q1": 1.75, "median": 2.25, "q3": 2.75, "max": 3.25,
    }
    explicit = dq.numerical_statistics(data, ["code", "blank"])
    assert explicit.loc["code", "count"] == 5
    assert explicit.loc["blank", "count"] == 0
    assert pd.isna(explicit.loc["blank", "mean"])


def test_categorical_frequencies_and_missing_denominators():
    data = pd.DataFrame({
        "label": ["x", "x", None, "y", None],
        "flag": [True, False, True, False, True],
        "mixed": pd.Series([1, "1", None, pd.NA, 1], dtype=object),
    })
    automatic = dq.categorical_frequencies(data)
    assert list(automatic) == ["label", "flag"]
    assert automatic["label"]["count"].tolist() == [2, 1]
    assert automatic["label"]["percent"].tolist() == pytest.approx([200 / 3, 100 / 3])
    table = dq.categorical_frequencies(data, ["mixed"], include_missing=True)["mixed"]
    observed = table.loc[table.value.notna()]
    assert observed.value.tolist() == [1, "1"]
    assert observed["count"].tolist() == [2, 1]
    assert table.loc[table.value.isna(), "count"].tolist() == [2]
    assert table["percent"].sum() == pytest.approx(100)


def test_high_cardinality_uses_both_inclusive_thresholds():
    data = pd.DataFrame({
        "unique": [1, 2, 3, 4],
        "half": [1, 1, 1, 2],
        "small": [1, None, None, None],
        "all_missing": [None] * 4,
    })
    result = dq.high_cardinality_variables(data, min_distinct=2, min_ratio=0.5)
    assert result.distinct_ratio.to_dict() == {"unique": 1, "half": 0.5}
    assert dq.high_cardinality_variables(data, 2, 0.51).index.tolist() == ["unique"]


def test_empty_data_and_all_missing_frequency():
    empty = pd.DataFrame({"field": pd.Series(dtype="Int64")})
    assert dq.dataset_dimensions(empty) == {"rows": 0, "columns": 1}
    assert dq.missing_values(empty).loc["field", "missing_count"] == 0
    assert pd.isna(dq.missing_values(empty).loc["field", "missing_percent"])
    assert dq.entirely_missing_variables(empty).empty
    assert dq.infer_variable_types(empty).loc["field", "analytical_type"] == "unknown"
    assert dq.exact_duplicates(empty)["groups"].empty
    assert dq.exact_duplicates(pd.DataFrame(index=range(3)))["group_count"] == 0
    assert dq.duplicate_identifiers(empty, ["field"])["missing_identifier_positions"] == []
    assert dq.numerical_statistics(empty).empty
    missing = pd.DataFrame({"field": [None, pd.NA]})
    assert dq.categorical_frequencies(missing, ["field"])["field"].empty
    assert dq.categorical_frequencies(missing, ["field"], include_missing=True)["field"]["count"].tolist() == [2]


def test_configuration_errors_and_no_input_mutation():
    data = pd.DataFrame({"one": ["a", None, "a"], "two": [2, 2, 2]})
    original = data.copy(deep=True)
    with pytest.raises(KeyError, match="Unknown columns"):
        dq.duplicate_identifiers(data, ["unknown"])
    with pytest.raises(ValueError, match="at least one"):
        dq.duplicate_identifiers(data, [])
    with pytest.raises(TypeError, match="sequence"):
        dq.duplicate_identifiers(data, "one")
    with pytest.raises(ValueError, match="unique"):
        dq.distinct_values(pd.DataFrame([[1, 2]], columns=["one", "one"]))
    with pytest.raises(ValueError, match="real numeric"):
        dq.numerical_statistics(data, ["one"])
    with pytest.raises(ValueError, match="between zero and one"):
        dq.high_cardinality_variables(data, min_ratio=1.1)
    dq.exact_duplicates(data)
    dq.duplicate_identifiers(data, ["one"])
    dq.infer_variable_types(data)
    dq.numerical_statistics(data, ["two"])
    dq.categorical_frequencies(data)
    assert_frame_equal(data, original)
