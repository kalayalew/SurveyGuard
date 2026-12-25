"""Dataset-agnostic profiling for pandas DataFrames."""

from collections.abc import Hashable, Sequence
from numbers import Integral

import numpy as np
import pandas as pd
from pandas.api.types import infer_dtype


def _columns(data: pd.DataFrame, columns: Sequence[Hashable] | None = None) -> list:
    if not data.columns.is_unique:
        raise ValueError("DataFrame column labels must be unique.")
    if isinstance(columns, (str, bytes)):
        raise TypeError("Pass column labels as a sequence, such as ['column'].")
    selected = list(data.columns if columns is None else columns)
    if len(set(selected)) != len(selected):
        raise ValueError("Column selection must not contain repeated labels.")
    unknown = [column for column in selected if column not in data.columns]
    if unknown:
        raise KeyError(f"Unknown columns: {unknown}")
    return selected


def dataset_dimensions(data: pd.DataFrame) -> dict:
    """Return row and column counts."""
    rows, columns = data.shape
    return {"rows": rows, "columns": columns}


def infer_variable_types(data: pd.DataFrame, categorical_max_distinct: int = 10) -> pd.DataFrame:
    """Return storage dtype, observed value kind, and heuristic analytical type."""
    if not isinstance(categorical_max_distinct, Integral) or categorical_max_distinct < 0:
        raise ValueError("categorical_max_distinct must be a nonnegative integer.")

    results = []
    for column in _columns(data):
        series = data[column]
        observed = infer_dtype(series, skipna=True)
        if series.count() == 0:
            analytical = "unknown"
        elif isinstance(series.dtype, pd.CategoricalDtype):
            analytical = "ordinal" if series.dtype.ordered else "categorical"
        elif observed == "boolean":
            analytical = "boolean"
        elif observed in {"string", "bytes", "unicode"}:
            values = series.dropna()
            analytical = "text" if values.nunique() > 20 and values.map(lambda value: len(str(value))).median() >= 30 else "categorical"
        elif observed in {"datetime", "datetime64", "date", "timedelta", "timedelta64", "time"}:
            analytical = "temporal"
        elif observed in {"integer", "floating", "mixed-integer-float", "decimal"}:
            values = series.dropna()
            numbers = values.to_numpy(dtype=float)
            finite = numbers[np.isfinite(numbers)]
            integral = len(finite) == len(numbers) and np.equal(finite, np.trunc(finite)).all()
            if observed == "integer" or integral:
                analytical = (
                    "categorical" if values.nunique() <= categorical_max_distinct
                    else "numeric_discrete"
                )
            else:
                analytical = "numeric_continuous"
        else:
            analytical = "mixed_or_other"
        results.append((str(series.dtype), observed, analytical))
    return pd.DataFrame(results, index=data.columns, columns=[
        "storage_dtype", "observed_kind", "analytical_type",
    ])


def missing_values(data: pd.DataFrame) -> pd.DataFrame:
    """Count pandas missing values and report percentages of all rows."""
    _columns(data)
    counts = data.isna().sum()
    percentages = counts * 100.0 / len(data) if len(data) else counts.astype(float) * np.nan
    return pd.DataFrame({"missing_count": counts, "missing_percent": percentages})


def distinct_values(data: pd.DataFrame) -> pd.DataFrame:
    """Count distinct observed values, excluding missing cells."""
    _columns(data)
    return data.nunique(dropna=True).to_frame("distinct_count")


def _duplicate_summary(keys: pd.DataFrame, positions: np.ndarray) -> dict:
    # Integer codes unify missing markers and avoid sorting mixed Python values.
    groups = []
    if len(keys) and keys.shape[1]:
        codes = pd.DataFrame({
            index: pd.factorize(keys.iloc[:, index])[0] for index in range(keys.shape[1])
        })
        pattern_ids = codes.groupby(list(codes.columns), sort=False).ngroup()
        repeated = pattern_ids.duplicated(keep=False)
        for _, members in pd.Series(positions)[repeated].groupby(pattern_ids[repeated], sort=False):
            groups.append(tuple(int(position) for position in members))
    return {
        "group_count": len(groups),
        "involved_count": sum(map(len, groups)),
        "excess_count": sum(len(group) - 1 for group in groups),
        "groups": pd.DataFrame({
            "group_id": range(1, len(groups) + 1),
            "size": [len(group) for group in groups],
            "row_positions": groups,
        }),
    }


def exact_duplicates(data: pd.DataFrame) -> dict:
    """Group equal rows across all columns, comparing missing values as equal."""
    _columns(data)
    return _duplicate_summary(data, np.arange(len(data)))


def duplicate_identifiers(data: pd.DataFrame, columns: Sequence[Hashable]) -> dict:
    """Group repeated complete keys and list rows with incomplete keys separately."""
    selected = _columns(data, columns)
    if columns is None or not selected:
        raise ValueError("Specify at least one identifier column.")
    keys = data.loc[:, selected]
    missing = keys.isna().any(axis=1).to_numpy()
    result = _duplicate_summary(keys.iloc[~missing], np.flatnonzero(~missing))
    result["identifier_columns"] = selected
    result["missing_identifier_count"] = int(missing.sum())
    result["missing_identifier_positions"] = np.flatnonzero(missing).tolist()
    return result


def numerical_statistics(
    data: pd.DataFrame, columns: Sequence[Hashable] | None = None,
    *, categorical_max_distinct: int = 10,
) -> pd.DataFrame:
    """Summarize finite real numbers for inferred numerical or selected columns."""
    if columns is None:
        types = infer_variable_types(data, categorical_max_distinct)
        columns = types.index[types.analytical_type.isin(
            ["numeric_discrete", "numeric_continuous"]
        )]
    selected = _columns(data, columns)
    results = []
    for column in selected:
        series = data[column].dropna()
        if len(series) and infer_dtype(series) not in {
            "integer", "floating", "mixed-integer-float", "decimal",
        }:
            raise ValueError(f"Column {column!r} must contain real numeric values.")
        numeric = series.to_numpy(dtype=float)
        finite = pd.Series(numeric[np.isfinite(numeric)])
        results.append({
            "count": len(finite),
            "nonfinite_count": len(series) - len(finite),
            "mean": finite.mean(),
            "std": finite.std(),
            "min": finite.min(),
            "q1": finite.quantile(0.25),
            "median": finite.median(),
            "q3": finite.quantile(0.75),
            "max": finite.max(),
        })
    return pd.DataFrame(results, index=pd.Index(selected, tupleize_cols=False), columns=[
        "count", "nonfinite_count", "mean", "std", "min", "q1", "median", "q3", "max",
    ])


def categorical_frequencies(
    data: pd.DataFrame, columns: Sequence[Hashable] | None = None,
    *, include_missing: bool = False, categorical_max_distinct: int = 10,
) -> dict:
    """Return frequency tables for inferred categorical/Boolean or selected columns."""
    if columns is None:
        types = infer_variable_types(data, categorical_max_distinct)
        columns = types.index[types.analytical_type.isin(["categorical", "boolean"])]
    results = {}
    for column in _columns(data, columns):
        codes, values = pd.factorize(data[column], use_na_sentinel=not include_missing)
        counts = np.bincount(codes[codes >= 0], minlength=len(values))
        results[column] = pd.DataFrame({
            "value": values.to_numpy(),
            "count": counts,
            "percent": counts * 100.0 / counts.sum() if len(counts) else np.array([]),
        })
    return results


def constant_variables(data: pd.DataFrame) -> pd.DataFrame:
    """Return columns with exactly one distinct observed value."""
    counts = distinct_values(data)
    return counts.loc[counts.distinct_count.eq(1)]


def entirely_missing_variables(data: pd.DataFrame) -> pd.DataFrame:
    """Return columns consisting entirely of missing values in nonempty datasets."""
    missing = missing_values(data)
    return missing.loc[missing.missing_percent.eq(100)]


def high_cardinality_variables(
    data: pd.DataFrame, min_distinct: int = 50, min_ratio: float = 0.5,
) -> pd.DataFrame:
    """Return columns meeting both inclusive count and distinct/observed thresholds."""
    if not isinstance(min_distinct, Integral) or min_distinct < 1:
        raise ValueError("min_distinct must be a positive integer.")
    if not 0 <= min_ratio <= 1:
        raise ValueError("min_ratio must be between zero and one.")
    counts = distinct_values(data)
    observed = data.count()
    counts["distinct_ratio"] = counts.distinct_count / observed.where(observed.ne(0))
    return counts.loc[counts.distinct_count.ge(min_distinct) & counts.distinct_ratio.ge(min_ratio)]
