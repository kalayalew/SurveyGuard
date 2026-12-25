"""Flag potential statistical anomalies while preserving the input data."""

from collections.abc import Hashable, Sequence
from numbers import Integral, Real

import numpy as np
import pandas as pd

from .data_quality import _columns
from .validation import evaluate_condition


_DEFAULT_THRESHOLDS = {"iqr": 1.5, "mad": 3.5, "zscore": 3.0}


def _statistics(values, method, threshold):
    if np.all(values == values[0]):
        return None, np.nan, np.nan, 0.0
    if method == "iqr":
        q1, q3 = np.quantile(values, [0.25, 0.75], method="linear")
        spread = q3 - q1
        return None, q1 - threshold * spread, q3 + threshold * spread, spread
    if method == "mad":
        center = np.median(values)
        spread = np.median(np.abs(values - center))
        factor = 0.6744897501960817
    else:
        center = values.mean()
        spread = values.std(ddof=1)
        factor = 1.0
    if spread == 0:
        return None, -threshold, threshold, spread
    return (values - center) / spread * factor, -threshold, threshold, spread


def _float_value(value):
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        return np.nan
    try:
        return float(value)
    except OverflowError:
        return np.inf


def detect_outliers(
    data: pd.DataFrame,
    columns: Sequence[Hashable],
    *,
    method: str = "iqr",
    threshold: float | None = None,
    group_by: Sequence[Hashable] = (),
    log_transform: bool = False,
    when: dict | None = None,
    min_observations: int = 4,
) -> dict[str, pd.DataFrame]:
    """Return row-level findings and counts per selected variable and group."""
    selected = _columns(data, columns)
    grouping = _columns(data, group_by)
    if columns is None or not selected:
        raise ValueError("Specify at least one numerical column.")
    if group_by is None:
        raise ValueError("Use an empty group_by sequence for a pooled assessment.")
    if not isinstance(method, str) or method not in _DEFAULT_THRESHOLDS:
        raise ValueError("method must be 'iqr', 'mad', or 'zscore'.")
    if threshold is None:
        threshold = _DEFAULT_THRESHOLDS[method]
    if not isinstance(threshold, Real) or isinstance(threshold, (bool, np.bool_)):
        raise ValueError("threshold must be a finite positive number.")
    threshold = _float_value(threshold)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be a finite positive number.")
    if not isinstance(min_observations, Integral) or min_observations < 2:
        raise ValueError("min_observations must be an integer of at least 2.")
    if not isinstance(log_transform, (bool, np.bool_)):
        raise ValueError("log_transform must be Boolean.")

    n_rows = len(data)
    applicable = (evaluate_condition(data, when) if when is not None
                  else pd.array(np.ones(n_rows, dtype=bool), dtype="boolean"))
    if grouping:
        keys = data.loc[:, grouping].astype(object)
        keys = keys.where(keys.notna(), None)
        groups = pd.Series(list(keys.itertuples(index=False, name=None)), dtype=object)
        missing_group = keys.isna().any(axis=1).to_numpy()
        partitions = groups.groupby(groups, sort=False).indices
    else:
        groups = pd.Series([()] * n_rows, dtype=object)
        missing_group = np.zeros(n_rows, dtype=bool)
        partitions = {(): np.arange(n_rows)}

    findings = []
    summary = []
    for column in selected:
        source = data[column]
        numeric = np.asarray([_float_value(value) for value in source], dtype=float)
        missing = source.isna().to_numpy()
        reasons = np.select(
            [
                (~applicable).fillna(False).to_numpy(dtype=bool),
                applicable.isna(), missing_group, missing,
                np.isnan(numeric), ~np.isfinite(numeric), log_transform & (numeric <= 0),
            ],
            [
                "inapplicable", "unknown_applicability", "missing_group", "missing_value",
                "non_numeric", "nonfinite_value", "nonpositive_for_log",
            ],
            default="",
        ).astype(object)
        status = np.full(n_rows, "excluded", dtype=object)
        status[reasons == "unknown_applicability"] = "unevaluable"
        eligible = reasons == ""
        analysis_values = np.full(n_rows, np.nan)
        analysis_values[eligible] = np.log(numeric[eligible]) if log_transform else numeric[eligible]
        scores = np.full(n_rows, np.nan)
        lower_bounds = np.full(n_rows, np.nan)
        upper_bounds = np.full(n_rows, np.nan)
        metadata = {"variable": column, "method": method, "threshold": threshold,
                    "log_transform": log_transform}

        for group, members in partitions.items():
            positions = members[eligible[members]]
            values = analysis_values[positions]
            if len(values) < min_observations:
                status[positions] = "unevaluable"
                reasons[positions] = "insufficient_observations"
            else:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
                    score, lower, upper, spread = _statistics(values, method, threshold)
                if spread == 0:
                    status[positions] = "unevaluable"
                    reasons[positions] = "zero_spread"
                elif (not np.isfinite([lower, upper, spread]).all()
                      or (score is not None and not np.isfinite(score).all())):
                    status[positions] = "unevaluable"
                    reasons[positions] = "nonfinite_statistics"
                else:
                    lower_bounds[positions], upper_bounds[positions] = lower, upper
                    comparison = values if score is None else score
                    if score is not None:
                        scores[positions] = score
                    status[positions] = np.where(
                        (comparison < lower) | (comparison > upper), "flagged", "assessed",
                    )

            group_status = status[members]
            flagged = int(np.count_nonzero(group_status == "flagged"))
            summary.append({
                **metadata, "group": group, "observations": len(members),
                "assessed": flagged + int(np.count_nonzero(group_status == "assessed")),
                "excluded": int(np.count_nonzero(group_status == "excluded")),
                "unevaluable": int(np.count_nonzero(group_status == "unevaluable")),
                "flagged": flagged,
            })
        findings.append(pd.DataFrame({
            **{key: [value] * n_rows for key, value in metadata.items()},
            "row_position": np.arange(n_rows),
            "observed_value": source.to_numpy(dtype=object),
            "analysis_value": analysis_values, "group": groups,
            "score": scores, "lower_bound": lower_bounds, "upper_bound": upper_bounds,
            "status": status, "reason": reasons,
        }))

    return {
        "findings": pd.concat(findings, ignore_index=True),
        "summary": pd.DataFrame(summary, columns=[
            "variable", "method", "threshold", "log_transform", "group", "observations",
            "assessed", "excluded", "unevaluable", "flagged",
        ]),
    }
