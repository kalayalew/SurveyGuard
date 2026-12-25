"""Sample-based disclosure risk measurements for researcher-selected QIs."""

import re
from collections import Counter
from collections.abc import Hashable, Sequence
from numbers import Integral, Real

import numpy as np
import pandas as pd

from .data_quality import _columns


def _selected_qis(data, quasi_identifiers):
    if quasi_identifiers is None:
        raise ValueError("Explicitly select one or more quasi-identifiers.")
    selected = _columns(data, quasi_identifiers)
    if not selected:
        raise ValueError("Explicitly select one or more quasi-identifiers.")
    return selected


def _codes(data, selected):
    if not selected:
        return np.empty((len(data), 0), dtype=np.intp)
    return np.column_stack([pd.factorize(data[column])[0] for column in selected])


def _check_k(k):
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, Integral) or k < 1:
        raise ValueError("k must be a positive integer.")
    return int(k)


def identify_equivalence_classes(
    data: pd.DataFrame,
    quasi_identifiers: Sequence[Hashable],
    *,
    missing: str = "exact_pattern",
) -> dict[str, pd.DataFrame]:
    """Identify equal QI patterns and retain positions of any excluded rows."""
    selected = _selected_qis(data, quasi_identifiers)
    if missing not in ("exact_pattern", "complete_case"):
        raise ValueError("missing must be 'exact_pattern' or 'complete_case'.")

    codes = _codes(data, selected)
    incomplete = (codes == -1).any(axis=1)
    assessed = ~incomplete if missing == "complete_case" else np.ones(len(data), dtype=bool)
    positions = np.flatnonzero(assessed)
    rows = codes[assessed]
    frame = pd.DataFrame(rows)
    class_ids = frame.groupby(list(frame.columns), sort=False).ngroup().to_numpy(dtype=np.intp)
    sizes = np.bincount(class_ids)

    record_ids = pd.array([pd.NA] * len(data), dtype="Int64")
    record_sizes = record_ids.copy()
    record_ids[assessed] = class_ids + 1
    record_sizes[assessed] = sizes[class_ids]
    first_positions = np.full(len(sizes), len(data), dtype=np.intp)
    np.minimum.at(first_positions, class_ids, positions)
    return {
        "records": pd.DataFrame({
            "row_position": np.arange(len(data)), "incomplete": incomplete,
            "assessed": assessed, "class_id": record_ids, "class_size": record_sizes,
        }),
        "classes": pd.DataFrame({
            "class_id": np.arange(1, len(sizes) + 1), "class_size": sizes,
            "representative_row_position": first_positions,
        }),
    }


def _distribution(classes):
    result = classes.class_size.value_counts(sort=False).sort_index().rename_axis("class_size")
    result = result.reset_index(name="class_count")
    result["record_count"] = result.class_size * result.class_count
    return result


def _summary(records, classes, k):
    sizes = records.class_size.dropna().to_numpy(dtype=np.intp)
    n_assessed = len(sizes)
    unique = int(np.count_nonzero(sizes == 1))
    below = int(np.count_nonzero(sizes < k))
    return {
        "k": k, "total_records": len(records), "assessed_records": n_assessed,
        "incomplete_records": int(records.incomplete.sum()),
        "excluded_records": len(records) - n_assessed, "class_count": len(classes),
        "sample_unique_count": unique,
        "sample_unique_percent": 100 * unique / n_assessed if n_assessed else np.nan,
        "below_k_count": below,
        "below_k_percent": 100 * below / n_assessed if n_assessed else np.nan,
        "average_sample_risk_proxy": len(classes) / n_assessed if n_assessed else np.nan,
        "maximum_sample_risk_proxy": 1 / sizes.min() if n_assessed else np.nan,
        "meets_k_among_assessed": not below if n_assessed else None,
    }


def assess_k_anonymity(
    data: pd.DataFrame,
    quasi_identifiers: Sequence[Hashable],
    k: int,
    *,
    missing: str = "exact_pattern",
) -> dict[str, pd.DataFrame]:
    """Measure exact-match sample k and reciprocal class-size proxies."""
    k = _check_k(k)
    result = identify_equivalence_classes(data, quasi_identifiers, missing=missing)
    records, classes = result["records"], result["classes"]
    records["sample_unique"] = records.class_size.eq(1)
    records["below_k"] = records.class_size.lt(k)
    records["sample_risk_proxy"] = 1 / records.class_size
    result["distribution"] = _distribution(classes)
    result["summary"] = pd.DataFrame([{
        "missing_policy": missing, **_summary(records, classes, k),
    }])
    return result


def qi_sensitivity(
    data: pd.DataFrame,
    qi_subsets: Sequence[Sequence[Hashable]],
    k_values: Sequence[int],
    *,
    missing: str = "exact_pattern",
    leave_one_out: bool = False,
) -> dict[str, pd.DataFrame]:
    """Compare explicitly chosen QI subsets and optional single-column removals."""
    subsets = [tuple(_selected_qis(data, subset)) for subset in qi_subsets]
    thresholds = list(dict.fromkeys(_check_k(k) for k in k_values))
    if not subsets or not thresholds:
        raise ValueError("Provide at least one QI subset and one k threshold.")
    if not isinstance(leave_one_out, (bool, np.bool_)):
        raise ValueError("leave_one_out must be Boolean.")
    summaries, distributions, comparisons = [], [], []
    assessed_sets = {}

    for subset in subsets:
        assessed_sets.setdefault(frozenset(subset), subset)
        if leave_one_out and len(subset) > 1:
            for column in subset:
                reduced = tuple(qi for qi in subset if qi != column)
                assessed_sets.setdefault(frozenset(reduced), reduced)
                comparisons.append((subset, column, reduced))

    for selected in assessed_sets.values():
        classes = identify_equivalence_classes(data, selected, missing=missing)
        records, class_table = classes["records"], classes["classes"]
        for k in thresholds:
            summaries.append({
                "quasi_identifiers": selected, "missing_policy": missing,
                **_summary(records, class_table, k),
            })
        distribution = _distribution(class_table)
        distribution.insert(0, "quasi_identifiers", [selected] * len(distribution))
        distributions.append(distribution)

    return {
        "summary": pd.DataFrame(summaries),
        "distribution": pd.concat(distributions, ignore_index=True),
        "leave_one_out": pd.DataFrame([
            (assessed_sets[frozenset(base)], removed, assessed_sets[frozenset(reduced)])
            for base, removed, reduced in comparisons
        ], columns=["base_quasi_identifiers", "removed_variable", "quasi_identifiers"]),
    }


def wildcard_compatibility(
    data: pd.DataFrame, quasi_identifiers: Sequence[Hashable],
) -> dict[str, pd.DataFrame]:
    """Count records agreeing wherever both rows have an observed QI value."""
    codes = _codes(data, _selected_qis(data, quasi_identifiers))
    wildcard = codes == -1
    return _compatibility(codes, wildcard, "wildcard_compatibility")


def _compatibility(codes, wildcard, label):
    observed = ~wildcard
    patterns, groups = np.unique(observed, axis=0, return_inverse=True)
    groups = groups.ravel()
    positions = [np.flatnonzero(groups == index) for index in range(len(patterns))]
    counts = np.zeros(len(codes), dtype=np.intp)
    # Project each pair of observed-field patterns onto their shared columns.
    for index, left in enumerate(positions):
        for other in range(index, len(positions)):
            right = positions[other]
            shared = patterns[index] & patterns[other]
            if not shared.any():
                counts[left] += len(right)
                if index != other:
                    counts[right] += len(left)
                continue
            left_keys = list(map(tuple, codes[np.ix_(left, shared)]))
            right_keys = left_keys if index == other else list(map(tuple, codes[np.ix_(right, shared)]))
            right_sizes = Counter(right_keys)
            counts[left] += [right_sizes[key] for key in left_keys]
            if index != other:
                left_sizes = Counter(left_keys)
                counts[right] += [left_sizes[key] for key in right_keys]
    return {
        "records": pd.DataFrame({
            "row_position": np.arange(len(codes)), "incomplete": (codes == -1).any(axis=1),
            "compatibility_count_including_self": counts,
        }),
        "summary": pd.DataFrame([{
            "diagnostic": label, "records": len(codes),
            "incomplete_records": int((codes == -1).any(axis=1).sum()),
            "missingness_patterns": len(patterns),
            "minimum_compatibility_count": int(counts.min()) if len(counts) else np.nan,
            "maximum_compatibility_count": int(counts.max()) if len(counts) else np.nan,
        }]),
    }


_DIRECT_NAMES = {"id", "identifier", "name", "email", "phone", "passport", "ssn", "address", "uuid"}
_QI_NAMES = {
    "age", "gender", "sex", "birth", "date", "zip", "postcode", "region", "district",
    "location", "occupation", "education", "residence", "marital",
}
_IDENTIFIER_PATTERN = re.compile(
    r"(?:[^\s@]+@[^\s@]+\.[^\s@]+|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}|[a-z]{1,4}[-_]?[0-9]{4,})",
    re.IGNORECASE,
)


def suggest_identifying_variables(data: pd.DataFrame) -> pd.DataFrame:
    """Return advisory hints for human review without selecting any QIs."""
    columns = _columns(data)
    codes = _codes(data, columns)
    results = []
    for index, column in enumerate(columns):
        series = data[column].dropna()
        counts = np.bincount(codes[codes[:, index] >= 0, index])
        n = len(series)
        distinct = len(counts)
        unique = int(np.count_nonzero(counts == 1))
        tokens = set(re.findall(r"[a-z]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(column)).lower()))
        pattern_count = sum(isinstance(value, str) and bool(_IDENTIFIER_PATTERN.fullmatch(value))
                            for value in series)
        reasons = []
        if tokens & _DIRECT_NAMES:
            reasons.append("direct_identifier_name_hint")
        if tokens & _QI_NAMES:
            reasons.append("quasi_identifier_name_hint")
        if n and distinct > 1 and unique / n >= 0.9:
            reasons.append("high_sample_uniqueness")
        if distinct >= 20 and distinct / n >= 0.5:
            reasons.append("high_distinct_ratio")
        if n and pattern_count / n >= 0.8:
            reasons.append("identifier_like_text_pattern")
        if "direct_identifier_name_hint" in reasons or "identifier_like_text_pattern" in reasons:
            suggestion = "review_as_possible_direct_identifier"
        elif reasons:
            suggestion = "review_as_possible_quasi_identifier"
        else:
            suggestion = "no_heuristic_signal"
        results.append({
            "variable": column, "observed_count": n, "distinct_count": distinct,
            "sample_unique_count": unique, "identifier_pattern_count": pattern_count,
            "distinct_ratio": distinct / n if n else np.nan,
            "sample_unique_percent": 100 * unique / n if n else np.nan,
            "suggestion": suggestion, "reasons": tuple(reasons),
        })
    return pd.DataFrame(results, columns=[
        "variable", "observed_count", "distinct_count", "sample_unique_count",
        "identifier_pattern_count", "distinct_ratio", "sample_unique_percent", "suggestion", "reasons",
    ])


def _check_mask(data, selected, mask):
    if (not isinstance(mask, pd.DataFrame) or not mask.index.equals(pd.RangeIndex(len(data)))
            or not mask.columns.is_unique or set(mask.columns) != set(selected)
            or not all(pd.api.types.is_bool_dtype(dtype) for dtype in mask.dtypes)
            or mask.isna().to_numpy().any()):
        raise ValueError("Supply a Boolean positional mask with one column per selected QI.")
    mask = mask[selected].to_numpy(dtype=bool)
    if (mask & data[selected].notna().to_numpy()).any():
        raise ValueError("Suppressed mask cells must be missing in the transformed data.")
    return mask


def suppression_compatibility(data: pd.DataFrame, quasi_identifiers, mask, k: int) -> dict:
    """Compare wildcard counts and visible suppression patterns under an internal mask."""
    selected = _selected_qis(data, quasi_identifiers)
    k = _check_k(k)
    wildcard = _check_mask(data, selected, mask)
    codes = _codes(data, selected)
    result = _compatibility(codes, wildcard, "suppression_only_wildcard")
    records = result["records"]
    records["intentionally_suppressed"] = wildcard.any(axis=1)
    visible_codes = pd.DataFrame(np.where(wildcard, -2, codes))
    visible_sizes = visible_codes.groupby(list(visible_codes.columns), sort=False)[0].transform("size")
    records["visible_pattern_size"] = visible_sizes
    result["summary"]["k"] = k
    result["summary"]["wildcard_below_k"] = int(records.compatibility_count_including_self.lt(k).sum())
    result["summary"]["visible_pattern_below_k"] = int(visible_sizes.lt(k).sum())
    return result


def compare_disclosure_risk(
    original: pd.DataFrame, transformed: pd.DataFrame, qi_pairs: dict, k: int, *,
    paired: bool = True, suppression_mask: pd.DataFrame | None = None,
    transformation_audit: pd.DataFrame | None = None,
) -> dict:
    """Compare matched QI concepts on all available rows and an optional common sample."""
    k = _check_k(k)
    if not isinstance(qi_pairs, dict) or not qi_pairs:
        raise ValueError("Map each original QI to its transformed counterpart.")
    before = _selected_qis(original, list(qi_pairs))
    after = _selected_qis(transformed, list(qi_pairs.values()))
    if paired and (len(original) != len(transformed) or not original.index.equals(transformed.index)):
        raise ValueError("Paired comparison requires the same rows in the same positional order.")
    mask = None
    if suppression_mask is not None:
        mask = _check_mask(transformed, after, suppression_mask)
        if paired and (mask & original[before].isna().to_numpy()).any():
            raise ValueError("An original missing value cannot be marked as newly suppressed.")
    summaries, distributions, missingness = [], [], []
    cohorts = [("available", original, transformed)]
    if paired:
        keep = original[before].notna().all(axis=1).to_numpy() & transformed[after].notna().all(axis=1).to_numpy()
        cohorts.append(("common_complete", original.iloc[keep], transformed.iloc[keep]))
    for cohort, left, right in cohorts:
        for policy in ("exact_pattern", "complete_case"):
            for stage, data, qis in (("original", left, before), ("transformed", right, after)):
                metrics = assess_k_anonymity(data, qis, k, missing=policy)
                metadata = {"cohort": cohort, "stage": stage, "missing_policy": policy}
                summaries.append(metrics["summary"].assign(**metadata))
                distributions.append(metrics["distribution"].assign(**metadata))
    for position, (left, right) in enumerate(qi_pairs.items()):
        original_missing = int(original[left].isna().sum())
        transformed_missing = int(transformed[right].isna().sum())
        missingness.append({
            "original_variable": left, "transformed_variable": right,
            "original_missing": original_missing, "transformed_missing": transformed_missing,
            "missing_change": transformed_missing - original_missing,
            "original_missing_percent": 100 * original_missing / len(original) if len(original) else np.nan,
            "transformed_missing_percent": 100 * transformed_missing / len(transformed) if len(transformed) else np.nan,
            "suppressed_cells": int(mask[:, position].sum()) if mask is not None else None,
        })
    return {
        "summary": pd.concat(summaries, ignore_index=True),
        "distribution": pd.concat(distributions, ignore_index=True),
        "missingness": pd.DataFrame(missingness),
        "transformations": transformation_audit.copy() if transformation_audit is not None else pd.DataFrame(),
        "compatibility": (suppression_compatibility(transformed, after, suppression_mask, k)
                          if mask is not None else None),
    }


def assess_sensitive_attributes(
    data: pd.DataFrame, quasi_identifiers, sensitive_attributes, *,
    l: int, concentration_threshold: float, missing: str = "exact_pattern",
) -> dict[str, pd.DataFrame]:
    """Measure distinct diversity and largest observed category shares by class."""
    l = _check_k(l)
    if (isinstance(concentration_threshold, (bool, np.bool_))
            or not isinstance(concentration_threshold, Real)
            or not 0 < concentration_threshold <= 1):
        raise ValueError("concentration_threshold must be in (0, 1].")
    qis = _selected_qis(data, quasi_identifiers)
    attributes = _selected_qis(data, sensitive_attributes)
    if set(qis) & set(attributes):
        raise ValueError("Select sensitive attributes separately from quasi-identifiers.")
    equivalence = identify_equivalence_classes(data, qis, missing=missing)
    rows = equivalence["records"]
    classes = equivalence["classes"][["class_id", "class_size"]]
    tables, summary = [], []
    for variable in attributes:
        source = data[variable]
        observed = source.notna().to_numpy()
        kind = pd.api.types.infer_dtype(source, skipna=True)
        if observed.any() and not (
            isinstance(source.dtype, pd.CategoricalDtype) or kind in {"string", "boolean"}
        ):
            raise ValueError(f"{variable}: explicitly categorize this sensitive attribute first.")
        valid = rows.assessed.to_numpy() & observed
        codes = pd.factorize(source)[0]
        applicable = pd.DataFrame({"class_id": rows.loc[valid, "class_id"], "category": codes[valid]})
        frequency = applicable.groupby(["class_id", "category"], sort=False).size()
        stats = frequency.groupby(level=0).agg(observed_count="sum", distinct_categories="size", largest="max")
        table = classes.join(stats, on="class_id")
        table["observed_count"] = table.observed_count.fillna(0).astype(int)
        table["missing_count"] = table.class_size - table.observed_count
        table["evaluable"] = table.observed_count.gt(0)
        table["distinct_categories"] = table.distinct_categories.astype("Int64")
        table["max_concentration"] = table.pop("largest") / table.observed_count.where(table.evaluable)
        table["homogeneous"] = table.distinct_categories.eq(1)
        table["below_l"] = table.distinct_categories.lt(l)
        table["above_concentration"] = table.max_concentration.gt(concentration_threshold).astype("boolean")
        table.loc[~table.evaluable, "above_concentration"] = pd.NA
        table.insert(0, "sensitive_attribute", variable)
        tables.append(table)
        evaluable_records = int(table.loc[table.evaluable, "class_size"].sum())
        result = {
            "sensitive_attribute": variable, "missing_policy": missing, "l": l,
            "concentration_threshold": concentration_threshold, "total_records": len(data),
            "assessed_records": int(rows.assessed.sum()),
            "excluded_records": int((~rows.assessed).sum()),
            "observed_sensitive_records": int(valid.sum()),
            "missing_sensitive_records": int((rows.assessed.to_numpy() & ~observed).sum()),
            "total_observed_sensitive_records": int(observed.sum()),
            "total_missing_sensitive_records": int((~observed).sum()),
            "unevaluable_classes": int((~table.evaluable).sum()),
            "unevaluable_records": int(table.loc[~table.evaluable, "class_size"].sum()),
            "evaluable_records": evaluable_records,
        }
        for metric in ("homogeneous", "below_l", "above_concentration"):
            count = int(table.loc[table[metric].fillna(False), "class_size"].sum())
            result[f"{metric}_records"] = count
            result[f"{metric}_percent"] = 100 * count / evaluable_records if evaluable_records else np.nan
        summary.append(result)
    return {"classes": pd.concat(tables, ignore_index=True), "summary": pd.DataFrame(summary)}
