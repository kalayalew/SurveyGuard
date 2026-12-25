"""Before-and-after comparisons of standalone, unweighted analyses."""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

from .analysis import _numeric, run_analysis
from .data_quality import _columns
from .validation import evaluate_condition


def verified_alignment(original, transformed, row_keys):
    """Align explicit, externally verified unique record references; never infer by length."""
    if not isinstance(row_keys, (tuple, list)) or len(row_keys) != 2:
        raise ValueError("Provide original and transformed record references.")
    left, right = [pd.Index(keys) for keys in row_keys]
    if len(left) != len(original) or len(right) != len(transformed):
        raise ValueError("Reference lengths must match the datasets.")
    if left.hasnans or right.hasnans or not left.is_unique or not right.is_unique:
        raise ValueError("References must be unique and observed in each dataset.")
    right_positions = right.get_indexer(left)
    shared = right_positions >= 0
    return np.flatnonzero(shared), right_positions[shared]


def _eligible(data, specification):
    if "when" not in specification:
        return np.ones(len(data), dtype=bool)
    return evaluate_condition(data, specification["when"]).fillna(False).to_numpy(dtype=bool)


def _sample(data, specification, key):
    """Return the analytical membership for a particular result key."""
    params = specification.get("parameters", {})
    kind = specification["type"]
    valid = _eligible(data, specification)
    numeric = []
    observed = []
    if kind in ("descriptive", "subgroup"):
        numeric = [key[-1]]
        if kind == "subgroup":
            for column, level in zip(params["group_by"], key[:-1]):
                valid &= data[column].eq(level).fillna(False).to_numpy(dtype=bool)
    elif kind == "correlation":
        numeric = list(key)
    elif kind in ("contingency", "association"):
        observed = [params["row"], params["column"]]
    elif kind in ("frequency", "indicator"):
        observed = [params["column"]]
    elif kind in ("ols", "logit"):
        numeric = [params["outcome"], *params.get("predictors", [])]
        observed = list(params.get("categorical") or {})
    elif kind == "hypothesis":
        return None
    for column in numeric:
        if kind == "logit" and column == params["outcome"] and pd.api.types.is_bool_dtype(data[column]):
            valid &= data[column].notna().to_numpy()
        else:
            valid &= _numeric(data[column]).notna().to_numpy()
    for column in observed:
        valid &= data[column].notna().to_numpy()
    return valid


def _align_estimates(before, after, near_zero):
    table = before.merge(after, on=["analysis_id", "key", "statistic", "estimation"],
                         how="outer", suffixes=("_before", "_after"), validate="one_to_one")
    for side in ("before", "after"):
        column = f"status_{side}"
        table[column] = table[column].fillna("key_absent")
    comparable = table.status_before.eq("ok") & table.status_after.eq("ok")
    table["change"] = (table.estimate_after - table.estimate_before).where(comparable)
    table["relative_change_percent"] = (
        100 * table.change / table.estimate_before.abs().where(table.estimate_before.abs().gt(near_zero))
    )
    table["n_used_change"] = table.n_used_after - table.n_used_before
    table["comparison_status"] = np.where(comparable, "comparable", "unavailable")
    return table


def compare_utility(original, transformed, specifications, *, row_keys=None, near_zero=1e-6):
    """Align available estimates and optionally reestimate on each verified common sample."""
    if not isinstance(specifications, list) or not specifications:
        raise ValueError("Supply a nonempty list of analysis specifications.")
    if not np.isfinite(near_zero) or near_zero < 0:
        raise ValueError("near_zero must be finite and nonnegative.")
    alignment = verified_alignment(original, transformed, row_keys) if row_keys is not None else None
    ids = set()
    tables = []
    for specification in specifications:
        before = run_analysis(original, specification)
        identifier = specification.get("id", specification["type"])
        if identifier in ids:
            raise ValueError("Analysis IDs must be unique within comparisons.")
        ids.add(identifier)
        try:
            after = run_analysis(transformed, specification)
            error = ""
        except (KeyError, ValueError) as exc:
            after = before.iloc[:0].copy()
            error = str(exc)
        table = _align_estimates(before, after, near_zero)
        table["input_rows_before"] = len(original)
        table["input_rows_after"] = len(transformed)
        table["unavailability_reason"] = error
        if alignment is not None and not error:
            for side in ("before", "after"):
                table[f"common_status_{side}"] = pd.Series(index=table.index, dtype=object)
            left, right = alignment
            cache = {}
            common = []
            for key in table.key:
                before_mask = _sample(original, specification, key)
                after_mask = _sample(transformed, specification, key)
                if before_mask is None:
                    common.append({})
                    continue
                intersection = before_mask[left] & after_mask[right]
                positions = tuple(np.flatnonzero(intersection))
                cache_key = positions
                if cache_key not in cache:
                    a = run_analysis(original.iloc[left[intersection]], specification)
                    b = run_analysis(transformed.iloc[right[intersection]], specification)
                    cache[cache_key] = _align_estimates(a, b, near_zero).set_index(["key", "statistic"])
                common.append((cache[cache_key], len(positions)))
            for index, value in enumerate(common):
                if not value:
                    continue
                estimates, common_count = value
                table.loc[index, "common_rows"] = common_count
                lookup = (table.at[index, "key"], table.at[index, "statistic"])
                if lookup not in estimates.index:
                    continue
                row = estimates.loc[[lookup]].iloc[0]
                for metric in ("estimate", "n_used", "status", "standard_error", "ci_lower", "ci_upper",
                               "p_value", "adjusted_r_squared", "odds_ratio", "odds_ci_lower", "odds_ci_upper",
                               "aic", "bic", "log_likelihood"):
                    for side in ("before", "after"):
                        name = f"{metric}_{side}"
                        if name in row:
                            table.loc[index, f"common_{name}"] = row[name]
                table.loc[index, "common_change"] = row["change"]
                table.loc[index, "before_sample_selection_change"] = row["estimate_before"] - table.at[index, "estimate_before"]
                table.loc[index, "after_sample_selection_change"] = table.at[index, "estimate_after"] - row["estimate_after"]
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def structural_loss(original, transformed, *, row_keys=None, renamed=None, audit=None, suppression_mask=None):
    """Summarize retained columns, aligned records, missingness, and cardinality."""
    renamed = {} if renamed is None else renamed
    _columns(original, list(renamed))
    _columns(transformed, list(renamed.values()))
    mapping = {column: renamed.get(column, column) for column in original
               if renamed.get(column, column) in transformed}
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Renaming must map distinct original columns to distinct targets.")
    alignment = verified_alignment(original, transformed, row_keys) if row_keys is not None else None
    if suppression_mask is not None:
        if alignment is None:
            raise ValueError("Suppression comparison requires verified row alignment.")
        if (not isinstance(suppression_mask, pd.DataFrame)
                or not suppression_mask.index.equals(pd.RangeIndex(len(transformed)))
                or not suppression_mask.columns.is_unique or not set(suppression_mask) <= set(transformed)
                or not all(pd.api.types.is_bool_dtype(dtype) for dtype in suppression_mask.dtypes)
                or suppression_mask.isna().to_numpy().any()):
            raise ValueError("Supply a positional Boolean suppression mask.")
        if (suppression_mask & transformed[suppression_mask.columns].notna().reset_index(drop=True)).any().any():
            raise ValueError("Suppressed cells must be missing.")
    records = []
    rules = {}
    if audit is not None:
        rules = audit.groupby("variable")["changed_cells"].sum().to_dict()
    for before, after in mapping.items():
        a, b = original[before], transformed[after]
        changed = np.nan
        newly_missing = np.nan
        if alignment is not None:
            left, right = alignment
            av, bv = a.iloc[left].reset_index(drop=True), b.iloc[right].reset_index(drop=True)
            observed = av.notna() & bv.notna()
            equal = av.isna() & bv.isna()
            equal.loc[observed] = av.loc[observed].astype(object).eq(bv.loc[observed].astype(object)).fillna(False)
            changed = int((~equal).sum())
            newly_missing = int((av.notna() & bv.isna()).sum())
        suppressed = None
        if suppression_mask is not None and after in suppression_mask:
            suppressed = int(suppression_mask[after].sum())
            left, right = alignment
            if (suppression_mask[after].iloc[right].to_numpy() & a.iloc[left].isna().to_numpy()).any():
                raise ValueError("A pre-existing missing value cannot be newly suppressed.")
        records.append({"original_variable": before, "candidate_variable": after,
                        "status": "renamed" if before != after else "transformed" if changed > 0 else "retained",
                        "changed_cells": changed, "audit_changed_cells": rules.get(before, 0),
                        "missing_before": int(a.isna().sum()), "missing_after": int(b.isna().sum()),
                        "newly_missing_aligned": newly_missing, "suppressed_cells": suppressed,
                        "distinct_before": a.nunique(), "distinct_after": b.nunique(),
                        "cardinality_loss": a.nunique()-b.nunique()})
    for column in original.columns.difference(list(mapping), sort=False):
        records.append({"original_variable": column, "status": "removed",
                        "distinct_before": original[column].nunique(), "missing_before": int(original[column].isna().sum()),
                        "audit_changed_cells": rules.get(column, 0)})
    for column in transformed.columns.difference(list(mapping.values()), sort=False):
        records.append({"candidate_variable": column, "status": "added", "distinct_after": transformed[column].nunique()})
    retained = len(alignment[0]) if alignment is not None else None
    return {"variables": pd.DataFrame(records), "summary": {
        "original_records": len(original), "candidate_records": len(transformed),
        "retained_records": retained,
        "record_retention_percent": 100*retained/len(original) if retained is not None and len(original) else np.nan,
        "retained_variables": len(mapping), "removed_variables": len(original.columns)-len(mapping),
        "added_variables": len(transformed.columns)-len(mapping),
        "variable_retention_percent": 100*len(mapping)/len(original.columns) if len(original.columns) else np.nan,
        "suppressed_cells": int(suppression_mask.to_numpy().sum()) if suppression_mask is not None else None,
        "suppressed_records": int(suppression_mask.any(axis=1).sum()) if suppression_mask is not None else None,
    }}


def distribution_preservation(original, transformed, *, categorical=(), numerical=()):
    """Compare explicitly harmonized representations using observed values."""
    _columns(original, [*categorical, *numerical])
    _columns(transformed, [*categorical, *numerical])
    summaries, details = [], []
    for column in categorical:
        a, b = original[column], transformed[column]
        levels = list(pd.unique(pd.concat([a, b]).dropna()))
        left = a.value_counts().reindex(levels, fill_value=0)
        right = b.value_counts().reindex(levels, fill_value=0)
        p = left / left.sum() if left.sum() else left * np.nan
        q = right / right.sum() if right.sum() else right * np.nan
        valid = bool(left.sum() and right.sum())
        details.append(pd.DataFrame({"variable": column, "category": levels,
                                     "count_before": left.to_numpy(), "count_after": right.to_numpy(),
                                     "proportion_before": p.to_numpy(), "proportion_after": q.to_numpy(),
                                     "percentage_point_change": 100*(q-p).to_numpy()}))
        summaries.append({"variable": column, "n_before": int(left.sum()), "n_after": int(right.sum()),
                          "max_abs_percentage_point": 100*(q-p).abs().max() if valid else np.nan,
                          "total_variation": .5*(q-p).abs().sum() if valid else np.nan,
                          "js_divergence_base2": jensenshannon(p,q,base=2)**2 if valid else np.nan})
    for column in numerical:
        a, b = _numeric(original[column]).dropna(), _numeric(transformed[column]).dropna()
        summaries.append({"variable": column, "n_before": len(a), "n_after": len(b),
                          "ks_distance": stats.ks_2samp(a,b).statistic if len(a) and len(b) else np.nan})
    return {"summary": pd.DataFrame(summaries),
            "categories": pd.concat(details, ignore_index=True) if details else pd.DataFrame()}


def subgroup_retention(original, transformed, column, row_keys, suppression_mask=None):
    left, right = verified_alignment(original, transformed, row_keys)
    a, b = original[column], transformed[column]
    rows = []
    suppressed = (suppression_mask[column].iloc[right].to_numpy(dtype=bool)
                  if suppression_mask is not None and column in suppression_mask else None)
    for level in a.dropna().unique():
        original_count = int(a.eq(level).sum())
        old = a.iloc[left].eq(level).fillna(False).to_numpy(dtype=bool)
        new = b.iloc[right]
        retained = int((old & new.eq(level).fillna(False).to_numpy(dtype=bool)).sum())
        unknown = int((old & new.isna().to_numpy()).sum())
        rows.append({"group": level, "original_count": original_count,
                     "candidate_count": int(b.eq(level).sum()), "retained_members": retained,
                     "unknown_membership": unknown,
                     "suppressed_membership": int((old & suppressed).sum()) if suppressed is not None else None,
                     "removed_records": original_count-int(old.sum()),
                     "changed_membership": int(old.sum())-retained-unknown,
                     "retention_percent": 100*retained/original_count})
    return pd.DataFrame(rows)


def tolerance_result(value, limit=None):
    """Apply an explicit maximum absolute change tolerance."""
    if limit is None:
        return "unspecified"
    if not np.isfinite(limit) or limit < 0:
        raise ValueError("Tolerance must be finite and nonnegative.")
    if pd.isna(value) or not np.isfinite(value):
        return "unevaluable"
    return "met" if abs(value) <= limit else "unmet"


def privacy_utility_assessment(original, candidate, *, harmonized_original, row_keys, quasi_identifiers,
                               k_values, specifications, categorical=(), numerical=(), subgroup=None,
                               audit=None, suppression_mask=None, tolerances=None):
    """Combine separate risk and utility tables for one verified candidate version."""
    from .disclosure_risk import assess_k_anonymity

    tolerances = {} if tolerances is None else tolerances
    if not original.index.equals(harmonized_original.index):
        raise ValueError("Harmonization must preserve the original verified row order.")
    structural = structural_loss(original, candidate, row_keys=row_keys,
                                 audit=audit, suppression_mask=suppression_mask)
    distributions = distribution_preservation(harmonized_original, candidate,
                                               categorical=categorical, numerical=numerical)
    comparisons = compare_utility(harmonized_original, candidate, specifications, row_keys=row_keys,
                                  near_zero=tolerances.get("near_zero", 1e-6))
    comparisons["tolerance"] = [
        tolerances.get("analyses", {}).get(row.analysis_id, {}).get(row.statistic)
        for row in comparisons.itertuples()
    ]
    comparisons["tolerance_status"] = [
        tolerance_result(row.change, row.tolerance if pd.notna(row.tolerance) else None)
        for row in comparisons.itertuples()
    ]
    assessments = []
    for name, data in (("original", original), ("candidate", candidate)):
        for k in k_values:
            for policy in ("exact_pattern", "complete_case"):
                assessments.append(assess_k_anonymity(data, quasi_identifiers, k, missing=policy)["summary"].assign(
                    stage=name, missing_policy=policy))
    checks = []
    for row in distributions["summary"].to_dict("records"):
        for metric in ("max_abs_percentage_point", "total_variation", "js_divergence_base2", "ks_distance"):
            limit = tolerances.get("distributions", {}).get(row["variable"], {}).get(metric)
            if metric in row and (pd.notna(row[metric]) or limit is not None):
                checks.append({"variable": row["variable"], "metric": metric, "value": row[metric],
                               "tolerance": limit, "status": tolerance_result(row[metric], limit)})
    return {"privacy": pd.concat(assessments, ignore_index=True), "structural": structural,
            "harmonization": structural_loss(original, harmonized_original, row_keys=(row_keys[0], row_keys[0])),
            "distributions": distributions, "analyses": comparisons,
            "distribution_tolerances": pd.DataFrame(checks),
            "subgroups": subgroup_retention(harmonized_original, candidate, subgroup, row_keys, suppression_mask)
                         if subgroup is not None else pd.DataFrame()}
