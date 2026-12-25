"""Researcher-configured transformations with separate internal audits."""

from math import isfinite
from numbers import Integral, Real

import numpy as np
import pandas as pd

from .data_quality import _columns
from .disclosure_risk import (
    _check_k,
    _codes,
    assess_k_anonymity,
    assess_sensitive_attributes,
    compare_disclosure_risk,
)


def _number(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and isfinite(value)


def _configure_columns(data, columns):
    if not isinstance(columns, list) or not all(isinstance(column, str) for column in columns):
        raise ValueError("Configured columns must be a list of strings.")
    return _columns(data, columns)


def _transform(data, rule):
    kind, variable = rule["type"], rule["variable"]
    source = data[variable].reset_index(drop=True)
    if kind in {"interval", "top_code", "bottom_code"}:
        if not source.dropna().map(_number).all():
            raise ValueError(f"{variable}: numerical transformations require finite numbers.")
    if kind == "interval":
        edges, labels = rule.get("boundaries"), rule.get("labels")
        if (not isinstance(edges, list) or len(edges) < 2 or not all(map(_number, edges))
                or any(a >= b for a, b in zip(edges, edges[1:]))):
            raise ValueError("Interval boundaries must be finite and strictly increasing.")
        if (not isinstance(labels, list) or len(labels) != len(edges) - 1
                or not all(isinstance(label, str) and label.strip() for label in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError("Supply distinct, nonempty interval labels.")
        # All intervals are left-closed, with the final upper endpoint also included.
        result = pd.cut(source.astype(float), edges, labels=labels, right=False).astype(object)
        result.loc[source.eq(edges[-1]).fillna(False)] = labels[-1]
    elif kind in {"top_code", "bottom_code"}:
        limit = rule.get("limit")
        if not _number(limit):
            raise ValueError("Coding limits must be finite numbers.")
        replace = (source.gt(limit) if kind == "top_code" else source.lt(limit)).fillna(False)
        result = source.astype(object).mask(replace, limit)
    elif "hierarchy_column" in rule:
        parent = rule["hierarchy_column"]
        _configure_columns(data, [parent])
        if parent == variable:
            raise ValueError("A hierarchy column must differ from its target.")
        hierarchy = data[[variable, parent]].dropna()
        if hierarchy.groupby(variable, sort=False)[parent].nunique().gt(1).any():
            raise ValueError("A hierarchy cannot assign one child to multiple parents.")
        result = data[parent].reset_index(drop=True).astype(object)
    else:
        mappings = rule.get("mapping")
        if not isinstance(mappings, list) or not mappings:
            raise ValueError("Supply a nonempty mapping list of [source, target] pairs.")
        lookup = {}
        for pair in mappings:
            if (not isinstance(pair, list) or len(pair) != 2 or not all(
                isinstance(value, (str, bool)) or _number(value) for value in pair
            ) or pair[0] in lookup):
                raise ValueError("Mapping pairs must contain scalar values with unique source keys.")
            lookup[pair[0]] = pair[1]
        result = source.map(lookup).astype(object)

    unmatched = source.notna() & result.isna()
    if unmatched.any() and rule.get("unmatched", "error") == "error":
        raise ValueError(f"{variable}: {int(unmatched.sum())} observed values were unmatched.")
    result = result.mask(source.isna() | unmatched, source)
    return source, result, unmatched


def generalize(data: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    """Apply explicit rules without modifying the source or adding release columns."""
    if not isinstance(config, dict) or set(config) - {"rules", "direct_identifiers", "remove_columns"}:
        raise ValueError("Unknown generalization configuration fields.")
    direct = _configure_columns(data, config.get("direct_identifiers", []))
    removed = _configure_columns(data, config.get("remove_columns", []))
    if set(direct) & set(removed):
        raise ValueError("Removal lists must be disjoint.")
    rules = config.get("rules", [])
    if not isinstance(rules, list):
        raise ValueError("rules must be a list.")
    allowed = {
        "interval": {"boundaries", "labels", "unmatched"},
        "top_code": {"limit"}, "bottom_code": {"limit"},
        "recode": {"mapping", "unmatched"},
        "geography": {"mapping", "hierarchy_column", "unmatched"},
    }
    candidate = data.copy()
    audit = []
    used = set(direct + removed)
    for rule in rules:
        if not isinstance(rule, dict) or rule.get("type") not in allowed:
            raise ValueError("Unknown generalization rule type.")
        kind, variable = rule["type"], rule.get("variable")
        _configure_columns(data, [variable])
        if (set(rule) - allowed[kind] - {"type", "variable"}
                or rule.get("unmatched", "error") not in ("error", "keep")
                or ("mapping" in rule and "hierarchy_column" in rule)):
            raise ValueError("Invalid generalization rule fields.")
        if variable in used:
            raise ValueError("Each column can have at most one transformation or removal.")
        used.add(variable)
        source, result, unmatched = _transform(data, rule)
        changed = (source.notna() & ~source.astype(object).eq(result).fillna(False)).to_numpy()
        if changed.any():
            candidate[variable] = result.infer_objects().array
        audit.append({
            "variable": variable, "operation": kind,
            "changed_cells": int(changed.sum()), "affected_records": int(changed.sum()),
            "unmatched_records": int(unmatched.sum()), "row_positions": tuple(np.flatnonzero(changed)),
        })
    for variable in direct + removed:
        audit.append({
            "variable": variable, "operation": "remove_direct_identifier" if variable in direct else "remove_column",
            "changed_cells": len(data), "affected_records": len(data), "unmatched_records": 0,
            "row_positions": tuple(range(len(data))),
        })
    return {"data": candidate.drop(columns=direct + removed), "audit": pd.DataFrame(audit, columns=[
        "variable", "operation", "changed_cells", "affected_records", "unmatched_records", "row_positions",
    ])}


def _nonnegative_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")
    return int(value)


def _suppression_move(data, qis, eligible, k, remaining, costs):
    codes = _codes(data, qis)
    best = None
    for order, variable in enumerate(eligible):
        column = qis.index(variable)
        buckets = {}
        for position, row in enumerate(map(tuple, codes)):
            projected = row[:column] + row[column + 1:]
            buckets.setdefault(projected, {}).setdefault(row[column], []).append(position)
        for classes in buckets.values():
            blank = classes.get(-1, [])
            observed = [rows for code, rows in classes.items() if code != -1]
            small = sorted((rows for rows in observed if len(rows) < k), key=lambda rows: (len(rows), rows[0]))
            if not small and not 0 < len(blank) < k:
                continue
            donors = min((rows for rows in observed if len(rows) >= k),
                         key=lambda rows: (len(rows), rows[0]), default=None)
            options = []
            batch = []
            for rows in small:
                batch.extend(rows)
                if len(batch) + len(blank) >= k:
                    options.append((batch.copy(), len(batch)))
            if len(batch) + len(blank) < k and donors is not None:
                options.append((batch + donors, len(batch)))
            for positions, affected in options:
                gain = affected + (len(blank) if len(blank) < k else 0)
                if not positions or len(positions) > remaining[variable] or gain <= 0:
                    continue
                rank = (-gain / (len(positions) * costs[variable]), -gain,
                        len(positions), order, min(positions))
                if best is None or rank < best[0]:
                    best = rank, variable, positions
    return best


def suppress_cells(data: pd.DataFrame, config: dict) -> dict:
    """Greedily merge whole exact-pattern classes by blanking selected QI cells."""
    fields = {"quasi_identifiers", "k", "eligible", "protected", "costs",
              "max_cells", "per_variable_limits", "max_iterations"}
    if not isinstance(config, dict) or set(config) - fields:
        raise ValueError("Invalid suppression configuration fields.")
    qis = _configure_columns(data, config.get("quasi_identifiers"))
    if not qis:
        raise ValueError("Select at least one quasi-identifier.")
    eligible = _configure_columns(data, config.get("eligible"))
    protected = _configure_columns(data, config.get("protected", []))
    if not set(eligible) <= set(qis) or set(eligible) & set(protected):
        raise ValueError("Eligible columns must be QIs and cannot be protected.")
    k = _check_k(config.get("k"))
    budget = _nonnegative_integer(config.get("max_cells"), "max_cells")
    max_iterations = _nonnegative_integer(config.get("max_iterations", 100), "max_iterations")
    costs = config.get("costs", {})
    limits = config.get("per_variable_limits", {})
    if any(not isinstance(setting, dict) or set(setting) - set(eligible) for setting in (costs, limits)):
        raise ValueError("Costs and limits can only name eligible variables.")
    costs = {column: costs.get(column, 1) for column in eligible}
    if any(not _number(cost) or cost <= 0 for cost in costs.values()):
        raise ValueError("Suppression costs must be finite and positive.")
    limits = {column: _nonnegative_integer(limits.get(column, budget), "variable limit")
              for column in eligible}

    candidate = data.copy()
    mask = pd.DataFrame(False, index=pd.RangeIndex(len(data)), columns=qis)
    observed = data[eligible].notna().sum()
    assessment = assess_k_anonymity(candidate, qis, k)
    below = int(assessment["summary"].below_k_count.item())
    initial_below = below
    audit = []
    used = dict.fromkeys(eligible, 0)
    total = 0
    iterations = 0
    while True:
        if not len(data) or k > len(data):
            reason = "empty_sample" if not len(data) else "k_exceeds_sample"
            break
        if below == 0:
            reason = "target_met"
            break
        if total >= budget:
            reason = "cell_budget_exhausted"
            break
        if iterations >= max_iterations:
            reason = "iteration_limit"
            break
        remaining = {column: min(budget - total, limits[column] - used[column]) for column in eligible}
        move = _suppression_move(candidate, qis, eligible, k, remaining, costs)
        if move is None:
            reason = "no_feasible_improving_move"
            break
        _, variable, positions = move
        updated = candidate.copy()
        updated[variable] = updated[variable].astype(object)
        slot = updated.columns.get_loc(variable)
        updated.iloc[positions, slot] = pd.NA
        assessment = assess_k_anonymity(updated, qis, k)
        remaining_below = int(assessment["summary"].below_k_count.item())
        if remaining_below >= below:
            reason = "candidate_failed_reassessment"
            break
        iterations += 1
        audit.extend({"iteration": iterations, "variable": variable, "row_position": position,
                      "below_k_before": below, "below_k_after": remaining_below} for position in positions)
        candidate = updated
        mask.iloc[positions, mask.columns.get_loc(variable)] = True
        below = remaining_below
        used[variable] += len(positions)
        total += len(positions)
    by_variable = pd.DataFrame([
        {"variable": column, "eligible_observed_cells": int(observed[column]) if column in used else 0,
         "suppressed_cells": used.get(column, 0),
         "suppression_percent": (100 * used[column] / observed[column]
                                 if column in used and observed[column] else np.nan),
         "missing_before": int(data[column].isna().sum()),
         "missing_after": int(candidate[column].isna().sum())}
        for column in qis
    ])
    observed_total = int(observed.sum())
    affected = int(mask.any(axis=1).sum())
    return {
        "data": candidate, "mask": mask, "by_variable": by_variable,
        "audit": pd.DataFrame(audit, columns=[
            "iteration", "variable", "row_position", "below_k_before", "below_k_after",
        ]),
        "summary": {
            "k": k, "newly_suppressed_cells": total, "eligible_observed_cells": observed_total,
            "suppression_percent": 100 * total / observed_total if observed_total else np.nan,
            "affected_records": affected, "affected_percent": 100 * affected / len(data) if len(data) else np.nan,
            "below_k_before": initial_below, "below_k_after": below, "iterations": iterations,
            "target_met": reason == "target_met", "stopping_reason": reason,
        },
    }


def anonymization_workflow(data: pd.DataFrame, config: dict) -> dict:
    """Assess or transform data and return a candidate separately from internal reports."""
    allowed = {
        "quasi_identifiers", "direct_identifiers", "k", "generalization",
        "suppression", "sensitive", "assessment_only",
    }
    if not isinstance(config, dict) or set(config) - allowed:
        raise ValueError("Invalid workflow configuration fields.")
    qis = _configure_columns(data, config.get("quasi_identifiers"))
    direct = _configure_columns(data, config.get("direct_identifiers"))
    if not qis or set(qis) & set(direct):
        raise ValueError("Select QIs separately from direct identifiers.")
    k = _check_k(config.get("k"))
    assessment_only = config.get("assessment_only", False)
    if not isinstance(assessment_only, bool):
        raise ValueError("assessment_only must be Boolean.")
    global_config = config.get("generalization", {})
    if not isinstance(global_config, dict) or set(global_config) - {"rules", "remove_columns"}:
        raise ValueError("Supply only rules and remove_columns under generalization.")
    removed = _configure_columns(data, global_config.get("remove_columns", []))
    if set(qis) & set(removed):
        raise ValueError("Remove no selected QIs from the comparison dataset.")
    suppression_config = config.get("suppression")
    if suppression_config is not None and (
        not isinstance(suppression_config, dict) or set(suppression_config) & {"k", "quasi_identifiers"}
    ):
        raise ValueError("Workflow suppression inherits the selected QIs and k.")
    sensitive = config.get("sensitive")
    if (not isinstance(sensitive, dict)
            or set(sensitive) != {"attributes", "l", "concentration_threshold"}):
        raise ValueError("Configure attributes, l, and concentration_threshold under sensitive.")
    attributes = _configure_columns(data, sensitive["attributes"])
    if not attributes or set(attributes) & (set(direct) | set(removed)):
        raise ValueError("Select sensitive attributes retained in both datasets.")

    def attribute_reports(frame):
        return {
            policy: assess_sensitive_attributes(
                frame, qis, attributes, l=sensitive["l"],
                concentration_threshold=sensitive["concentration_threshold"], missing=policy,
            )
            for policy in ("exact_pattern", "complete_case")
        }

    initial = assess_k_anonymity(data, qis, k)
    attributes_before = attribute_reports(data)
    global_result = generalize(data, {} if assessment_only else {**global_config, "direct_identifiers": direct})
    candidate = global_result["data"]
    suppression = None
    if suppression_config is not None and not assessment_only:
        suppression = suppress_cells(candidate, {**suppression_config, "quasi_identifiers": qis, "k": k})
        candidate = suppression["data"]
    comparison = compare_disclosure_risk(
        data, candidate, dict(zip(qis, qis)), k,
        suppression_mask=suppression["mask"] if suppression is not None else None,
        transformation_audit=global_result["audit"],
    )
    final = comparison["summary"].query(
        "cohort == 'available' and stage == 'transformed' and missing_policy == 'exact_pattern'"
    ).iloc[0]
    target_met = bool(final.assessed_records and final.below_k_count == 0)
    return {
        "candidate": None if assessment_only else candidate,
        "status": {
            "k": k, "target_met": target_met,
            "candidate_status": ("assessment_only" if assessment_only else
                                 "exact_pattern_target_met" if target_met else "incomplete_candidate"),
            "below_k": int(final.below_k_count),
        },
        "internal": {
            "initial": initial, "comparison": comparison,
            "suppression": ({key: value for key, value in suppression.items() if key != "data"}
                            if suppression is not None else None),
            "sensitive_before": attributes_before,
            "sensitive_after": attributes_before if assessment_only else attribute_reports(candidate),
        },
    }
