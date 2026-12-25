"""Validate survey responses against explicit, dataset-independent rules."""

import math
import operator
from numbers import Integral, Real

import numpy as np
import pandas as pd


class RuleConfigurationError(ValueError):
    """A rule or its referenced schema is invalid."""


_COMPARISONS = {
    "eq": operator.eq, "ne": operator.ne, "lt": operator.lt,
    "le": operator.le, "gt": operator.gt, "ge": operator.ge,
}
_PRESENCE = {"is_missing", "is_present"}
_MEMBERSHIP = {"in", "not_in"}
_STATUSES = ("passed", "failed", "not_applicable", "unevaluable")
_FIELDS = {
    "range": {"min", "max", "min_inclusive", "max_inclusive", "integer"},
    "categories": {"values"},
    "required": set(),
    "conditional_required": {"when"},
    "logic": {"assert", "when"},
    "skip": {"when"},
    "group_consistency": {"group_by"},
}


def _literal(value):
    return type(value) in (str, bool, int) or (type(value) is float and math.isfinite(value))


def _column(name, columns):
    if not isinstance(name, str) or name not in columns:
        raise RuleConfigurationError(f"Unknown or invalid column {name!r}.")


def _condition_schema(condition, columns):
    if not isinstance(condition, dict):
        raise RuleConfigurationError("A condition must be an object.")
    keys = set(condition)
    if keys in ({"and"}, {"or"}):
        children = next(iter(condition.values()))
        if not isinstance(children, list) or not children:
            raise RuleConfigurationError("AND/OR requires a nonempty list of conditions.")
        for child in children:
            _condition_schema(child, columns)
        return

    _column(condition.get("column"), columns)
    op = condition.get("op")
    if not isinstance(op, str):
        raise RuleConfigurationError("A comparison needs an operator.")
    operands = keys - {"column", "op"}
    if op in _PRESENCE and not operands:
        return
    if op in _COMPARISONS:
        if operands == {"other_column"}:
            _column(condition["other_column"], columns)
            return
        if operands == {"value"} and _literal(condition["value"]):
            return
    if op in _MEMBERSHIP and operands == {"values"}:
        values = condition["values"]
        if isinstance(values, list) and values and all(_literal(value) for value in values):
            return
    raise RuleConfigurationError(f"Invalid operator or operands for {op!r}.")


def validate_rule_configuration(data: pd.DataFrame, config: dict) -> None:
    """Raise RuleConfigurationError before running any data checks."""
    if not data.columns.is_unique:
        raise RuleConfigurationError("DataFrame column labels must be unique.")
    if not isinstance(config, dict) or set(config) != {"rules"} or not isinstance(config["rules"], list):
        raise RuleConfigurationError("Configuration must be an object containing a rules list.")

    seen = set()
    for position, rule in enumerate(config["rules"]):
        try:
            if not isinstance(rule, dict):
                raise RuleConfigurationError("Each rule must be an object.")
            rule_id, kind = rule.get("id"), rule.get("type")
            if not isinstance(rule_id, str) or not rule_id.strip() or rule_id in seen:
                raise RuleConfigurationError("Rule IDs must be nonempty, unique strings.")
            if not isinstance(kind, str) or kind not in _FIELDS:
                raise RuleConfigurationError(f"Unknown rule type {kind!r}.")
            if set(rule) - {"id", "type", "variable", "description"} - _FIELDS[kind]:
                raise RuleConfigurationError("Unexpected rule fields.")
            _column(rule.get("variable"), data.columns)
            if not isinstance(rule.get("description"), str) or not rule["description"].strip():
                raise RuleConfigurationError("A nonempty description is required.")
            if kind == "range":
                bounds = {key: rule[key] for key in ("min", "max") if key in rule}
                if (not bounds and rule.get("integer") is not True) or any(
                    type(value) not in (int, float) or not _literal(value)
                    for value in bounds.values()
                ):
                    raise RuleConfigurationError("A range needs at least one finite numeric bound or an integer-only requirement.")
                for flag in ("min_inclusive", "max_inclusive", "integer"):
                    if flag in rule and type(rule[flag]) is not bool:
                        raise RuleConfigurationError(f"{flag} must be Boolean.")
                low, high = bounds.get("min", -math.inf), bounds.get("max", math.inf)
                if low > high or (low == high and not (
                    rule.get("min_inclusive", True) and rule.get("max_inclusive", True)
                )):
                    raise RuleConfigurationError("Range bounds define an empty interval.")
                for bound in ("min", "max"):
                    if f"{bound}_inclusive" in rule and bound not in bounds:
                        raise RuleConfigurationError(f"{bound}_inclusive requires {bound}.")
            if kind == "categories":
                _condition_schema(
                    {"column": rule["variable"], "op": "in", "values": rule.get("values")},
                    data.columns,
                )
            if "when" in rule or kind in {"conditional_required", "skip"}:
                _condition_schema(rule.get("when"), data.columns)
            if kind == "logic":
                _condition_schema(rule.get("assert"), data.columns)
            if kind == "group_consistency":
                groups = rule.get("group_by")
                if not isinstance(groups, list) or not groups:
                    raise RuleConfigurationError("group_by must list at least one column.")
                for group in groups:
                    _column(group, data.columns)
                if len(set(groups)) != len(groups) or rule["variable"] in groups:
                    raise RuleConfigurationError("Grouping columns must be distinct from each other and the target.")
            seen.add(rule_id)
        except RuleConfigurationError as error:
            raise RuleConfigurationError(f"Rule at position {position}: {error}") from error


def _is_bool(value):
    return isinstance(value, (bool, np.bool_))


def _equal(left, right):
    return _is_bool(left) == _is_bool(right) and bool(left == right)


def _compare(left, right, op):
    if pd.isna(left) or pd.isna(right):
        return pd.NA
    if op in {"eq", "ne"}:
        equal = _equal(left, right)
        return equal if op == "eq" else not equal
    if _is_bool(left) or _is_bool(right):
        return pd.NA
    try:
        return bool(_COMPARISONS[op](left, right))
    except (TypeError, ValueError):
        return pd.NA


def _condition(data, node):
    if "and" in node or "or" in node:
        op, children = next(iter(node.items()))
        combine = operator.and_ if op == "and" else operator.or_
        result = _condition(data, children[0])
        for child in children[1:]:
            result = combine(result, _condition(data, child))
        return result

    source = data[node["column"]]
    op = node["op"]
    if op in _PRESENCE:
        return pd.array(source.isna() if op == "is_missing" else source.notna(), dtype="boolean")
    if op in _MEMBERSHIP:
        return pd.array([
            pd.NA if pd.isna(value) else
            any(_equal(value, allowed) for allowed in node["values"]) == (op == "in")
            for value in source
        ], dtype="boolean")
    if "other_column" in node:
        results = [_compare(left, right, op) for left, right in zip(source, data[node["other_column"]])]
    else:
        results = [_compare(value, node["value"], op) for value in source]
    return pd.array(results, dtype="boolean")


def _in_range(value, rule):
    if pd.isna(value):
        return pd.NA
    if _is_bool(value) or not isinstance(value, Real):
        return False
    if not isinstance(value, Integral) and not math.isfinite(value):
        return False
    left = operator.ge if rule.get("min_inclusive", True) else operator.gt
    right = operator.le if rule.get("max_inclusive", True) else operator.lt
    return (
        ("min" not in rule or left(value, rule["min"]))
        and ("max" not in rule or right(value, rule["max"]))
        and (not rule.get("integer", False) or value == int(value))
    )


def evaluate_condition(data: pd.DataFrame, condition: dict) -> pd.arrays.BooleanArray:
    """Validate and evaluate a safe condition in input row order."""
    if not data.columns.is_unique:
        raise RuleConfigurationError("DataFrame column labels must be unique.")
    _condition_schema(condition, data.columns)
    return _condition(data, condition)


def _group_status(data, rule):
    columns = rule["group_by"]
    variable = rule["variable"]
    complete = data[columns].notna().all(axis=1).to_numpy()
    observed = complete & data[variable].notna().to_numpy()
    status = np.full(len(data), "unevaluable", dtype=object)
    subsets = data.loc[observed, columns + [variable]]
    row_positions = subsets.index.to_numpy()
    values = subsets[variable].to_numpy()
    for positions in subsets.groupby(columns, sort=False, observed=True).indices.values():
        if len(positions) >= 2:
            first = values[positions[0]]
            agrees = all(_equal(values[position], first) for position in positions[1:])
            status[row_positions[positions]] = "passed" if agrees else "failed"
    return status


def _rule_status(data, rule, source):
    kind = rule["type"]
    if kind == "group_consistency":
        return _group_status(data, rule)

    applicable = _condition(data, rule["when"]) if "when" in rule else None
    if kind in {"required", "conditional_required"}:
        result = pd.array(source.notna(), dtype="boolean")
    elif kind == "skip":
        applicable = ~applicable
        result = pd.array(source.isna(), dtype="boolean")
    elif kind == "range":
        result = pd.array([_in_range(value, rule) for value in source], dtype="boolean")
    elif kind == "categories":
        result = _condition(data, {"column": rule["variable"], "op": "in", "values": rule["values"]})
    else:
        result = _condition(data, rule["assert"])

    status = np.full(len(data), "unevaluable", dtype=object)
    status[result.fillna(False).to_numpy(dtype=bool)] = "passed"
    status[(~result).fillna(False).to_numpy(dtype=bool)] = "failed"
    if applicable is not None:
        status[(~applicable).fillna(False).to_numpy(dtype=bool)] = "not_applicable"
        status[applicable.isna()] = "unevaluable"
    return status


def validate(data: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    """Return one check per rule and row, plus per-rule counts for all four statuses."""
    validate_rule_configuration(data, config)
    frame = data.reset_index(drop=True)
    checks = []
    summaries = []
    check_columns = [
        "rule_id", "rule_type", "variable", "row_position", "observed_value", "status", "description",
    ]
    for rule in config["rules"]:
        observed = frame[rule["variable"]]
        status = _rule_status(frame, rule, observed)
        metadata = {
            "rule_id": rule["id"], "rule_type": rule["type"], "variable": rule["variable"],
        }
        checks.append(pd.DataFrame({
            **metadata, "row_position": frame.index, "observed_value": observed.astype(object),
            "status": status, "description": rule["description"],
        }))
        counts = pd.Series(status).value_counts()
        summaries.append({**metadata, **{state: int(counts.get(state, 0)) for state in _STATUSES}})
    return {
        "checks": pd.concat(checks, ignore_index=True) if checks else pd.DataFrame(columns=check_columns),
        "summary": pd.DataFrame(summaries, columns=check_columns[:3] + list(_STATUSES)),
    }
