"""Explicit, transactional cleaning with separate record lineage and audit data."""

import copy
import json
import hashlib
from decimal import Decimal, InvalidOperation
import operator

import numpy as np
import pandas as pd

from .data_quality import _columns, exact_duplicates, duplicate_identifiers
from .validation import evaluate_condition, validate_rule_configuration, validate, RuleConfigurationError


_FIELDS = {
    "set": {"variable", "value"},
    "standardize_missing": {"variable", "values", "blank"},
    "impute": {"variable", "method", "value", "group_by"},
    "complete_case": {"columns"},
    "duplicates": {"match", "columns", "strategy", "order_by", "priority_columns", "tie"},
    "remove_records": {"rows"},
    "recode": {"variable", "target", "overwrite", "mapping", "unmatched"},
    "interval": {"variable", "target", "overwrite", "boundaries", "labels", "unmatched"},
    "numeric": {"variable", "target", "overwrite", "dtype", "on_failure"},
    "normalize_string": {"variable", "target", "overwrite", "strip", "case"},
    "indicator": {"variable", "target", "overwrite", "positive", "negative"},
    "derive": {"target", "expression"},
    "unit_conversion": {"variable", "target", "overwrite", "factor", "offset", "from_unit", "to_unit"},
    "rename": {"variable", "target"},
    "remove_column": {"variable"},
    "correct": {"rules"},
    "flag": {"variable"},
}
_COMMON = {"id", "type", "reason", "when", "max_cells", "max_records"}


def _literal(value):
    return value is None or isinstance(value, (str, bool, int)) or (
        isinstance(value, float) and np.isfinite(value)
    )


def _equal(left, right):
    if pd.isna(left) or pd.isna(right):
        return bool(pd.isna(left) and pd.isna(right))
    if isinstance(left, (bool, np.bool_)) != isinstance(right, (bool, np.bool_)):
        return False
    return bool(left == right)


def _mask(data, condition):
    if condition is None:
        return pd.Series(True, index=data.index)
    return pd.Series(evaluate_condition(data, condition).fillna(False), index=data.index, dtype=bool)


def _assign(data, variable, mask, values):
    if not np.asarray(mask).any():
        return
    source = data[variable].astype(object)
    source.loc[mask] = values
    data[variable] = source.infer_objects()


def _configuration(data, config):
    if not isinstance(config, dict) or set(config) - {"operations", "protected"}:
        raise ValueError("Invalid cleaning configuration fields.")
    json.dumps(config, allow_nan=False)
    protected = config.get("protected", [])
    if not isinstance(protected, list):
        raise ValueError("protected must be a list.")
    _columns(data, protected)
    operations = config.get("operations")
    if not isinstance(operations, list):
        raise ValueError("operations must be an ordered list.")
    seen = set()
    for op in operations:
        if not isinstance(op, dict) or not isinstance(op.get("type"), str) or op["type"] not in _FIELDS:
            raise ValueError("Unknown cleaning operation.")
        if set(op) - _COMMON - _FIELDS[op["type"]]:
            raise ValueError(f"Unknown fields for {op['type']}.")
        if not isinstance(op.get("id"), str) or not op["id"].strip() or op["id"] in seen:
            raise ValueError("Operation IDs must be unique, nonempty strings.")
        seen.add(op["id"])
        if not isinstance(op.get("reason"), str) or not op["reason"].strip():
            raise ValueError("A researcher-provided reason is required.")
        for limit in ("max_cells", "max_records"):
            if limit in op and (type(op[limit]) is not int or op[limit] < 0):
                raise ValueError("Limits must be nonnegative integers.")
    if sum(op["type"] == "correct" for op in operations) > 1:
        raise ValueError("Use a single simultaneous correction block to avoid repeated correction cycles.")
    return operations, set(protected)


def _target(data, op, protected):
    variable = op.get("variable")
    if not isinstance(variable,str) or not variable.strip():
        raise ValueError("Select an explicit target variable.")
    _columns(data, [variable])
    if variable in protected:
        raise ValueError(f"{variable!r} is protected.")
    return variable


def _applicability(data, variable, validation_rules):
    applicable = pd.Series(True, index=data.index, dtype="boolean")
    if validation_rules is not None:
        for rule in validation_rules["rules"]:
            if rule["variable"] == variable and rule["type"] in ("skip", "conditional_required"):
                applicable &= pd.Series(evaluate_condition(data, rule["when"]), index=data.index)
    return applicable


def _impute(data, op, variable, mask, validation_rules):
    method = op.get("method")
    if method not in ("constant", "mean", "median", "mode"):
        raise ValueError("Choose an explicit imputation method.")
    if method == "constant" and ("value" not in op or not _literal(op["value"]) or op["value"] is None):
        raise ValueError("Constant imputation requires a nonmissing scalar.")
    if method != "constant" and "value" in op:
        raise ValueError("Only constant imputation uses value.")
    groups = op.get("group_by", [])
    if not isinstance(groups, list):
        raise ValueError("group_by must be a list.")
    _columns(data, groups)
    if variable in groups:
        raise ValueError("The target cannot be its own grouping variable.")
    if method == "constant" and groups:
        raise ValueError("Constant imputation does not use groups.")
    applicable = _applicability(data, variable, validation_rules)
    eligible = mask & applicable.fillna(False)
    missing = data[variable].isna() & eligible
    source = data[variable]
    tied = empty = missing_group = 0
    if method == "constant":
        _assign(data, variable, missing, op["value"])
    else:
        source = source.astype(object).copy()
        if groups:
            complete_keys = data[groups].notna().all(axis=1)
            missing_group = int((missing & ~complete_keys).sum())
            complete = data.loc[eligible & complete_keys]
            partitions = complete.groupby(groups, sort=False, observed=True).indices
            positions = [complete.index[indices] for indices in partitions.values()]
        else:
            positions = [data.index[eligible]]
        for indices in positions:
            donors = source.loc[indices].dropna()
            targets = source.loc[indices].isna()
            if not targets.any():
                continue
            if donors.empty:
                empty += int(targets.sum())
                continue
            if method in ("mean", "median"):
                from .analysis import _numeric
                donors = _numeric(donors).dropna()
                if donors.empty:
                    empty += int(targets.sum())
                    continue
                value = donors.mean() if method == "mean" else donors.median()
            else:
                modes = donors.mode()
                if len(modes) != 1:
                    tied += int(targets.sum())
                    continue
                value = modes.iloc[0]
            source.loc[indices[targets]] = value
        data[variable] = source.infer_objects()
    unresolved = int((missing & data[variable].isna()).sum())
    structural = int((mask & data[variable].isna() & applicable.eq(False).fillna(False)).sum())
    unknown = int((mask & data[variable].isna() & applicable.isna()).sum())
    return [f"Unresolved applicable missing: {unresolved}; structural missing: {structural}; unknown applicability: {unknown}; tied mode: {tied}; empty donors: {empty}; missing group keys: {missing_group}."]


def _duplicate_groups(data, op):
    match = op.get("match")
    if match == "exact":
        if "columns" in op:
            raise ValueError("Exact duplicate detection uses every column.")
        return exact_duplicates(data)["groups"]
    if match == "identifier":
        columns = op.get("columns")
        if not isinstance(columns, list) or not columns:
            raise ValueError("Select identifier columns.")
        return duplicate_identifiers(data, columns)["groups"]
    raise ValueError("Choose exact or identifier matching.")


def _resolve_duplicates(data, op, mask):
    strategy = op.get("strategy")
    if strategy not in ("flag", "keep_first", "keep_last", "keep_most_complete"):
        raise ValueError("Specify a duplicate resolution strategy.")
    order_by = op.get("order_by", [])
    priority = op.get("priority_columns", [])
    tie = op.get("tie", "unresolved")
    if not isinstance(order_by, list) or not isinstance(priority, list):
        raise ValueError("Ordering and priority columns must be lists.")
    _columns(data, order_by)
    _columns(data, priority)
    if strategy == "keep_most_complete" and not priority:
        raise ValueError("Select completeness priority columns.")
    if tie not in ("unresolved", "first", "last"):
        raise ValueError("Specify a valid tie strategy.")
    groups = _duplicate_groups(data, op)
    dropped, flags = [], []
    for members in groups.row_positions:
        refs = data.index[list(members)]
        subset = data.loc[refs]
        conflicting = len(exact_duplicates(subset)["groups"]) != 1 or not subset.duplicated(keep=False).all()
        flag = {"row_references": tuple(refs), "kind": "conflicting_identifier" if conflicting else "exact_duplicate"}
        if strategy == "flag" or not mask.loc[refs].all():
            flags.append({**flag, "status": "retained"})
            continue
        ordered = subset.sort_values(order_by, kind="stable", na_position="last") if order_by else subset
        if strategy == "keep_most_complete":
            scores = ordered[priority].notna().sum(axis=1)
            winners = scores.index[scores.eq(scores.max())]
            if len(winners) > 1 and tie == "unresolved":
                flags.append({**flag, "status":"unresolved_tie"})
                continue
            kept = winners[-1] if tie == "last" else winners[0]
        else:
            kept = ordered.index[-1] if strategy == "keep_last" else ordered.index[0]
        dropped.extend(reference for reference in refs if reference != kept)
        flags.append({**flag, "status": "resolved", "retained_reference": kept})
    result = data.drop(index=dropped)
    remaining = len(_duplicate_groups(result, op))
    return result, [f"Remaining duplicate groups: {remaining}."], flags


def _output_column(data, op, protected, source=None):
    target = op.get("target")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("A nonempty target column name is required.")
    overwrite = op.get("overwrite", False)
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be Boolean.")
    if target in protected or (target in data and not (target == source and overwrite)):
        raise ValueError(f"Target {target!r} exists or is protected.")
    return target


_ARITHMETIC = {"add": operator.add, "subtract": operator.sub, "multiply": operator.mul, "divide": operator.truediv}


def _arithmetic(data, expression):
    if not isinstance(expression, dict):
        raise ValueError("Arithmetic expressions must be objects.")
    if set(expression) == {"column"}:
        column = expression["column"]
        _columns(data, [column])
        source = data[column]
        numeric = pd.to_numeric(source, errors="coerce")
        numeric = numeric.where(source.map(lambda v: isinstance(v, (int, float, np.integer, np.floating))
                                           and not isinstance(v, (bool, np.bool_))))
        numeric = numeric.astype(float)
        return numeric.where(np.isfinite(numeric))
    if set(expression) == {"value"} and type(expression["value"]) in (int, float) and np.isfinite(expression["value"]):
        return pd.Series(float(expression["value"]), index=data.index)
    if set(expression) != {"op", "left", "right"} or not isinstance(expression["op"],str) or expression["op"] not in _ARITHMETIC:
        raise ValueError("Invalid restricted arithmetic expression.")
    left = _arithmetic(data, expression["left"])
    right = _arithmetic(data, expression["right"])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = _ARITHMETIC[expression["op"]](left, right)
    return result.where(np.isfinite(result))


def _transform_column(data, op, protected, mask):
    from .anonymization import generalize

    kind = op["type"]
    source = None if kind == "derive" else op.get("variable")
    if kind != "derive":
        if not isinstance(source,str) or not source.strip():
            raise ValueError("Select an explicit source variable.")
        _columns(data, [source])
    target = _output_column(data, op, protected, source)
    flags = []
    selected = data.loc[mask]
    values = selected[source] if source is not None else None
    if kind in ("recode", "interval"):
        rule = {key: value for key, value in op.items()
                if key in ("type", "variable", "mapping", "boundaries", "labels", "unmatched")}
        transformed = generalize(selected, {"rules":[rule]})
        result = transformed["data"][source]
        unmatched = int(transformed["audit"].unmatched_records.iloc[0])
        warnings = [f"Unmatched retained: {unmatched}."] if unmatched else []
    elif kind == "numeric":
        if op.get("dtype") not in ("float", "integer") or op.get("on_failure", "keep") not in ("keep", "error"):
            raise ValueError("Choose float or integer and a conversion failure policy.")
        converted = {}
        for ref, value in values.items():
            if pd.isna(value):
                continue
            try:
                if isinstance(value,(bool,np.bool_)):
                    continue
                number = Decimal(str(value))
                if not number.is_finite():
                    continue
                if op["dtype"] == "integer":
                    if number == number.to_integral_value() and -(2**63) <= number < 2**63:
                        converted[ref] = int(number)
                elif np.isfinite(float(number)):
                    converted[ref] = float(number)
            except (InvalidOperation,ValueError,OverflowError):
                continue
        valid = values.index.isin(converted)
        invalid = values.notna() & ~valid
        if invalid.any() and op.get("on_failure", "keep") == "error":
            raise ValueError("Numeric conversion failed.")
        result = values.astype(object).copy()
        if converted:
            result.loc[valid] = pd.Series(converted,dtype=object)
        flags = [{"row_reference": ref, "variable": target, "kind":"failed_conversion"} for ref in values.index[invalid]]
        warnings = [f"Failed conversions retained: {int(invalid.sum())}."]
        if not invalid.any():
            result = result.astype("Int64" if op["dtype"] == "integer" else "Float64")
    elif kind == "normalize_string":
        if not isinstance(op.get("strip", False), bool) or op.get("case", "none") not in ("none","lower","upper","casefold"):
            raise ValueError("Invalid string normalization options.")
        def normalize(value):
            if not isinstance(value, str):
                return value
            value = value.strip() if op.get("strip", False) else value
            return value if op.get("case", "none") == "none" else getattr(value, op["case"])()
        result = values.map(normalize)
        invalid = values.notna() & ~values.map(lambda v:isinstance(v,str))
        flags = [{"row_reference":ref,"variable":target,"kind":"non_string"} for ref in values.index[invalid]]
        warnings = [f"Non-string inputs retained: {int(invalid.sum())}."]
    elif kind == "indicator":
        positive, negative = op.get("positive"), op.get("negative")
        if not isinstance(positive,list) or not positive or not isinstance(negative,list) or not negative:
            raise ValueError("Provide explicit positive and negative categories.")
        if not all(_literal(v) and v is not None for v in positive+negative) or any(
            _equal(p,n) for p in positive for n in negative
        ):
            raise ValueError("Indicator categories must be disjoint observed scalars.")
        result = values.map(lambda v: None if pd.isna(v) else
                            1 if any(_equal(v,p) for p in positive) else
                            0 if any(_equal(v,n) for n in negative) else None)
        invalid = values.notna() & result.isna()
        flags = [{"row_reference":ref,"variable":target,"kind":"unmapped_indicator"} for ref in values.index[invalid]]
        warnings = [f"Unmapped indicator inputs: {int(invalid.sum())}."]
    else:
        if kind == "unit_conversion":
            factor, offset = op.get("factor"), op.get("offset",0)
            if (type(factor) not in (int,float) or not np.isfinite(factor) or factor == 0
                    or type(offset) not in (int,float) or not np.isfinite(offset)
                    or not all(isinstance(op.get(k),str) and op[k].strip() for k in ("from_unit","to_unit"))):
                raise ValueError("Unit conversion needs finite scale/offset and named units.")
            expression = {"op":"add","left":{"op":"multiply","left":{"column":source},
                          "right":{"value":factor}},"right":{"value":offset}}
        else:
            expression = op.get("expression")
        result = _arithmetic(selected, expression)
        invalid = result.isna()
        flags = [{"row_reference":ref,"variable":target,"kind":"undefined_arithmetic"} for ref in result.index[invalid]]
        warnings = [f"Undefined arithmetic rows: {int(invalid.sum())}."]
        if target == source:
            result = result.where(~invalid, values)
    if target not in data:
        data[target] = pd.Series(None,index=data.index,dtype=object)
    _assign(data, target, mask, result)
    # Preserve explicit numerical dtype when every row was selected and conversion succeeded.
    if kind == "numeric" and mask.all() and not flags:
        data[target] = result
    return data, warnings, flags


def _correct(data, op, protected, mask, validation_rules):
    rules = op.get("rules")
    if not isinstance(rules,list) or not rules:
        raise ValueError("Provide a nonempty list of correction rules.")
    proposals = {}
    findings = validate(data, validation_rules)["checks"] if validation_rules is not None else None
    seen = set()
    for rule in rules:
        if not isinstance(rule,dict) or set(rule)-{"id","variable","when","failure_rule","value","source","reason"}:
            raise ValueError("Invalid correction rule fields.")
        identifier = rule.get("id")
        if not isinstance(identifier,str) or not identifier.strip() or identifier in seen:
            raise ValueError("Correction IDs must be unique strings.")
        if not isinstance(rule.get("reason"),str) or not rule["reason"].strip():
            raise ValueError("Each correction needs a reason.")
        seen.add(identifier)
        variable = _target(data,rule,protected)
        if ("value" in rule) == ("source" in rule):
            raise ValueError("Choose one explicit value or source column.")
        if "value" in rule and not _literal(rule["value"]):
            raise ValueError("Correction value must be scalar.")
        if "source" in rule:
            _columns(data,[rule["source"]])
        if "when" not in rule and "failure_rule" not in rule:
            raise ValueError("A correction needs a condition or failed validation rule.")
        selected = mask & _mask(data,rule.get("when"))
        if "failure_rule" in rule:
            if findings is None or rule["failure_rule"] not in set(findings.rule_id):
                raise ValueError("Unknown validation rule for correction.")
            failed = findings.loc[findings.rule_id.eq(rule["failure_rule"]) & findings.status.eq("failed"),"row_position"]
            selected &= data.index.isin(data.index[failed])
        for ref in data.index[selected]:
            value = data.at[ref,rule["source"]] if "source" in rule else rule["value"]
            key = (ref,variable)
            if key in proposals and not _equal(proposals[key][0],value):
                raise ValueError(f"Conflicting corrections for {variable!r} at record {ref}.")
            proposals[key] = (value,identifier)
    flags = []
    for variable in dict.fromkeys(key[1] for key in proposals):
        entries = {ref:value for (ref,col),(value,_) in proposals.items() if col == variable}
        selected = data.index.isin(entries)
        _assign(data,variable,selected,pd.Series(entries))
    for (ref,variable),(_,identifier) in proposals.items():
        flags.append({"row_reference":ref,"variable":variable,"kind":"correction_proposal","rule_id":identifier})
    return data, [], flags


def _validation_comparison(original, cleaned, validation_rules):
    if validation_rules is None:
        return pd.DataFrame()
    before = validate(original,validation_rules)["checks"]
    before["row_reference"] = original.index.to_numpy()[before.row_position]
    usable = []
    for rule in validation_rules["rules"]:
        try:
            validate_rule_configuration(cleaned,{"rules":[rule]})
        except RuleConfigurationError:
            continue
        usable.append(rule)
    after = validate(cleaned,{"rules":usable})["checks"]
    after["row_reference"] = cleaned.index.to_numpy()[after.row_position.astype(int)]
    fields = ["rule_id","row_reference","variable","status"]
    joined = before[fields].merge(after[fields],on=["rule_id","row_reference","variable"],how="outer",
                                  suffixes=("_before","_after"))
    failures = joined.loc[joined.status_before.eq("failed") | joined.status_after.eq("failed")].copy()
    def transition(row):
        if row.status_after == "failed":
            return "unresolved" if row.status_before == "failed" else "new_failure"
        if row.row_reference not in cleaned.index:
            return "record_removed"
        if pd.isna(row.status_after):
            return "rule_unavailable"
        return "resolved" if row.status_after in ("passed","not_applicable") else "unevaluable_after"
    failures["transition"] = [transition(row) for row in failures.itertuples()]
    return failures


def _apply(data, op, protected, validation_rules):
    kind = op["type"]
    mask = _mask(data, op.get("when"))
    if kind == "correct":
        return _correct(data,op,protected,mask,validation_rules)
    if kind == "flag":
        variable = op.get("variable")
        _columns(data,[variable])
        if "when" not in op:
            raise ValueError("Flagging requires an explicit condition.")
        return data, [], [{"row_reference":ref,"variable":variable,"kind":"review"} for ref in data.index[mask]]
    if kind in ("recode","interval","numeric","normalize_string","indicator","derive","unit_conversion"):
        return _transform_column(data,op,protected,mask)
    if kind in ("rename","remove_column"):
        if "when" in op:
            raise ValueError("Schema operations cannot be conditional.")
        variable = _target(data,op,protected)
        if kind == "rename":
            target = _output_column(data,op,protected)
            return data.rename(columns={variable:target}), [], []
        return data.drop(columns=variable), [], []
    if kind == "duplicates":
        return _resolve_duplicates(data, op, mask)
    if kind == "remove_records":
        rows = op.get("rows")
        if not isinstance(rows, list) or any(type(row) is not int for row in rows) or len(set(rows)) != len(rows):
            raise ValueError("Select unique integer record references.")
        if not set(rows) <= set(data.index) or not mask.loc[rows].all():
            raise ValueError("Selected record references are absent or outside applicability.")
        return data.drop(index=rows), [], []
    if kind == "complete_case":
        columns = op.get("columns")
        if not isinstance(columns, list) or not columns:
            raise ValueError("Select complete-case columns.")
        _columns(data, columns)
        incomplete = pd.Series(False, index=data.index)
        for column in columns:
            incomplete |= data[column].isna() & _applicability(data, column, validation_rules).fillna(False)
        return data.loc[~(mask & incomplete)].copy(), [], []
    variable = _target(data, op, protected)
    if kind == "set":
        if "value" not in op or not _literal(op["value"]):
            raise ValueError("set requires a scalar value.")
        _assign(data, variable, mask, op["value"])
    elif kind == "standardize_missing":
        values, blank = op.get("values", []), op.get("blank", False)
        if not isinstance(values, list) or not all(_literal(v) and v is not None for v in values) or not isinstance(blank, bool):
            raise ValueError("Configure observed sentinel codes and/or a Boolean blank option.")
        if not values and not blank:
            raise ValueError("Select at least one missing-code policy.")
        source = data[variable]
        matches = source.map(lambda value: not pd.isna(value) and (
            any(_equal(value, code) for code in values) or (blank and isinstance(value, str) and not value.strip())
        ))
        _assign(data, variable, mask & matches, None)
    elif kind == "impute":
        return data, _impute(data, op, variable, mask, validation_rules), []
    return data, [], []


def _changes(before, after, op, sequence, cell_log, removed_log):
    metadata = {"operation_id": op["id"], "sequence": sequence, "operation": op["type"]}
    removed = before.index.difference(after.index, sort=False)
    shared = before.index.intersection(after.index, sort=False)
    affected = set(removed)
    cells = len(removed) * len(before.columns)
    for position in removed:
        removed_log.append({**metadata, "row_reference": position,
                            "record": before.loc[position].to_dict()})
    for variable in before.columns.union(after.columns, sort=False):
        old = before[variable].reindex(shared) if variable in before else pd.Series(None, index=shared)
        new = after[variable].reindex(shared) if variable in after else pd.Series(None, index=shared)
        # Column additions and removals affect cells even when values are missing.
        if variable not in before or variable not in after:
            changed = shared
        elif old.equals(new):
            continue
        else:
            changed = [position for position, left, right in zip(shared, old, new)
                       if not _equal(left, right)]
        cells += len(changed)
        affected.update(changed)
        for position in changed:
            cell_log.append({**metadata, "row_reference": position, "variable": variable,
                             "original_value": old.loc[position], "replacement_value": new.loc[position]})
    for name, count in (("max_cells", cells), ("max_records", len(affected))):
        if name in op and count > op[name]:
            raise ValueError(f"{op['id']}: {name} exceeded ({count} > {op[name]}).")
    return cells, len(affected), len(removed)


def clean_data(data, config, *, preview=False, validation_rules=None, retain_recovery=False):
    """Evaluate an ordered plan on a private copy; return proposed data and internal audit."""
    if not isinstance(preview, bool) or not isinstance(retain_recovery, bool):
        raise ValueError("preview and retain_recovery must be Boolean.")
    operations, protected = _configuration(data, config)
    if validation_rules is not None:
        validate_rule_configuration(data, validation_rules)
    working = data.copy(deep=True).reset_index(drop=True)
    initial = working.copy(deep=True)
    summaries, cells, removed, flags, schema = [], [], [], [], []
    for sequence, op in enumerate(operations, 1):
        before = working.copy(deep=True)
        working, warnings, operation_flags = _apply(working, op, protected, validation_rules)
        if "when" in op:
            unknown = int(evaluate_condition(before,op["when"]).isna().sum())
            if unknown:
                warnings.append(f"Unknown applicability excluded: {unknown}.")
        schema.extend(_schema_changes(before,working,op,sequence))
        count, records, dropped = _changes(before, working, op, sequence, cells, removed)
        summaries.append({
            "operation_id": op["id"], "sequence": sequence, "operation": op["type"],
            "reason": op["reason"], "parameters": copy.deepcopy(op),
            "affected_cells": count, "affected_records": records, "removed_records": dropped,
            "variables": sorted({entry["variable"] for entry in cells if entry["sequence"] == sequence}),
            "warnings": warnings, "information_change": _information_change(op),
            "imputation_method": op.get("method") if op["type"] == "impute" else None, "imputed_cells": count if op["type"] == "impute" else 0,
            "before_rows": len(before), "after_rows": len(working),
            "before_columns": len(before.columns), "after_columns": len(working.columns),
        })
        flags.extend({"operation_id": op["id"], **flag} for flag in operation_flags)
    cleaned = working.reset_index(drop=True)
    return {"data": cleaned, "row_references": working.index.to_list(),
            "configuration": copy.deepcopy(config), "validation_rules": copy.deepcopy(validation_rules),
            "input_checksum": dataset_checksum(data), "output_checksum": dataset_checksum(cleaned),
            "lineage_checksum": hashlib.sha256(json.dumps(working.index.to_list()).encode()).hexdigest(),
            "recovery_snapshot": data.copy(deep=True) if retain_recovery else None,
            "schema_audit": pd.DataFrame(schema),
            "preview": preview, "audit": pd.DataFrame(summaries),
            "cell_audit": pd.DataFrame(cells), "removed_records": pd.DataFrame(removed),
            "flags": pd.DataFrame(flags),
            "validation_changes": _validation_comparison(initial,working,validation_rules)}


def _schema_changes(before, after, op, sequence):
    rows = []
    if op["type"] == "rename":
        rows.append({"change":"renamed","original_column":op["variable"],"new_column":op["target"]})
    else:
        for column in before.columns.difference(after.columns,sort=False):
            rows.append({"change":"removed","original_column":column})
        for column in after.columns.difference(before.columns,sort=False):
            rows.append({"change":"added","new_column":column})
    for column in before.columns.intersection(after.columns,sort=False):
        if before[column].dtype != after[column].dtype:
            rows.append({"change":"dtype","original_column":column,"new_column":column,
                         "before_dtype":str(before[column].dtype),"after_dtype":str(after[column].dtype)})
    return [{"operation_id":op["id"],"sequence":sequence,**row} for row in rows]


def _information_change(op):
    if op["type"] in ("flag","rename"):
        return "information_preserving"
    if op["type"] == "duplicates" and op.get("strategy") == "flag":
        return "information_preserving"
    if op.get("target") and op.get("target") != op.get("variable"):
        return "source_retained"
    return "potentially_information_reducing"


def dataset_checksum(data):
    """Hash frame values, schema, index and order for local replay verification."""
    digest = hashlib.sha256()
    schema = [(repr(column),str(dtype),repr(dtype)) for column,dtype in data.dtypes.items()]
    digest.update(repr((schema, type(data.index).__name__, data.index.names, data.shape)).encode())
    # Hash each column with its scalar type where object storage could conflate text and numbers.
    for column in data:
        values = data[column]
        if pd.api.types.is_object_dtype(values.dtype):
            values = values.map(lambda value: (type(value).__name__,repr(value)))
        digest.update(pd.util.hash_pandas_object(values,index=True).to_numpy().tobytes())
    digest.update(pd.util.hash_pandas_object(data.index).to_numpy().tobytes())
    return digest.hexdigest()


def replay_cleaning(source, previous):
    """Reapply the saved configuration to the verified original source."""
    if dataset_checksum(source) != previous["input_checksum"]:
        raise ValueError("Source checksum does not match the cleaning audit.")
    result = clean_data(source,previous["configuration"],validation_rules=previous["validation_rules"],
                        preview=previous["preview"],retain_recovery=previous["recovery_snapshot"] is not None)
    if result["output_checksum"] != previous["output_checksum"] or result["lineage_checksum"] != previous["lineage_checksum"]:
        raise ValueError("Replay does not match the audited output.")
    return result


def recover_source(result):
    """Restore an explicitly retained and verified complete original snapshot."""
    snapshot = result.get("recovery_snapshot")
    if snapshot is None:
        raise ValueError("Recovery requires the retained original snapshot.")
    if (dataset_checksum(result["data"]) != result["output_checksum"]
            or hashlib.sha256(json.dumps(result["row_references"]).encode()).hexdigest() != result["lineage_checksum"]
            or dataset_checksum(snapshot) != result["input_checksum"]):
        raise ValueError("Recovery checksum verification failed.")
    return snapshot.copy(deep=True)


def cleaning_assessment(source, result, config):
    """Reuse the existing analytical modules to compare a verified cleaning result."""
    from .data_quality import dataset_dimensions, missing_values
    from .outliers import detect_outliers
    from .utility import compare_utility, distribution_preservation, structural_loss, subgroup_retention, tolerance_result

    allowed = {"identifiers","outliers","categorical","numerical","subgroup","analyses","tolerances","renamed","harmonize"}
    if not isinstance(config,dict) or set(config)-allowed:
        raise ValueError("Invalid cleaning assessment configuration.")
    if dataset_checksum(source) != result["input_checksum"] or dataset_checksum(result["data"]) != result["output_checksum"]:
        raise ValueError("Cleaning assessment checksum mismatch.")
    refs = result["row_references"]
    if hashlib.sha256(json.dumps(refs).encode()).hexdigest() != result["lineage_checksum"]:
        raise ValueError("Cleaning assessment lineage mismatch.")
    candidate = result["data"]
    keys = (list(range(len(source))),refs)
    structural = structural_loss(source,candidate,row_keys=keys,renamed=config.get("renamed"))
    missing = missing_values(source).add_suffix("_before").join(missing_values(candidate).add_suffix("_after"),how="outer")
    missing["missing_count_change"] = missing.missing_count_after-missing.missing_count_before
    duplicates = []
    for stage, frame in (("before",source),("after",candidate)):
        summary = exact_duplicates(frame)
        duplicates.append({"stage":stage,"identifier":"exact",**{k:v for k,v in summary.items() if k!="groups"}})
        for columns in config.get("identifiers",[]):
            if not set(columns) <= set(frame):
                duplicates.append({"stage":stage,"identifier":tuple(columns),"status":"unavailable"})
                continue
            summary = duplicate_identifiers(frame,columns)
            duplicates.append({"stage":stage,"identifier":tuple(columns),**{k:v for k,v in summary.items() if k!="groups"}})
    comparison_source = source
    if config.get("harmonize"):
        from .anonymization import generalize
        comparison_source = generalize(source,{"rules":config["harmonize"]})["data"]
    if config.get("renamed"):
        comparison_source = comparison_source.rename(columns=config["renamed"])
    outlier_rows = []
    for spec in config.get("outliers",[]):
        if not set(spec["columns"]) <= set(comparison_source) or not set(spec["columns"]) <= set(candidate):
            outlier_rows.append({"variable":tuple(spec["columns"]),"method":spec.get("method","iqr"),"status":"unavailable"})
            continue
        before = detect_outliers(comparison_source,**spec)["findings"]
        after = detect_outliers(candidate,**spec)["findings"]
        for variable in spec["columns"]:
            a = before.loc[before.variable.eq(variable) & before.status.eq("flagged"),"row_position"]
            b = after.loc[after.variable.eq(variable) & after.status.eq("flagged"),"row_position"]
            left,right = set(a),{refs[position] for position in b}
            outlier_rows.append({"variable":variable,"method":spec.get("method","iqr"),"before_flags":len(left),
                                 "after_flags":len(right),"retained_flags":len(left&right),
                                 "removed_record_flags":len(left-set(refs)),
                                 "new_flags":len(right-left),"previous_flags_no_longer_flagged":len((left-right)&set(refs))})
    analysis = compare_utility(comparison_source,candidate,config["analyses"],row_keys=keys) if config.get("analyses") else pd.DataFrame()
    common = set(comparison_source)&set(candidate)
    categorical = config.get("categorical",[])
    numerical = config.get("numerical",[])
    distributions = distribution_preservation(comparison_source,candidate,categorical=[c for c in categorical if c in common],
                                               numerical=[c for c in numerical if c in common])
    distributions["summary"] = pd.concat([distributions["summary"],pd.DataFrame([
        {"variable":c,"status":"unavailable"} for c in [*categorical,*numerical] if c not in common
    ])],ignore_index=True)
    subgroup = subgroup_retention(comparison_source,candidate,config["subgroup"],keys) if config.get("subgroup") in common else pd.DataFrame()
    transitions = result["validation_changes"]
    counts = transitions.transition.value_counts().to_dict() if not transitions.empty else {}
    metrics = {
        "removed_records": len(source)-len(candidate),
        "new_validation_failures": counts.get("new_failure",0) if result["validation_rules"] is not None else np.nan,
        "imputed_cells": int(result["audit"].imputed_cells.sum()) if not result["audit"].empty else 0,
    }
    tolerance_config = config.get("tolerances",{})
    tolerances = pd.DataFrame([{"metric":metric,"value":value,"limit":tolerance_config.get(metric),
                                "status":tolerance_result(value,tolerance_config.get(metric))}
                               for metric,value in metrics.items()])
    if not analysis.empty:
        analysis["tolerance_status"] = [
            tolerance_result(row.change,tolerance_config.get("analyses",{}).get(row.analysis_id,{}).get(row.statistic))
            for row in analysis.itertuples()
        ]
    return {"dimensions":{"before":dataset_dimensions(source),"after":dataset_dimensions(candidate)},
            "structural":structural,"missingness":missing.reset_index(names="variable"),
            "duplicates":pd.DataFrame(duplicates),"outliers":pd.DataFrame(outlier_rows),
            "validation_transitions":pd.DataFrame(list(counts.items()),columns=["transition","count"]),
            "analyses":analysis,"distributions":distributions,"subgroups":subgroup,"tolerances":tolerances,
            "operation_summary":result["audit"].drop(columns=["parameters"],errors="ignore")}
