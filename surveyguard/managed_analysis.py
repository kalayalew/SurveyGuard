"""Connect managed metadata and lineage to the standalone analytical modules."""

import copy

import pandas as pd

from .analysis import run_analysis
from .anonymization import anonymization_workflow
from .data_management import (ManagedDataset, aligned_dataset_keys, generalize_dataset,
                              inspect_dataset, transform_dataset)
from .disclosure_risk import assess_k_anonymity
from .metadata import confirmed_variables
from .outliers import detect_outliers
from .survey_design import compare_survey_utility, run_survey_analysis, validate_survey_design
from .utility import compare_utility
from .validation import validate, validate_rule_configuration


def _require_confirmation(confirmed):
    if confirmed is not True:
        raise ValueError("Explicit researcher confirmation is required to reuse metadata in analysis.")


def metadata_rules(dataset, *, confirmed=False):
    """Translate configured constraints and questionnaire applicability into safe rules."""
    _require_confirmation(confirmed)
    rules = []
    for column, info in dataset.metadata["variables"].items():
        sources = info.get("field_sources", {})
        explicit = {key: value for key, value in info.items() if sources.get(key) != "inferred"}
        def add(kind, **parameters):
            rules.append({"id": f"metadata:{column}:{kind}", "type": kind, "variable": column,
                          "description": f"Configured {kind} for {column}.", **parameters})
        if "valid_range" in explicit:
            add("range", **explicit["valid_range"])
        if "categories" in explicit:
            add("categories", values=explicit["categories"])
        if "applicable_when" in explicit:
            add("skip", when=explicit["applicable_when"])
        if explicit.get("required"):
            if "applicable_when" in explicit:
                add("conditional_required", when=explicit["applicable_when"])
            else:
                add("required")
        rules.extend(copy.deepcopy(explicit.get("validation_rules", [])))
    configuration = {"rules": rules}
    validate_rule_configuration(dataset.data, configuration)
    return configuration


def survey_design_from_metadata(dataset, settings, *, confirmed=False):
    """Populate design columns only from confirmed roles and explicit role requests."""
    _require_confirmation(confirmed)
    design = copy.deepcopy(settings)
    for field, role in (("weight", "weight"), ("psu", "psu"), ("strata", "stratum")):
        if design.get(field) == "from_metadata":
            selected = confirmed_variables(dataset.metadata, role)
            if len(selected) != 1:
                raise ValueError(f"Select exactly one confirmed {role} variable.")
            design[field] = selected[0]
    validate_survey_design(dataset.data, design)
    return design


def _condition_columns(node):
    if not isinstance(node, dict):
        return set()
    if "and" in node or "or" in node:
        return set().union(*(_condition_columns(child) for child in node.get("and", node.get("or", []))))
    return {node[key] for key in ("column", "other_column") if key in node}


def _analysis_columns(specification):
    params = specification.get("parameters", {})
    columns = _condition_columns(specification.get("when"))
    for name in ("column", "row", "outcome", "value", "other", "group", "pair_id", "columns", "predictors", "group_by"):
        item = params.get(name)
        if isinstance(item, str):
            columns.add(item)
        elif isinstance(item, (list, tuple)):
            columns.update(item)
    columns.update((params.get("categorical") or {}).keys())
    return columns


def _prepare_specification(dataset, specification, *, use_metadata=False, confirmed=False):
    spec = copy.deepcopy(specification)
    absent = _analysis_columns(spec) - set(dataset.data)
    if absent:
        raise ValueError(f"Required variables are absent: {sorted(absent)}")
    info = dataset.metadata["variables"]
    params = spec.setdefault("parameters", {})
    if use_metadata:
        _require_confirmation(confirmed)
        for role, level_key in (("column", "levels"), ("row", "row_levels"), ("column", "column_levels")):
            column = params.get(role)
            if spec["type"] in ("frequency", "subgroup_frequency", "contingency") and column in info:
                if (spec["type"] == "contingency") != (level_key != "levels"):
                    continue
                levels = info[column].get("category_order", info[column].get("categories"))
                if levels is not None:
                    params.setdefault(level_key, copy.deepcopy(levels))
    # Only explicit analytical definitions constrain numerical treatment; inference remains advisory.
    numerical = list(params.get("predictors", []))
    if spec["type"] in ("descriptive", "subgroup", "correlation"):
        numerical.extend(params.get("columns", []))
    if spec["type"] == "ols" or (spec["type"] == "regression" and params.get("family", "linear") == "linear"):
        numerical.append(params.get("outcome"))
    if spec["type"] == "estimate" and params.get("statistic") != "proportion":
        numerical.append(params.get("column"))
    for column in numerical:
        definition = info.get(column, {})
        if (definition.get("analytical_type") in ("categorical", "ordinal", "text", "temporal", "mixed_or_other", "boolean")
                and definition.get("field_sources", {}).get("analytical_type") != "inferred"):
            raise ValueError(f"{column}: explicit analytical type is incompatible with numerical treatment; review metadata.")
    return spec


def anonymize_dataset(dataset, config):
    """Keep workflow findings internal and carry source lineage into the candidate."""
    result = anonymization_workflow(dataset.data, config)
    if result["candidate"] is None:
        return {"dataset": None, "status": result["status"], "internal": result["internal"]}
    generalization = generalize_dataset(dataset, {**config.get("generalization", {}),
                                                "direct_identifiers": config["direct_identifiers"]})
    metadata = generalization["dataset"].metadata
    candidate = result["candidate"]
    suppression = result["internal"]["suppression"]
    if suppression is not None:
        for column in suppression["mask"]:
            count = int(suppression["mask"][column].sum())
            if count:
                info = metadata["variables"].setdefault(column, {})
                info.setdefault("transformation_history", []).append({"operation": "suppression", "cells": count})
                if set(info.get("confirmed_roles", [])) & {"weight", "psu", "stratum"}:
                    info["confirmed_roles"] = [role for role in info["confirmed_roles"] if role not in {"weight", "psu", "stratum"}]
                info["storage_type"] = str(candidate[column].dtype)
                info.setdefault("field_sources", {}).update(storage_type="inferred", transformation_history="researcher")
    return {"dataset": ManagedDataset(candidate, metadata, dataset.lineage), "status": result["status"],
            "internal": result["internal"], "removed_metadata": generalization["removed_metadata"],
            "warnings": generalization["warnings"]}


def run_managed_analysis(dataset, kind, config=None, *, confirmed=False):
    """Dispatch explicit configurations and report unavailable analyses with reasons."""
    config = copy.deepcopy({} if config is None else config)
    data = dataset.data
    try:
        if not isinstance(config, dict):
            raise ValueError("Managed analysis configuration must be an object.")
        for flag in ("use_metadata", "use_metadata_roles", "use_metadata_applicability", "use_metadata_rules"):
            if flag in config and type(config[flag]) is not bool:
                raise ValueError(f"{flag} must be Boolean.")
        if kind == "profile":
            result = inspect_dataset(dataset, **config)
        elif kind == "validation":
            if config == {"use_metadata": True}:
                config = metadata_rules(dataset, confirmed=confirmed)
            result = validate(data, config)
        elif kind == "outliers":
            if config.pop("use_metadata_applicability", False):
                _require_confirmation(confirmed)
                columns = config.get("columns", [])
                if len(columns) != 1 or "when" in config:
                    raise ValueError("Select one variable and no competing applicability condition.")
                condition = dataset.metadata["variables"].get(columns[0], {}).get("applicable_when")
                if condition is not None:
                    config["when"] = condition
            result = detect_outliers(data, **config)
        elif kind == "cleaning":
            if config.pop("use_metadata_rules", False):
                config["validation_rules"] = metadata_rules(dataset, confirmed=confirmed)
            result = transform_dataset(dataset, **config)
        elif kind == "analysis":
            if set(config) - {"specification", "use_metadata"}:
                raise ValueError("Unknown managed analysis settings.")
            spec = _prepare_specification(dataset, config["specification"], use_metadata=config.get("use_metadata", False), confirmed=confirmed)
            result = run_analysis(data, spec)
        elif kind == "survey":
            if set(config) - {"specification", "design", "use_metadata"}:
                raise ValueError("Unknown managed survey settings.")
            design = config["design"]
            if config.get("use_metadata"):
                design = survey_design_from_metadata(dataset, design, confirmed=confirmed)
            spec = _prepare_specification(dataset, config["specification"], use_metadata=config.get("use_metadata", False), confirmed=confirmed)
            result = run_survey_analysis(data, design, spec)
        elif kind in ("disclosure", "anonymization"):
            if config.pop("use_metadata_roles", False):
                _require_confirmation(confirmed)
                if "quasi_identifiers" not in config:
                    config["quasi_identifiers"] = confirmed_variables(dataset.metadata, "quasi_identifier")
                if kind == "anonymization" and "direct_identifiers" not in config:
                    config["direct_identifiers"] = confirmed_variables(dataset.metadata, "direct_identifier")
            result = assess_k_anonymity(data, **config) if kind == "disclosure" else anonymize_dataset(dataset, config)
        else:
            raise ValueError("Unknown managed analysis kind.")
    except (ValueError, KeyError, TypeError) as exc:
        return {"status": "unavailable", "reason": str(exc), "result": None}
    return {"status": "available", "reason": "", "result": result}


def compare_managed_utility(original, candidate, specifications, *, paired=False, original_design=None, candidate_design=None):
    """Compare compatible estimands on available and optionally verified common records."""
    if not isinstance(specifications, list) or not specifications:
        raise ValueError("Select explicit analysis specifications.")
    keys = aligned_dataset_keys(original, candidate) if paired else None
    if (original_design is None) != (candidate_design is None):
        raise ValueError("Configure both survey designs for weighted comparison.")
    result = []
    ids = set()
    for specification in specifications:
        identifier = specification.get("id", specification["type"])
        if identifier in ids:
            raise ValueError("Comparison analysis IDs must be unique.")
        ids.add(identifier)
        try:
            spec = _prepare_specification(original, specification)
            _prepare_specification(candidate, specification)
            columns = _analysis_columns(spec)
            if original_design is not None:
                for design in (original_design, candidate_design):
                    columns.update(design[key] for key in ("weight", "psu", "strata", "fpc") if design.get(key))
                validate_survey_design(original.data, original_design)
                validate_survey_design(candidate.data, candidate_design)
            for column in columns:
                before = original.metadata["variables"].get(column, {})
                after = candidate.metadata["variables"].get(column, {})
                design_roles = {"weight", "psu", "stratum"}
                if original_design is not None and (set(before.get("confirmed_roles", [])) & design_roles) != (set(after.get("confirmed_roles", [])) & design_roles):
                    raise ValueError(f"{column}: confirmed survey-design roles changed; review the design.")
                for field in ("units", "categories", "value_labels", "analytical_type", "derived_definition", "applicable_when"):
                    if before.get(field) != after.get(field):
                        if field == "analytical_type" and all(info.get("field_sources", {}).get(field) == "inferred" for info in (before, after)):
                            continue
                        raise ValueError(f"{column}: {field} changed; explicitly harmonize analytical definitions.")
                if before.get("transformation_history") != after.get("transformation_history"):
                    history = after.get("transformation_history", [])
                    if any(isinstance(entry.get("operation"), dict) and entry["operation"].get("type") in ("interval", "recode", "geography", "unit_conversion", "derive") for entry in history):
                        raise ValueError(f"{column}: transformation changed its analytical definition; review harmonization.")
            if original_design is None:
                table = compare_utility(original.data, candidate.data, [spec], row_keys=keys)
            else:
                table = compare_survey_utility(original.data, candidate.data, original_design, candidate_design, [spec], row_keys=keys)
        except (ValueError, KeyError, TypeError) as exc:
            table = pd.DataFrame([{"analysis_id": identifier, "comparison_status": "unavailable", "unavailability_reason": str(exc)}])
        result.append(table)
    return pd.concat(result, ignore_index=True)
