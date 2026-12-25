"""Explicit, provenance-aware variable metadata and reconciliation."""

import copy
import json
from numbers import Real

import pandas as pd

from .data_quality import infer_variable_types
from .disclosure_risk import suggest_identifying_variables
from .validation import validate_rule_configuration, evaluate_condition


ROLES={"identifier","group_identifier","direct_identifier","quasi_identifier","sensitive_attribute","weight","psu","stratum","internal"}
TYPES={"numeric_discrete","numeric_continuous","categorical","ordinal","text","boolean","temporal","mixed_or_other","unknown"}
FIELDS={"label","description","storage_type","analytical_type","units","value_labels","valid_range",
        "categories","category_order","reference_category","missing_codes","user_missing_ranges","applicable_when","required","roles",
        "confirmed_roles","suggested_roles","derived_definition","provenance","transformation_history",
        "validation_rules","source_format","constraint_notes","skip_notes","field_sources"}


class MetadataError(ValueError):
    def __init__(self,message,conflicts=None):
        self.conflicts=[] if conflicts is None else conflicts
        super().__init__(message)


def _literal(value):
    return type(value) in (str,int,float,bool) and not pd.isna(value)


def _definition(document, *, partial=False):
    if document is None:
        return {"variables":{},"dataset":{}}
    if not isinstance(document,dict) or set(document)-{"variables","dataset"}:
        raise MetadataError("Metadata must contain variable and dataset objects.")
    document=copy.deepcopy(document)
    document.setdefault("variables",{})
    document.setdefault("dataset",{})
    if not isinstance(document["variables"],dict) or not isinstance(document["dataset"],dict):
        raise MetadataError("Metadata objects must be mappings.")
    try:
        json.dumps(document,allow_nan=False)
    except (ValueError,TypeError) as exc:
        raise MetadataError("Metadata must be JSON-compatible.") from exc
    for name,info in document["variables"].items():
        if not isinstance(name,str) or not name.strip() or not isinstance(info,dict) or set(info)-FIELDS:
            raise MetadataError(f"Invalid variable definition for {name!r}.")
        for field in ("label","description","storage_type","units","source_format","constraint_notes","skip_notes"):
            if field in info and not isinstance(info[field],str):
                raise MetadataError(f"{name}: {field} must be text.")
        if "analytical_type" in info and info["analytical_type"] not in TYPES:
            raise MetadataError(f"{name}: unknown analytical type.")
        for field in ("roles","confirmed_roles","suggested_roles"):
            if field in info and (not isinstance(info[field],list) or not all(
                isinstance(role,str) and role in ROLES for role in info[field]
            ) or len(set(info[field]))!=len(info[field])):
                raise MetadataError(f"{name}: invalid {field}.")
        if not partial and set(info.get("confirmed_roles",[]))-set(info.get("roles",[])):
            raise MetadataError(f"{name}: confirm only explicitly assigned roles.")
        for field in ("categories","category_order","missing_codes"):
            if field in info and (not isinstance(info[field],list) or
                    not all(_literal(value) for value in info[field]) or len(set(info[field]))!=len(info[field])):
                raise MetadataError(f"{name}: {field} must contain unique observed scalar codes.")
        if "category_order" in info and "categories" in info and set(info["category_order"]) != set(info["categories"]):
            raise MetadataError(f"{name}: category order must include every permitted category exactly once.")
        if "reference_category" in info:
            reference = info["reference_category"]
            if not _literal(reference) or ("categories" in info and reference not in info["categories"]) or ("category_order" in info and reference not in info["category_order"]):
                raise MetadataError(f"{name}: reference category must be a valid configured code.")
        if "value_labels" in info:
            labels=info["value_labels"]
            if not isinstance(labels,list) or not all(isinstance(entry,dict) and set(entry)=={"code","label"}
                    and _literal(entry["code"]) and isinstance(entry["label"],str) for entry in labels):
                raise MetadataError(f"{name}: value labels need code/label objects.")
            if len({entry["code"] for entry in labels})!=len(labels):
                raise MetadataError(f"{name}: duplicate value-label codes.")
        if "user_missing_ranges" in info:
            ranges = info["user_missing_ranges"]
            if not isinstance(ranges, list):
                raise MetadataError(f"{name}: user missing ranges must be a list.")
            for item in ranges:
                if not isinstance(item, dict) or set(item) != {"lo", "hi"} or not all(_literal(value) for value in item.values()):
                    raise MetadataError(f"{name}: user missing range needs valid lo and hi values.")
                low, high = item["lo"], item["hi"]
                numeric = type(low) in (int, float) and type(high) in (int, float) and low <= high
                text_code = isinstance(low, str) and low == high
                if not (numeric or text_code):
                    raise MetadataError(f"{name}: invalid user missing range bounds.")
        if "valid_range" in info:
            bounds=info["valid_range"]
            if not isinstance(bounds,dict) or not (set(bounds)&{"min","max"} or bounds.get("integer") is True) or set(bounds)-{"min","max","min_inclusive","max_inclusive","integer"}:
                raise MetadataError(f"{name}: invalid range definition.")
            for bound in ("min","max"):
                if bound in bounds and type(bounds[bound]) not in (int,float):
                    raise MetadataError(f"{name}: range bounds must be numeric.")
            if bounds.get("min",float("-inf"))>bounds.get("max",float("inf")):
                raise MetadataError(f"{name}: reversed range.")
        if "required" in info and type(info["required"]) is not bool:
            raise MetadataError(f"{name}: required must be Boolean.")
        sources=info.get("field_sources",{})
        if not isinstance(sources,dict) or set(sources)-set(info) or any(
                value not in ("inferred","imported","researcher") for value in sources.values()):
            raise MetadataError(f"{name}: invalid field provenance.")
    return document


def reconcile_metadata(left,right,*,conflict="error",right_source="researcher"):
    """Merge metadata fields under an explicit conflict policy, returning all conflicts."""
    if conflict not in ("error","left","right") or right_source not in ("researcher","imported","inferred"):
        raise MetadataError("Choose an explicit metadata conflict policy.")
    first,second=_definition(left),_definition(right,partial=True)
    conflicts=[]
    for variable,info in second["variables"].items():
        dest=first["variables"].setdefault(variable,{})
        sources=dest.setdefault("field_sources",{})
        for field,value in info.items():
            if field=="field_sources":
                continue
            if field in dest and dest[field]!=value:
                conflicts.append({"variable":variable,"field":field,"left":dest[field],"right":value})
                if conflict in ("error","left"):
                    continue
            dest[field]=value
            sources[field]=info.get("field_sources",{}).get(field,right_source)
    for field,value in second["dataset"].items():
        if field in first["dataset"] and first["dataset"][field]!=value:
            conflicts.append({"variable":None,"field":field,"left":first["dataset"][field],"right":value})
            if conflict in ("error","left"):
                continue
        first["dataset"][field]=value
    if conflicts and conflict=="error":
        raise MetadataError("Metadata definitions conflict; select an explicit policy.",conflicts)
    return {"metadata":_definition(first),"conflicts":conflicts}


def validate_metadata(data,metadata):
    """Validate definitions against the frame and return observed compatibility findings."""
    document=_definition(metadata)
    if not data.columns.is_unique:
        raise MetadataError("Dataset variable names must be unique.")
    unknown=set(document["variables"])-set(data)
    if unknown:
        raise MetadataError(f"Metadata references absent variables: {sorted(unknown)}.")
    issues=[]
    for name,info in document["variables"].items():
        series=data[name]
        observed=series.dropna()
        def issue(code,detail):
            issues.append({"variable":name,"issue":code,"detail":detail})
        if "storage_type" in info and info["storage_type"]!=str(series.dtype):
            issue("storage_type_mismatch",f"Configured {info['storage_type']}; observed {series.dtype}.")
        if info.get("analytical_type") in ("numeric_discrete","numeric_continuous") and len(observed):
            if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
                issue("analytical_type_mismatch","Observed storage is not numerical.")
        if "categories" in info:
            count=int((~observed.isin(info["categories"])).sum())
            if count:
                issue("observed_outside_categories",str(count))
            unlabelled=[value for value in info["categories"] if info.get("value_labels") and
                        value not in [entry["code"] for entry in info["value_labels"]]]
            if unlabelled:
                issue("missing_value_labels",str(len(unlabelled)))
        if "value_labels" in info:
            count=int((~observed.isin([entry["code"] for entry in info["value_labels"]])).sum())
            if count:
                issue("observed_without_value_label",str(count))
        if "applicable_when" in info:
            evaluate_condition(data,info["applicable_when"])
        if "valid_range" in info:
            validate_rule_configuration(data,{"rules":[{"id":"metadata_range","type":"range","variable":name,
                                                         "description":"Researcher-defined range.",**info["valid_range"]}]})
        if "validation_rules" in info:
            validate_rule_configuration(data,{"rules":info["validation_rules"]})
        if set(info.get("roles",[]))-set(info.get("confirmed_roles",[])):
            issue("unconfirmed_roles","Researcher confirmation required before using roles.")
    return pd.DataFrame(issues,columns=["variable","issue","detail"])


def create_metadata(data,*,imported=None,researcher=None,conflict="error",suggest_roles=True):
    """Combine explicit information and advisory inference without editing values."""
    imported=_definition(imported)
    for info in imported["variables"].values():
        sources=info.setdefault("field_sources",{})
        for field in info:
            if field!="field_sources":
                sources.setdefault(field,"imported")
    combined=reconcile_metadata(imported,researcher,conflict=conflict)
    metadata=combined["metadata"]
    types=infer_variable_types(data)
    suggestions=suggest_identifying_variables(data).set_index("variable") if suggest_roles else None
    for name in data:
        info=metadata["variables"].setdefault(name,{})
        sources=info.setdefault("field_sources",{})
        suggestion=types.at[name,"analytical_type"]
        if info.get("category_order"):
            suggestion="ordinal"
        elif info.get("value_labels") and data[name].notna().any() and data[name].dropna().isin([item["code"] for item in info["value_labels"]]).all():
            suggestion="categorical"
        for field,value in (("storage_type",types.at[name,"storage_dtype"]),("analytical_type",suggestion)):
            if field not in info:
                info[field]=value
                sources[field]="inferred"
        if suggestions is not None and "suggested_roles" not in info:
            suggestion=suggestions.at[name,"suggestion"]
            roles=["direct_identifier"] if suggestion=="review_as_possible_direct_identifier" else (
                ["quasi_identifier"] if suggestion=="review_as_possible_quasi_identifier" else [])
            if roles:
                info["suggested_roles"]=roles
                sources["suggested_roles"]="inferred"
    return {"metadata":metadata,"conflicts":combined["conflicts"],"issues":validate_metadata(data,metadata)}


def edit_metadata(data,metadata,changes,*,conflict="right"):
    result=reconcile_metadata(metadata,changes,conflict=conflict)
    result["issues"]=validate_metadata(data,result["metadata"])
    return result


def confirmed_variables(metadata,role):
    """Return explicitly confirmed roles only."""
    document=_definition(metadata)
    if role not in ROLES:
        raise MetadataError("Unknown role.")
    return [name for name,info in document["variables"].items() if role in info.get("confirmed_roles",[])]
