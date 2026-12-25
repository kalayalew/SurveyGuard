"""Local dataset views and controlled transformations with separate lineage."""

import copy
from dataclasses import dataclass

import pandas as pd

from .cleaning import clean_data
from .data_quality import _columns, dataset_dimensions, distinct_values, infer_variable_types, missing_values
from .metadata import _definition, create_metadata, edit_metadata, validate_metadata
from .utility import structural_loss, verified_alignment
from .validation import evaluate_condition, RuleConfigurationError


@dataclass
class ManagedDataset:
    data: pd.DataFrame
    metadata: dict
    lineage: pd.DataFrame

    def __post_init__(self):
        if not self.data.columns.is_unique or any(not isinstance(c,str) for c in self.data):
            raise ValueError("Managed data requires unique string variable names.")
        self.data=self.data.copy(deep=True).reset_index(drop=True)
        self.metadata=_definition(self.metadata)
        if set(self.metadata["variables"])-set(self.data):
            raise ValueError("Managed metadata contains absent variable definitions.")
        if (list(self.lineage)!=["record_ref","origins"] or len(self.lineage)!=len(self.data)
                or self.lineage.record_ref.isna().any() or not self.lineage.record_ref.is_unique
                or not self.lineage.record_ref.map(lambda value:isinstance(value,str) and bool(value)).all()
                or not self.lineage.origins.map(lambda value:isinstance(value,(tuple,list)) and bool(value)
                                               and all(isinstance(v,str) and bool(v) for v in value)).all()):
            raise ValueError("Lineage must contain one unique internal reference and original sources per row.")
        self.lineage=self.lineage.copy(deep=True).reset_index(drop=True)
        self.lineage["origins"]=self.lineage.origins.map(tuple)


def make_dataset(data,source_id,*,metadata=None):
    """Assign stable source references independently of any researcher identifier."""
    if not isinstance(source_id,str) or not source_id.strip() or ":" in source_id:
        raise ValueError("Choose a nonempty source namespace without colons.")
    metadata=create_metadata(data,imported=metadata)["metadata"]
    refs=[f"{source_id}:{position}" for position in range(len(data))]
    lineage=pd.DataFrame({"record_ref":refs,"origins":[(ref,) for ref in refs]})
    return ManagedDataset(data,metadata,lineage)


def inspect_dataset(dataset,*,preview_rows=0):
    """Return schema, counts and optional local raw preview."""
    if type(preview_rows) is not int or preview_rows<0:
        raise ValueError("preview_rows must be a nonnegative integer.")
    data=dataset.data
    profile=infer_variable_types(data).join(missing_values(data)).join(distinct_values(data))
    try:
        issues=validate_metadata(data,dataset.metadata)
    except RuleConfigurationError as exc:
        issues=pd.DataFrame([{"issue":"dependency_unavailable","detail":str(exc)}])
    return {"dimensions":dataset_dimensions(data),"profile":profile,"metadata":copy.deepcopy(dataset.metadata),
            "metadata_issues":issues,"preview":data.head(preview_rows).copy() if preview_rows else None}


def view_dataset(dataset,*,columns=None,when=None,sort_by=None,ascending=True,limit=None):
    """Construct a temporary analytical view without changing values or source lineage."""
    data=dataset.data
    selected=_columns(data,columns)
    if limit is not None and (type(limit) is not int or limit<0):
        raise ValueError("limit must be nonnegative.")
    positions=data.index
    if when is not None:
        condition=evaluate_condition(data,when)
        positions=positions[condition.fillna(False).to_numpy(dtype=bool)]
    if sort_by is not None:
        sorting=_columns(data,sort_by)
        if not sorting:
            raise ValueError("Specify sorting columns.")
        positions=data.loc[positions].sort_values(sorting,ascending=ascending,kind="stable",na_position="last").index
    if limit is not None:
        positions=positions[:limit]
    metadata=copy.deepcopy(dataset.metadata)
    metadata["variables"]={column:metadata["variables"][column] for column in selected if column in metadata["variables"]}
    return ManagedDataset(data.loc[positions,selected],metadata,dataset.lineage.loc[positions])


def _rename_references(value,mapping):
    """Rewrite only recognized variable-reference fields, retaining human-readable history."""
    if isinstance(value,list):
        return [_rename_references(item,mapping) for item in value]
    if not isinstance(value,dict):
        return value
    result={}
    for key,item in value.items():
        if key in ("column","other_column","variable") and isinstance(item,str):
            result[key]=mapping.get(item,item)
        elif key=="group_by" and isinstance(item,list):
            result[key]=[mapping.get(column,column) for column in item]
        else:
            result[key]=_rename_references(item,mapping)
    return result


def transform_dataset(dataset,config,*,metadata_changes=None,validation_rules=None):
    """Run the existing cleaning engine and maintain metadata and internal references."""
    result=clean_data(dataset.data,config,validation_rules=validation_rules)
    metadata=copy.deepcopy(dataset.metadata)
    variables=metadata["variables"]
    removed_metadata={}
    warnings=[]
    operations=config["operations"]
    for operation in operations:
        kind=operation["type"]
        column=operation.get("variable")
        if kind=="rename":
            target=operation["target"]
            variables[target]=variables.pop(column,{})
            for info in variables.values():
                for field in ("applicable_when","validation_rules","derived_definition"):
                    if field in info:
                        info[field]=_rename_references(info[field],{column:target})
        elif kind=="remove_column":
            removed_metadata[column]=variables.pop(column,{})
        elif kind in ("recode","interval","numeric","normalize_string","indicator","derive","unit_conversion"):
            target=operation["target"]
            previous=copy.deepcopy(variables.get(target,{}))
            info=variables.setdefault(target,{})
            if target in variables and previous:
                stale={"categories","value_labels","valid_range","validation_rules","analytical_type","storage_type"}
                if kind=="unit_conversion":
                    stale.add("units")
                for field in stale:
                    info.pop(field,None)
                    info.get("field_sources",{}).pop(field,None)
                if set(info.get("confirmed_roles", [])) & {"weight", "psu", "stratum"}:
                    info["confirmed_roles"] = [role for role in info["confirmed_roles"] if role not in {"weight", "psu", "stratum"}]
                warnings.append(f"{target}: transformed definitions retained in history; review active metadata.")
            info.setdefault("transformation_history",[]).append({"operation":copy.deepcopy(operation),"previous_definition":previous})
            sources=info.setdefault("field_sources",{})
            sources["transformation_history"]="researcher"
            if kind=="unit_conversion":
                info["units"]=operation["to_unit"]
                sources["units"]="researcher"
            if kind=="derive":
                info["derived_definition"]=copy.deepcopy(operation["expression"])
                sources["derived_definition"]="researcher"
    data=result["data"]
    inferred=infer_variable_types(data)
    for column in data:
        info=variables.setdefault(column,{})
        sources=info.setdefault("field_sources",{})
        if info.get("storage_type")!=str(data[column].dtype):
            info["storage_type"]=str(data[column].dtype)
            sources["storage_type"]="inferred"
        if "analytical_type" not in info:
            info["analytical_type"]=inferred.at[column,"analytical_type"]
            sources["analytical_type"]="inferred"
    if metadata_changes is not None:
        edited=edit_metadata(data,metadata,metadata_changes)
        metadata=edited["metadata"]
    candidate=ManagedDataset(data,metadata,dataset.lineage.iloc[result["row_references"]])
    return {"dataset":candidate,"audit":result,"removed_metadata":removed_metadata,"warnings":warnings}


def compare_datasets(original,candidate,*,paired=False,renamed=None):
    """Use internal references to measure retention for explicitly paired datasets."""
    first,second=original.data,candidate.data
    keys=None
    if paired:
        keys=aligned_dataset_keys(original,candidate)
    return structural_loss(first,second,row_keys=keys,renamed=renamed)


def aligned_dataset_keys(original, candidate):
    """Require matching reference origins before treating records as paired."""
    keys = (original.lineage.record_ref, candidate.lineage.record_ref)
    left, right = verified_alignment(original.data, candidate.data, keys)
    if len(original.data) and len(candidate.data) and not len(left):
        raise ValueError("Datasets have no verified shared record references.")
    for a, b in zip(left, right):
        if original.lineage.origins.iloc[a] != candidate.lineage.origins.iloc[b]:
            raise ValueError("Shared record references have inconsistent origins.")
    return keys


def generalize_dataset(dataset, config):
    """Apply configured generalization and invalidate superseded definitions."""
    from .anonymization import generalize

    result = generalize(dataset.data, config)
    data = result["data"]
    metadata = copy.deepcopy(dataset.metadata)
    variables = metadata["variables"]
    removed = {column: variables.pop(column, {}) for column in dataset.data if column not in data}
    warnings = []
    inferred = infer_variable_types(data)
    for rule in config.get("rules", []):
        column = rule["variable"]
        info = variables.setdefault(column, {})
        previous = copy.deepcopy(info)
        stale = {"categories", "value_labels", "valid_range", "validation_rules", "analytical_type", "storage_type"}
        if rule["type"] in ("interval", "recode", "geography"):
            stale.add("units")
        for field in stale:
            info.pop(field, None)
            info.get("field_sources", {}).pop(field, None)
        if set(info.get("confirmed_roles", [])) & {"weight", "psu", "stratum"}:
            info["confirmed_roles"] = [role for role in info["confirmed_roles"] if role not in {"weight", "psu", "stratum"}]
        info.setdefault("transformation_history", []).append({"operation": copy.deepcopy(rule), "previous_definition": previous})
        info.update(storage_type=str(data[column].dtype), analytical_type=inferred.at[column, "analytical_type"])
        info.setdefault("field_sources", {}).update(storage_type="inferred", analytical_type="inferred", transformation_history="researcher")
        warnings.append(f"{column}: generalized definition requires review before comparing analytical estimates.")
    return {"dataset": ManagedDataset(data, metadata, dataset.lineage), "audit": result["audit"],
            "removed_metadata": removed, "warnings": warnings}
