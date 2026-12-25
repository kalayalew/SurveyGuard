"""Internal and disclosure-conscious dictionary interchange."""

import copy
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .data_quality import categorical_frequencies, distinct_values, infer_variable_types, missing_values, numerical_statistics
from .metadata import FIELDS, _definition, create_metadata, validate_metadata, MetadataError


def _json_value(value):
    if pd.isna(value):
        return None
    if isinstance(value,np.generic):
        value=value.item()
    if isinstance(value,float) and not np.isfinite(value):
        return None
    if isinstance(value,(str,int,float,bool)):
        return value
    return str(value)


def generate_dictionary(data,metadata=None,*,public=False,max_categories=20):
    """Build a dictionary with observations separate from configured constraints."""
    if type(public) is not bool or type(max_categories) is not int or max_categories<1:
        raise ValueError("Specify Boolean public and a positive category limit.")
    if metadata is None:
        metadata=create_metadata(data)["metadata"]
    else:
        validate_metadata(data,metadata)
        metadata=create_metadata(data,imported=metadata,suggest_roles=False)["metadata"]
    document=copy.deepcopy(metadata)
    types=infer_variable_types(data)
    missing=missing_values(data)
    distinct=distinct_values(data)
    observed={}
    for column in data:
        info=document["variables"][column]
        stats={"storage_type":types.at[column,"storage_dtype"],
               "inferred_analytical_type":types.at[column,"analytical_type"],
               "missing_count":int(missing.at[column,"missing_count"]),
               "missing_percent":_json_value(missing.at[column,"missing_percent"]),
               "distinct_count":int(distinct.at[column,"distinct_count"])}
        if not public:
            if types.at[column,"observed_kind"] in ("integer","floating","mixed-integer-float","decimal"):
                numbers=numerical_statistics(data,[column])
                stats["observed_min"]=_json_value(numbers.at[column,"min"])
                stats["observed_max"]=_json_value(numbers.at[column,"max"])
            if (info.get("analytical_type") in ("categorical","ordinal","boolean") and stats["distinct_count"]<=max_categories
                    and not set(info.get("roles",[])+info.get("suggested_roles",[])) & {"direct_identifier","identifier","group_identifier","internal","sensitive_attribute"}):
                table=categorical_frequencies(data,[column])[column]
                stats["frequencies"]=[{"value":_json_value(row.value),"count":int(row.count),"percent":_json_value(row.percent)}
                                      for row in table.itertuples()]
        else:
            # Public dictionaries contain schema and aggregate counts, never observed category values or extrema.
            safe={"label","description","units","storage_type","analytical_type"}
            if set(info.get("roles",[])+info.get("suggested_roles",[])) & {
                    "direct_identifier","identifier","group_identifier","quasi_identifier","sensitive_attribute","internal"}:
                safe={"storage_type","analytical_type"}
            public_info={key:value for key,value in info.items() if key in safe}
            public_info["field_sources"]={key:value for key,value in info.get("field_sources",{}).items() if key in safe}
            document["variables"][column]=public_info
        observed[column]=stats
    if public:
        document["dataset"]={}
    return {"kind":"public" if public else "internal","metadata":document,"observed":observed,
            "records":len(data)}


def export_dictionary(dictionary,path,*,overwrite=False):
    """Save canonical JSON or one-variable-per-row CSV with JSON-encoded fields."""
    path=Path(path)
    if "://" in str(path) or path.suffix.lower() not in (".csv",".json"):
        raise ValueError("Select a local CSV or JSON dictionary path.")
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    metadata=_definition(dictionary["metadata"])
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,suffix=path.suffix,delete=False) as stream:
        temporary=Path(stream.name)
    try:
        if path.suffix.lower()==".json":
            temporary.write_text(json.dumps(dictionary,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
        else:
            rows=[]
            for variable,info in metadata["variables"].items():
                from .data_io import _formula_like
                if _formula_like(variable):
                    raise ValueError("Formula-like variable names require a JSON dictionary.")
                rows.append({"variable_name":variable,"dictionary_kind":dictionary["kind"],
                             "records":dictionary["records"],"dataset_json":json.dumps(metadata["dataset"],ensure_ascii=False),
                             "observed_json":json.dumps(dictionary["observed"].get(variable,{}),ensure_ascii=False),
                             **{field:json.dumps(value,ensure_ascii=False) for field,value in info.items()}})
            if not rows:
                raise ValueError("Use JSON for a dictionary with no variables.")
            pd.DataFrame(rows).to_csv(temporary,index=False)
        if overwrite:
            temporary.replace(path)
        else:
            os.link(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def import_dictionary(path):
    """Import canonical dictionaries or preserve legacy dictionary prose as metadata notes."""
    path=Path(path)
    if "://" in str(path):
        raise ValueError("Select a local dictionary path.")
    if path.suffix.lower()==".json":
        document=json.loads(path.read_text(encoding="utf-8"))
        document["metadata"]=_definition(document["metadata"])
        return document
    if path.suffix.lower()!=".csv":
        raise ValueError("Select CSV or JSON dictionary.")
    from .data_io import import_dataset
    frame=import_dataset(path,{"empty_fields":"preserve"})["data"]
    if "variable_name" not in frame or frame.variable_name.duplicated().any():
        raise MetadataError("Dictionary variable names must be unique.")
    if "dictionary_kind" not in frame:
        variables={}
        type_map={"integer":"numeric_discrete","decimal":"numeric_continuous","categorical":"categorical",
                  "boolean":"boolean","string":"unknown"}
        for row in frame.to_dict("records"):
            info={}
            for field,source in (("label","variable_label"),("description","description"),("units","units"),
                                 ("constraint_notes","valid_categories_or_range"),("skip_notes","skip_condition")):
                if row.get(source):
                    info[field]=row[source]
            if row.get("data_type") in type_map:
                info["analytical_type"]=type_map[row["data_type"]]
            if row.get("analytical_level"):
                info["provenance"]={"legacy_analytical_level":row["analytical_level"]}
            info["field_sources"]={field:"imported" for field in info}
            variables[row["variable_name"]]=info
        return {"kind":"legacy","metadata":_definition({"variables":variables,"dataset":{}}),"observed":{},
                "records":None,"warnings":["Free-text legacy ranges and skips are retained as notes; confirm executable constraints explicitly."]}
    required={"variable_name","dictionary_kind","records","dataset_json","observed_json"}
    if not required<=set(frame) or set(frame)-required-FIELDS:
        raise MetadataError("Invalid canonical dictionary columns.")
    if frame.empty or any(frame[key].nunique()!=1 for key in ("dictionary_kind","records","dataset_json")):
        raise MetadataError("Canonical dictionary rows disagree about dataset metadata.")
    variables={}
    observed={}
    for row in frame.to_dict("records"):
        name=row["variable_name"]
        variables[name]={field:json.loads(row[field]) for field in FIELDS if row.get(field)}
        observed[name]=json.loads(row["observed_json"])
    return {"kind":frame.dictionary_kind.iloc[0],"records":int(frame.records.iloc[0]),
            "metadata":_definition({"variables":variables,"dataset":json.loads(frame.dataset_json.iloc[0])}),
            "observed":observed}
