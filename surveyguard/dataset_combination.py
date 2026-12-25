"""Explicit, cardinality-checked local dataset combination."""

import copy
import hashlib
import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from pandas.api.types import infer_dtype

from .data_management import ManagedDataset, _rename_references
from .cleaning import _equal
from .data_quality import _columns, duplicate_identifiers
from .metadata import reconcile_metadata, MetadataError


class DatasetCombinationError(ValueError):
    def __init__(self,message,report):
        self.report=report
        super().__init__(message)


_SEMANTIC={"units","categories","value_labels","analytical_type","valid_range","missing_codes","user_missing_ranges"}


def _metadata_conflicts(left,right,columns,policy,allow_unverified):
    errors,warnings,conflicts=[],[],[]
    merged={}
    for column in columns:
        a=copy.deepcopy(left.get(column,{}))
        b=copy.deepcopy(right.get(column,{}))
        advisory_differences=set()
        for field in (set(a)&set(b)) - {"field_sources"}:
            if a[field]!=b[field]:
                left_source=a.get("field_sources",{}).get(field)
                right_source=b.get("field_sources",{}).get(field)
                if left_source=="inferred" or right_source=="inferred":
                    warnings.append(f"{column}: differing inferred {field}; retained explicit or left advisory definition.")
                    advisory_differences.add(field)
                    discarded=a if left_source=="inferred" and right_source!="inferred" else b
                    discarded.pop(field)
                    discarded.get("field_sources",{}).pop(field,None)
        for field in _SEMANTIC:
            if field in a and field in b and a[field]!=b[field]:
                errors.append(f"{column}: incompatible {field}; harmonize values and definitions explicitly.")
            elif (field in a)!=(field in b) and field not in advisory_differences:
                warnings.append(f"{column}: {field} is defined on only one side.")
                if not allow_unverified:
                    errors.append(f"{column}: incomplete {field}; confirm compatibility explicitly.")
        try:
            result=reconcile_metadata({"variables":{column:a}},{"variables":{column:b}},
                                      conflict={"error":"error","left":"left","right":"right"}[policy])
            merged[column]=result["metadata"]["variables"][column]
            conflicts.extend(result["conflicts"])
        except MetadataError as exc:
            conflicts.extend(exc.conflicts)
            errors.append(f"{column}: conflicting metadata.")
    return merged,errors,warnings,conflicts


def _key_values(data,keys):
    groups=defaultdict(list)
    complete=data[keys].notna().all(axis=1).to_numpy()
    for pos,values in enumerate(data[keys].itertuples(index=False,name=None)):
        if complete[pos]:
            groups[tuple(values)].append(pos)
    return groups,complete


def _potential_zero_mismatches(left,right):
    a={str(value) for value in left.dropna().unique()}
    b={str(value) for value in right.dropna().unique()}
    def count(source,target):
        return sum(bool(re.fullmatch(r"0[0-9]+",value)) and str(int(value)) in target and value not in target for value in source)
    return count(a,b)+count(b,a)


def _key_mapping(keys):
    if isinstance(keys,list) and keys:
        mapping={column:column for column in keys}
        if len(mapping)!=len(keys):
            raise ValueError("Merge keys must be unique.")
    elif isinstance(keys,dict) and keys:
        mapping=dict(keys)
    else:
        raise ValueError("Specify explicit merge keys.")
    if not all(isinstance(c,str) for c in [*mapping,*mapping.values()]) or len(set(mapping.values()))!=len(mapping):
        raise ValueError("Merge key mapping must contain distinct string names.")
    return mapping


def _merge_plan(left,right,keys,relationship,how,overlap,metadata_conflict,allow_unverified_metadata,max_rows):
    if relationship not in ("one_to_one","one_to_many","many_to_one"):
        raise ValueError("Choose one-to-one, one-to-many or many-to-one; unrestricted many-to-many is unsupported.")
    if how not in ("inner","left","right","outer") or overlap not in ("error","suffix","prefer_left","prefer_right"):
        raise ValueError("Choose an explicit join and overlap policy.")
    if metadata_conflict not in ("error","left","right") or type(allow_unverified_metadata) is not bool:
        raise ValueError("Invalid metadata conflict policy.")
    if max_rows is not None and (type(max_rows) is not int or max_rows<0):
        raise ValueError("max_rows must be a nonnegative integer.")
    mapping=_key_mapping(keys)
    a,b=list(mapping),list(mapping.values())
    _columns(left.data,a)
    _columns(right.data,b)
    right_rename={r:l for l,r in mapping.items() if l!=r}
    if set(right_rename.values()) & (set(right.data)-set(b)):
        raise ValueError("Renamed right keys would collide with non-key columns.")
    groups_l,complete_l=_key_values(left.data,a)
    groups_r,complete_r=_key_values(right.data,b)
    errors=[]
    warnings=["Linked datasets can expose additional identifiers and associations; existing single-dataset risk assessments cover only their original inputs."]
    compatibility=[]
    for l,r in mapping.items():
        lk=infer_dtype(left.data[l].dropna().astype(object),skipna=True)
        rk=infer_dtype(right.data[r].dropna().astype(object),skipna=True)
        compatible=lk==rk or "empty" in (lk,rk)
        leading=_potential_zero_mismatches(left.data[l],right.data[r])
        compatibility.append({"left":l,"right":r,"left_kind":lk,"right_kind":rk,
                              "compatible":compatible,"potential_leading_zero_mismatches":leading})
        if not compatible:
            errors.append(f"Merge key {l!r}/{r!r} has incompatible observed types.")
    left_unique=all(len(group)==1 for group in groups_l.values())
    right_unique=all(len(group)==1 for group in groups_r.values())
    if relationship in ("one_to_one","one_to_many") and not left_unique:
        errors.append("Left complete keys are not unique as requested.")
    if relationship in ("one_to_one","many_to_one") and not right_unique:
        errors.append("Right complete keys are not unique as requested.")
    common=set(groups_l)&set(groups_r)
    matched_pairs=sum(len(groups_l[key])*len(groups_r[key]) for key in common)
    matched_left=sum(len(groups_l[key]) for key in common)
    matched_right=sum(len(groups_r[key]) for key in common)
    unmatched_left=len(left.data)-matched_left
    unmatched_right=len(right.data)-matched_right
    expected=matched_pairs+(unmatched_left if how in ("left","outer") else 0)+(unmatched_right if how in ("right","outer") else 0)
    if max_rows is not None and expected>max_rows:
        errors.append(f"Expected {expected} rows exceeds the authorized limit {max_rows}.")
    overlaps=sorted((set(left.data)-set(a)) & (set(right.data)-set(b)))
    if overlaps and overlap=="error":
        errors.append("Overlapping non-key variables require an explicit policy.")
    lv=left.metadata["variables"]
    rv={right_rename.get(column,column):_rename_references(info,right_rename) for column,info in right.metadata["variables"].items()}
    combine=a+(overlaps if overlap in ("prefer_left","prefer_right") else [])
    merged,metadata_errors,metadata_warnings,conflicts=_metadata_conflicts(lv,rv,combine,metadata_conflict,allow_unverified_metadata)
    errors.extend(metadata_errors)
    warnings.extend(metadata_warnings)
    if overlaps and overlap in ("suffix", "error"):
        _, separate_errors, separate_warnings, separate_conflicts = _metadata_conflicts(
            lv, rv, overlaps, metadata_conflict, allow_unverified_metadata)
        conflicts.extend(separate_conflicts)
        warnings.extend(separate_warnings)
        warnings.extend(f"Separate overlapping variable definitions: {message}" for message in separate_errors)
    left_names = [f"{column}_left" if overlap == "suffix" and column in overlaps else column for column in left.data]
    right_names = [f"{column}_right" if overlap == "suffix" and column in overlaps else column
                   for column in right.data if column not in b
                   and not (column in overlaps and overlap in ("prefer_left", "prefer_right"))]
    expected_variables = len(left_names) + len(right_names)
    if len(set(left_names + right_names)) != expected_variables and overlap != "error":
        errors.append("Output column names collide; explicitly rename before merging.")
    report={"relationship":relationship,"how":how,"left_records":len(left.data),"right_records":len(right.data),
            "left_complete_keys":int(complete_l.sum()),"right_complete_keys":int(complete_r.sum()),
            "left_duplicate_groups":duplicate_identifiers(left.data,a)["group_count"],
            "right_duplicate_groups":duplicate_identifiers(right.data,b)["group_count"],
            "left_unique_complete_keys":left_unique,"right_unique_complete_keys":right_unique,
            "observed_cardinality":("one" if left_unique else "many")+"_to_"+("one" if right_unique else "many"),
            "key_compatibility":compatibility,"overlapping_variables":overlaps,"metadata_conflicts":conflicts,
            "expected_rows":expected,"expected_variables":expected_variables,"estimated_output_cells":expected*expected_variables,"matched_pairs":matched_pairs,"matched_left":matched_left,"matched_right":matched_right,
            "unmatched_left":unmatched_left,"unmatched_right":unmatched_right,
            "row_multiplication_left":matched_pairs-matched_left,"row_multiplication_right":matched_pairs-matched_right,
            "errors":errors,"warnings":warnings}
    return report,mapping,groups_l,groups_r,merged


def preview_merge(left,right,keys,*,relationship,how="inner",overlap="error",
                  metadata_conflict="error",allow_unverified_metadata=False,max_rows=None):
    return _merge_plan(left,right,keys,relationship,how,overlap,metadata_conflict,allow_unverified_metadata,max_rows)[0]


def _take(series,positions):
    """Preserve integer precision when unmatched positions introduce missingness."""
    source=series.reset_index(drop=True)
    if any(position is None for position in positions):
        if pd.api.types.is_unsigned_integer_dtype(source):
            source=source.astype("UInt64")
        elif pd.api.types.is_integer_dtype(source):
            source=source.astype("Int64")
        elif pd.api.types.is_bool_dtype(source):
            source=source.astype("boolean")
    return source.reindex([position if position is not None else -1 for position in positions]).reset_index(drop=True)


def _paired_positions(groups_l,groups_r,n_left,n_right,how):
    right_matches={pos:group for key,positions in groups_l.items() if key in groups_r
                   for pos in positions for group in [groups_r[key]]}
    left_matches={pos:group for key,positions in groups_r.items() if key in groups_l
                  for pos in positions for group in [groups_l[key]]}
    pairs=[]
    if how=="right":
        for r in range(n_right):
            pairs.extend((l,r) for l in left_matches.get(r,[None]))
    else:
        for l in range(n_left):
            if l in right_matches:
                pairs.extend((l,r) for r in right_matches[l])
            elif how in ("left","outer"):
                pairs.append((l,None))
        if how=="outer":
            pairs.extend((None,r) for r in range(n_right) if r not in left_matches)
    return pairs


def _combine_values(left,right,prefer_left,left_positions,right_positions):
    first,second=(left,right) if prefer_left else (right,left)
    first_positions=left_positions if prefer_left else right_positions
    out=first.astype(object)
    absent=np.array([position is None for position in first_positions],dtype=bool)
    out.loc[absent]=second.astype(object).loc[absent]
    if first.dtype==second.dtype:
        try:
            out=out.astype(first.dtype)
        except (ValueError,TypeError):
            pass
    return out


def merge_datasets(left,right,keys,*,relationship,how="inner",overlap="error",
                   metadata_conflict="error",allow_unverified_metadata=False,max_rows=None):
    plan,mapping,groups_l,groups_r,merged=_merge_plan(left,right,keys,relationship,how,overlap,
                                                       metadata_conflict,allow_unverified_metadata,max_rows)
    if plan["errors"]:
        raise DatasetCombinationError("Merge preflight failed.",plan)
    pairs=_paired_positions(groups_l,groups_r,len(left.data),len(right.data),how)
    if len(pairs)!=plan["expected_rows"]:
        raise RuntimeError("Merge cardinality differs from preview.")
    lpos=[l for l,_ in pairs]
    rpos=[r for _,r in pairs]
    overlaps=plan["overlapping_variables"]
    lrename={column:f"{column}_left" for column in overlaps} if overlap=="suffix" else {}
    rrename={column:f"{column}_right" for column in overlaps} if overlap=="suffix" else {}
    rrename.update({r:l for l,r in mapping.items()})
    data={}
    variables={}
    value_conflicts=[]
    for column in left.data:
        name=lrename.get(column,column)
        info=left.metadata["variables"].get(column,{})
        vector=_take(left.data[column],lpos)
        if column in mapping or (column in overlaps and overlap in ("prefer_left","prefer_right")):
            other_column=mapping.get(column,column)
            other=_take(right.data[other_column],rpos)
            paired=np.array([l is not None and r is not None for l,r in pairs],dtype=bool)
            unequal=paired & np.array([not _equal(a,b) for a,b in zip(vector,other)],dtype=bool)
            if column in overlaps:
                value_conflicts.append({"variable":column,"conflicting_matched_rows":int(unequal.sum())})
            vector=_combine_values(vector,other,column in mapping or overlap=="prefer_left",lpos,rpos)
            info=merged.get(column,info)
        if name in data:
            raise DatasetCombinationError("Output column names collide.",plan)
        data[name]=vector
        variables[name]=_rename_references(copy.deepcopy(info),lrename)
    for column in right.data:
        if column in mapping.values() or (column in overlaps and overlap in ("prefer_left","prefer_right")):
            continue
        name=rrename.get(column,column)
        if name in data:
            raise DatasetCombinationError("Output column names collide.",plan)
        data[name]=_take(right.data[column],rpos)
        variables[name]=_rename_references(copy.deepcopy(right.metadata["variables"].get(column,{})),rrename)
    records=[]
    for l,r in pairs:
        refs=[left.lineage.iloc[l] if l is not None else None,right.lineage.iloc[r] if r is not None else None]
        identity=[ref.record_ref if ref is not None else None for ref in refs]
        digest=hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        origins=tuple(dict.fromkeys(origin for ref in refs if ref is not None for origin in ref.origins))
        records.append({"record_ref":f"merge:{digest}","origins":origins})
    lineage=pd.DataFrame(records,columns=["record_ref","origins"])
    result=ManagedDataset(pd.DataFrame(data),{"variables":variables,"dataset":{"combination":"merge",
                          "source_metadata":[left.metadata["dataset"],right.metadata["dataset"]]}},lineage)
    plan.update(output_rows=len(result.data),output_variables=len(result.data.columns),variable_conflicts=value_conflicts,
                key_conflicts=0,storage_types={c:str(t) for c,t in result.data.dtypes.items()})
    return {"dataset":result,"report":plan}


def append_datasets(left,right,*,allow_schema_difference=False,metadata_conflict="error",allow_unverified_metadata=False):
    """Stack explicitly compatible datasets and preserve source record references."""
    if type(allow_schema_difference) is not bool or type(allow_unverified_metadata) is not bool or metadata_conflict not in ("error","left","right"):
        raise ValueError("Invalid append configuration.")
    if set(left.lineage.record_ref)&set(right.lineage.record_ref):
        raise DatasetCombinationError("Append contains overlapping internal record references.",{})
    shared=[column for column in left.data if column in right.data]
    left_only=[column for column in left.data if column not in right.data]
    right_only=[column for column in right.data if column not in left.data]
    variables,errors,warnings,conflicts=_metadata_conflicts(left.metadata["variables"],right.metadata["variables"],
                                                        shared,metadata_conflict,allow_unverified_metadata)
    if (left_only or right_only) and not allow_schema_difference:
        errors.append("Different schemas require explicit authorization.")
    for column in shared:
        if left.data[column].dtype!=right.data[column].dtype:
            errors.append(f"{column}: storage types differ; explicitly harmonize before append.")
    report={"errors":errors,"warnings":warnings,"metadata_conflicts":conflicts,"left_only":left_only,"right_only":right_only,
            "expected_rows":len(left.data)+len(right.data),"introduced_schema_missing_cells":
            len(left_only)*len(right.data)+len(right_only)*len(left.data)}
    if errors:
        raise DatasetCombinationError("Append preflight failed.",report)
    a,b=left.data.copy(),right.data.copy()
    for column in left_only:
        variables[column]=copy.deepcopy(left.metadata["variables"].get(column,{}))
        b[column]=_take(a[column],[None]*len(b)).array
    for column in right_only:
        variables[column]=copy.deepcopy(right.metadata["variables"].get(column,{}))
        a[column]=_take(b[column],[None]*len(a)).array
    # Align nullable columns before stacking so that integer identifiers cannot become floats.
    for column in left_only:
        if b[column].dtype!=a[column].dtype and pd.api.types.is_integer_dtype(a[column]):
            a[column]=a[column].astype(b[column].dtype)
    for column in right_only:
        if a[column].dtype!=b[column].dtype and pd.api.types.is_integer_dtype(b[column]):
            b[column]=b[column].astype(a[column].dtype)
    frame=pd.concat([a,b],ignore_index=True)
    lineage=pd.concat([left.lineage,right.lineage],ignore_index=True)
    result=ManagedDataset(frame,{"variables":variables,"dataset":{"combination":"append",
                         "source_metadata":[left.metadata["dataset"],right.metadata["dataset"]]}},lineage)
    report["output_rows"]=len(frame)
    report["output_variables"]=len(frame.columns)
    return {"dataset":result,"report":report}
