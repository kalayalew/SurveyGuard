"""Local dataset interchange with explicit parsing and metadata preservation."""

import csv
import importlib.util
import json
import os
import re
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .data_quality import missing_values, infer_variable_types
from .import_types import suggest_text_storage


_FORMATS = {".csv":"csv", ".tsv":"tsv", ".xlsx":"excel", ".dta":"stata",
            ".sav":"spss", ".parquet":"parquet"}
_OPTIONAL = {"excel":"openpyxl", "spss":"pyreadstat", "parquet":"pyarrow"}


class DatasetIOError(ValueError):
    def __init__(self,message,report=None):
        self.report={} if report is None else report
        super().__init__(message)


def available_formats():
    return {name: name not in _OPTIONAL or importlib.util.find_spec(_OPTIONAL[name]) is not None
            for name in _FORMATS.values()}


def _path_format(path):
    if "://" in str(path):
        raise DatasetIOError("Only local file paths are accepted.")
    path=Path(path)
    kind=_FORMATS.get(path.suffix.lower())
    if kind is None:
        raise DatasetIOError("Unsupported dataset format.")
    if not available_formats()[kind]:
        raise DatasetIOError(f"{kind} requires optional dependency {_OPTIONAL[kind]}.")
    return path,kind


def _headers(values):
    names=[str(value) if value is not None else "" for value in values]
    duplicates=pd.Index(names)[pd.Index(names).duplicated()].unique().tolist()
    if duplicates or any(not name.strip() for name in names):
        raise DatasetIOError("Duplicate or empty variable names require explicit correction.",
                             {"duplicate_variable_names":duplicates})
    return names


def _scalar(value):
    if isinstance(value,np.generic):
        return value.item()
    return value


def _labels(mapping):
    return [{"code":_scalar(code),"label":str(label)} for code,label in mapping.items()]


def _blank_metadata(frame):
    return {"variables":{column:{} for column in frame.columns},"dataset":{}}


def _read_text(path,config,kind,warnings):
    delimiter=config.get("delimiter","\t" if kind=="tsv" else ",")
    encoding=config.get("encoding","utf-8-sig")
    header=config.get("header",0)
    if not isinstance(delimiter,str) or len(delimiter)!=1 or (header is not None and (type(header) is not int or header<0)):
        raise DatasetIOError("Specify one delimiter and a nonnegative header row or null.")
    with path.open(encoding=encoding,newline="") as stream:
        reader=csv.reader(stream,delimiter=delimiter,strict=True)
        rows=list(reader)
    if header is not None:
        if header>=len(rows):
            raise DatasetIOError("Header row is outside the file.")
        names=_headers(rows[header])
        rows=rows[header+1:]
    else:
        names=[f"column_{position+1}" for position in range(len(rows[0]) if rows else 0)]
        warnings.append("Header absent; generated variable names.")
    invalid=[position for position,row in enumerate(rows) if len(row)!=len(names)]
    if invalid:
        raise DatasetIOError("Ragged delimited records require explicit repair.",{"invalid_record_positions":invalid})
    frame=pd.DataFrame(rows,columns=names,dtype="str")
    warnings.append("Delimited fields were parsed as text before missing-value handling and type suggestions.")
    return frame,_blank_metadata(frame),[]


def _read_excel(path,config,warnings):
    import openpyxl
    workbook=openpyxl.load_workbook(path,read_only=True,data_only=False)
    try:
        sheet=config.get("sheet",0)
        if type(sheet) is int:
            if not 0<=sheet<len(workbook.sheetnames):
                raise DatasetIOError("Excel sheet index is outside the workbook.")
            sheet=workbook.sheetnames[sheet]
        if sheet not in workbook.sheetnames:
            raise DatasetIOError("Excel sheet not found.")
        header=config.get("header",0)
        if header is not None and (type(header) is not int or header<0):
            raise DatasetIOError("Invalid Excel header row.")
        rows=list(workbook[sheet].values)
        if header is not None:
            if header>=len(rows):
                raise DatasetIOError("Excel header outside worksheet.")
            names=_headers(rows[header])
            rows=rows[header+1:]
        else:
            names=[f"column_{i+1}" for i in range(len(rows[0]) if rows else 0)]
        frame=pd.DataFrame(rows,columns=names,dtype=object)
        metadata=_blank_metadata(frame)
        metadata["dataset"]["sheet"]=sheet
        warnings.append("Excel formatting, comments, workbook formulas and other sheets are not dataset metadata; formula expressions are read as text, never evaluated. Display-only zero padding is not recovered.")
        return frame,metadata,[]
    finally:
        workbook.close()


def _read_stata(path,config,warnings):
    from pandas.io.stata import StataMissingValue
    policy=config.get("tagged_missing","preserve")
    if policy not in ("preserve","as_na"):
        raise DatasetIOError("Choose preserve or as_na for Stata tagged missing values.")
    with pd.read_stata(path,iterator=True,convert_categoricals=False,convert_missing=True,
                       convert_dates=False) as reader:
        frame=reader.read()
        metadata=_blank_metadata(frame)
        labels=reader.variable_labels()
        sets=reader.value_labels()
        # pandas exposes label sets publicly but stores the per-variable association internally.
        names=getattr(reader,"_varlist",None)
        associations=getattr(reader,"_lbllist",None)
        for variable,label in labels.items():
            if label:
                metadata["variables"][variable]["label"]=label
        if names is not None and associations is not None:
            for variable,label_set in zip(names,associations):
                if label_set in sets:
                    metadata["variables"][variable]["value_labels"]=_labels(sets[label_set])
        elif sets:
            warnings.append("Variable-to-value-label associations unavailable.")
            metadata["dataset"]["unassociated_value_labels"]={name:_labels(values) for name,values in sets.items()}
        formats=getattr(reader,"_fmtlist",None)
        if formats is not None and names is not None:
            for variable,fmt in zip(names,formats):
                metadata["variables"][variable]["source_format"]=fmt
        metadata["dataset"]["label"]=reader.data_label
    tags=[]
    for column in frame:
        selected=frame[column].map(lambda v:isinstance(v,StataMissingValue))
        for position in np.flatnonzero(selected):
            tags.append({"row_position":int(position),"variable":column,"tag":str(frame[column].iloc[position]),"source_kind":"stata_missing"})
        if policy=="as_na" and selected.any():
            frame[column]=frame[column].mask(selected).infer_objects()
    if config.get("convert_dates", False):
        converted = pd.read_stata(path, convert_categoricals=False, convert_missing=False, convert_dates=True)
        for column in frame:
            if pd.api.types.is_datetime64_any_dtype(converted[column]):
                if policy == "preserve" and any(item["variable"] == column for item in tags):
                    warnings.append(f"{column}: date conversion deferred while raw Stata missing objects are requested; use as_na for a compatible date column.")
                else:
                    frame[column] = converted[column]
    warnings.append("Stata category codes are retained; tagged missings are separately catalogued. Display formats and arbitrary Stata characteristics may not round-trip.")
    return frame,metadata,tags


def _read_spss(path,config,warnings):
    import pyreadstat
    convert_dates=config.get("convert_dates", False)
    if type(convert_dates) is not bool:
        raise DatasetIOError("convert_dates must be Boolean.")
    frame,source=pyreadstat.read_sav(str(path),apply_value_formats=False,user_missing=True,
                                       disable_datetime_conversion=True)
    metadata=_blank_metadata(frame)
    for column,label in source.column_names_to_labels.items():
        if label:
            metadata["variables"][column]["label"]=label
    for column,labels in source.variable_value_labels.items():
        metadata["variables"][column]["value_labels"]=_labels(labels)
    for column,ranges in source.missing_ranges.items():
        metadata["variables"][column]["user_missing_ranges"]=ranges
    for column,fmt in source.original_variable_types.items():
        metadata["variables"][column]["source_format"]=fmt
    metadata["dataset"]["label"]=source.file_label
    metadata["dataset"]["notes"]=source.notes
    policy=config.get("spss_missing","preserve")
    if policy not in ("preserve","as_na"):
        raise DatasetIOError("Choose preserve or as_na for SPSS user-defined missing values.")
    tags=[]
    for column,ranges in source.missing_ranges.items():
        def user_missing(value):
            if pd.isna(value):
                return False
            return any(value==item["lo"] if item["lo"]==item["hi"] else
                       item["lo"]<=value<=item["hi"] for item in ranges)
        selected=frame[column].map(user_missing)
        for position in np.flatnonzero(selected):
            tags.append({"row_position":int(position),"variable":column,"tag":_scalar(frame[column].iloc[position]),"source_kind":"spss_user_missing"})
        if policy=="as_na":
            frame[column]=frame[column].mask(selected)
    if convert_dates:
        converted, _ = pyreadstat.read_sav(str(path), apply_value_formats=False, user_missing=False, disable_datetime_conversion=False)
        for column in frame:
            native = converted[column]
            if pd.api.types.is_numeric_dtype(frame[column]) and not pd.api.types.is_numeric_dtype(native):
                if policy == "preserve" and any(item["variable"] == column for item in tags):
                    warnings.append(f"{column}: date conversion deferred to retain user-missing codes.")
                else:
                    frame[column] = native
    warnings.append(f"SPSS user-defined missing policy: {policy}. Metadata includes missing ranges and separate category labels. Other SPSS settings may not round-trip. Date conversion is explicitly configurable.")
    return frame,metadata,tags


def _read_parquet(path,config,warnings):
    import pyarrow.parquet as pq
    table=pq.read_table(path)
    frame=table.to_pandas()
    metadata=_blank_metadata(frame)
    raw=table.schema.metadata or {}
    if b"surveyguard_metadata" in raw:
        metadata=json.loads(raw[b"surveyguard_metadata"].decode())
    unknown=[key.decode(errors="replace") for key in raw if key not in (b"pandas",b"surveyguard_metadata")]
    if unknown:
        metadata.setdefault("dataset",{})["unsupported_parquet_keys"]=unknown
        warnings.append("Unrecognized Parquet metadata keys were reported; their contents are not interpreted.")
    return frame,metadata,[]


def _convert(value,kind,decimal,thousands,fmt):
    if pd.isna(value):
        return value
    if kind=="string":
        return str(value)
    if kind=="datetime":
        return pd.to_datetime(value,format=fmt,errors="raise")
    if kind=="boolean":
        if isinstance(value,(bool,np.bool_)):
            return bool(value)
        if str(value).lower() in ("true","false"):
            return str(value).lower()=="true"
        raise ValueError("Expected true/false.")
    if kind not in ("integer","float"):
        raise ValueError("Unknown explicit variable type.")
    from decimal import Decimal
    text=str(value)
    if thousands:
        text=text.replace(thousands,"")
    if decimal!=".":
        text=text.replace(decimal,".")
    number=Decimal(text)
    if not number.is_finite():
        raise ValueError("Nonfinite numerical conversion.")
    if kind=="integer":
        if number!=number.to_integral_value() or not -(2**63)<=number<2**63:
            raise ValueError("Integer conversion would truncate or overflow.")
        return int(number)
    converted=float(number)
    if not np.isfinite(converted):
        raise ValueError("Floating-point overflow.")
    return converted


def import_dataset(path,config=None):
    """Read a local dataset with loss-aware metadata and conversion diagnostics."""
    config={} if config is None else config
    path,kind=_path_format(path)
    common={"types","missing_codes","global_missing_codes","decimal","thousands","date_formats","auto_types","preserve_identifiers"}
    fields={"csv":{"delimiter","encoding","header","empty_fields","whitespace_fields"},"tsv":{"delimiter","encoding","header","empty_fields","whitespace_fields"},
            "excel":{"sheet","header"},"stata":{"tagged_missing","convert_dates","native_string_missing"},"spss":{"spss_missing","convert_dates"},"parquet":set()}
    if not isinstance(config,dict) or set(config)-common-fields[kind]:
        raise DatasetIOError("Unknown import settings for the selected format.")
    for key in ("auto_types", "preserve_identifiers", "native_string_missing", "convert_dates"):
        if key in config and type(config[key]) is not bool:
            raise DatasetIOError(f"{key} must be Boolean.")
    for key in ("empty_fields", "whitespace_fields"):
        if key in config and config[key] not in ("missing", "preserve"):
            raise DatasetIOError(f"{key} must be missing or preserve.")
    warnings=[]
    readers={"excel":_read_excel,"stata":_read_stata,"spss":_read_spss,"parquet":_read_parquet}
    frame,metadata,tags=(_read_text(path,config,kind,warnings) if kind in ("csv","tsv") else readers[kind](path,config,warnings))
    _headers(frame.columns)
    frame=frame.reset_index(drop=True)
    types=config.get("types",{})
    missing=config.get("missing_codes",{})
    date_formats=config.get("date_formats",{})
    for mapping in (types,missing,date_formats):
        if not isinstance(mapping,dict) or not set(mapping)<=set(frame):
            raise DatasetIOError("Import settings must reference existing variable names.")
    if any(kind not in ("string","integer","float","boolean","datetime") for kind in types.values()):
        raise DatasetIOError("Unknown explicit variable type.")
    if set(date_formats)-{key for key,value in types.items() if value=="datetime"}:
        raise DatasetIOError("Date formats require an explicit datetime type.")
    decimal,thousands=config.get("decimal","."),config.get("thousands")
    if not isinstance(decimal,str) or len(decimal)!=1 or (thousands is not None and (
        not isinstance(thousands,str) or len(thousands)!=1 or thousands==decimal)):
        raise DatasetIOError("Invalid numerical separators.")
    normalized=[]
    events=[]
    field_counts={}
    from decimal import Decimal, InvalidOperation
    global_codes=config.get("global_missing_codes", [])
    if not isinstance(global_codes, list) or any(type(code) not in (str,int,float,bool) for code in global_codes):
        raise DatasetIOError("Global missing codes must be an explicit list of scalar values.")

    def normalize(column, mask, reason):
        positions=np.flatnonzero(mask.fillna(False).to_numpy(dtype=bool))
        for position in positions:
            events.append({"row_position":int(position), "variable":column,
                           "tag":_scalar(frame[column].iloc[position]), "source_kind":reason})
        if len(positions):
            frame[column]=frame[column].mask(mask)
        normalized.append({"variable":column,"cells":len(positions),"reason":reason})

    if kind in ("csv", "tsv") or (kind=="stata" and config.get("native_string_missing", False)):
        for column in frame:
            empty=frame[column].map(lambda value:isinstance(value,str) and value=="")
            whitespace=frame[column].map(lambda value:isinstance(value,str) and bool(value) and not value.strip())
            field_counts[column]={"empty":int(empty.sum()),"whitespace_only":int(whitespace.sum())}
            if config.get("empty_fields","missing")=="missing":
                normalize(column,empty,"empty_field" if kind in ("csv","tsv") else "stata_empty_string")
            if config.get("whitespace_fields","preserve")=="missing":
                normalize(column,whitespace,"whitespace_field")
    for column in frame:
        codes=missing.get(column, [])
        if not isinstance(codes,list) or any(type(code) not in (str,int,float,bool) for code in codes):
            raise DatasetIOError("Missing codes must be explicit scalar lists.")
        if global_codes or codes:
            explicit=list(codes)+list(global_codes)
            # The UI's global line entries match text exactly or native numerical values of the same magnitude.
            observed_kind=pd.api.types.infer_dtype(frame[column],skipna=True)
            if observed_kind in ("integer","floating","mixed-integer-float","decimal"):
                for code in global_codes:
                    if isinstance(code,str) and re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?",code):
                        try:
                            number=Decimal(code)
                            if number.is_finite():
                                if number==number.to_integral_value():
                                    explicit.append(int(number))
                                elif Decimal(str(float(number)))==number:
                                    explicit.append(float(number))
                        except (InvalidOperation,OverflowError,ValueError):
                            pass
            if observed_kind=="boolean":
                explicit.extend(code.lower()=="true" for code in global_codes if isinstance(code,str) and code.lower() in ("true","false"))
            normalize(column,frame[column].isin(explicit),"researcher_missing_code")
    suggestions=[]
    applied_types=dict(types)
    auto=config.get("auto_types",False)
    if kind in ("csv","tsv"):
        for column in frame:
            suggested,reason,identifier=suggest_text_storage(frame[column],decimal=decimal,thousands=thousands,preserve_identifiers=config.get("preserve_identifiers",True))
            if auto and column not in applied_types and suggested!="string":
                applied_types[column]=suggested
            suggestions.append({"variable":column,"suggested_storage":suggested,"reason":reason,"potential_identifier":identifier,
                                "applied":column in applied_types})
            if auto and suggested=="string" and applied_types.get(column,"string")=="string" and (identifier or "retained for review" in reason or "Mixed numerical" in reason or "precision" in reason):
                warnings.append(f"{column}: {reason}")
            if column in config.get("types",{}) and applied_types[column]!=suggested:
                warnings.append(f"{column}: explicit storage override differs from the conservative suggestion; review original spelling and precision.")
    types=applied_types
    failures=[]
    for column,storage in types.items():
        converted=[]
        failed=[]
        for position,value in enumerate(frame[column]):
            try:
                converted.append(_convert(value,storage,decimal,thousands,date_formats.get(column, "ISO8601" if storage=="datetime" and column not in config.get("types",{}) else None)))
            except (ValueError,TypeError,ArithmeticError):
                converted.append(value)
                failed.append(position)
        if failed:
            failures.append({"variable":column,"count":len(failed),"row_positions":failed})
            frame[column]=pd.Series(converted,dtype=object)
        else:
            dtype={"string":"string","integer":"Int64","float":"Float64","boolean":"boolean","datetime":None}[storage]
            frame[column]=pd.Series(converted,dtype=dtype)
    if failures:
        warnings.append("Failed conversions retain the original imported values.")
    for variable,info in metadata.get("variables",{}).items():
        sources=info.setdefault("field_sources",{})
        for field in info:
            if field!="field_sources":
                sources.setdefault(field,"imported")
    metadata.setdefault("dataset",{})["source_format"]=kind
    profile=infer_variable_types(frame)
    if kind not in ("csv","tsv"):
        suggestions=[{"variable":column,"suggested_storage":str(frame[column].dtype),"reason":"Preserve native imported storage unless explicitly converted.","potential_identifier":False,"applied":column in types} for column in frame]
    for suggestion in suggestions:
        column=suggestion["variable"]
        suggestion["suggested_analytical_type"]="ordinal" if metadata.get("variables",{}).get(column,{}).get("category_order") else profile.at[column,"analytical_type"]
        suggestion["storage_type"]=str(frame[column].dtype)
        observed=profile.at[column,"observed_kind"]
        if observed in ("integer","floating","mixed-integer-float","boolean","string"):
            suggestion["binary_candidate"]=frame[column].nunique(dropna=True)==2
        else:
            suggestion["binary_candidate"]=False
    possible_missing=[]
    for column in frame:
        if profile.at[column,"observed_kind"] in ("integer","floating","mixed-integer-float","string"):
            for code in (-99, -999, 98, 99):
                count=int(frame[column].isin([code,str(code)]).sum())
                if count:
                    possible_missing.append({"variable":column,"code":code,"count":count,"note":"Possible response code; retained until explicitly configured as missing."})
    report={"format":kind,"records":len(frame),"variables":len(frame.columns),"variable_names":frame.columns.tolist(),
            "storage_types":{c:str(t) for c,t in frame.dtypes.items()},"missing_counts":missing_values(frame).missing_count.to_dict(),
            "missing_standardizations":normalized,"empty_field_counts":field_counts,"type_suggestions":suggestions,"possible_missing_codes":possible_missing,"applied_types":types,"conversion_failures":failures,"duplicate_variable_names":[],
            "tagged_missing_count":len(tags),
            "tagged_missing_by_variable":pd.Series([tag["variable"] for tag in tags],dtype=object).value_counts().to_dict(),
            "warnings":warnings}
    return {"data":frame,"metadata":metadata,"report":report,"missing_tags":pd.DataFrame(tags),"missing_events":pd.DataFrame(events)}


def _formula_like(value):
    return isinstance(value,str) and (value.startswith(("=","+","-","@","\t","\r","\n")) or
                                      value.lstrip().startswith(("=","+","-","@")))


def export_dataset(data,path,*,metadata=None,config=None,overwrite=False):
    """Write an ordinary data file. Metadata is opt-in and lineage is never appended."""
    config={} if config is None else config
    path,kind=_path_format(path)
    allowed={"csv":{"delimiter","encoding","formula_policy","missing_representation"},
             "tsv":{"delimiter","encoding","formula_policy","missing_representation"},
             "excel":{"sheet","formula_policy"},"stata":set(),"spss":set(),"parquet":{"embed_metadata"}}
    if not isinstance(config,dict) or set(config)-allowed[kind]:
        raise DatasetIOError("Unknown export settings for the selected format.")
    if type(overwrite) is not bool:
        raise DatasetIOError("overwrite must be Boolean.")
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    if any(not isinstance(column,str) for column in data):
        raise DatasetIOError("Ordinary exports require explicit string variable names.")
    _headers(data.columns)
    metadata={} if metadata is None else metadata
    frame=data.copy()
    warnings=[]
    if kind in ("csv","tsv","excel"):
        if any(_formula_like(column) for column in frame):
            raise DatasetIOError("Spreadsheet formula-like variable names require explicit renaming.")
        suspicious=sum(int(frame[column].map(_formula_like).sum()) for column in frame)
        policy=config.get("formula_policy","reject")
        allowed_policy=("reject","escape","allow") if kind!="excel" else ("reject","literal")
        if policy not in allowed_policy:
            raise DatasetIOError("Invalid spreadsheet formula policy.")
        if suspicious and policy=="reject":
            raise DatasetIOError("Spreadsheet formula-like strings require an explicit export policy.")
        if suspicious and policy=="escape":
            frame=frame.map(lambda value:"'"+value if _formula_like(value) else value)
            warnings.append(f"{suspicious} exported cells were explicitly escaped; source values are unchanged.")
        elif suspicious:
            warnings.append(f"{suspicious} formula-like strings handled under {policy} policy.")
    portable={column:info for column,info in metadata.get("variables",{}).items() if column in frame}
    if any("internal" in info.get("roles", []) for info in portable.values()):
        raise DatasetIOError("Ordinary exports cannot contain variables explicitly designated as internal; select a release view.")
    labels={column:info["label"] for column,info in portable.items() if "label" in info}
    value_labels={column:{entry["code"]:entry["label"] for entry in info["value_labels"]}
                  for column,info in portable.items() if info.get("value_labels")}
    if kind in ("csv","tsv","excel"):
        warnings.append("Variable/value labels, category types and survey metadata are not embedded; delimited text also loses native types.")
    if kind in ("csv", "tsv"):
        warnings.append("Missing-value representations can collide with observed strings; configure the representation and import missing codes explicitly.")
    if kind=="excel":
        warnings.append("Excel stores numbers with limited precision (approximately 15 significant digits); blank cells and empty strings may become indistinguishable.")
    if kind in ("stata", "spss", "excel"):
        for column in frame:
            if pd.api.types.is_integer_dtype(frame[column]) and any(abs(int(value))>2**53 for value in frame[column].dropna()):
                raise DatasetIOError(f"{column}: integer values exceed the exact binary64 range; explicitly export as strings or use Parquet.")
    if kind=="stata":
        if any(len(column)>32 or not column.isascii() or not column.isidentifier() for column in frame):
            raise DatasetIOError("Stata names must be compatible ASCII identifiers of at most 32 characters.")
        if any(len(label)>80 for label in labels.values()):
            raise DatasetIOError("Stata variable labels exceed the 80-character limit.")
        if any(not pd.api.types.is_numeric_dtype(frame[column]) for column in value_labels):
            raise DatasetIOError("Stata value labels require numerical category codes.")
        warnings.append("Stata export preserves supported variable/value labels; pandas may change numeric storage widths, date formats, or missing representations. Empty and missing strings may coincide. Extended missing tags require separate handling. Stata reserved names are verified by the writer.")
    if kind=="spss":
        warnings.append("SPSS export preserves supported labels and user-missing ranges; other metadata and storage types may change. Numeric values use double precision, and system-missing strings may become empty strings.")
    if kind=="parquet" and not config.get("embed_metadata",False):
        warnings.append("Research metadata is omitted unless embed_metadata is explicitly selected.")
    preserved_fields={"stata":{"label","value_labels"},"spss":{"label","value_labels","user_missing_ranges"},
                      "parquet":{"label","description","units","value_labels","analytical_type","storage_type","valid_range","categories","category_order","reference_category","missing_codes","user_missing_ranges"} if config.get("embed_metadata") else set()}
    unsupported={column:sorted(set(info)-preserved_fields.get(kind,set())-{"field_sources"})
                 for column,info in portable.items()}
    unsupported={column:fields for column,fields in unsupported.items() if fields}
    if unsupported:
        warnings.append("Additional variable metadata is not embedded; keep the separate metadata representation.")
    unsupported_dataset = sorted(set(metadata.get("dataset", {})) - ({"label"} if kind in ("stata", "spss") else set()))
    if unsupported_dataset:
        warnings.append("Additional dataset metadata is omitted; retain the local metadata sidecar.")
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,suffix=path.suffix,delete=False) as stream:
        temporary=Path(stream.name)
    try:
        if kind in ("csv","tsv"):
            frame.to_csv(temporary,index=False,sep=config.get("delimiter","\t" if kind=="tsv" else ","),
                         encoding=config.get("encoding","utf-8"),na_rep=config.get("missing_representation",""))
        elif kind=="excel":
            import openpyxl
            workbook=openpyxl.Workbook()
            sheet=workbook.active
            sheet.title=config.get("sheet","Data")
            for row in [tuple(frame.columns),*frame.itertuples(index=False,name=None)]:
                sheet.append([None if pd.isna(value) else _scalar(value) for value in row])
                for cell in sheet[sheet.max_row]:
                    if isinstance(cell.value,str):
                        cell.data_type="s"
            workbook.save(temporary)
        elif kind=="stata":
            import warnings as python_warnings
            with python_warnings.catch_warnings(record=True) as captured:
                python_warnings.simplefilter("always")
                frame.to_stata(temporary,write_index=False,version=118,time_stamp=datetime(2000,1,1),
                               variable_labels=labels,value_labels=value_labels,
                               data_label=metadata.get("dataset",{}).get("label",""))
            if any("invalid" in type(item.message).__name__.lower() for item in captured):
                raise DatasetIOError("Stata writer rejected variable names or values.")
            warnings.extend(str(item.message) for item in captured)
        elif kind=="spss":
            import pyreadstat
            pyreadstat.write_sav(frame, str(temporary),column_labels=labels,
                                 file_label=metadata.get("dataset",{}).get("label", ""),
                                 variable_value_labels=value_labels,
                                 missing_ranges={c:i["user_missing_ranges"] for c,i in portable.items() if i.get("user_missing_ranges")})
        else:
            import pyarrow as pa
            import pyarrow.parquet as pq
            table=pa.Table.from_pandas(frame,preserve_index=False)
            if config.get("embed_metadata",False):
                if type(config["embed_metadata"]) is not bool:
                    raise DatasetIOError("embed_metadata must be Boolean.")
                # Embed descriptive metadata only, never version or audit information.
                safe={"variables":{c:{k:v for k,v in info.items() if k in ("label","description","units","value_labels","analytical_type","storage_type","valid_range","categories","category_order","reference_category","missing_codes","user_missing_ranges")}
                                   for c,info in portable.items()},"dataset":{}}
                raw=dict(table.schema.metadata or {})
                raw[b"surveyguard_metadata"]=json.dumps(safe,allow_nan=False).encode()
                table=table.replace_schema_metadata(raw)
                warnings.append("Only descriptive and value metadata is embedded; internal provenance remains separate.")
            pq.write_table(table,temporary)
        if overwrite:
            temporary.replace(path)
        else:
            os.link(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"format":kind,"records":len(frame),"variables":len(frame.columns),"unsupported_metadata":unsupported,"unsupported_dataset_metadata":unsupported_dataset,"warnings":warnings}
