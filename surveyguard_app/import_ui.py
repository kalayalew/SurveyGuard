"""Native import controls and optional integrity preview."""

import hashlib
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from surveyguard.reporting import _markdown
from .common import config_editor, show_table
from .imports import FORMATS, default_import_settings, prepare_import, commit_import, verify_import_source
from .state import signature


_FORMAT_LABELS = {"csv":"CSV", "tsv":"TSV", "xlsx":"Excel", "dta":"Stata", "sav":"SPSS", "parquet":"Parquet"}


def _settings(upload):
    suffix = Path(upload.name).suffix.lower().lstrip(".")
    settings = default_import_settings(upload.name)
    key = f"import_{suffix}"
    st.markdown("#### Common import settings")
    if suffix in ("csv", "tsv", "xlsx"):
        header = st.checkbox("File has a header row", value=True, key=f"{key}_header")
        if header:
            row = st.number_input("Header row number", min_value=1, value=1, step=1, key=f"{key}_header_row")
            settings["header"] = row-1
        else:
            settings["header"] = None
    if suffix in ("csv", "tsv"):
        cols = st.columns(2)
        with cols[0]:
            delimiter = st.selectbox("Field delimiter", ["Comma", "Tab", "Semicolon", "Pipe"], index=1 if suffix=="tsv" else 0, key=f"{key}_delimiter")
            settings["delimiter"] = {"Comma":",", "Tab":"\t", "Semicolon":";", "Pipe":"|"}[delimiter]
            settings["encoding"] = st.selectbox("File encoding", ["utf-8-sig", "utf-8", "cp1252", "latin-1", "utf-16"], key=f"{key}_encoding")
        with cols[1]:
            settings["decimal"] = st.selectbox("Decimal separator", [".", ","], key=f"{key}_decimal")
            thousands = st.selectbox("Thousands separator", ["None", ",", ".", "Space", "Apostrophe"], key=f"{key}_thousands")
            settings["thousands"] = {"None":None, "Space":" ", "Apostrophe":"'"}.get(thousands, thousands)
        settings["auto_types"] = st.checkbox("Apply conservative automatic storage types", value=True, key=f"{key}_auto")
        settings["preserve_identifiers"] = st.checkbox("Protect identifier-like codes and their spelling", value=True, key=f"{key}_identifiers")
        settings["empty_fields"] = "missing" if st.checkbox("Treat empty fields as missing", value=True, key=f"{key}_empty") else "preserve"
        settings["whitespace_fields"] = "missing" if st.checkbox("Treat whitespace-only fields as missing", key=f"{key}_whitespace") else "preserve"
        if settings["decimal"] == settings["thousands"]:
            st.error("Decimal and thousands separators must differ.")
            return None
    elif suffix == "xlsx":
        from openpyxl import load_workbook
        try:
            book = load_workbook(BytesIO(upload.getvalue()), read_only=True, data_only=False)
            try:
                sheets = list(book.sheetnames)
            finally:
                book.close()
            settings["sheet"] = st.selectbox("Excel worksheet", sheets, key=f"{key}_sheet_{upload.file_id}")
        except Exception:
            st.warning("Worksheet names could not be read. Check that this is a valid .xlsx workbook.")
    elif suffix == "dta":
        st.caption("Stata ordinary and extended missing values are normalized for analysis; the original tags are retained in the private audit.")
        settings["convert_dates"] = st.checkbox("Interpret supported Stata dates and timestamps", value=True, key=f"{key}_dates")
        settings["native_string_missing"] = st.checkbox("Treat Stata empty strings as missing", value=True, key=f"{key}_strings")
    elif suffix == "sav":
        settings["spss_missing"] = "as_na" if st.checkbox("Normalize declared SPSS user-defined missing codes and ranges", value=True, key=f"{key}_missing") else "preserve"
        settings["convert_dates"] = st.checkbox("Interpret supported SPSS dates and times", value=True, key=f"{key}_dates")
    else:
        st.caption("Parquet retains its native storage and supported metadata. Empty strings remain observed values.")
    codes = st.text_area("Additional missing codes (one exact code per line, applied to all variables)", key=f"{key}_codes", height=80,
                         help="Leave empty unless the survey documentation identifies these values as missing. Literal values such as None, No and Unknown remain observed by default.")
    if codes:
        settings["global_missing_codes"] = [code for code in codes.splitlines() if code != ""]
    with st.expander("Advanced import settings"):
        st.caption("Use graphical settings for ordinary imports. Optional JSON overrides allow explicit per-variable storage, missing codes and custom date formats.")
        if st.checkbox("Enable advanced JSON overrides", key=f"{key}_advanced_enabled"):
            overrides = config_editor("Advanced import overrides (JSON)", {}, f"{key}_advanced")
            if not isinstance(overrides, dict):
                return None
            settings.update(overrides)
    return settings


def _summary(label, data, report, *, ready=False):
    st.success(_markdown(f"{'Ready to import' if ready else 'Imported dataset'} — {label}"))
    metrics = st.columns(4)
    metrics[0].metric("Observations", f"{report['records']:,}")
    metrics[1].metric("Variables", report["variables"])
    metrics[2].metric("Missing cells", f"{sum(report['missing_counts'].values()):,}")
    metrics[3].metric("Variables with missing values", sum(count>0 for count in report["missing_counts"].values()))
    types = [item.get("suggested_analytical_type") for item in report["type_suggestions"]]
    numeric = sum(item in ("numeric_discrete", "numeric_continuous") for item in types)
    categorical = sum(item in ("categorical", "ordinal", "boolean") for item in types)
    text = sum(item in ("text", "mixed_or_other") for item in types)
    unresolved = sum(item=="unknown" for item in types)
    numeric_storage = sum(pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype) for dtype in data.dtypes)
    st.caption(f"Numerical measurements suggested: {numeric} · Categorical/binary suggested: {categorical} · Text/mixed suggested: {text} · Temporal suggested: {types.count('temporal')} · Numerical storage: {numeric_storage}")
    st.caption(f"Suggested analytical classifications: {len(types)-unresolved} · Unresolved: {unresolved}")
    st.caption("Analytical types are advisory until reviewed. Review or confirm them in Inspect and metadata.")
    warnings = report.get("warnings", [])
    if warnings:
        st.warning(_markdown(f"{len(warnings)} import notes or warnings. {warnings[0]}"))
    if report["conversion_failures"]:
        st.warning("Some explicit type conversions failed. Original failed values were retained. Review the proposed types in metadata.")
    if report.get("possible_missing_codes"):
        st.caption("Possible conventional missing codes were detected; their values remain unchanged unless explicitly configured.")
    with st.expander("Import details and type suggestions"):
        show_table(pd.DataFrame(report["type_suggestions"]))
        if report.get("possible_missing_codes"):
            show_table(pd.DataFrame(report["possible_missing_codes"]))
        st.json(report)


def _error(exc):
    if isinstance(exc, UnicodeError):
        action="Choose a different file encoding, such as UTF-8 or Windows-1252."
    elif "header" in str(exc).lower() or "ragged" in str(exc).lower() or "variable names" in str(exc).lower():
        action="Review the selected delimiter/header row and repair duplicate, empty or inconsistent fields in a copy of the source."
    elif "snapshot" in str(exc).lower() or "parquet" in str(exc).lower() or "hashable" in str(exc).lower():
        action="The file cannot currently be represented as an exact analysis version. Review unsupported types or specify a compatible type explicitly in advanced settings."
    else:
        action="Check the file format, worksheet, import settings and value types. Correct the settings or use a supported local file."
    st.error(f"Import could not be completed. {action} Your existing versions are unchanged.")
    with st.expander("Technical error details"):
        st.text(str(exc))


def render_import(ws):
    st.subheader("Import a local dataset")
    st.caption("Select a file, review optional settings, and import directly. Preview is available if you want to check the data first.")
    upload = st.file_uploader("Choose dataset", type=list(FORMATS), key="dataset_upload")
    limit = st.number_input("Upload limit (MB)", min_value=1, max_value=50, value=50, key="upload_limit")
    if upload is not None:
        suffix = Path(upload.name).suffix.lower().lstrip(".")
        st.caption(f"Detected format: {_FORMAT_LABELS.get(suffix, 'Unsupported')}")
        label = st.text_input("Dataset name", value=Path(upload.name).stem, key=f"import_name_{upload.file_id}")
        actions = st.container()
        settings = _settings(upload)
        contents = upload.getvalue()
        digest=hashlib.sha256(contents).hexdigest()
        base_token=signature({"filename":upload.name,"sha256":digest,"settings":settings,"limit":limit}) if settings is not None else None
        stored=getattr(ws,"import_storage_choices",None)
        if stored is None or stored[0]!=base_token:
            ws.import_storage_choices=(base_token,{},{})
        choices, date_formats=ws.import_storage_choices[1:]
        if choices:
            st.caption(_markdown("Explicit storage overrides: "+", ".join(f"{name}: {kind}" for name,kind in choices.items())))
            if st.button("Clear storage overrides",key="clear_import_storage"):
                ws.import_storage_choices=(base_token,{},{})
                ws.import_preview=None
                st.rerun()
        if settings is not None and choices:
            settings={**settings,"types":{**settings.get("types",{}),**choices},"date_formats":{**settings.get("date_formats",{}),**date_formats}}
        token = signature({"filename":upload.name,"sha256":digest,"settings":settings,"limit":limit}) if settings is not None else None
        previous = getattr(ws,"import_preview",None)
        if previous and previous[0] != token:
            ws.import_preview = None
            previous = None
        with actions:
            primary, secondary = st.columns(2)
            direct = primary.button("Import dataset", type="primary", disabled=token is None or not label.strip(), key="import_dataset", width="stretch")
            preview = secondary.button("Preview dataset", disabled=token is None, key="preview_import", width="stretch")
        if direct or preview:
            try:
                with st.spinner("Checking data and local version compatibility…"):
                    prepared = previous[1] if previous else prepare_import(ws, upload.name, contents, settings, limit_mb=limit)
                    if direct:
                        commit_import(ws, prepared, contents, label)
                        ws.import_preview = None
                        st.rerun()
                    else:
                        ws.import_preview = (token, prepared)
            except Exception as exc:
                ws.import_preview = None
                _error(exc)
        previous = getattr(ws,"import_preview",None)
        if previous and previous[0] == token:
            prepared = previous[1]
            _summary(label, prepared["data"], prepared["report"], ready=True)
            with st.expander("Adjust a variable's storage type (optional)"):
                variable=st.selectbox("Variable to adjust",list(prepared["data"]),key="import_storage_variable")
                named={"Use automatic or native type":None,"Keep as text":"string","Integer":"integer","Decimal":"float","Boolean":"boolean","Date or timestamp":"datetime"}
                default=next((name for name,kind in named.items() if kind==choices.get(variable)),"Use automatic or native type")
                selection=st.selectbox("Storage override",list(named),index=list(named).index(default),key=f"import_storage_type_{variable}")
                kind=named[selection]
                fmt=st.text_input("Date format (ISO8601 or explicit format such as %d/%m/%Y)",value=date_formats.get(variable,"ISO8601"),key=f"import_storage_date_{variable}") if kind=="datetime" else None
                approved=st.checkbox("I authorize this explicit storage conversion; original upload remains unchanged",key=f"import_storage_confirm_{variable}_{selection}")
                if st.button("Apply storage override",disabled=not approved,key="import_storage_apply"):
                    new_choices=dict(choices);new_dates=dict(date_formats)
                    if kind is None:new_choices.pop(variable,None)
                    else:new_choices[variable]=kind
                    if kind=="datetime":new_dates[variable]=fmt
                    else:new_dates.pop(variable,None)
                    ws.import_storage_choices=(base_token,new_choices,new_dates)
                    ws.import_preview=None
                    # Re-evaluate the updated setting on the next explicit preview or direct import.
                    st.rerun()
                st.caption("After applying an override, choose Preview dataset again or Import dataset; integrity checks run using the current settings.")
            if st.checkbox("Show up to 20 imported raw records", key="import_raw"):
                show_table(prepared["data"].head(20))
    if ws.active and ws.audits.get(ws.active, {}).get("operation") == "import":
        audit = ws.audits[ws.active]["result"]
        _summary(ws.versions[ws.active]["label"], ws.dataset.data, audit["report"])
        with st.expander("Private import provenance"):
            st.caption("Original upload, conversion settings and missing-value tags stay inside this session. Ordinary exports omit them.")
            st.json({"source_sha256":audit["source_sha256"],"configuration":audit["configuration"],"special_missing_tags":len(audit["missing_tags"]),"normalized_cells":len(audit["missing_events"])})
            if st.button("Verify retained source and replay import",key=f"verify_source_{ws.active}"):
                try:
                    with st.spinner("Verifying source checksum and replay…"):
                        verify_import_source(ws,ws.active,replay=True)
                    st.success("Retained source, audit, and recreated data match the immutable imported version.")
                except Exception as exc:
                    _error(exc)
