"""Shared interface controls and local rendering helpers."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd
import streamlit as st

from surveyguard.reporting import json_value, _markdown
from surveyguard.data_io import export_dataset
from .state import Workspace, signature
from .mode import require_local


def workspace():
    require_local()
    if "workspace" not in st.session_state:
        st.session_state.workspace = Workspace()
    return st.session_state.workspace


def header(title, purpose, *, require=True):
    st.title(title)
    st.caption(purpose)
    ws = workspace()
    if ws.dataset is None:
        if require:
            st.info("Load a synthetic demonstration or import a dataset on Data management to begin.")
            st.stop()
    else:
        version = ws.versions[ws.active]
        st.caption(_markdown(f"Active dataset · {ws.active} · {version['label']} · {version['rows']:,} records · {version['columns']} variables"))
        if version.get("candidate_status"):
            st.warning(f"Candidate status: {version['candidate_status']}. Contextual review required.")
    return ws


def config_editor(label, default, key, *, height=180):
    text = st.text_area(label, value=json.dumps(default, ensure_ascii=False, indent=2), key=key, height=height)
    try:
        value = json.loads(text)
        json.dumps(value, allow_nan=False)
        return value
    except (ValueError, TypeError) as exc:
        st.error(_markdown(f"Invalid JSON: {exc}"))
        return None


def config_download(label, config, filename, *, key):
    if config is not None:
        st.download_button(label, json.dumps(json_value(config), ensure_ascii=False, indent=2), filename, "application/json", key=key)


def _mixed_display(value):
    try:
        scalar = json_value(value)
    except TypeError:
        return str(value)
    return None if scalar is None else json.dumps(scalar, ensure_ascii=False)


def show_table(table, *, key=None, download=False, label="Download table", labels=None):
    if not isinstance(table, pd.DataFrame):
        st.json(json_value(table))
        return
    # Nested objects are displayed as JSON strings; the analytical result remains unchanged.
    display = table.copy()
    for column in display:
        if display[column].dtype == object:
            column_values = display[column]
            kind = pd.api.types.infer_dtype(column_values, skipna=True)
            if kind in ("mixed", "mixed-integer", "mixed-integer-float"):
                display[column] = column_values.map(_mixed_display)
            else:
                display[column] = column_values.map(lambda value: json.dumps(json_value(value), ensure_ascii=False) if isinstance(value, (tuple, list, dict)) else value)
    st.dataframe(display.rename(columns=labels or {}), hide_index=True, width="stretch", key=key)
    if download:
        with TemporaryDirectory(dir=workspace().path) as directory:
            path = Path(directory) / "table.csv"
            try:
                export_dataset(display.reset_index(drop=True), path, config={"formula_policy": "escape"})
                st.download_button(label, path.read_bytes(), "table.csv", "text/csv", key=f"{key}_download")
            except Exception as exc:
                st.caption(f"Table export unavailable: {exc}")


def compute(ws, name, config, function, *, label="Run analysis", key=None, version=None):
    clicked = st.button(label, type="primary", disabled=config is None, key=key or f"run_{name}")
    if clicked:
        try:
            with st.spinner("Processing locally…"):
                result = function()
                ws.record_result(name, config, result, version=version)
        except Exception as exc:
            ws.results.get(version or ws.active, {}).pop(name, None)
            st.error(_markdown(f"Analysis unavailable: {exc}"))
    entry = ws.result(name, config, version=version) if config is not None else None
    if entry is None and ws.result(name, version=version) is not None:
        st.info("A previous result belongs to different settings. Run the current configuration to update it.")
    return entry["result"] if entry else None


def preview_action(ws, operation, config, function, *, parents=None, label="Preview changes"):
    if st.button(label, type="primary", disabled=config is None, key=f"preview_{operation}"):
        try:
            with st.spinner("Preparing a local preview…"):
                ws.preview(operation, config, function(), parents=parents)
        except Exception as exc:
            ws.previews.pop(operation, None)
            st.error(_markdown(f"Preview unavailable: {exc}"))
    had_preview = operation in ws.previews
    if config is None:
        ws.previews.pop(operation, None)
    entry = ws.current_preview(operation, config, parents=parents) if config is not None else None
    if entry is None and had_preview:
        st.warning("Preview is stale. Preview the current settings before execution.")
    return entry


def commit_action(ws, operation, config, entry, *, kind, label, parents=None, reconstruction=None):
    if entry is None:
        return
    confirmed = st.checkbox("I authorize this exact preview to create a new immutable dataset version", key=f"confirm_{entry['nonce']}")
    if st.button("Create derived version", key=f"commit_{operation}", disabled=not confirmed, type="primary"):
        try:
            with st.spinner("Verifying and saving the derived version…"):
                ws.commit(operation, config, entry["nonce"], kind=kind, label=label, parents=parents, reconstruction=reconstruction)
            st.rerun()
        except Exception as exc:
            st.error(_markdown(f"Version creation failed: {exc}"))


def archive_directory(directory):
    from io import BytesIO
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(Path(directory).rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(directory))
    return buffer.getvalue()
