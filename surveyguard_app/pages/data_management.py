import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import streamlit as st

from surveyguard.data_io import export_dataset, available_formats
from surveyguard.data_dictionary import generate_dictionary, export_dictionary
from surveyguard.data_management import inspect_dataset, view_dataset, ManagedDataset
from surveyguard.dataset_combination import preview_merge, merge_datasets, append_datasets, DatasetCombinationError
from surveyguard.metadata import edit_metadata, ROLES, TYPES
from surveyguard_app.common import header, config_editor, config_download, show_table, compute, preview_action, commit_action
from surveyguard_app.imports import parse_dictionary, FORMATS
from surveyguard_app.import_ui import render_import
from surveyguard_app.metadata_ui import bulk_editor, individual_editor
from surveyguard_app.state import signature

ws = header("Data management", "Import local files, inspect and configure metadata, create reviewed views, and manage versions.", require=False)
tabs = st.tabs(["Import", "Inspect and metadata", "Views and combination", "Versions and export"])
with tabs[0]:
    render_import(ws)

if ws.dataset is None:
    st.info("Load a dataset to inspect metadata or create versions.")
    st.stop()
dataset = ws.dataset
version = ws.active
columns = list(dataset.data)
with tabs[1]:
    st.subheader("Dataset inspection")
    entry = ws.result("inspection", {})
    if entry is None:
        entry = ws.record_result("inspection", {}, inspect_dataset(dataset))
    inspection = entry["result"]
    st.caption(f"{inspection['dimensions']['rows']:,} observations · {inspection['dimensions']['columns']} variables · {int(inspection['profile'].missing_count.sum()):,} missing cells")
    with st.expander("Observed storage and profile details"):
        show_table(inspection["profile"].reset_index(names="variable"),labels={"variable":"Variable","storage_dtype":"Storage type","observed_kind":"Observed value type","analytical_type":"Suggested analytical type","missing_count":"Missing values","missing_percent":"Missing (%)","distinct_count":"Distinct nonmissing values"})
    if not inspection["metadata_issues"].empty:
        st.warning(f"{len(inspection['metadata_issues'])} metadata findings require review.")
        with st.expander("Metadata validation details"):
            show_table(inspection["metadata_issues"])
    if st.checkbox("Show local raw preview", key=f"raw_preview_{version}"):
        count = st.slider("Preview rows", 1, 100, 20, key=f"raw_limit_{version}")
        show_table(dataset.data.head(count))
    if columns:
        bulk_editor(ws, inspection["profile"])
        individual_editor(ws)
    with st.expander("Import metadata or data dictionary"):
        metadata_file = st.file_uploader("Metadata JSON or dictionary CSV/JSON", type=["json", "csv"], key=f"metadata_file_{version}")
        conflict = st.selectbox("Metadata conflict policy", ["error", "left", "right"], key=f"metadata_conflict_{version}")
        meta_config = {"digest": hashlib.sha256(metadata_file.getvalue()).hexdigest(), "name": metadata_file.name, "conflict": conflict} if metadata_file else None
        def imported_meta():
            changes = parse_dictionary(ws, metadata_file.name, metadata_file.getvalue())
            edited = edit_metadata(dataset.data, dataset.metadata, changes, conflict=conflict)
            return {"dataset": ManagedDataset(dataset.data, edited["metadata"], dataset.lineage), "issues": edited["issues"], "conflicts": edited["conflicts"], "status": {"candidate_status": ws.versions[version].get("candidate_status")}}
        candidate = preview_action(ws, "metadata_import", meta_config, imported_meta, label="Preview imported metadata")
        if candidate:
            show_table(candidate["result"]["issues"])
            st.json(candidate["result"]["conflicts"])
            commit_action(ws, "metadata_import", meta_config, candidate, kind="derived", label="Imported reviewed metadata")
    st.subheader("Data dictionary")
    public = st.radio("Dictionary mode", ["Disclosure-conscious", "Internal"], key=f"dict_mode_{version}") == "Disclosure-conscious"
    dictionary = compute(ws, "dictionary", {"public": public}, lambda: generate_dictionary(dataset.data, dataset.metadata, public=public), label="Generate data dictionary")
    if dictionary is not None:
        show_table(pd.DataFrame.from_dict(dictionary["observed"], orient="index").reset_index(names="variable"))
        for extension in ("json", "csv"):
            with TemporaryDirectory(dir=ws.path) as directory:
                path = Path(directory) / f"dictionary.{extension}"
                export_dictionary(dictionary, path)
                st.download_button(f"Download dictionary ({extension.upper()})", path.read_bytes(), path.name, key=f"dictionary_{extension}_{version}")
    config_download("Download internal metadata JSON", dataset.metadata, "metadata.json", key=f"download_metadata_{version}")

with tabs[2]:
    st.subheader("Temporary view or persistent derived version")
    selection = st.multiselect("Select and order columns", columns, default=columns, key=f"view_columns_{version}")
    sorting = st.multiselect("Sort by", columns, key=f"view_sort_{version}")
    ascending = st.checkbox("Ascending order", True, key=f"view_ascending_{version}")
    condition = config_editor("Filter condition (JSON; {} selects every row)", {}, f"view_filter_{version}")
    settings = {"columns": selection, "ascending": ascending, **({"sort_by": sorting} if sorting else {}), **({"when": condition} if condition else {})} if isinstance(condition, dict) else None
    candidate = preview_action(ws, "view", settings, lambda: {"dataset": view_dataset(dataset, **settings)}, label="Preview temporary view")
    if candidate:
        view = candidate["result"]["dataset"]
        st.write({"records": len(view.data), "variables": len(view.data.columns)})
        if st.checkbox("Show raw view rows", key=f"view_raw_{version}"):
            show_table(view.data.head(20))
        commit_action(ws, "view", settings, candidate, kind="derived", label="Persisted analytical view", reconstruction={"operation": "view", "config": settings})
    st.subheader("Combine datasets")
    st.warning("Linking datasets can increase disclosure risk. Existing single-dataset assessments do not establish linkage safety.")
    others = [item for item in ws.versions if item != version]
    if others:
        second = st.selectbox("Second dataset version", others, key=f"combine_second_{version}")
        method = st.radio("Combination", ["Merge", "Append"], key=f"combine_kind_{version}")
        default = {"keys": [], "relationship": "many_to_one", "how": "left", "overlap": "error", "metadata_conflict": "error", "max_rows": 100000} if method == "Merge" else {"allow_schema_difference": False, "metadata_conflict": "error"}
        settings = config_editor("Combination configuration (JSON)", default, f"combine_config_{version}_{method}")
        parents = [version, second]
        def combination():
            other = ws.datasets[second]
            if method == "Merge":
                plan = preview_merge(dataset, other, **settings)
                if plan["errors"]:
                    return {"dataset": None, "report": plan}
                return merge_datasets(dataset, other, **settings)
            try:
                return append_datasets(dataset, other, **settings)
            except DatasetCombinationError as exc:
                return {"dataset": None, "report": exc.report}
        candidate = preview_action(ws, "combine", {"method": method, "settings": settings} if settings is not None else None, combination, parents=parents, label="Preview combination and cardinality")
        if candidate:
            st.json(candidate["result"]["report"])
            if candidate["result"]["dataset"] is not None:
                commit_action(ws, "combine", {"method": method, "settings": settings}, candidate, parents=parents, kind="merged" if method == "Merge" else "appended", label=f"{method} dataset versions", reconstruction={"operation": method.lower(), "config": settings})
    else:
        st.info("Import or load a second dataset version to combine datasets.")

with tabs[3]:
    st.subheader("Immutable versions")
    show_table(pd.DataFrame([{"version": key, "kind": item["kind"], "parents": ", ".join(item["parents"]), "description": item["label"], "records": item["rows"], "columns": item["columns"], "candidate_status": item["candidate_status"]} for key, item in ws.versions.items()]))
    with st.expander("Active version manifest (internal)"):
        st.json(ws.store.manifest(version))
    st.subheader("Export selected dataset columns")
    format = st.selectbox("Format", [name for name in FORMATS if available_formats()[{"xlsx":"excel", "dta":"stata", "sav":"spss"}.get(name,name)]], key=f"export_format_{version}")
    selected = st.multiselect("Columns to export", columns, default=columns, key=f"export_columns_{version}")
    embed = st.checkbox("Include supported variable metadata", key=f"export_labels_{version}")
    export_settings = config_editor("Format export settings (JSON)", {}, f"export_settings_{version}_{format}")
    reviewed = st.checkbox("I reviewed the selected ordinary dataset export", key=f"export_review_{version}")
    config = {"format": format, "columns": selected, "metadata": embed, "settings": export_settings} if reviewed and export_settings is not None else None
    def prepare_export():
        with TemporaryDirectory(dir=ws.path) as directory:
            path = Path(directory) / f"dataset.{format}"
            report = export_dataset(dataset.data[selected], path, metadata=dataset.metadata if embed else {"variables": {c: {"roles": dataset.metadata["variables"].get(c, {}).get("roles", [])} for c in selected}}, config=export_settings)
            return {"bytes": path.read_bytes(), "report": report}
    result = compute(ws, "dataset_export", config, prepare_export, label="Prepare dataset export")
    if result:
        st.json(result["report"])
        st.download_button("Download dataset", result["bytes"], f"dataset.{format}", key=f"dataset_download_{version}")
