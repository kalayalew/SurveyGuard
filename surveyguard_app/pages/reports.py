import base64
import pandas as pd
import streamlit as st

from surveyguard.publication_readiness import assess_publication_readiness
from surveyguard_app.common import header, config_editor, show_table, compute, config_download
from surveyguard_app.report_actions import available_evidence, build_report, report_bytes, readiness_evidence, build_package, package_parts
from surveyguard_app.demo import example

ws = header("Reports and publication readiness", "Assemble reviewed evidence, check release criteria and package explicitly selected reproducible tasks.")
version = st.selectbox("Dataset version for report or review", list(ws.versions), index=list(ws.versions).index(ws.active), format_func=lambda key: f"{key} · {ws.versions[key]['label']}", key=f"reports_version_{ws.active}")
dataset = ws.datasets[version]
manifest = ws.versions[version]
tabs = st.tabs(["Reports", "Publication readiness", "Research package"])
with tabs[0]:
    st.subheader("Report content")
    title = st.text_input("Report title", "SurveyGuard research report", key=f"report_title_{version}")
    description = st.text_input("Report description", key=f"report_description_{version}")
    mode = st.radio("Report mode", ["public", "internal"], key=f"report_mode_{version}", format_func=lambda value: "Disclosure-conscious public" if value == "public" else "Internal")
    choices = available_evidence(ws, version)
    selections = st.multiselect("Include selected analytical sections", choices, key=f"report_sections_{version}")
    public_variables = st.multiselect("Reviewed variable names for public summaries", list(dataset.data), key=f"report_variables_{version}")
    commentary = st.text_area("Researcher commentary", key=f"report_commentary_{version}")
    reviewed = st.checkbox("I reviewed selected aggregate tables, labels, metadata, commentary and figures for disclosure", key=f"report_review_{version}") if mode == "public" else True
    config = {"version": version, "title": title, "description": description, "mode": mode, "selections": selections,
              "public_variables": public_variables, "commentary": commentary, "reviewed": reviewed} if reviewed and title.strip() else None
    report = compute(ws, "report", config, lambda: build_report(ws, config), label="Preview report", version=version)
    if report:
        document = report.document()
        st.text(document["title"])
        for section in document["sections"]:
            with st.expander(section["title"], expanded=True):
                for field in ("notes", "warnings", "commentary"):
                    for note in section[field]:
                        st.text(note)
                for table in section["tables"]:
                    st.text(table["title"])
                    show_table(pd.DataFrame(table["rows"], columns=table["columns"]))
                for figure in section["figures"]:
                    st.image(base64.b64decode(figure["png_base64"]), caption=figure["caption"])
        format = st.selectbox("Report export format", ["html", "markdown", "excel", "csv", "json"], key=f"report_format_{version}")
        export = compute(ws, "report_export", {"report": config, "format": format}, lambda: report_bytes(ws, report, format), label="Prepare report export", version=version)
        if export:
            st.download_button("Download prepared report", export["bytes"], export["filename"], key=f"report_download_{version}")
    st.caption("HTML is self-contained. CSV exports are a ZIP of escaped tables and an index. Public reports omit internal record summaries and unreviewed individual-level figures by default.")

with tabs[1]:
    st.subheader("Publication readiness criteria")
    source = st.radio("Review configuration", ["Manual criteria", "Synthetic readiness example"], key=f"readiness_source_{version}")
    default = example("readiness_config") if source == "Synthetic readiness example" else {"scope": "Researcher-selected evidence", "criteria": []}
    criteria = config_editor("Review criteria JSON", default, f"readiness_criteria_{version}_{source}", height=250)
    base = readiness_evidence(ws, version)
    evidence = config_editor("Evidence mapping JSON (missing evidence stays unresolved)", base, f"readiness_evidence_{version}_{str(base)}", height=170)
    if isinstance(criteria, dict):
        human = [item.get("evidence") for item in criteria.get("criteria", []) if item.get("kind") == "human" and item.get("evidence")]
        if human:
            with st.expander("Record a documented human decision"):
                reference = st.selectbox("Evidence reference", human, key=f"human_ref_{version}")
                decision = st.radio("Decision", ["met", "unmet"], key=f"human_decision_{version}")
                reviewer = st.text_input("Reviewer reference", key=f"human_reviewer_{version}")
                explanation = st.text_area("Decision explanation", key=f"human_explanation_{version}")
                if st.button("Record human decision", disabled=not (reviewer.strip() and explanation.strip()), key=f"human_record_{version}"):
                    if not hasattr(ws, "human_decisions"):
                        ws.human_decisions = {}
                    ws.human_decisions.setdefault(version, {})[reference] = {"decision": decision, "reviewer_reference": reviewer, "explanation": explanation}
                    st.success("Human decision recorded locally.")
    if isinstance(evidence, dict):
        evidence = {**evidence, **getattr(ws, "human_decisions", {}).get(version, {})}
    config = {"version": version, "criteria": criteria, "evidence": evidence, "candidate_status": manifest.get("candidate_status")} if isinstance(criteria, dict) and isinstance(evidence, dict) else None
    def evaluate():
        return assess_publication_readiness(criteria, evidence, candidate_status=manifest.get("candidate_status"))
    readiness = compute(ws, "readiness", config, evaluate, label="Evaluate publication readiness", version=version)
    if readiness:
        st.json(readiness["summary"])
        show_table(readiness["criteria"], key=f"readiness_table_{version}", download=True)
    config_download("Download review criteria", criteria, "readiness_criteria.json", key=f"readiness_download_{version}")
    st.warning("This review does not authorize release. Mandatory blockers and contextual or institutional human decisions remain explicit.")

with tabs[2]:
    st.subheader("Reviewed research package")
    entries = ws.results.get(version, {})
    options = ["profile"] + [name for name in ("descriptive", "statistical", "survey") if name in entries]
    if entries.get("quality", {}).get("configuration", {}).get("rules") is not None:
        options.append("validation")
    tasks = st.multiselect("Executable analysis tasks", options, default=["profile"], key=f"package_tasks_{version}")
    components = st.multiselect("Additional reviewed components", ["Reviewed metadata", "Version manifest", "Methodology", "Aggregate result tables", "Transformation configuration", "Reviewed public report"], key=f"package_components_{version}")
    include_data = st.checkbox("Include explicitly authorized synthetic or public-use data", key=f"package_data_{version}")
    columns, license = [], None
    if include_data:
        columns = st.multiselect("Authorized dataset columns", list(dataset.data), key=f"package_columns_{version}")
        license = st.selectbox("Dataset authorization", ["synthetic"] if manifest["synthetic"] else ["public_use"], key=f"package_license_{version}")
    metadata = {}
    if "Reviewed metadata" in components:
        # Metadata review is explicit, with an editable redacted definition.
        meta_columns = st.multiselect("Metadata variables to include", list(dataset.data), key=f"package_meta_cols_{version}")
        metadata = config_editor("Reviewed metadata JSON", {"variables": {column: {field: value for field, value in dataset.metadata["variables"].get(column, {}).items() if field in ("units", "analytical_type", "storage_type")} for column in meta_columns}}, f"package_meta_{version}_{str(meta_columns)}")
    replay = st.checkbox("Execute packaged tasks locally to verify available inputs", key=f"package_replay_{version}", disabled=not include_data)
    reviewed = st.checkbox("I confirm the inclusion checklist and reviewed all selected metadata/configuration contents", key=f"package_review_{version}")
    current_report = ws.result("report", version=version)
    report = current_report["result"] if current_report and current_report["configuration"]["version"] == version else None
    if "Reviewed public report" in components and (report is None or report.mode != "public"):
        st.warning("Generate a reviewed public report for this version first.")
    config = {"version": version, "tasks": tasks, "components": components, "include_data": include_data, "columns": columns, "data_license": license, "metadata": metadata, "replay": replay} if reviewed and tasks and (not include_data or columns) and isinstance(metadata, dict) and ("Reviewed public report" not in components or report is not None and report.mode == "public") else None
    if config:
        try:
            selected, workflow = package_parts(ws, config, report)
            st.write([{"path": item["path"], "kind": item["kind"]} for item in selected])
            if st.checkbox("Inspect selected JSON configurations and metadata", key=f"package_inspect_{version}"):
                for item in selected:
                    if isinstance(item["content"], (dict, list)):
                        st.markdown(f"**{item['path']}**")
                        st.json(item["content"])
        except Exception as exc:
            st.error(str(exc))
            config = None
    package = compute(ws, "research_package", config, lambda: build_package(ws, config, report), label="Build reviewed research package", version=version)
    if package:
        st.json(package["manifest"])
        if package["replay"] is not None:
            st.success(f"Executed {len(package['replay'])} selected tasks against included data.")
            for name, table in package["replay"].items():
                st.markdown(f"**Reproduced {name}**")
                show_table(table)
        st.download_button("Download research package ZIP", package["archive"], "research_package.zip", "application/zip", key=f"package_download_{version}")
    st.caption("Source data, raw audit information, recovery snapshots and internal references are excluded by default. Required external inputs and matching dependencies are recorded in the manifest; reference configurations may require separate workflows.")
