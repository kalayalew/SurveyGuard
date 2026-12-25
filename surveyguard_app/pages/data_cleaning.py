import pandas as pd
import streamlit as st

from surveyguard.cleaning import cleaning_assessment
from surveyguard.data_management import transform_dataset
from surveyguard_app.common import header, config_editor, config_download, show_table, preview_action, commit_action, compute
from surveyguard_app.demo import example
from surveyguard_app.rules import choose_rules

ws = header("Data cleaning", "Review and authorize an explicit ordered transformation plan. Original snapshots remain immutable.")
version, dataset = ws.active, ws.dataset
st.subheader("Cleaning configuration")
choices = ["Manual operations"]
if ws.versions[version]["synthetic"] and {"respondent_id", "employment_status", "household_id"} <= set(dataset.data):
    choices.append("Synthetic cleaning configuration")
mode = st.radio("Plan source", choices, key=f"clean_mode_{version}")
if mode == "Synthetic cleaning configuration":
    default = example("cleaning_config")
else:
    st.caption("Define an ordered operations list and optional protected columns. Each operation requires an ID, type and reason; use max_cells or max_records limits as appropriate.")
    default = {"protected": [], "operations": []}
plan = config_editor("Cleaning configuration JSON", default, f"clean_config_{version}_{mode}", height=330)
with st.expander("Supported operations and configuration examples"):
    st.markdown("Missing-code normalization, constant/statistical/subgroup imputation, exact/identifier duplicate resolution, recoding, interval coding, numeric conversion, string normalization, indicators, derived arithmetic, unit conversion, renaming, explicit correction, record/column removal and review flags.")
    st.json({"protected": [], "operations": [{"id": "missing", "type": "standardize_missing", "variable": "selected_column", "values": [-99], "reason": "Documented no-response code", "max_cells": 10}]})
valid, rules = choose_rules(ws, "clean")
config = {"config": plan, "validation_rules": rules} if valid and isinstance(plan, dict) and plan.get("operations") else None
config_download("Download cleaning configuration", plan, "cleaning_config.json", key=f"clean_download_{version}")
entry = preview_action(ws, "cleaning", config, lambda: transform_dataset(dataset, **config), label="Preview cleaning changes")
if entry is not None:
    result = entry["result"]
    audit = result["audit"]
    st.subheader("Preview review")
    st.write({"before": list(dataset.data.shape), "after": list(result["dataset"].data.shape)})
    show_table(audit["audit"].drop(columns=["parameters"], errors="ignore"))
    if len(audit["validation_changes"]):
        show_table(audit["validation_changes"].transition.value_counts().rename_axis("transition").reset_index(name="count"))
    for warning in result.get("warnings", []):
        st.warning(warning)
    st.caption("Configured operation limits are enforced by the existing cleaning engine. Ambiguous responses and unresolved findings remain subject to review.")
    commit_action(ws, "cleaning", config, entry, kind="cleaned", label="Authorized cleaning plan", reconstruction={"operation": "cleaning", "config": config})

saved = ws.audits.get(version)
if saved and saved["operation"] == "cleaning":
    st.divider()
    st.subheader("Executed cleaning audit")
    audit = saved["result"]["audit"]
    show_table(audit["audit"].drop(columns=["parameters"], errors="ignore"))
    transitions = audit["validation_changes"]
    if not transitions.empty:
        show_table(transitions.transition.value_counts().rename_axis("transition").reset_index(name="count"))
        st.metric("New validation failures", int(transitions.transition.eq("new_failure").sum()))
    if st.checkbox("Reveal authorized internal audit details", key=f"clean_internal_{version}"):
        for name in ("cell_audit", "removed_records", "flags", "validation_changes", "schema_audit"):
            with st.expander(name.replace("_", " ").title()):
                show_table(audit[name].head(500))
    assessment = config_editor("Before/after assessment options and tolerances (JSON)", {"tolerances": {"removed_records": 0, "new_validation_failures": 0, "imputed_cells": 0}}, f"clean_assess_{version}")
    parent = ws.datasets[ws.versions[version]["parents"][0]]
    result = compute(ws, "cleaning_assessment", assessment, lambda: cleaning_assessment(parent.data, audit, assessment), label="Run before-and-after assessment")
    if result:
        for name in ("missingness", "duplicates", "validation_transitions", "outliers", "tolerances"):
            st.markdown(f"**{name.replace('_', ' ').title()}**")
            show_table(result[name])
    config_download("Download executed cleaning plan", saved["configuration"], "executed_cleaning.json", key=f"clean_exec_download_{version}")
st.info("Correcting a rule failure does not establish the original true response. Statistical substitutions change analytical evidence and must be reviewed.")
