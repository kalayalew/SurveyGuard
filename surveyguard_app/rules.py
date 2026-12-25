"""Explicit rule-source controls shared by quality and cleaning pages."""

import json
import streamlit as st
from surveyguard.managed_analysis import metadata_rules
from .common import config_editor, config_download
from .demo import example
from .imports import safe_upload


def choose_rules(ws, prefix):
    version = ws.active
    dataset = ws.dataset
    options = ["No rules", "Manual JSON", "Confirmed metadata"]
    synthetic = ws.versions[version]["synthetic"] and {"respondent_id", "employment_status", "household_id"} <= set(dataset.data)
    if synthetic:
        options.append("Synthetic survey rules")
    if ws.result("quality") and ws.result("quality")["configuration"].get("rules") is not None:
        options.append("Previous quality rules")
    source = st.selectbox("Validation rule source", options, key=f"{prefix}_rules_source_{version}")
    try:
        if source == "No rules":
            return True, None
        if source == "Confirmed metadata":
            if not st.checkbox("Confirm the configured metadata constraints and skip rules", key=f"{prefix}_metadata_rules_{version}"):
                return False, None
            rules = metadata_rules(dataset, confirmed=True)
        elif source == "Synthetic survey rules":
            rules = config_editor("Validation rules JSON", example("validation_rules"), f"{prefix}_synthetic_rules_{version}", height=200)
        elif source == "Previous quality rules":
            rules = ws.result("quality")["configuration"]["rules"]
        else:
            uploaded = st.file_uploader("Optional validation JSON file", type=["json"], key=f"{prefix}_rules_upload_{version}")
            default = {"rules": []}
            if uploaded:
                safe_upload(uploaded.name, uploaded.getvalue(), extensions=("json",))
                default = json.loads(uploaded.getvalue())
            rules = config_editor("Validation rules JSON", default, f"{prefix}_manual_rules_{version}_{uploaded.file_id if uploaded else 'manual'}", height=200)
        config_download("Download validation configuration", rules, "validation_rules.json", key=f"{prefix}_rules_download_{version}")
        return isinstance(rules, dict), rules
    except Exception as exc:
        st.error(str(exc))
        return False, None
