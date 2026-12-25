import pandas as pd
import streamlit as st

from surveyguard.disclosure_risk import assess_k_anonymity, assess_sensitive_attributes, suggest_identifying_variables
from surveyguard.managed_analysis import anonymize_dataset
from surveyguard_app.common import header, show_table, config_editor, config_download, compute, preview_action, commit_action
from surveyguard_app.demo import example

ws = header("Privacy and anonymization", "Review explicitly selected sample-based disclosure risks and configure candidate transformations.")
version, dataset = ws.active, ws.dataset
columns = list(dataset.data)
st.info("Class-size risk proxies describe the selected sample and quasi-identifiers. K-anonymity and sensitive attribute diagnostics cover limited risks; contextual review remains necessary.")
if st.button("Review advisory identifier suggestions", key=f"privacy_suggest_{version}"):
    ws.record_result("qi_suggestions", {}, suggest_identifying_variables(dataset.data))
suggestions = ws.result("qi_suggestions", {})
if suggestions:
    show_table(suggestions["result"])
    st.caption("Suggestions are advisory and require researcher confirmation.")
st.subheader("Disclosure risk assessment")
qis = st.multiselect("Quasi-identifiers", columns, key=f"risk_qis_{version}")
k = st.number_input("Selected k", min_value=1, value=5, key=f"risk_k_{version}")
missing = st.selectbox("Missing-QI assessment policy", ["exact_pattern", "complete_case"], key=f"risk_missing_{version}")
attributes = st.multiselect("Sensitive attributes (explicitly categorical)", columns, key=f"risk_attributes_{version}")
l = st.number_input("Distinct sensitive categories threshold l", min_value=1, value=2, key=f"risk_l_{version}")
concentration = st.number_input("Maximum category concentration threshold", min_value=.01, max_value=1., value=.8, key=f"risk_concentration_{version}")
confirmed = st.checkbox("I confirm the selected quasi-identifiers, thresholds and sensitive attributes", key=f"risk_confirm_{version}")
config = {"quasi_identifiers": qis, "k": k, "missing": missing, "attributes": attributes, "l": l, "concentration_threshold": concentration} if qis and confirmed else None

def assess():
    result = assess_k_anonymity(dataset.data, qis, k, missing=missing)
    if attributes:
        result["sensitive"] = assess_sensitive_attributes(dataset.data, qis, attributes, l=l, concentration_threshold=concentration, missing=missing)
    return result

risk = compute(ws, "disclosure", config, assess, label="Run disclosure assessment")
if risk:
    show_table(risk["summary"], key=f"risk_summary_{version}", download=True)
    show_table(risk["distribution"], key=f"risk_distribution_{version}", download=True)
    if "sensitive" in risk:
        show_table(risk["sensitive"]["summary"])
    config_download("Download disclosure specification", config, "disclosure.json", key=f"risk_download_{version}")

st.divider()
st.subheader("Anonymized candidate configuration")
options = ["Build workflow", "JSON workflow"]
if ws.versions[version]["synthetic"] and {"district", "age", "gender", "education_level", "respondent_id", "household_id"} <= set(columns):
    options.append("Synthetic demonstration workflow")
source = st.radio("Workflow source", options, key=f"anon_source_{version}")
if source == "Synthetic demonstration workflow":
    example_config = example("generalization")
    default = {"quasi_identifiers": example_config["quasi_identifiers"], "direct_identifiers": example_config["direct_identifiers"], "k": k,
               "generalization": {"rules": example_config["rules"], "remove_columns": example_config["remove_columns"]},
               "suppression": {**example_config["suppression"], "max_cells": example_config["candidate_budget"]}, "sensitive": example_config["sensitive"]}
    workflow = config_editor("Anonymization workflow JSON", default, f"anon_synthetic_{version}_{k}", height=350)
elif source == "JSON workflow":
    workflow = config_editor("Anonymization workflow JSON", {"quasi_identifiers": [], "direct_identifiers": [], "k": 5, "sensitive": {"attributes": [], "l": 2, "concentration_threshold": .8}}, f"anon_json_{version}", height=300)
else:
    chosen = st.multiselect("Candidate quasi-identifiers", columns, default=qis, key=f"anon_qis_{version}")
    direct = st.multiselect("Direct identifiers to remove", columns, key=f"anon_direct_{version}")
    remove = st.multiselect("Other variables to remove", columns, key=f"anon_remove_{version}")
    target = st.number_input("Candidate k target", min_value=1, value=k, key=f"anon_k_{version}")
    generalization = config_editor("Generalization rules (JSON array of interval, geography, recode, top/bottom code rules)", [], f"anon_rules_{version}", height=150)
    sensitive = st.multiselect("Candidate sensitive attributes", columns, default=attributes, key=f"anon_sensitive_{version}")
    use_suppression = st.checkbox("Configure local suppression", key=f"anon_suppress_{version}")
    suppression = None
    valid = isinstance(generalization, list)
    if use_suppression:
        eligible = st.multiselect("Eligible QI variables", chosen, key=f"anon_eligible_{version}")
        protected = st.multiselect("Protected QI variables", chosen, key=f"anon_protected_{version}")
        budget = st.number_input("Maximum newly suppressed cells", min_value=0, max_value=100000, value=0, key=f"anon_budget_{version}")
        costs = config_editor("Suppression costs, per-variable limits and max_iterations (JSON)", {}, f"anon_costs_{version}", height=100)
        valid &= isinstance(costs, dict)
        if isinstance(costs, dict):
            suppression = {**costs, "eligible": eligible, "protected": protected, "max_cells": budget}
    workflow = {"quasi_identifiers": chosen, "direct_identifiers": direct, "k": target, "generalization": {"rules": generalization, "remove_columns": remove}, "sensitive": {"attributes": sensitive, "l": l, "concentration_threshold": concentration}, **({"suppression": suppression} if suppression is not None else {})} if valid else None
with st.expander("Generalization configuration example"):
    st.json({"type": "interval", "variable": "selected_measurement", "boundaries": [0, 10, 20], "labels": ["0–9", "10–20"]})
reviewed = st.checkbox("Confirm this workflow's quasi-identifiers, direct identifiers, thresholds, sensitive attributes and transformation limits", key=f"anon_review_{version}")
config = workflow if isinstance(workflow, dict) and reviewed else None
config_download("Download anonymization workflow", workflow, "anonymization.json", key=f"anon_download_{version}")
entry = preview_action(ws, "anonymization", config, lambda: anonymize_dataset(dataset, config), label="Preview anonymization candidate")


def display_candidate(result):
    st.json(result["status"])
    if result["status"].get("candidate_status") == "incomplete_candidate":
        st.warning("Incomplete candidate: the exact-pattern target remains unmet.")
    internal = result["internal"]
    comparison = internal["comparison"]
    for name in ("summary", "distribution", "missingness", "transformations"):
        if isinstance(comparison.get(name), pd.DataFrame):
            st.markdown(f"**{name.title()}**")
            show_table(comparison[name].drop(columns="row_positions", errors="ignore"))
    if comparison.get("compatibility") is not None:
        st.markdown("**Suppression-aware compatibility diagnostic**")
        show_table(comparison["compatibility"]["summary"])
        st.caption("Compatible sets are not equivalence classes.")
    if internal.get("suppression") is not None:
        st.json(internal["suppression"]["summary"])
        show_table(internal["suppression"]["by_variable"])
    for stage in ("before", "after"):
        for policy, evidence in internal.get(f"sensitive_{stage}", {}).items():
            with st.expander(f"Sensitive attributes — {stage}, {policy}"):
                show_table(evidence["summary"])


if entry:
    st.subheader("Candidate preview")
    display_candidate(entry["result"])
    if entry["result"]["dataset"] is not None:
        commit_action(ws, "anonymization", config, entry, kind="anonymized", label=f"Anonymized candidate (k={config['k']})", reconstruction={"operation": "anonymization", "config": config})
saved = ws.audits.get(version)
if saved and saved["operation"] == "anonymization":
    st.subheader("Saved candidate review")
    display_candidate(saved["result"])
    config_download("Download executed anonymization workflow", saved["configuration"], "executed_anonymization.json", key=f"anon_exec_{version}")
