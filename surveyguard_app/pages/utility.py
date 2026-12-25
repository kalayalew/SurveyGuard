import pandas as pd
import streamlit as st

from surveyguard.visualization import create_figure
from surveyguard_app.common import header, config_editor, config_download, show_table, compute
from surveyguard_app.comparisons import compare_versions, privacy_utility_rows
from surveyguard_app.demo import example

ws = header("Analytical utility", "Compare reviewed dataset versions, compatible estimands, sample composition and privacy metrics.")
version = ws.active
if len(ws.versions) < 2:
    st.info("Create or import a second dataset version to compare.")
    st.stop()
ids = list(ws.versions)
original = st.selectbox("Original or comparison baseline version", ids, format_func=lambda key: f"{key} · {ws.versions[key]['label']}", key=f"utility_original_{version}")
candidate = st.selectbox("Candidate version", [key for key in ids if key != original], format_func=lambda key: f"{key} · {ws.versions[key]['label']}", key=f"utility_candidate_{version}_{original}")
paired = st.checkbox("Request verified common-sample comparison using internal lineage", key=f"utility_paired_{version}")
columns = sorted(set(ws.datasets[original].data) & set(ws.datasets[candidate].data))
categorical = st.multiselect("Categorical distribution variables", columns, key=f"utility_cat_{version}")
numerical = st.multiselect("Numerical distribution variables", columns, key=f"utility_num_{version}")
subgroup = st.selectbox("Subgroup retention (requires verified alignment)", columns, index=None, key=f"utility_subgroup_{version}")
if subgroup and not paired:
    st.info("Select verified alignment to calculate subgroup retention.")
source = st.selectbox("Analytical specification source", ["JSON specifications", "Synthetic analysis specifications", "Saved unweighted specifications"], key=f"utility_source_{version}")
if source == "Synthetic analysis specifications":
    default = example("utility_analyses")
elif source == "Saved unweighted specifications":
    default = [value for name, value in ws.configurations.items() if name.startswith("analysis:")]
else:
    default = []
specifications = config_editor("Analysis specifications JSON array", default, f"utility_specs_{version}_{source}", height=210)
tolerances = config_editor("Researcher-defined tolerances (JSON)", {"analyses": {}, "distributions": {}}, f"utility_tolerance_{version}")
weighted = st.checkbox("Compare supported survey-weighted estimands", key=f"utility_weighted_{version}")
designs = {}
valid = isinstance(specifications, list) and isinstance(tolerances, dict)
if weighted:
    for side in ("original", "candidate"):
        design = config_editor(f"{side.title()} survey design JSON", {}, f"utility_design_{version}_{side}")
        designs[f"{side}_design"] = design
        valid &= isinstance(design, dict)
config = {"original": original, "candidate": candidate, "paired": paired, "categorical": categorical, "numerical": numerical,
          "subgroup": subgroup, "specifications": specifications, "tolerances": tolerances, **designs} if valid else None
result = compute(ws, "utility", config, lambda: compare_versions(ws, config), label="Run utility comparison")
if result is not None:
    st.subheader("Structural information and retention")
    st.json(result["structural"]["summary"])
    show_table(result["structural"]["variables"])
    st.subheader("Distribution preservation")
    for table in result["distributions"].values():
        show_table(table)
    st.subheader("Analytical comparison and individual tolerances")
    show_table(result["analyses"], key=f"utility_analysis_{version}", download=True)
    show_table(result["distribution_tolerances"])
    if not result["subgroups"].empty:
        st.subheader("Subgroup retention and unknown membership")
        show_table(result["subgroups"])
    for name in ("survey_distributions", "survey_subgroups", "survey_warnings"):
        if name in result:
            st.subheader(name.replace("_", " ").title())
            if isinstance(result[name], dict):
                for table in result[name].values():
                    show_table(table)
            else:
                show_table(result[name])
    st.caption("Available-case differences may reflect changed values and changed analytical sample composition. Verified common-sample estimates retain their separate interpretation. Unavailable or incompatible estimands remain visible.")
    config_download("Download comparison configuration", config, "utility.json", key=f"utility_download_{version}")
    if st.button("Save reusable comparison", key=f"utility_save_{version}"):
        ws.configurations[f"utility:{original}:{candidate}"] = config
    if "statistic" in result["analyses"] and {"estimate_before", "estimate_after"} <= set(result["analyses"]):
        metric = st.selectbox("Comparison statistic to plot", list(result["analyses"].statistic.dropna().unique()), key=f"utility_metric_{version}")
        chart_config = {"comparison": config, "metric": metric}
        def plot():
            table = result["analyses"].loc[result["analyses"].statistic.eq(metric) & result["analyses"].comparison_status.eq("comparable")].copy()
            table["label"] = table.analysis_id + " " + table.key.map(str)
            long = table.melt(id_vars="label", value_vars=["estimate_before", "estimate_after"], var_name="stage", value_name="estimate")
            return create_figure(long, "grouped", {"category": "label", "group": "stage", "title": "Selected comparable estimates"})
        figure = compute(ws, "utility_figure", chart_config, plot, label="Generate comparison chart")
        if figure:
            st.image(figure["png"], caption=figure["caption"])
            st.download_button("Download comparison PNG", figure["png"], "comparison.png", key=f"utility_png_{version}")
            st.download_button("Download comparison SVG", figure["svg"], "comparison.svg", key=f"utility_svg_{version}")

st.divider()
st.subheader("Privacy–utility comparison across candidates")
selection = st.multiselect("Candidate versions", [key for key in ids if key != original], key=f"tradeoff_candidates_{version}")
shared = list(ws.datasets[original].data.columns)
qis = st.multiselect("Confirmed comparison quasi-identifiers", shared, key=f"tradeoff_qis_{version}")
k = st.number_input("Common k threshold", min_value=1, value=5, key=f"tradeoff_k_{version}")
missing = st.selectbox("Missing QI policy", ["exact_pattern", "complete_case"], key=f"tradeoff_missing_{version}")
spec = config_editor("One analysis specification (JSON)", {"id": "selected", "type": "descriptive", "parameters": {"columns": []}}, f"tradeoff_spec_{version}")
metric = st.text_input("Statistic to compare", "mean", key=f"tradeoff_stat_{version}")
confirmed = st.checkbox("I confirm common QIs, threshold and comparable metric", key=f"tradeoff_confirm_{version}")
config = {"original": original, "candidates": selection, "quasi_identifiers": qis, "k": k, "missing": missing, "specification": spec, "statistic": metric, "paired": paired} if selection and qis and confirmed and isinstance(spec, dict) else None
tradeoff = compute(ws, "privacy_utility", config, lambda: privacy_utility_rows(ws, config), label="Compare risk and selected metric")
if tradeoff is not None:
    show_table(tradeoff, key=f"tradeoff_table_{version}", download=True)
    st.caption("Separate measures for deliberation; no composite score or universal candidate ranking.")
