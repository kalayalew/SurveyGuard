import pandas as pd
import streamlit as st

from surveyguard.survey_design import validate_survey_design, weight_diagnostics, estimator_design_effect, _prepare
from surveyguard.managed_analysis import run_managed_analysis
from surveyguard.visualization import create_figure
from surveyguard_app.common import header, config_editor, config_download, compute, show_table
from surveyguard_app.analysis_ui import choose_column
from surveyguard_app.demo import example

ws = header("Survey design", "Configure survey weights and supported first-stage design inference. Domain estimation retains full design context.")
version, dataset = ws.active, ws.dataset
columns = list(dataset.data)
st.subheader("Sampling design configuration")
choices = ["Build design", "JSON design"]
saved_designs = [name for name in ws.configurations if name.startswith("survey:")]
if saved_designs:
    choices.append("Reuse saved survey specification")
if ws.versions[version]["synthetic"] and {"sampling_weight", "stratum", "psu", "population_psus"} <= set(columns):
    choices.append("Synthetic survey-design specification")
source = st.radio("Design source", choices, key=f"design_source_{version}")
saved_spec = None
if source == "Reuse saved survey specification":
    name = st.selectbox("Saved weighted specification", saved_designs, key=f"design_saved_{version}")
    saved_spec = ws.configurations[name]["specification"]
    design = config_editor("Survey design JSON", ws.configurations[name]["design"], f"design_saved_json_{version}_{name}")
elif source == "Synthetic survey-design specification":
    design = config_editor("Survey design JSON", example("survey_design")["design"], f"design_synthetic_{version}")
elif source == "JSON design":
    design = config_editor("Survey design JSON", {"weight": "", "weight_type": "sampling", "variance_method": "point_only"}, f"design_json_{version}")
else:
    weight = choose_column("Weight variable", columns, f"design_weight_{version}")
    weight_type = st.selectbox("Weight interpretation", ["sampling", "frequency", "analytic"], key=f"design_type_{version}")
    variance = st.selectbox("Variance method", ["point_only", "ultimate_cluster_wr", "srswor"], key=f"design_variance_{version}")
    psu = choose_column("PSU variable (optional for point-only)", columns, f"design_psu_{version}")
    strata = choose_column("Stratum variable (optional)", columns, f"design_strata_{version}")
    fpc = choose_column("Population PSU count (SRSWOR FPC)", columns, f"design_fpc_{version}") if variance == "srswor" else None
    singleton = st.selectbox("Singleton PSU policy", ["unavailable", "error", "certainty"], key=f"design_singleton_{version}")
    missing = st.selectbox("Missing design information", ["error", "exclude"], key=f"design_missing_{version}")
    population = st.checkbox("Weights support population totals", key=f"design_population_{version}")
    nested = st.checkbox("PSU codes are nested within strata", key=f"design_nested_{version}")
    when = config_editor("Design eligibility condition ({} includes all records)", {}, f"design_when_{version}", height=100)
    design = {"weight": weight, "weight_type": weight_type, "variance_method": variance, "singleton_policy": singleton, "missing_policy": missing, "population_totals": population, "nest_psu": nested, **({"psu": psu} if psu else {}), **({"strata": strata} if strata else {}), **({"fpc": fpc} if fpc else {}), **({"when": when} if when else {})} if weight and isinstance(when, dict) else None
confirmed = st.checkbox("I confirm the selected weight interpretation and design settings", key=f"design_confirm_{version}")
validated = compute(ws, "design_validation", design if confirmed and isinstance(design, dict) else None,
                    lambda: {"diagnostics": validate_survey_design(dataset.data, design), "weights": weight_diagnostics(dataset.data, design)}, label="Validate survey design")
if validated:
    st.subheader("Design diagnostics")
    st.json(validated["diagnostics"])
    show_table(validated["weights"] if isinstance(validated["weights"], pd.DataFrame) else pd.DataFrame([validated["weights"]]))
    config_download("Download design configuration", design, "survey_design.json", key=f"design_download_{version}")
else:
    st.info("Validate the current design before running weighted estimates. Unsupported designs do not receive substitute variance estimates.")

st.subheader("Weighted analysis")
kind = st.selectbox("Estimator", ["estimate", "descriptive", "frequency", "indicator", "subgroup", "subgroup_frequency", "contingency", "regression"], key=f"survey_estimator_{version}")
key = f"survey_{version}_{kind}"
parameters = {}
if kind in ("estimate", "frequency", "indicator", "subgroup_frequency"):
    parameters["column"] = choose_column("Analysis variable", columns, f"{key}_column")
if kind == "estimate":
    parameters["statistic"] = st.selectbox("Statistic", ["mean", "total", "proportion"], key=f"{key}_statistic")
    parameters["confidence"] = st.number_input("Confidence level", min_value=.01, max_value=.99, value=.95, key=f"{key}_confidence")
    group = choose_column("Optional domain variable", columns, f"{key}_domain")
    if group:
        level = config_editor("Domain level JSON", "", f"{key}_domain_level", height=80)
        parameters.update(group_by=group, group_level=level)
if kind == "indicator" or kind == "estimate" and parameters["statistic"] == "proportion":
    values = config_editor("Positive and negative codes (JSON)", {"positive": True, "negative": False}, f"{key}_codes", height=100)
    if isinstance(values, dict):
        parameters.update(values)
if kind in ("descriptive", "subgroup"):
    parameters["columns"] = st.multiselect("Numerical variables", columns, key=f"{key}_columns")
if kind in ("subgroup", "subgroup_frequency"):
    parameters["group_by"] = choose_column("Subgroup variable", columns, f"{key}_group")
if kind == "contingency":
    parameters["row"] = choose_column("Row variable", columns, f"{key}_row")
    parameters["column"] = choose_column("Column variable", columns, f"{key}_column")
if kind == "regression":
    parameters["outcome"] = choose_column("Outcome", columns, f"{key}_outcome")
    parameters["predictors"] = st.multiselect("Numerical predictors", columns, key=f"{key}_predictors")
    parameters["categorical"] = config_editor("Categorical predictors and reference-first levels (JSON)", {}, f"{key}_categorical", height=100)
    parameters["family"] = st.selectbox("Regression family", ["linear", "logistic"], key=f"{key}_family")
    parameters["intercept"] = st.checkbox("Include intercept", True, key=f"{key}_intercept")
    parameters["confidence"] = st.number_input("Confidence level", min_value=.01, max_value=.99, value=.95, key=f"{key}_confidence")
when = config_editor("Analysis domain condition ({} uses design eligibility)", {}, f"{key}_when", height=100)
# The editor exposes additional levels, metrics, quantiles, domains and supported estimator parameters.
default = saved_spec if saved_spec is not None else {"id": kind, "type": kind, "parameters": parameters, **({"when": when} if when else {})}
spec = config_editor("Review or edit complete weighted specification (JSON)", default, f"{key}_spec_{str(default)}", height=200)
config = {"design": design, "specification": spec} if validated and isinstance(spec, dict) and isinstance(when, dict) else None

def execute():
    result = run_managed_analysis(dataset, "survey", config)
    if result["status"] != "available":
        raise ValueError(result["reason"])
    return result["result"]

result = compute(ws, "survey", config, execute, label="Run weighted analysis")
if result is not None:
    show_table(result, key=f"survey_result_{version}", download=True)
    config_download("Download weighted specification", config, "weighted_analysis.json", key=f"survey_download_{version}")
    if st.button("Save reusable weighted specification", key=f"survey_save_{version}"):
        ws.configurations[f"survey:{spec.get('id', kind)}"] = config
        st.success("Saved in this session.")
    st.caption("Point estimates and design-adjusted inference are explicitly distinguished in the result. Domain conditions preserve eligible PSUs and strata.")
    if "design_variance" in result and len(result):
        st.subheader("Estimator-specific design effect")
        row = st.selectbox("Estimate row", list(range(len(result))), key=f"deff_row_{version}")
        variance = st.number_input("Explicit SRS reference variance", min_value=0., value=0., key=f"deff_variance_{version}")
        description = st.text_input("Reference variance description", key=f"deff_description_{version}")
        ref = {"row": row, "variance": variance, "description": description, "analysis": config}
        effect = compute(ws, "design_effect", ref if variance > 0 and description.strip() else None,
                         lambda: estimator_design_effect(result.iloc[row].to_dict(), srs_reference_variance=variance, reference_description=description), label="Compute design effect")
        if effect is not None:
            show_table(effect if isinstance(effect, pd.DataFrame) else pd.DataFrame([effect]))
if validated:
    st.subheader("Weighted distribution plot")
    variable = choose_column("Numerical measurement", columns, f"weighted_plot_var_{version}")
    plot_settings = config_editor("Histogram settings (JSON)", {"bins": 10}, f"weighted_plot_settings_{version}", height=100)
    figure_config = {"design": design, "variable": variable, "settings": plot_settings} if variable and isinstance(plot_settings, dict) else None
    def plot():
        context = _prepare(dataset.data, design)
        frame = context["data"].loc[context["eligible"]]
        result = create_figure(frame, "weighted_histogram", {**plot_settings, "x": variable, "numerical": [variable], "weight": design["weight"]}, metadata=dataset.metadata)
        result["caption"] += f" Design eligibility retained {len(frame)} of {len(dataset.data)} records."
        return result
    chart = compute(ws, "weighted_figure", figure_config, plot, label="Generate weighted histogram")
    if chart:
        st.image(chart["png"], caption=chart["caption"])
        st.download_button("Download weighted plot PNG", chart["png"], "weighted.png", key=f"weighted_png_{version}")
        st.download_button("Download weighted plot SVG", chart["svg"], "weighted.svg", key=f"weighted_svg_{version}")
