"""Configuration controls and result display for standalone estimators."""

import json
import numpy as np
import pandas as pd
import streamlit as st

from surveyguard.data_management import view_dataset
from surveyguard.managed_analysis import run_managed_analysis
from surveyguard.visualization import create_figure
from .common import config_editor, config_download, compute, show_table
from .imports import safe_upload



def eligible_numeric_columns(dataset):
    """Offer observed numeric columns without overriding confirmed analytical definitions."""
    columns=[]
    for column in dataset.data:
        series=dataset.data[column]
        info=dataset.metadata["variables"].get(column,{})
        if info.get("field_sources",{}).get("analytical_type")!="inferred" and info.get("analytical_type") in {"categorical","ordinal","boolean","text","temporal","mixed_or_other"}:
            continue
        observed=pd.api.types.infer_dtype(series,skipna=True)
        if observed in {"integer","floating","mixed-integer-float"} or (series.count()==0 and pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)):
            columns.append(column)
    return columns


def choose_column(label, columns, key):
    return st.selectbox(label, columns, index=None, key=key)


def analysis_specification(ws, prefix, *, kinds):
    version, dataset = ws.active, ws.dataset
    columns = list(dataset.data)
    numeric_columns=eligible_numeric_columns(dataset)
    root = f"{prefix}_{version}"
    source_options = ["Build specification", "JSON specification"]
    saved = [name for name in ws.configurations if name.startswith("analysis:")]
    if saved:
        source_options.append("Saved specification")
    source = st.radio("Specification source", source_options, key=f"{root}_source")
    if source == "Saved specification":
        name = st.selectbox("Saved analysis", saved, key=f"{root}_saved")
        return config_editor("Analysis specification JSON", ws.configurations[name], f"{root}_saved_config_{name}")
    if source == "JSON specification":
        uploaded = st.file_uploader("Optional analysis JSON file", type=["json"], key=f"{root}_upload")
        try:
            default = {"id": "analysis", "type": kinds[0], "parameters": {}}
            if uploaded:
                safe_upload(uploaded.name, uploaded.getvalue(), extensions=("json",))
                default = json.loads(uploaded.getvalue())
            return config_editor("Analysis specification JSON", default, f"{root}_json_{uploaded.file_id if uploaded else 'manual'}")
        except Exception as exc:
            st.error(str(exc))
            return None
    kind = st.selectbox("Analysis type", kinds, key=f"{root}_type")
    key = f"{root}_{kind}"
    identifier = st.text_input("Analysis name", value=kind, key=f"{key}_name")
    parameters = {}
    valid = bool(identifier.strip())
    if kind in ("descriptive", "subgroup", "correlation"):
        parameters["columns"] = st.multiselect("Numerical variables", numeric_columns, key=f"{key}_columns")
        valid &= bool(parameters["columns"])
        if kind in ("descriptive", "subgroup"):
            percentiles = config_editor("Additional percentiles (JSON array, 0–1)", [], f"{key}_percentiles", height=80)
            if percentiles is not None:
                parameters["percentiles"] = percentiles
            else:
                valid = False
        if kind == "subgroup":
            parameters["group_by"] = st.multiselect("Subgroup variables", columns, key=f"{key}_group")
            valid &= bool(parameters["group_by"])
        if kind == "correlation":
            parameters["method"] = st.selectbox("Correlation method", ["pearson", "spearman"], key=f"{key}_method")
            valid &= len(parameters["columns"]) >= 2
    elif kind in ("frequency", "indicator"):
        parameters["column"] = choose_column("Categorical variable", columns, f"{key}_column")
        valid &= parameters["column"] is not None
        if kind == "frequency":
            levels = config_editor("Category order (JSON array; [] uses observed levels)", [], f"{key}_levels", height=80)
            if levels:
                parameters["levels"] = levels
            valid &= isinstance(levels, list)
        else:
            selected = config_editor("Indicator coding (positive and negative JSON values)", {"positive": True, "negative": False}, f"{key}_indicator", height=100)
            if isinstance(selected, dict) and set(selected) == {"positive", "negative"}:
                parameters.update(selected)
            else:
                valid = False
    elif kind in ("contingency", "association"):
        parameters["row"] = choose_column("Row variable", columns, f"{key}_row")
        parameters["column"] = choose_column("Column variable", columns, f"{key}_column")
        valid &= parameters["row"] is not None and parameters["column"] is not None and parameters["row"] != parameters["column"]
        if kind == "contingency":
            for field in ("row_levels", "column_levels"):
                levels = config_editor(field.replace("_", " ").title()+" (JSON array)", [], f"{key}_{field}", height=80)
                if levels:
                    parameters[field] = levels
                valid &= isinstance(levels, list)
    elif kind == "hypothesis":
        method = st.selectbox("Hypothesis test", ["one_sample_t", "welch_t", "paired_t", "mann_whitney", "chi_square", "fisher", "anova", "pearson", "spearman"], key=f"{key}_method")
        parameters["method"] = method
        parameters["value"] = choose_column("Outcome or first variable", columns, f"{key}_{method}_value")
        valid &= parameters["value"] is not None
        if method in ("paired_t", "pearson", "spearman", "chi_square", "fisher"):
            parameters["other"] = choose_column("Second variable", columns, f"{key}_{method}_other")
            valid &= parameters["other"] is not None
        if method == "paired_t":
            parameters["pair_id"] = choose_column("Verified pair identifier", columns, f"{key}_pair_id")
            valid &= parameters["pair_id"] is not None
        if method in ("welch_t", "mann_whitney", "anova"):
            parameters["group"] = choose_column("Group variable", columns, f"{key}_{method}_group")
            valid &= parameters["group"] is not None
        if method in ("welch_t", "mann_whitney", "anova", "chi_square", "fisher"):
            levels = config_editor("Group/category levels (JSON array; [] uses supported defaults)", [], f"{key}_{method}_levels", height=80)
            if levels:
                parameters["levels"] = levels
            valid &= isinstance(levels, list)
        if method == "one_sample_t":
            parameters["null_mean"] = st.number_input("Null mean", value=0., key=f"{key}_null")
        parameters["confidence"] = st.number_input("Confidence level", min_value=.01, max_value=.99, value=.95, key=f"{key}_confidence")
    elif kind in ("ols", "logit"):
        parameters["outcome"] = choose_column("Outcome variable", numeric_columns if kind=="ols" else columns, f"{key}_outcome")
        parameters["predictors"] = st.multiselect("Numerical predictors", numeric_columns, key=f"{key}_predictors")
        categorical = st.multiselect("Categorical predictors", columns, key=f"{key}_categorical")
        parameters["categorical"] = {}
        for column in categorical:
            levels = config_editor(f"{column} levels (reference first)", [], f"{key}_levels_{column}", height=90)
            if isinstance(levels, list) and len(levels) >= 2:
                parameters["categorical"][column] = levels
            else:
                valid = False
        parameters["intercept"] = st.checkbox("Include intercept", True, key=f"{key}_intercept")
        parameters["covariance"] = st.selectbox("Covariance estimator", ["nonrobust", "HC0", "HC1", "HC2", "HC3"] if kind == "ols" else ["nonrobust", "HC0"], key=f"{key}_covariance")
        parameters["confidence"] = st.number_input("Confidence level", min_value=.01, max_value=.99, value=.95, key=f"{key}_confidence")
        valid &= parameters["outcome"] is not None
    when = config_editor("Eligibility condition ({} uses all rows)", {}, f"{key}_when", height=100)
    valid &= isinstance(when, dict)
    return {"id": identifier, "type": kind, "parameters": parameters, **({"when": when} if when else {})} if valid else None


def render_analysis(ws, prefix, specification):
    config = {"specification": specification} if isinstance(specification, dict) else None
    def execute():
        result = run_managed_analysis(ws.dataset, "analysis", config)
        if result["status"] != "available":
            raise ValueError(result["reason"])
        return result["result"]
    result = compute(ws, prefix, config, execute, label="Run unweighted analysis")
    if specification is not None:
        config_download("Download analysis specification", specification, "analysis.json", key=f"{prefix}_download_{ws.active}")
        if st.button("Save reusable specification", key=f"{prefix}_save_{ws.active}"):
            if isinstance(specification, dict):
                ws.configurations[f"analysis:{specification.get('id', prefix)}"] = specification
                st.success("Specification saved in this session.")
    if result is not None:
        show_table(result, key=f"{prefix}_result_{ws.active}", download=True)
        st.caption("Unweighted estimates. Sample sizes, missing eligibility, reference levels and uncertainty are available in the results and specification. Associations do not establish causal effects.")
    return result


def figure_controls(ws, prefix, result, specification):
    st.subheader("Selected visualization")
    version, dataset = ws.active, ws.dataset
    key = f"{prefix}_figure_{version}"
    kinds = ["histogram", "box", "scatter"] + (["bar", "coefficient", "heatmap", "grouped"] if result is not None else [])
    kind = st.selectbox("Figure type", kinds, key=f"{key}_kind")
    mode = st.radio("Figure audience", ["internal", "public"], key=f"{key}_mode")
    if kind in ("histogram", "box", "scatter"):
        x = choose_column("Numerical x variable", list(dataset.data), f"{key}_{kind}_x")
        y = choose_column("Numerical y variable", list(dataset.data), f"{key}_{kind}_y") if kind == "scatter" else None
        default = {"x": x, "numerical": [column for column in (x, y) if column is not None], **({"y": y} if kind == "scatter" else {}), **({"bins": 10} if kind == "histogram" else {})}
        data = dataset.data
    elif kind == "heatmap":
        columns = list(dict.fromkeys(item for row in result.key if isinstance(row, tuple) and len(row) == 2 for item in row)) if "key" in result else []
        data = pd.DataFrame(np.nan, index=columns, columns=columns)
        for row in result.itertuples():
            if isinstance(row.key, tuple) and len(row.key) == 2 and row.statistic in ("pearson", "spearman"):
                first, second = row.key
                data.loc[first, second] = data.loc[second, first] = row.estimate
        default = {"columns": columns}
    else:
        data = result.copy()
        if "statistic" in data:
            metric = st.selectbox("Statistic to plot", list(data.statistic.unique()), key=f"{key}_{kind}_stat") if len(data) else None
            data = data.loc[data.statistic.eq(metric)].copy()
        if "key" in data:
            data["label"] = data.key.map(str)
            if kind == "grouped":
                data["category"] = data.key.map(lambda value: str(value[-1]) if isinstance(value, tuple) and value else str(value))
                data["group"] = data.key.map(lambda value: str(value[:-1]) if isinstance(value, tuple) else str(value))
        default = {"category": "label", "value": "estimate"}
        if kind == "grouped":
            default.update(category="category", group="group")
    approved = st.checkbox("I reviewed the selected public figure and its disclosure implications", key=f"{key}_{kind}_approval") if mode == "public" else True
    settings = config_editor("Figure configuration JSON", default, f"{key}_{kind}_{mode}_config_{json.dumps(default,sort_keys=True)}", height=130)
    if isinstance(settings, dict) and approved and mode == "public":
        settings = {**settings, "authorize_individual": True, "reviewed_aggregate": True}
    config = {"kind": kind, "mode": mode, "settings": settings, "analysis": specification} if isinstance(settings, dict) and approved else None
    def generate():
        frame = view_dataset(dataset, when=specification.get("when") if isinstance(specification, dict) else None).data if kind in ("histogram", "box", "scatter") else data
        return create_figure(frame, kind, settings, mode=mode, metadata=dataset.metadata)
    plotted = compute(ws, f"{prefix}_figure", config, generate, label="Generate figure")
    if plotted:
        st.image(plotted["png"], caption=plotted["caption"])
        for extension in ("png", "svg"):
            st.download_button(f"Download {extension.upper()}", plotted[extension], f"figure.{extension}", key=f"{key}_{extension}")
