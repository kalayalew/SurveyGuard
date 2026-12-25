import streamlit as st
from surveyguard.reporting import quality_results
from surveyguard.outliers import detect_outliers
from surveyguard.data_quality import exact_duplicates, duplicate_identifiers
from surveyguard.visualization import create_figure
from surveyguard_app.common import header, show_table, compute, config_editor, config_download
from surveyguard_app.rules import choose_rules
from surveyguard_app.analysis_ui import eligible_numeric_columns

PROFILE_LABELS={"variable":"Variable", "storage_dtype":"Storage type", "observed_kind":"Observed value type", "analytical_type":"Suggested analytical type", "missing_count":"Missing values", "missing_percent":"Missing values (%)", "distinct_count":"Distinct nonmissing values", "distinct_ratio":"Distinct / observed ratio"}
DUPLICATE_LABELS={"check":"Duplicate check", "group_count":"Number of duplicate groups", "involved_count":"Records involved", "excess_count":"Excess duplicate records", "missing_identifier_count":"Incomplete identifier records"}

ws = header("Data quality", "Profile missingness, duplicates and configured validity findings. Statistical flags require review.")
version, dataset = ws.active, ws.dataset
columns = list(dataset.data)
st.subheader("Profiling and rule-based validation")
identifier = st.multiselect("Identifier columns (composite key allowed)", columns, key=f"quality_ids_{version}")
valid, rules = choose_rules(ws, "quality")
with st.expander("Optional high-cardinality settings"):
    cardinality_min=st.number_input("Minimum distinct observed values",min_value=1,value=50,key=f"quality_cardinality_min_{version}")
    cardinality_ratio=st.number_input("Minimum distinct / observed ratio",min_value=0.,max_value=1.,value=.5,key=f"quality_cardinality_ratio_{version}")
config = {"rules": rules, "identifiers": [identifier] if identifier else [], "cardinality_min":cardinality_min,"cardinality_ratio":cardinality_ratio} if valid else None
result = compute(ws, "quality", config, lambda: quality_results(dataset.data, **config), label="Run quality assessment")
if result is not None:
    st.subheader("Dataset overview")
    counts = st.columns(3)
    counts[0].metric("Records", result["dimensions"]["rows"])
    counts[1].metric("Variables", result["dimensions"]["columns"])
    counts[2].metric("Missing cells", int(result["missingness"].missing.sum()))
    flags=result["variable_flags"]
    stats=st.columns(3)
    stats[0].metric("Constant variables",len(flags["constant"]))
    stats[1].metric("Entirely missing variables",len(flags["entirely_missing"]))
    stats[2].metric("High-cardinality variables",len(flags["high_cardinality"]))
    with st.expander("Variable profile and review flags",expanded=True):
        show_table(result["profile"], key=f"profile_table_{version}", download=True,labels=PROFILE_LABELS)
        for name,table in flags.items():
            if not table.empty:
                st.markdown(f"**{name.replace('_',' ').title()}**")
                show_table(table.reset_index(names="variable"),labels=PROFILE_LABELS)
        st.caption("High cardinality is an advisory review finding; it does not establish an identifier role.")
    st.subheader("Missingness and applicability")
    show_table(result["missingness"], key=f"missing_table_{version}", download=True,labels={"variable":"Variable","missing":"Missing values","structural":"Structural missing","unexpected_required":"Unexpected required missing","unevaluable":"Unable to assess","unclassified":"Unclassified missing"})
    st.caption("Structural, unexpected, unknown and unclassified blanks are distinct. Metadata and configured rules determine applicability.")
    if len(result["missingness"]) and st.button("Generate missingness chart", key=f"missing_chart_{version}"):
        ws.record_result("missingness_chart", config, create_figure(result["missingness"], "missingness", {"value": "missing", "title": "Missing cells by variable"}))
    plotted = ws.result("missingness_chart", config)
    if plotted:
        st.image(plotted["result"]["png"], caption=plotted["result"]["caption"])
        for extension in ("png", "svg"):
            st.download_button(f"Download missingness {extension.upper()}", plotted["result"][extension], f"missingness.{extension}", key=f"missing_{extension}_{version}")
    st.subheader("Duplicate groups")
    duplicate_table=result["duplicates"].copy()
    duplicate_table["check"]=duplicate_table["check"].map(lambda value:"All variables (exact records)" if value=="exact" else " + ".join(identifier))
    show_table(duplicate_table,labels=DUPLICATE_LABELS)
    st.caption("A duplicate group contains two or more matching records. Records involved counts every member. Excess duplicate records counts all but one record in each group. Incomplete identifiers are reported separately.")
    if st.checkbox("Inspect internal duplicate row positions", key=f"duplicate_rows_{version}"):
        with st.expander("Exact duplicate groups"):
            show_table(exact_duplicates(dataset.data)["groups"])
        if identifier:
            with st.expander("Identifier duplicate groups"):
                show_table(duplicate_identifiers(dataset.data, identifier)["groups"])
    if result["validation"] is not None:
        st.subheader("Validation findings")
        summary = result["validation"]["summary"]
        st.metric("Failed rule × record checks", int(summary.failed.sum()))
        show_table(summary, key=f"validation_summary_{version}", download=True)
        if st.checkbox("Inspect internal row-level findings", key=f"quality_internal_{version}"):
            checks = result["validation"]["checks"]
            statuses = st.multiselect("Finding statuses", ["failed", "unevaluable", "passed", "not_applicable"], default=["failed"], key=f"quality_status_{version}")
            filtered = checks.loc[checks.status.isin(statuses)]
            rule_types = st.multiselect("Rule types", list(summary.rule_type.unique()), key=f"quality_rule_types_{version}")
            if rule_types:
                filtered = filtered.loc[filtered.rule_type.isin(rule_types)]
            st.caption(f"{len(filtered):,} matching checks. Showing up to 500 internal rows.")
            show_table(filtered.head(500))

st.divider()
st.subheader("Statistical outlier assessment")
numerical = st.multiselect("Numerical measurements", eligible_numeric_columns(dataset), key=f"outlier_columns_{version}")
method = st.selectbox("Outlier method", ["iqr", "mad", "zscore"], key=f"outlier_method_{version}")
threshold = st.number_input("Positive threshold", min_value=.01, value={"iqr":1.5,"mad":3.5,"zscore":3.0}[method], key=f"outlier_threshold_{version}_{method}")
groups = st.multiselect("Optional grouping columns", columns, key=f"outlier_groups_{version}")
log = st.checkbox("Log transform strictly positive values", key=f"outlier_log_{version}")
minimum = st.number_input("Minimum valid observations", min_value=2, value=4, key=f"outlier_min_{version}")
when = config_editor("Applicability condition ({} means pooled eligibility)", {}, f"outlier_when_{version}")
config = {"columns": numerical, "method": method, "threshold": threshold, "group_by": groups, "log_transform": log, "min_observations": minimum, **({"when": when} if when else {})} if numerical and isinstance(when, dict) else None
outliers = compute(ws, "outliers", config, lambda: detect_outliers(dataset.data, **config), label="Run outlier assessment")
if outliers:
    show_table(outliers["summary"], key=f"outlier_summary_{version}", download=True)
    if st.checkbox("Inspect internal outlier findings", key=f"outlier_internal_{version}"):
        findings = outliers["findings"]
        st.caption(f"{int(findings.status.eq('flagged').sum()):,} potential anomalies. Showing up to 500 flagged records.")
        show_table(findings.loc[findings.status.eq("flagged")].head(500))
    config_download("Download outlier configuration", config, "outliers.json", key=f"outlier_download_{version}")
st.info("Outliers are potential statistical anomalies; no values are modified automatically.")
