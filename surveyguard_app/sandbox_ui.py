"""Synthetic-only widget routing. No local page, workspace or user specifications."""

from base64 import b64encode

import numpy as np
import pandas as pd
import streamlit as st

from . import sandbox_analysis as analysis
from . import sandbox_changes as changes
from .sandbox import Sandbox, SOURCES, TYPES, IDENTIFIERS, DESIGN_FIELDS, fingerprint, require_demo
from .sandbox_review import aggregate_download, APPROVED

LABELS = {"qis":"Grouping variables", "n_used":"Observations used", "n_rows":"Input records",
          "key":"Term or category", "below_k_count":"Records below k",
          "mean":"Mean", "sample_unique_count":"Sample unique records", "psu":"Primary sampling unit",
          "sample_unique_percent":"Sample unique (%)", "below_k_percent":"Below k (%)",
          "p_value":"p-value", "ci_lower":"Lower CI", "ci_upper":"Upper CI", "model_status":"Model diagnostics",
          "change":"Available-sample change", "common_change":"Common-sample change", "common_rows":"Common records",
          "status_before":"Original status", "status_after":"Comparison status", "k":"Minimum size (k)",
          "max_sample_risk_proxy":"Largest reciprocal group size"}
STATS = {"10th percentile":"p10", "90th percentile":"p90", "Observed count":"valid_count", "Missing count":"missing_count","Mean":"mean", "Median":"median", "Standard deviation":"std", "Minimum":"min", "Maximum":"max",
         "Lower quartile":"q1","Upper quartile":"q3","Interquartile range":"iqr","Variance":"variance"}
def title(value):
    if isinstance(value, tuple):
        return " · ".join(title(item) for item in value)
    name = str(value)
    return LABELS.get(name, name.replace("_"," ").capitalize())


def table(frame):
    if frame.empty:
        st.caption("No findings for this selection.")
        return
    view = frame.copy()
    view.attrs.clear()
    for name in view:
        values = view[name]
        if pd.api.types.is_bool_dtype(values):
            view[name] = values.map({True:"Yes",False:"No"})
        elif not pd.api.types.is_numeric_dtype(values):
            view[name] = values.map(lambda item: title(item) if isinstance(item,tuple) else
                                    str(item).replace("_"," ") if item is not None else "")
    for name in view.select_dtypes("number"):
        values = view[name]
        if values.notna().all() and values.abs().le(1e12).all() and values.mod(1).eq(0).all():
            view[name] = values.astype(int).map("{:,}".format)
    view.columns = [title(c) for c in view]
    st.dataframe(view, hide_index=True, width="stretch", height=min(420, 40 + len(view)*37))


def select(label, columns, preferred=None, *, key=None, optional=False):
    options = list(columns)
    if optional:
        options = [None] + options
    if not options:
        raise ValueError("This version lacks a compatible field. Select an earlier version.")
    return st.selectbox(label, options, index=options.index(preferred) if preferred in options else 0,
                        format_func=lambda x: "None" if x is None else title(x), key=key)


def many(label, columns, initial, limit, key):
    return st.multiselect(label, list(columns), default=[c for c in initial if c in columns][:limit],
                          max_selections=limit, format_func=title, key=key)


def execute(lab, action, settings, button, *, preview=False):
    signature = (lab.active, action, fingerprint(settings))
    if lab.preview and lab.preview[0][1] == action and lab.preview[0] != signature:
        lab.last = lab.preview = None
    if st.button(button, key=f"run_{action}", type="primary"):
        with st.spinner("Running the selected SurveyGuard workflow…"):
            lab.run(action, settings)
        if action == "metadata":
            st.rerun()
    if not lab.last or lab.last[0] != signature:
        return
    st.caption("Live results · Bound to the selected version and current settings")
    if action=="model":
        st.caption("Read the eligible and used counts alongside the estimate. Scroll across the result to review intervals, fit diagnostics and exclusions.")
    for label, values in lab.last[1].items():
        st.markdown(f"**{label}**")
        table(values)
        if action == "describe":
            plot(values,settings)
    if action=="quality":
        if not lab.survey:
            st.caption("The sample has design definitions. No employment questionnaire checks apply.")
        proof = lab.current.evidence["quality"]
        if proof['rules']:
            st.write(f"**{proof['failed']:,} failed rule checks** across {proof['rules']:,} rules. A record can fail several checks.")
    if action in ("saved","utility"):
        st.caption("Unweighted comparison. Standard errors and confidence intervals, where present, apply to each fit separately. "
                   "The two estimates share respondents. Subtracting their p-values is not a test of change.")
        results = next(iter(lab.last[1].values()))
        comparison = results.loc[results.statistic.eq("coefficient")].copy()
        if not comparison.empty:
            comparison["Term"] = comparison.key.map(title)
            st.bar_chart(comparison.set_index("Term")[["estimate_before","estimate_after"]].rename(
                columns={"estimate_before":"Earlier","estimate_after":"Current"}),horizontal=True,stack=False)
        st.caption("The tolerance is an absolute change in each estimate's units. Common records must be eligible on both sides. "
                   "Use the report module to export these tables.")
    if (action in ("model","weighted","paired") and not settings.get("method","").startswith("weighted_")) or (action=="describe" and settings["method"]=="Summary"):
        from .sandbox_models import charts
        charts(lab.current, action, settings, lab.last[1])
    if action=="weighted" and settings["method"] in ("linear","logistic"):
        st.caption("The unweighted regression is an independent-record benchmark. Its uncertainty ignores stratification and clustering.")
    if preview and lab.preview:
        candidate = lab.preview[2]
        if action == "protect":
            residual_warning(candidate.disclosure)
        st.caption("Review the aggregate effects. The active version is preserved when you confirm.")
        nonce = lab.preview[1]
        approved = st.checkbox("I reviewed this preview and approve creating a separate version.",
                               key=f"accept_{nonce}")
        if st.button("Confirm and create version", key="confirm_change", disabled=not approved):
            if approved:
                lab.run(action,settings,token=nonce)
                st.rerun()
    elif action == "risk":
        residual_warning(lab.current.evidence["risk"])
    elif action == "report":
        st.warning("No release authorized. Criteria require contextual and institutional review.")
        downloads(lab.current)


def residual_warning(status):
    count = status["below_k"]
    if count:
        st.warning(f"Target unmet · {count:,} records below k = {status['k']}. Treat the candidate as incomplete.")
    else:
        st.info("Selected sample threshold met. External linkage, sensitive responses and human decisions remain open.")


def metadata(lab):
    v = lab.current
    with st.expander("First eight synthetic observations", expanded=True):
        columns = many("Preview variables",v.data.columns.tolist(),["region","age","gender","employment_status","monthly_earnings","income"],6,"preview_fields")
        if columns:
            table(v.data[columns].head(8))
    st.subheader("Variable dictionary")
    table(analysis.profile(v))
    st.caption("Questionnaire rules and design definitions are preloaded. Editing labels or policy changes metadata only. "
               "Review missing codes before normalizing responses in Cleaning.")
    if v.disclosure:
        st.info("Candidate definitions are frozen for the comparison. Edit a source version first.")
        return
    editable = [c for c in v.data if c not in (*IDENTIFIERS,*DESIGN_FIELDS)]
    variable = select("Variable to edit", editable, "age", key="definition_variable")
    info = v.metadata["variables"][variable]
    prefix = f"{v.key}_{variable}"
    left, right = st.columns(2)
    label = left.text_input("Variable label",info["label"],max_chars=64,key=f"label_{prefix}")
    kind = right.selectbox("Analytical type",list(TYPES),index=next((i for i,k in enumerate(TYPES)
                            if TYPES[k]==info["analytical_type"]),2),key=f"role_{prefix}")
    units = st.text_input("Measurement units",info.get("units",""),max_chars=24,key=f"units_{prefix}")
    options = dict(variable=variable,label=label,analytical_type=kind,units=units)
    if variable in v.numeric:
        if st.checkbox("Set numerical limits",key="numeric_limits"):
            bounds = info.get("valid_range",{})
            minimum, maximum = st.columns(2)
            options["minimum"] = minimum.number_input("Minimum",value=float(bounds.get("min",0)),key=f"low_{prefix}")
            options["maximum"] = maximum.number_input("Maximum",value=float(bounds.get("max",100)),key=f"high_{prefix}")
        if st.checkbox("Declare a missing code",key="declare_code"):
            options["missing_code"] = st.number_input("Documented code",value=-99,key=f"code_{prefix}")
    if variable in v.categories and v.data[variable].nunique()<=6 and all(type(x) is str for x in v.data[variable].dropna().unique()):
        if st.checkbox("Specify permitted categories"):
            observed = v.data[variable].dropna().unique().tolist()
            options["categories"] = many("Approved responses",observed,info.get("categories",[]),6,f"codes_{prefix}")
    execute(lab,"metadata",options,"Save metadata version")


def quality(lab):
    v = lab.current
    st.write("Choose the key that should identify a record. A repeated household code can be expected when several adults share a home.")
    default_ids = [c for c in ("respondent_id","record_id") if c in v.data]
    identifiers = many("Identifier fields",list(v.data),default_ids or list(v.data)[:1],2,"quality_ids")
    checks = ["Bounds","Permitted responses","Logic","Skip patterns","Required"]
    selected = st.multiselect("Questionnaire checks",checks,default=checks,key="checks") if lab.survey else []
    if not lab.survey:
        st.info("The separate sample has no bundled employment questionnaire. Profiles, keys and outliers remain available.")
    a,b = st.columns(2)
    with a:
        column = select("Outlier measurement",v.numeric,"monthly_earnings",key="quality_measure")
    method = b.selectbox("Flagging method", ["iqr","mad","zscore"],format_func=lambda x: {
        "iqr":"Interquartile range","mad":"Median absolute deviation","zscore":"Standard score"}[x])
    st.caption("A failed check counts one rule on one record. Missing responses can be structural. "
               "Outliers are potential anomalies. A repeated key and a complete duplicate answer different questions.")
    execute(lab,"quality",dict(identifiers=identifiers, variable=column, method=method, checks=selected),"Run quality checks")


def cleaning(lab):
    v = lab.current
    if not lab.survey or v.disclosure:
        st.info("Select an original or cleaned employment survey to modify responses.")
        return
    operation = st.selectbox("Cleaning operation",changes.CLEANING,key="clean_operation")
    options = {"operation":operation}
    if operation == changes.CLEANING[0]:
        st.write("Keep the first exact copy in source order. Conflicting respondent keys stay in the data for review.")
    elif operation == changes.CLEANING[1]:
        codes = {name:info["missing_codes"][0] for name,info in v.metadata["variables"].items() if info.get("missing_codes")}
        options["variable"] = select("Missing code field",list(dict.fromkeys(["gender",*codes])),key="clean_codes")
        if options["variable"] in codes:
            options["code"] = codes[options["variable"]]
        st.caption("Normalize whitespace-only gender responses or an explicitly declared code.")
    elif operation == changes.CLEANING[2]:
        options["variable"] = select("Incomplete response",["hours_worked","monthly_earnings","savings_amount","loan_amount"])
        options["method"] = st.radio("Imputation method",["median","mean","mode"],horizontal=True)
        st.caption("Questionnaire skips remain excluded. Single imputation understates uncertainty.")
    elif operation == changes.CLEANING[3]:
        variable = select("Field to recode",["gender","marital_status","residence_type"])
        observed = list(v.data[variable].dropna().unique())
        options.update(variable=variable,source=select("Recorded code",observed,"Womn"),
                       target=select("Replacement",observed,"Woman"))
        st.caption("Use the documented categories and review the number of affected observations.")
    elif operation == changes.CLEANING[4]:
        options["variable"] = select("Clear responses outside the questionnaire route",
                                     ["hours_worked","monthly_earnings","unemployment_duration"])
    elif operation == changes.CLEANING[5]:
        st.write("Divide monthly earnings by weekly hours. This ratio uses different time units. "
                 "It does not measure the hourly wage. Zero hours produce a missing ratio.")
    else:
        st.write("Execute the reviewed sequence of duplicate review, standardization, targeted corrections, "
                 "imputation and indicator construction. Allow up to a minute for the full plan.")
    execute(lab, "clean",options,"Preview cleaning",preview=True)


def describe(lab):
    v = lab.current
    method = st.selectbox("Summary type",["Summary","Group comparison","Frequencies","Mode","Cross-tabulation"],key="description_type")
    options = {"method":method}
    numerical = method in ("Summary","Group comparison")
    options["variable"] = select("Measurement" if numerical else "Category",v.numeric if numerical else v.categories,
                                 "monthly_earnings" if numerical else "gender", key="summary_field")
    if numerical:
        stats = st.multiselect("Statistics",list(STATS),default=["Mean","Median","Standard deviation"],max_selections=6)
        options["statistics"] = [STATS[item] for item in stats]
    if method in ("Group comparison","Cross-tabulation"):
        options["group"] = select("Group by",v.categories,"region", key="summary_group")
    st.caption("Unweighted estimates use observed records. Review the denominator and questionnaire applicability.")
    execute(lab,"describe",options,"Generate statistics")


def plot(results, settings):
    method = settings["method"]
    frame = results.copy()
    if method in ("Mode","Summary"):
        return
    elif method in ("Group comparison","Frequencies"):
        metric = settings.get("statistics",["count"])[0]
        frame = frame.loc[frame.statistic.eq(metric)].copy()
        frame["Group"] = frame.key.map(lambda key:str(key[0]))
        st.bar_chart(frame.set_index("Group")["estimate"],horizontal=True,color="#167C80",height=260)
    else:
        counts = frame[frame.statistic.eq("count")].copy()
        counts[["Row","Column"]] = pd.DataFrame(counts.key.tolist(),index=counts.index)
        st.bar_chart(counts.pivot(index="Row",columns="Column",values="estimate"),horizontal=True,height=280)
    st.caption("The chart shows the first selected statistic or observed counts.")


def predictors(v, outcome, key, maximum=3):
    valid = [name for name in v.numeric if name != outcome]
    default = [c for c in ("hours_worked", "work_experience", "education") if c in valid]
    return many("Predictors", valid, default[:2] or valid[:1], maximum, key)


def models(lab):
    from .sandbox_models import controls
    controls(lab)


def weights(lab):
    if lab.survey:
        st.info("The employment survey has no probability design. Load the separate probability sample for this analysis.")
        st.button("Load probability sample",on_click=reset,args=(list(SOURCES)[2],))
        return
    st.write("The generator sampled clusters within three strata. Each adult in a sampled cluster receives the inverse "
             "selection probability. Stratum, primary sampling unit and weight roles are fixed by the verified design.")
    st.table(lab.current.data.groupby("stratum").agg(Clusters=("psu","nunique"), Adults=("age","size"),
                                                 Weight=("sampling_weight","mean")))
    method = st.selectbox("Estimator",["mean","total","proportion","linear","logistic",
        "weighted_summary","weighted_frequency","weighted_indicator","weighted_subgroup","weighted_subgroup_frequency","weighted_contingency"],format_func=title,key="design_estimator")
    column = select("Outcome", ["employed"] if method in ("proportion","logistic","weighted_frequency","weighted_indicator","weighted_subgroup_frequency","weighted_contingency") else ["income","education","age"])
    terms = many("Model predictors",[c for c in ["education","age","income"] if c!=column],
                 ["education"],2,"design_terms") if method in ("linear","logistic") else []
    variance = st.radio("Sampling variance",["srswor","ultimate_cluster_wr"],format_func=lambda n:
        "Without replacement · finite population correction" if n=="srswor" else "With replacement · cluster approximation")
    confidence = st.slider("Confidence level (%)",90,99,95)
    st.caption("Design uncertainty uses 13 sampled clusters and 10 design degrees of freedom. "
               "The effective count based on unequal weights alone omits correlation within clusters.")
    if method.startswith("weighted_"):
        st.caption("Weighted descriptions use the full sample. Quantiles and cell counts are point estimates. "
                   "Use the mean, proportion, total or regression controls for supported design inference.")
        group = None
        if method in ("weighted_subgroup","weighted_subgroup_frequency","weighted_contingency"):
            group = select("Subpopulation field",["stratum"] if column=="employed" else ["stratum","employed"])
        execute(lab,"weighted",dict(method=method,variable=column,predictors=[],factor=group,
                                    variance=variance,confidence=confidence),"Compute weighted description")
        return
    options = {}
    if method in ("linear","logistic"):
        options["intercept"] = st.checkbox("Include a constant",value=True)
        if st.checkbox("Adjust for the stratum as a predictor"):
            options["factor"] = "stratum"
            options["reference"] = select("Reference stratum",lab.current.data.stratum.unique().tolist())
        st.caption("These standard errors use the configured design and linearization. In a logistic fit, employment is coded 1.")
    if method in ("mean","proportion"):
        st.caption("The estimator design effect divides the design variance by the plug-in simple random sampling "
                   "variance, sample variance divided by n. The benchmark assumes independent draws with replacement.")
    execute(lab,"weighted",dict(method=method,variable=column,predictors=terms,variance=variance,confidence=confidence,**options),
            "Estimate with survey design")


def disclosure(lab):
    v = lab.current
    if not lab.survey:
        st.info("Choose an employment survey to review disclosure and analytical retention.")
        return
    st.write("Choose fields that someone outside the survey might know. Groups of fewer than k records "
             "deserve review. A unique sample pattern cannot establish a population match probability.")
    qis = many("Quasi-identifiers",changes.QI_OPTIONS,list(changes.QI_OPTIONS[:4]),4,"risk_qis")
    k = st.slider("Minimum class size (k)", 2,10,5,key="risk_k")
    sensitive = select("Sensitive response",changes.SENSITIVE,key="risk_sensitive")
    settings = dict(qis=qis,k=k,sensitive=sensitive)
    if v.disclosure:
        st.caption("Review record counts against this candidate's original target. Reassessments are stored separately.")
    st.caption("Exact missing patterns · At least two distinct observed sensitive responses per group · "
               "Review concentrations above 80%. Other linkage and attribute risks remain possible.")
    execute(lab,"risk",settings,"Assess disclosure risk")
    if v.disclosure:
        st.warning("A new assessment cannot replace the original candidate findings. Switch to the parent to try another transformation.")
        return
    st.subheader("Create a disclosure candidate")
    st.write("Remove person and household keys and exact years of schooling. Choose which fields to broaden and suppress.")
    general = [name for name in changes.GENERALIZABLE if name in qis]
    chosen = many("Generalize",general,general,3,"risk_general")
    allowed = [name for name in qis if name!="district"]
    eligible = many("Eligible for suppression", allowed, [c for c in ("gender","education_level","age") if c in allowed],
                    3,"risk_eligible")
    budget = st.slider("Maximum cells to suppress",0,60,60,step=5,key="risk_budget")
    with st.expander("Review the transformation rules"):
        st.write("Generalization groups exact age into life-stage bands, districts into their parent regions, "
                 "and education into two broad groups. Suppression searches for improving edits using up to six iterations.")
    execute(lab,"protect",dict(**settings,generalized=chosen,eligible=eligible,budget=budget),
            "Preview disclosure changes",preview=True)


def utility(lab):
    versions = list(lab.versions)
    earlier = versions[:versions.index(lab.active)]
    if not earlier:
        st.info("First create a comparison version. Preview the default disclosure plan, review the residual counts "
                "and confirm creation of a candidate. The original stays available.")
        st.button("Configure disclosure control",on_click=go,args=("Disclosure control",))
        return
    version = lab.current
    baseline = st.selectbox("Original or earlier version",earlier,
                            index=earlier.index(version.parent) if version.parent in earlier else 0,
                            format_func=lambda key:label(lab,key),key="utility_baseline")
    start = lab.versions[baseline]
    st.subheader("Repeat an earlier analysis")
    evidence = lab.versions[baseline].evidence.get("model",{})
    if evidence.get("spec",{}).get("type") in ("ols","logit","correlation","association"):
        st.write("Baseline settings", evidence["options"])
        margin = st.number_input("Absolute tolerance for each saved estimate",0.,1e6,2.,step=.1)
        execute(lab,"saved",dict(baseline=baseline,tolerance=margin),"Reestimate saved analysis")
        st.caption("Compare uncertainty and changes in eligible records alongside the estimates. A similar p-value or slope "
                   "can conceal losses in smaller groups. Selection columns show how restricting each fit to shared records changes it.")
    else:
        st.info("Run a linear or logistic model, correlation matrix or categorical association on the earlier version to retain its settings.")
    st.subheader("Distribution, group retention and model comparison")
    candidates = [x for x in start.numeric if x in version.numeric]
    st.write("The active version is the comparison. Choose any earlier baseline. "
             "Available-sample estimates use each version’s eligible records. Common-sample estimates use the same "
             "eligible adults on both sides, aligned by stable internal references.")
    measure = select("Measurement for distribution and mean",candidates,"monthly_earnings",key="utility_measure")
    matched = [x for x in start.categories if x in version.categories]
    group = select("Subgroup for retention",matched,"gender",key="utility_group")
    outcome = select("Linear model outcome",candidates,"monthly_earnings",key="utility_outcome")
    terms = many("Model predictors",[c for c in candidates if c!=outcome],["hours_worked","work_experience"],3,"utility_terms")
    factor = select("Optional factor",[x for x in matched if start.data[x].nunique()<=5 and version.data[x].nunique()<=5],
                    "gender" if lab.survey else None,optional=True,key="utility_factor")
    tolerance = st.number_input("Largest acceptable absolute estimate change",0.,1e6,1.,step=.01,
                                help="Illustrative tolerance in each displayed estimate’s own units.")
    st.caption("The grouped reference is harmonized to the candidate categories before comparison. "
               "Exact values lost through generalization cannot be used as numerical predictors.")
    execute(lab,"utility",dict(baseline=baseline,measure=measure,group=group,outcome=outcome,
                               predictors=terms,tolerance=tolerance,factor=factor),"Compare analytical utility")


def report(lab):
    v = lab.current
    st.write("Build a live criterion-by-criterion review from the evidence collected on this version. "
             "An unavailable finding stays open. No result authorizes release.")
    sections = [name for name in APPROVED if name in v.results]
    chosen = st.multiselect("Include these completed aggregate analyses",sections,default=sections,format_func=title)
    if v.disclosure:
        residual_warning(v.disclosure)
        st.caption("The disclosure review follows the original candidate settings. Questionnaire checks cover only "
                   "the rules that remain applicable to this schema.")
    st.caption("Downloads contain synthetic aggregate evidence only. The individual findings may overlap.")
    execute(lab,"report",{"sections":chosen},"Generate readiness report")
    if "report" in v.evidence:
        status = v.evidence["report"]
        st.warning(f"Human decisions required: {status['human_decisions_required']:,}. "
                   f"Blocking criteria: {status['blocking_criteria']:,}. Release is not authorized.")


def downloads(version):
    for format in ("HTML","CSV"):
        contents = b64encode(aggregate_download(version, format)).decode("ascii")
        mime = "text/html" if format=="HTML" else "text/csv"
        name = "review" if format=="HTML" else "aggregate-tables"
        # Inline the bounded bytes so another session cannot retrieve a shared media URL.
        st.iframe(f'<a download="surveyguard-{name}.{format.lower()}" href="data:{mime};base64,{contents}" '
                     f'style="font:16px sans-serif;color:#09605f">Download {name} ({format})</a>',height=32)


def go(module):
    st.session_state.research_module = module


def label(lab, key):
    version = lab.versions[key]
    return f"V{list(lab.versions).index(key)+1} · {version.name} · {len(version.data):,} records"


def reset(source=None):
    require_demo()
    for key in list(st.session_state):
        if key != "experience" and key != "research_module":
            del st.session_state[key]
    if source is not None:
        st.session_state.sandbox = Sandbox(source)


def _select():
    st.session_state.sandbox.select(st.session_state.lab_version)


def render_sandbox(modules):
    require_demo()
    if "sandbox" not in st.session_state:
        st.session_state.sandbox = Sandbox()
    lab = st.session_state.sandbox
    with st.sidebar:
        st.divider()
        st.subheader("Research sandbox")
        source = st.selectbox("Bundled dataset",list(SOURCES),index=list(SOURCES).index(lab.source),key="lab_source")
        if source != lab.source:
            st.warning("Changing examples resets this experiment.")
            st.button("Load selected dataset",key="load_lab_source",on_click=reset,args=(source,))
        version_ids = list(lab.versions)
        st.selectbox("Active version",version_ids,index=version_ids.index(lab.active),
                     format_func=lambda key:label(lab,key),key="lab_version",on_change=_select)
        st.button("Restore original",key="restore_lab",on_click=_restore,disabled=lab.active==lab.original)
        module = st.radio("Research modules",modules,key="research_module",on_change=_clear_preview)
        st.button("Reset session",key="reset_lab",on_click=reset)
        st.caption(f"{len(lab.versions)} of 6 versions · {lab.jobs} of 60 runs · Session memory only")
    st.title(module)
    st.caption(f"Live calculations  /  {lab.source}  /  {label(lab,lab.active)}  /  {len(lab.current.data.columns)} variables")
    if lab.current.disclosure:
        residual_warning(lab.current.disclosure)
    try:
        (metadata,quality,cleaning,describe,models,weights,disclosure,utility,report)[modules.index(module)](lab)
    except (ValueError, PermissionError, KeyError, TypeError, ArithmeticError) as error:
        if isinstance(error, ValueError) and str(error).startswith(("Select", "Choose", "Session", "A ", "Please", "This", "Review", "Use ", "Load ", "Four ", "Another", "The ")):
            st.warning(str(error)[:195])
        else:
            st.warning("This specification cannot be evaluated. Check observed categories, column types and the available sample.")


def _restore():
    st.session_state.sandbox.select(st.session_state.sandbox.original)
    st.session_state.pop("lab_version",None)


def _clear_preview():
    lab = st.session_state.sandbox
    lab.preview = lab.last = None
