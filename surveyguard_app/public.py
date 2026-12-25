"""Restricted entry point for the tour and interactive synthetic experiments."""

import pandas as pd
import streamlit as st

from . import public_data as demo
from .mode import mode


def overview(quality, scenario):
    source = demo.frame("reference.csv")
    st.title("Can we share a survey and still answer the research question?")
    st.caption(f"Guided demonstration · Step 1 of {len(STEPS)} · Live overview")
    st.write("Follow a fictional employment survey from validation to disclosure review. "
             "See how protecting respondents changes an estimate of the association between working hours and earnings.")
    first, second, third = st.columns(3)
    first.metric("Fictional adults", f"{len(source):,}")
    second.metric("Households", f"{source.household_id.nunique():,}")
    third.metric("Survey variables", len(source.columns))
    st.subheader("Explore the original survey")
    st.caption("Live preview · First six records from the synthetic reference survey")
    columns = ["region", "age", "education_level", "employment_status", "hours_worked", "monthly_earnings"]
    view = source[columns].head(6).copy()
    view.columns = ["Region", "Age", "Education", "Employment", "Weekly hours", "Monthly earnings"]
    st.table(view)
    st.caption("Start with data quality, then follow the estimates through disclosure control and review. "
               "The weighted example uses a separate probability sample.")


def quality_checks(quality, scenario):
    st.title("What did cleaning change?")
    st.caption("Recorded results · Synthetic questionnaire rules and reviewed cleaning plan")
    damaged = demo.frame("corrupted.csv")
    stages = quality["stages"]
    first, second, third = st.columns(3)
    first.metric("Corrupted records", f"{len(damaged):,}")
    second.metric("Failures before cleaning", stages[1]["Failed checks"])
    third.metric("Failures after cleaning", stages[2]["Failed checks"])
    sequence = ["Reference", "Corrupted", "Cleaned"]
    stages_table = pd.DataFrame(stages).set_index("Stage").loc[sequence]
    st.table(stages_table.map(lambda value: f"{value:,}" if isinstance(value, int) else value))
    st.bar_chart(stages_table["Failed checks"], horizontal=True, sort=False, color="#167C80", height=210)
    st.write("The generator introduced duplicates, invalid values and skip errors. The fixed cleaning plan removes "
             "exact copies, standardizes missing codes and flags conflicting identifiers for review.")
    st.write("A failed check counts one rule on one record. Several failures can refer to the same person. "
             "The plan retains conflicting interviews for review. Missing routing information can leave a question unevaluable.")
    st.warning(f"{quality['new_failures']} checks newly failed after cleaning. A smaller total can hide new problems.")



def statistics(quality, scenario):
    st.title("How do the regions compare?")
    st.caption("Live calculation · Unweighted reference survey")
    label = st.selectbox("Measurement", list(demo.MEASURES), key="preview_measure")
    estimates, regions = demo.describe(label)
    mean, median, count = st.columns(3)
    mean.metric("Mean", f"{estimates['mean']:,.2f}")
    median.metric("Median", f"{estimates['median']:,.2f}")
    count.metric("Observed responses", f"{estimates['valid_count']:,.0f}")
    st.subheader(f"Mean {label.lower()} by region")
    st.bar_chart(regions["mean"], color="#167C80", height=265, horizontal=True)
    st.caption("These are unweighted statistics across adult records. Household income is repeated for each "
               "sampled adult. The survey is illustrative and supports no population or causal conclusions.")


def weighting(quality, scenario):
    st.title("What do sampling weights change?")
    st.caption("Live calculation · Separate fictional probability sample")
    record, simple, n = demo.design_mean()
    a, b, c = st.columns(3)
    a.metric("Unweighted income mean", f"{simple:,.2f}")
    b.metric("Weighted income mean", f"{record.estimate:,.2f}")
    c.metric("Design standard error", f"{record.standard_error:,.2f}")
    st.subheader("Mean income in fictional currency")
    st.bar_chart(pd.DataFrame({"Mean": [simple, record.estimate]}, index=["Unweighted", "Sampling weighted"]),
                 height=210, horizontal=True, color="#167C80")
    st.write(f"The {n} adults come from a separate sample of clusters in three strata. "
             "Inverse selection weights give more influence to people from less frequently sampled clusters.")
    st.caption("First-stage stratified sampling without replacement, with a finite-population correction. "
               "The standard error accounts for the specified sampling design.")


def disclosure(quality, scenario):
    k = scenario["k"]
    before, after = scenario["risk"]
    st.title("Which records still stand out?")
    st.caption(f"Recorded results · Clean reference and transformed candidate · k = {k}")
    st.write("Group records by district, age, gender and education. A record falls below the target "
             f"when fewer than {k} records share its exact combination, including the record itself.")
    metrics = st.columns(3)
    metrics[0].metric("Before protection", f"{before['Records below k']:,}")
    metrics[1].metric("After generalization", scenario["generalized_below"])
    metrics[2].metric("After suppression", after["Records below k"])
    st.warning(f"Incomplete candidate. {after['Records below k']} records still fall below k = {k}. "
               "Release requires further assessment and human review.")
    st.table(pd.DataFrame(scenario["risk"]).map(lambda value: f"{value:,}" if type(value) is int else value))
    st.write("The workflow removes person and household keys and exact schooling years. It groups ages into "
             "bands, replaces districts with broader regions and combines education categories.")
    st.write(f"It then blanks {scenario['cells']} cells in {scenario['affected']} records under a "
             f"{scenario['budget']}-cell budget.")
    st.caption("Missing values form exact patterns. Class sizes describe this sample. Linkage to outside sources "
               "and sensitive-attribute disclosure require additional evidence.")


def utility(quality, scenario):
    st.title("Did the research result survive?")
    st.caption(f"Recorded results · Original and k = {scenario['k']} candidate · Unweighted")
    mean, slope = scenario["utility"]
    first, second, third = st.columns(3)
    first.metric("Original hours coefficient", f"{slope['Original']:.4f}")
    second.metric("Candidate coefficient", f"{slope['Candidate']:.4f}")
    third.metric("Fewer model observations", slope["Original n"] - slope["Candidate n"])
    comparison = pd.DataFrame([mean, slope])
    for field in ("Original n", "Candidate n"):
        comparison[field] = comparison[field].map("{:,}".format)
    st.table(comparison.round(4))
    st.write("The paid-worker regression relates monthly earnings to hours, experience and gender. "
             "The coefficient measures the fitted difference associated with one additional weekly hour.")
    if slope["Original n"] != slope["Candidate n"]:
        st.write("Suppression changes which records have all required predictors. Restrict both models to the same "
                 "observed records and the hours coefficient agrees to the displayed precision.")
    else:
        st.write("The available samples have the same size. Compare the matched-record changes separately.")
    st.warning(f"Configured utility tolerances exceeded across the full comparison: {scenario['unmet']}. "
               "The disclosure candidate remains incomplete.")
    st.caption("Two selected estimates are shown. The full tolerance assessment also evaluates other "
               "coefficients and distributions. An unchanged mean can coexist with lost subgroup information.")

    from .sandbox_tour import earnings
    earnings(scenario)



def readiness(quality, scenario):
    results = scenario["review"]
    st.title("Would you release this candidate?")
    st.caption(f"Recorded aggregate report · k = {scenario['k']} · Researcher-defined criteria")
    st.warning("Incomplete candidate. Publication is blocked. This example cannot authorize release.")
    a, b, c = st.columns(3)
    a.metric("Blocking criteria", results["blocking_criteria"])
    b.metric("Missing evidence", results["missing_evidence"])
    c.metric("Human decisions needed", results["human_decisions_required"])
    st.write("The technical review leaves questionnaire applicability, metadata, contextual disclosure "
             "and institutional approval open. A researcher must reconcile the evidence before dissemination.")
    rows = pd.DataFrame(scenario["criteria"]).rename(columns={
        "description": "Criterion", "status": "Finding", "blocking": "Blocks release",
    })
    rows["Finding"] = rows["Finding"].str.replace("_", " ").str.capitalize()
    rows["Blocks release"] = rows["Blocks release"].map({True:"Yes", False:"No"})
    st.table(rows)
    st.caption("These categories can overlap. Each criterion stands on its own. The review has no overall safety score.")


def inference(quality, scenario):
    from .sandbox_models import guided
    guided()


STEPS = {"Overview": overview, "Data quality": quality_checks, "Descriptive analysis": statistics,
         "Statistical analysis": inference, "Survey weights": weighting, "Disclosure control": disclosure, "Analytical utility": utility,
         "Publication review": readiness}


MODULES = ("Data & metadata", "Quality checks", "Cleaning", "Descriptive analysis", "Statistical models",
           "Survey design", "Disclosure control", "Analytical utility", "Publication review")
TO_MODULE = dict(zip(STEPS, (MODULES[i] for i in (0,1,3,4,5,6,7,8)), strict=True))


def _navigate(experience, module=None):
    if experience not in ("home", "tour", "lab"):
        return
    st.session_state.experience = experience
    st.session_state.pop("tour_analysis", None)
    if experience == "lab" and module in MODULES:
        st.session_state.research_module = module
    if "sandbox" in st.session_state:
        st.session_state.sandbox.preview = st.session_state.sandbox.last = None


def _landing():
    st.title("SurveyGuard")
    st.markdown("##### An integrated research platform for survey data quality, statistical analysis, "
                "disclosure control and analytical utility assessment.")
    st.write("What changes when a researcher protects respondents and then repeats the analysis?")
    first, second = st.columns(2, gap="medium")
    with first.container(border=True):
        st.caption("GUIDED DEMONSTRATION    /    3–5 MINUTES")
        st.subheader("Follow the survey")
        st.write("Follow a fictional employment survey from data quality assessment through disclosure "
                 "control and publication review.")
        st.button("Start guided tour", type="primary", key="start_tour", on_click=_navigate,
                  args=("tour",), width="stretch")
    with second.container(border=True):
        st.caption("INTERACTIVE RESEARCH SANDBOX    /    LIVE WORKSPACE")
        st.subheader("Run your own analysis")
        st.write("Explore synthetic surveys, configure checks and models, assess disclosure risk "
                 "and compare analytical utility across versions.")
        st.button("Launch interactive sandbox", type="primary", key="start_lab", on_click=_navigate,
                  args=("lab",), width="stretch")
    st.caption("SurveyGuard is an independent research software project. It is not affiliated with, sponsored "
               "by, or endorsed by any institution. All included demonstration datasets are synthetic.")


def _tour():
    step = st.radio("Guided demonstration", list(STEPS), key="tour_step", horizontal=True)
    if type(step) is not str or step not in STEPS:
        raise ValueError("Select a listed step.")
    k = 5
    if step in ("Disclosure control", "Analytical utility", "Publication review"):
        k = st.radio("Minimum group size (k)", demo.SCENARIOS, horizontal=True, key="tour_k")
    quality, scenario = demo.evidence(k)
    if step != "Statistical analysis":
        st.session_state.pop("tour_analysis",None)
    STEPS[step](quality, scenario)
    labels = list(STEPS)
    index = labels.index(step)
    next_step = labels[(index + 1) % len(labels)]
    back, forward, lab = st.columns([1,2,2])
    back.button("Previous", disabled=index == 0, on_click=_advance, args=(labels[index-1],))
    forward.button("Start again" if next_step == labels[0] else f"Next · {next_step}",
                   type="primary", key="tour_next", on_click=_advance, args=(next_step,))
    lab.button(f"Explore {TO_MODULE[step].lower()} live", key="open_linked_lab",
               on_click=_navigate, args=("lab",TO_MODULE[step]))
    st.caption(f"Step {index+1} of {len(labels)} · The sandbox uses your live session. Recorded candidates stay in the tour.")


def render_public():
    st.caption("SurveyGuard   /   v0.1.0 — Experimental Preview")
    st.info("Synthetic data demonstration only. Do not submit confidential or personal data.")
    if mode() != "demo":
        st.error("The synthetic demonstration is unavailable under this configuration.")
        return
    experience = st.session_state.get("experience", "home")
    if experience not in ("home","tour","lab"):
        st.error("Choose a supported experience.")
        return
    if not demo.RENDER_SLOTS.acquire(blocking=False):
        st.info("The demonstration is busy. Try again shortly.")
        return
    try:
        if experience != "home":
            with st.sidebar:
                st.subheader("SurveyGuard")
                st.button("Home", on_click=_navigate, args=("home",), width="stretch")
                destination = "lab" if experience == "tour" else "tour"
                st.button("Interactive sandbox" if destination == "lab" else "Guided tour",
                          on_click=_navigate, args=(destination,), width="stretch")
        if experience == "home":
            demo.evidence(5)
            _landing()
        elif experience == "tour":
            _tour()
        else:
            from .sandbox_ui import render_sandbox
            render_sandbox(MODULES)
    except (ValueError, TypeError, KeyError, PermissionError, OSError):
        st.error("The verified example is unavailable. Please retry later.")
        return
    finally:
        demo.RENDER_SLOTS.release()
    st.caption("SurveyGuard · v0.1.0 — Experimental Preview")


def _advance(step):
    if step in STEPS:
        st.session_state.tour_step = step
