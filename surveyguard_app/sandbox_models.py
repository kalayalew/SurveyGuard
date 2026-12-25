"""Shared graphical inference controls for the tour and the synthetic experiment."""

from base64 import b64encode

import numpy as np
import pandas as pd
import streamlit as st

from surveyguard.visualization import create_figure
from . import sandbox_statistics as stats
from .sandbox import Sandbox, SOURCES
from .sandbox_analysis import _observed


def controls(lab, guided=False):
    from .sandbox_ui import select, many, execute, title

    v = lab.current
    if guided:
        question = st.selectbox("Research question", list(stats.QUESTIONS), key="question")
        method = stats.QUESTIONS[question]
        st.caption("Live · Original employment survey · " + next(k for k,x in stats.METHODS.items() if x==method))
    else:
        method = stats.METHODS[st.selectbox("Statistical method", list(stats.METHODS), key="model_method")]
    if not v.numeric:
        raise ValueError("Select a version with an observed numerical measurement.")
    prefix = method + v.key
    if method == "paired_t":
        earlier = list(lab.versions)[:list(lab.versions).index(v.key)]
        if not earlier:
            st.info("Create a second version first. Compare one measurement on records matched by internal lineage.")
            return
        baseline = st.selectbox("Earlier measurement",earlier, format_func=lambda x:lab.versions[x].name)
        outcome = select("Same measurement in each version",set_in_order(v.numeric,lab.versions[baseline].numeric),"hours_worked")
        st.caption("Earlier minus current, matched by origin. This measures edits to the same responses. "
                   "The visits are not independent waves of a panel.")
        settings = dict(variable=outcome,baseline=baseline,confidence=st.slider("Confidence (%)",90,99,95))
        explain(method)
        execute(lab,"paired",settings,"Test matched differences")
        return

    paid = method in (*stats.GROUP_TESTS,"ols","pearson","spearman")
    samples = stats.SAMPLES if lab.survey else stats.SAMPLES[:1]
    sample = st.selectbox("Eligible sample",samples,index=int(paid and lab.survey),key=prefix+"sample")
    if method in ("one_sample_t","welch_t"):
        st.caption("Inspect extreme values and the distribution of the mean. For small groups the normal approximation can be unreliable.")
    if method=="logit":
        st.caption("The fitted event probability is conditional on the chosen sample. Eligibility defined by the outcome can preclude estimation.")
    if sample == stats.SAMPLES[1]:
        st.caption("Employees and self-employed workers. Unpaid family work follows a different earnings route.")
    settings = dict(method=method,sample=sample)
    categorical = method in stats.ASSOCIATIONS
    preferred = "education_level" if categorical else "monthly_earnings"
    columns = v.categories if categorical else v.numeric
    if method=="fisher":
        columns = [c for c in columns if v.data[c].nunique()==2]
        if len(columns)<2:
            st.info("Use an employment survey with two observed binary fields for the exact test.")
            return
    if method=="logit":
        columns = stats.outcomes(v)
        preferred = stats.EMPLOYED
    if method=="correlation":
        settings["predictors"] = many("Measurements",v.numeric,["hours_worked","monthly_earnings","age","income"],4,prefix+"matrix")
        settings["correlation"] = st.radio("Correlation",["pearson","spearman"],horizontal=True)
        settings["variable"] = next(iter(settings["predictors"]),None)
    else:
        settings["variable"] = select("Outcome or first variable",columns,preferred,key=prefix+"outcome")
    variable = settings["variable"]
    if method in ("ols","logit"):
        if variable==stats.EMPLOYED:
            st.caption("Employment = 1. Unemployment and outside the labor force = 0. Unknown or invalid status is excluded.")
        elif method=="logit":
            st.caption("The event is the observed value 1 or True. Missing responses are excluded.")
        initial = ["age","years_of_schooling"] if method=="logit" else ["hours_worked","work_experience"]
        terms = [c for c in v.numeric if c!=variable]
        settings["predictors"] = many("Numerical predictors",terms,[c for c in initial if c in terms] or terms[:1],3,prefix+"terms")
        factors = [c for c in v.categories if c!=variable and c not in settings["predictors"] and
                   2<=v.data[c].nunique()<=5 and (variable!=stats.EMPLOYED or c!="employment_status")]
        factor = select("Categorical predictor",factors,"gender" if lab.survey else None,optional=True,key=prefix+"factor")
        if factor:
            values = v.data[factor].dropna().unique().tolist()
            settings.update(factor=factor,reference=select("Reference category",values,"Woman",key=prefix+"ref"))
        covariance = ["nonrobust","HC0"] if method=="logit" else ["nonrobust","HC0","HC1","HC2","HC3"]
        settings["covariance"] = st.selectbox("Standard error estimator",covariance,key=prefix+"se")
        settings["intercept"] = st.checkbox("Include intercept",True,key=prefix+"intercept")
    elif method in stats.GROUP_TESTS:
        group = select("Grouping field",[c for c in v.categories if c!=variable and v.data[c].dtype.kind not in "bfiu"],
                       "region" if method=="anova" else "gender",key=prefix+"group")
        levels = v.data[group].dropna().unique().tolist()
        initial = levels[:6] if method=="anova" else ["Woman","Man"] if group=="gender" else levels[:2]
        settings.update(group=group,levels=many("Selected groups",levels,initial,6 if method=="anova" else 2,prefix+group))
    elif method=="one_sample_t":
        settings["null"] = st.number_input("Reference mean",value=100.)
    elif method!="correlation":
        second = "employment_status" if categorical else "hours_worked"
        if method=="fisher":
            st.caption("The observed order defines the row and column levels. The four counts determine the odds-ratio direction.")
        settings["other"] = select("Second field",[c for c in columns if c!=variable],second,key=prefix+"other")
    if method in ("ols","logit","one_sample_t","welch_t","pearson","fisher"):
        settings["confidence"] = st.slider("Confidence (%)",90,99,95,key=prefix+"ci")
    if method in stats.INTERPRETATIONS:
        settings["alpha"] = st.radio("Significance level",[.05,.01,.10],horizontal=True,key=prefix+"alpha")
    explain(method)
    if not guided:
        st.caption("Unweighted estimates on this version reflect any uncorrected codes or duplicates.")
    if method in ("ols","logit"):
        st.caption("A failed fit ends this run. Inspect the response coding, number of eligible cases and the model’s rank before refitting.")
    execute(lab,"model",settings,"Run statistical analysis")
    if not guided:
        st.caption("The last successful model for this version is retained. Refit it on a later version under Analytical utility.")


def set_in_order(first, second):
    return [c for c in first if c in second]


def explain(method):
    if method in stats.INTERPRETATIONS:
        null, alternative = stats.INTERPRETATIONS[method]
        st.write(f"**Null hypothesis**  {null}  **Alternative**  {alternative}")
    st.caption("Unweighted · Each estimate uses eligible observed values. The tests assume independent records or independent pairs. "
               "Household clustering can affect uncertainty. Exploratory associations do not establish cause.")
    if method in ("ols","logit"):
        st.caption("Assume a correctly specified conditional mean or log odds, independent errors and an identifiable model. "
                   "Classical linear errors assume constant variance. HC corrections still omit cluster dependence.")
    if method=="anova":
        st.caption("One-way ANOVA assumes independent errors, approximately normal residuals and equal group variances.")
    if method=="chi_square":
        st.caption("Inspect sparse cells and the expected-frequency warning. Use an exact test for suitable 2 × 2 tables.")


def figure(data, kind, **settings):
    from html import escape
    result = create_figure(data,kind,settings,mode="public")
    image = b64encode(result["png"]).decode("ascii")
    st.iframe(f'<body style="margin:0"><img width="100%" alt="{escape(settings["title"],quote=True)}" '
         f'style="max-height:420px;object-fit:contain" src="data:image/png;base64,{image}"></body>',height=424)
    st.caption(result["caption"])


def charts(version, action, options, tables):
    from .sandbox_ui import title
    result = next(iter(tables.values()))
    if action=="describe" and options["method"]=="Summary":
        x = options["variable"]
        data = _observed(version)
        values = data[x].dropna()
        if values.nunique()>1:
            bins = np.linspace(values.min(),values.max(),17).tolist()
            figure(data,"histogram",x=x,numerical=[x],bins=bins,title=f"Distribution of {title(x)}",xlabel=title(x))
            figure(data,"box",x=x,numerical=[x],authorize_individual=True,title=f"Spread of {title(x)}",xlabel=title(x))
        return
    method = options.get("method","paired_t")
    first = result.iloc[0]
    if action=="weighted" and method in ("mean","proportion","total"):
        st.caption("The reported confidence interval uses the selected first-stage variance method. Simple totals use a different scale.")
    if action in ("model","paired"):
        if first.status!="ok":
            st.warning("Review the status and warnings. Check variation, sample size and independent groups before interpreting.")
            return
        st.write(f"**{int(first.n_used):,} observations used** · {int(first.excluded_from_input):,} excluded from input")
        if method in stats.INTERPRETATIONS and method not in ("ols","logit") and pd.notna(first.p_value):
            alpha = options.get("alpha",.05)
            st.write(f"At α = {alpha:g}, the result " + ("provides evidence against the null hypothesis."
                     if first.p_value < alpha else "does not provide enough evidence to reject the null hypothesis."))
            if method=="welch_t":
                st.write(f"The estimated difference in group means is {first.effect_size:.2f} outcome units, in the selected order.")
            if "assumptions" in result:
                st.caption(str(first.assumptions))
        if action=="model" and method in ("ols","logit"):
            spec = version.evidence[action]["spec"]["parameters"]
            outcome = title(spec["outcome"])
            st.caption(f"Outcome: {outcome}. " + ("Slopes are conditional on the selected reference levels." if spec["intercept"] else
                "This fit omits the intercept. First-factor levels can have separate terms and a different interpretation."))
            term = result.loc[result.statistic.eq("coefficient") & result.key.map(lambda k:k!=("intercept",))]
            if len(term):
                row = term.iloc[0]
                unit = f"an odds ratio of {row.odds_ratio:.3g}" if method=="logit" else f"a fitted difference of {row.estimate:.3g} outcome units"
                st.write(f"{title(row.key)} has {unit}, conditional on the other predictors. "
                         f"Compare each term’s p-value with α = {options['alpha']:g}.")
        if method in ("pearson","spearman"):
            x,y = options["other"],options["variable"]
            frame = stats.sample_frame(_observed(version),version.evidence[action]["spec"])
            st.write(f"The estimated {'linear' if method=='pearson' else 'rank'} correlation is {first.estimate:.3f}.")
            figure(frame,"scatter",x=x,y=y,numerical=[x,y],authorize_individual=True,
                   title=f"{title(y)} and {title(x)}",xlabel=title(x),ylabel=title(y))
        if method=="correlation":
            columns = options["predictors"]
            matrix = pd.DataFrame(np.nan,index=columns,columns=columns)
            for (x,y), r in zip(result.key,result.estimate):
                matrix.loc[x,y] = matrix.loc[y,x] = r
            matrix.index = matrix.columns = [title(x) for x in columns]
            figure(matrix,"heatmap",reviewed_aggregate=True,title="Pairwise correlations")
        if method in stats.GROUP_TESTS:
            groups = tables["Group summaries"]
            means = groups[groups.statistic.eq("mean")].copy()
            means["Group"] = means.key.map(lambda k:str(k[0]))
            st.bar_chart(means.set_index("Group")["estimate"],horizontal=True,color="#167C80")
        if method in stats.ASSOCIATIONS:
            st.caption("Observed cell frequencies show how respondents are distributed across the two categories.")
            counts = tables["Cell frequencies"]
            counts = counts[counts.statistic.eq("count")].copy()
            if len(counts):
                counts[["Row","Column"]] = pd.DataFrame(counts.key.tolist(),index=counts.index)
                st.bar_chart(counts.pivot(index="Row",columns="Column",values="estimate"),horizontal=True)
    if action=="model" and method in ("one_sample_t","mann_whitney","paired_t"):
        st.caption("The table reports the effect in the selected direction. Inspect the estimate alongside its uncertainty.")
    if method in ("linear","logistic","ols","logit"):
        terms = result[result.statistic.eq("coefficient")].copy()
        if not terms.empty and "ci_lower" in terms:
            terms["Term"] = terms.key.map(title)
            figure(terms,"coefficient",category="Term",reviewed_aggregate=True,title="Coefficients and confidence intervals",
                   xlabel="Log odds" if method in ("logistic","logit") else "Conditional slope")


def guided():
    st.title("Statistical analysis")
    st.write("Choose a question and run an analysis on the original 5,000 fictional adults. "
             "Start with a mean difference, then explore associations and fitted models.")
    try:
        if "tour_analysis" not in st.session_state:
            st.session_state.tour_analysis = Sandbox(list(SOURCES)[1])
        controls(st.session_state.tour_analysis, guided=True)
    except (ValueError, TypeError, KeyError, ArithmeticError):
        st.warning("Check the selected fields, sample and model terms. Choose broader groups or remove redundant predictors.")
