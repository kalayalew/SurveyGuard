"""Build small, reviewed estimator requests and retain their original sample definitions."""

from copy import deepcopy

import pandas as pd

from surveyguard import analysis, utility
from surveyguard.hypothesis import hypothesis_test
from surveyguard.validation import evaluate_condition

from .public_data import configuration
from .sandbox import choice, fields, bounded
from .sandbox_analysis import binary, _observed, _binary_outcome

EMPLOYED = "currently_employed"


def outcomes(version):
    return ([EMPLOYED] if "employment_status" in version.data else []) + binary(version)


QUESTIONS = {
    "Do average earnings differ between two gender groups?":"welch_t",
    "Do average earnings differ across regions?":"anova",
    "Are education and employment status associated?":"chi_square",
    "Are hours and earnings linearly related?":"pearson",
    "Do earnings rise or fall monotonically with hours?":"spearman",
    "Which characteristics are associated with earnings?":"ols",
    "Which characteristics are associated with employment?":"logit",
}
METHODS = {
    "Linear regression":"ols", "Binary logistic regression":"logit",
    "One-sample t test":"one_sample_t", "Welch independent t test":"welch_t",
    "Matched-version paired t test":"paired_t", "Mann–Whitney U":"mann_whitney",
    "One-way ANOVA":"anova", "Chi-square independence":"chi_square",
    "Fisher exact test":"fisher", "Pearson correlation":"pearson", "Spearman correlation":"spearman",
    "Correlation matrix":"correlation", "Categorical association":"association",
}
PAID = {"column":"employment_type","op":"in","values":["Employee","Self-employed"]}
SAMPLES = ("All eligible adults","Paid workers","Employed adults","Urban residents","Rural residents")
GROUP_TESTS = ("welch_t","mann_whitney","anova")
ASSOCIATIONS = ("chi_square","fisher","association")
INTERPRETATIONS = {
    "one_sample_t":("The population mean equals the chosen reference.", "The mean differs from that value."),
    "welch_t":("The two population means are equal.", "The means differ. The groups can have different variances."),
    "paired_t":("The mean within-record difference is zero.", "The mean paired difference differs from zero."),
    "mann_whitney":("The group distributions are identical.", "The observations show a difference in rank ordering."),
    "anova":("All selected group means are equal.", "At least one group mean differs. The test does not identify which pair differs."),
    "chi_square":("The two categorical variables are independent.", "The variables are associated."),
    "fisher":("The two binary categories are independent.", "The odds ratio differs from one."),
    "pearson":("The linear correlation is zero.", "There is a nonzero linear association."),
    "spearman":("The rank correlation is zero.", "There is a monotonic association in the ranks."),
    "ols":("Each tested slope is zero, conditional on the other terms.", "The tested conditional slope differs from zero."),
    "logit":("Each tested log-odds slope is zero.", "The tested conditional odds ratio differs from one."),
}


def sample_filter(sample):
    choice(sample,SAMPLES)
    if sample == SAMPLES[1]:
        return deepcopy(PAID)
    if sample == SAMPLES[2]:
        return {"column":"employment_status","op":"eq","value":"Employed"}
    if sample in SAMPLES[3:]:
        return {"column":"residence_type","op":"eq","value":sample.split()[0]}
    return None


def factor_options(frame, variable, reference):
    levels = frame[variable].dropna().unique().tolist()
    if not 2 <= len(levels) <= 5:
        raise ValueError("Choose a factor with two to five observed groups.")
    choice(reference, levels)
    return {variable:[reference, *[x for x in levels if x != reference]]}


def specification(version, method, variable, predictors=None, factor=None, reference=None,
                  covariance="nonrobust", intercept=True, confidence=95, sample=SAMPLES[0],
                  group=None, levels=None, other=None, null=0, correlation="pearson", alpha=.05):
    choice(alpha,[.01,.05,.10])
    if method=="paired_t":
        raise ValueError("Select the matched-version workflow.")
    choice(method, METHODS.values())
    if (levels is not None or group is not None) and method not in GROUP_TESTS:
        raise ValueError("Choose a grouping test for these levels.")
    if factor is None and reference is not None:
        raise ValueError("Select a factor before its reference level.")
    if method not in ("ols","logit") and (factor or reference is not None):
        raise ValueError("Choose a regression to use a reference category.")
    if method not in ("ols","logit","correlation") and predictors is not None:
        raise ValueError("Choose a model or matrix to use multiple fields.")
    bounded(confidence,90,99,integer=True)
    if type(intercept) is not bool:
        raise ValueError("Choose a valid intercept setting.")
    spec = {"id":method}
    condition = sample_filter(sample)
    if condition:
        if "employment_status" not in version.data:
            raise ValueError("Choose all adults for the separate probability sample.")
        spec["when"] = condition
    data = _observed(version)
    if type(variable) is not str or not variable or (variable!=EMPLOYED and variable not in version.data):
        raise ValueError("Choose an observed outcome.")
    if method in ("ols","logit"):
        choice(variable,version.numeric if method == "ols" else outcomes(version))
        fields(predictors,version.numeric,3,0 if factor else 1)
        if variable==EMPLOYED and factor=="employment_status":
            raise ValueError("Employment status defines the outcome. Choose a different factor.")
        if variable in predictors or factor == variable or factor in predictors:
            raise ValueError("Choose different fields for the outcome and predictors.")
        choice(covariance, ["nonrobust","HC0"] if method=="logit" else ["nonrobust","HC0","HC1","HC2","HC3"])
        params = {"outcome":variable, "predictors":predictors, "covariance":covariance,
                  "confidence":confidence/100, "intercept":intercept}
        if factor:
            choice(factor,version.categories)
            params["categorical"] = factor_options(data,factor,reference)
        return dict(spec,type=method,parameters=params)
    if method == "correlation":
        fields(predictors,version.numeric,4,2)
        return dict(spec,type=method,parameters={"columns":predictors,"method":choice(correlation,["pearson","spearman"])})
    if method in ASSOCIATIONS:
        fields([variable,other],version.categories,2)
        if data[variable].nunique()*data[other].nunique()>64:
            raise ValueError("Select a table with at most 64 cells.")
        if method=="association":
            return dict(spec,type=method,parameters={"row":variable,"column":other})
    else:
        choice(variable, version.numeric)
    params = {"method":method, "value":variable, "confidence":confidence/100}
    if method in GROUP_TESTS:
        choice(group,version.categories)
        if variable == group:
            raise ValueError("Use a separate grouping field.")
        observed = data[group].dropna().unique().tolist()
        fields(levels,observed,6 if method=="anova" else 2,2)
        params.update(group=group,levels=levels)
        selected = {"column":group,"op":"in","values":levels}
        spec["when"] = {"and":[condition,selected]} if condition else selected
    elif method=="one_sample_t":
        params["null_mean"] = bounded(null,-1e6,1e6)
    elif method=="paired_t":
        raise ValueError("Choose a verified earlier version for paired measurements.")
    else:
        if method not in ASSOCIATIONS:
            fields([variable,other],version.numeric,2)
        params["other"] = other
        if method=="fisher":
            pairs = [data[c].dropna().unique().tolist() for c in [variable,other]]
            if any(len(level)!=2 for level in pairs):
                raise ValueError("Fisher's exact test requires two binary variables.")
            params["levels"] = pairs
    return dict(spec,type="hypothesis",parameters=params)


def _frame(version, spec):
    frame = _observed(version)
    if spec["type"]=="logit":
        outcome = spec["parameters"]["outcome"]
        if outcome == EMPLOYED:
            status = frame["employment_status"]
            definitions = configuration("validation_rules")["rules"]
            levels = next(rule["values"] for rule in definitions
                          if rule["variable"]=="employment_status" and rule["type"]=="categories")
            known = status.isin(levels)
            frame[outcome] = status.eq("Employed").where(known).astype(float)
        else:
            frame = _binary_outcome(frame,outcome)
    return frame


def sample_frame(data, spec):
    if "when" not in spec:
        return data
    return data.loc[evaluate_condition(data,spec["when"]).fillna(False)]


def paired(version, baseline, variable, confidence):
    choice(variable, version.numeric)
    choice(variable, baseline.numeric)
    if (version.metadata["variables"][variable].get("units") != baseline.metadata["variables"][variable].get("units")
        or variable in set(version.transformed)-set(baseline.transformed)):
        raise ValueError("Choose a measurement with the same units and scale on both sides.")
    bounded(confidence, 90,99, integer=True)
    left,right = utility.verified_alignment(baseline.data,version.data,(baseline.lineage,version.lineage))
    matched = pd.DataFrame({"baseline":_observed(baseline)[variable].iloc[left].to_numpy(),
                            "current":_observed(version)[variable].iloc[right].to_numpy(),
                            "pair_key":[baseline.lineage[i] for i in left]})
    result = hypothesis_test(matched, "paired_t", value="baseline", other="current", pair_id="pair_key",
                             confidence=confidence/100)
    result["original_rows"] = len(baseline.data)
    result["excluded_from_input"] = len(matched)-result.n_used
    result["unmatched_original"] = len(baseline.data)-len(left)
    result["direction"] = "baseline minus active"
    result["measurement"] = variable
    return {"Unweighted analysis":result}, {"method":"paired_t"}


def estimate(version, **options):
    spec = specification(version, **options)
    data = _frame(version,spec)
    try:
        result = analysis.run_analysis(data,spec)
    except (ArithmeticError,ValueError) as error:
        if options["method"] in ("ols","logit"):
            raise ValueError("Check observed variation, sparse levels, convergence and redundant terms. Broaden eligibility or simplify the model.") from error
        raise
    if result.empty:
        raise ValueError("The specification has no eligible sample. Try broader groups.")
    if "model_status" in result and not result.model_status.eq("ok").all():
        status = str(result.model_status.iloc[0]).replace("_"," ")
        raise ValueError(f"The fit returned {status}. Check variation, separation and collinearity. Try fewer terms or a broader sample.")
    kind, params = spec["type"], spec["parameters"]
    method = options["method"]
    tables = {"Unweighted analysis":result}
    if method in GROUP_TESTS:
        groups = analysis.subgroup_statistics(sample_frame(data,spec), [params["value"]],[params["group"]])
        tables["Group summaries"] = groups.loc[groups.statistic.isin(["mean","std","median","valid_count"])]
    if method in ASSOCIATIONS:
        tables["Cell frequencies"] = analysis.contingency_table(sample_frame(data,spec),options["variable"],options["other"])
    if method=="anova" and result.status.eq("ok").all():
        result["between_df"] = len(params["levels"])-1
        result["residual_df"] = result.n_used - len(params["levels"])
    result["excluded_from_input"] = len(data)-result.n_used
    if spec["type"]=="hypothesis" and method not in ("anova","chi_square"):
        result["direction"] = "two sided"
    if method=="one_sample_t":
        result["degrees_of_freedom"] = result.n_used-1
    if method=="pearson":
        result["degrees_of_freedom"] = result.n_used-2
    if method=="welch_t":
        result["contrast"] = " minus ".join(map(str,params["levels"]))
    if method=="chi_square":
        counts = pd.crosstab(*[sample_frame(data,spec)[options[c]] for c in ("variable","other")])
        result["degrees_of_freedom"] = (len(counts)-1)*(len(counts.columns)-1)
    if method=="one_sample_t":
        result["reference_mean"] = options.get("null",0)
    if method in ("ols","logit"):
        params = spec["parameters"]
        frame = sample_frame(data,spec)
        variables = [params["outcome"], *params["predictors"], *params.get("categorical",{})]
        complete = frame[variables].notna().all(axis=1)
        result["complete_inputs"] = int(complete.sum())
        if method=="logit":
            result["complete_events"] = int(frame.loc[complete,params["outcome"]].eq(1).sum())
    if method=="welch_t":
        result["selected_groups"] = " and ".join(map(str,params["levels"]))
    return tables, {"spec":deepcopy(spec), "method":method, "options":deepcopy(options)}


def common_comparison(original, candidate, spec, tolerance):
    """Reuse the estimator sample definitions and matched reestimation from the utility engine."""
    bounded(tolerance,0,1e6)
    if original is candidate:
        raise ValueError("Choose two different versions.")
    keys = (original.lineage,candidate.lineage)
    before, after = _frame(original,spec), _frame(candidate,spec)
    params = spec["parameters"]
    terms = set([params.get("outcome"), *params.get("predictors",[]), *params.get("columns",[]),
                 *params.get("categorical",{}),params.get("value"),params.get("group"),params.get("other")])
    terms.discard(None)
    if spec["type"]=="association":
        terms.update([params["row"],params["column"]])
    if "when" in spec:
        terms.add(spec["when"]["column"])
    if EMPLOYED in terms:
        terms.add("employment_status")
    if any(original.metadata["variables"].get(name,{}).get("units") !=
           candidate.metadata["variables"].get(name,{}).get("units") for name in terms):
        raise ValueError("Measurement units have changed. Reconcile definitions before repeating this model.")
    if terms.intersection(set(candidate.transformed)-set(original.transformed)):
        raise ValueError("This model uses a field that was generalized. Refit on harmonized categories or select retained terms.")
    if not terms.issubset(after):
        raise ValueError("A required variable was removed. Select a retained model.")
    if any(original.metadata["variables"].get(name,{}).get("missing_codes") !=
           candidate.metadata["variables"].get(name,{}).get("missing_codes") for name in terms):
        raise ValueError("The missing code policies differ. Normalize values or use consistent definitions.")
    table = utility.compare_utility(before, after, [spec], row_keys=keys)
    if spec["type"] in ("ols","logit"):
        table = table.loc[table.statistic.eq("coefficient")].copy()
    if table.empty or not table.comparison_status.eq("comparable").all() or table.common_change.isna().any():
        raise ValueError("The specification cannot be aligned. Check sample size, factor levels, variation and estimability.")
    table["tolerance_result"] = [utility.tolerance_result(value,tolerance) for value in table.change]
    table["common_tolerance"] = [utility.tolerance_result(value,tolerance) for value in table.common_change]
    available = ["key","statistic","estimate_before","estimate_after","n_used_before","n_used_after",
                 "change","relative_change_percent","tolerance_result","comparison_status"]
    common = ["key","statistic","common_estimate_before","common_estimate_after","common_rows",
              "common_change","common_tolerance","before_sample_selection_change","after_sample_selection_change"]
    inference = ["standard_error","ci_lower","ci_upper","p_value","odds_ratio"]
    for metric in inference:
        for side in ("before","after"):
            available.append(f"{metric}_{side}")
            common.append(f"common_{metric}_{side}")
    return {"Available observations":table.filter(items=available),
            "Common observations":table.filter(items=common)}, table


def saved_comparison(candidate, baseline, tolerance):
    evidence = baseline.evidence.get("model",{})
    spec = evidence.get("spec")
    if not spec or spec["type"] not in ("ols","logit","correlation","association"):
        raise ValueError("Run a regression, correlation matrix or association on the baseline first.")
    tables, estimates = common_comparison(baseline,candidate,spec,tolerance)
    tables["Specification"] = pd.DataFrame([{"Setting":key,"Selection":str(value)} for key,value in evidence["options"].items()])
    return tables, {"baseline":baseline.key, "spec":deepcopy(spec), "tolerance":tolerance,
                    "unmet":int(estimates.tolerance_result.eq("unmet").sum()),"unknown":int(estimates.tolerance_result.eq("unevaluable").sum())}
