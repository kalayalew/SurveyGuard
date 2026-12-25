"""Bound the graphical research choices before dispatch to the existing estimators."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from surveyguard import analysis, data_quality, utility as utility_engine, survey_design
from surveyguard.managed_analysis import metadata_rules
from surveyguard.outliers import detect_outliers
from surveyguard.validation import validate

from .public_data import configuration
from .sandbox import IDENTIFIERS, DESIGN_FIELDS, bounded, choice, fields
from .sandbox_changes import harmonize


def rules_for(version):
    if "sampling_weight" in version.data and not version.metadata.get("variables_edited"):
        return {"rules":[]}
    if not version.disclosure and "employment_status" in version.data:
        rules = configuration("validation_rules")
        for rule in rules["rules"]:
            info = version.metadata["variables"][rule["variable"]]
            if rule["type"]=="range":
                rule.update(info.get("valid_range",{}))
            elif rule["type"]=="categories":
                rule["values"] = info["categories"]
        return rules
    metadata = version.metadata
    if version.disclosure:
        from copy import deepcopy
        metadata = deepcopy(metadata)
        for info in metadata["variables"].values():
            info["validation_rules"] = [r for r in info.get("validation_rules", [])
                                        if all(c in version.data and c not in version.transformed for c in _dependencies(r))]
    dataset = SimpleNamespace(data=version.data, metadata=metadata)
    rules = metadata_rules(dataset, confirmed=True)["rules"]
    altered = set(version.transformed)
    # The original questionnaire cannot be applied to recoded geography or grouped ages.
    applicable = [r for r in rules if all(name in version.data and name not in altered for name in _dependencies(r))]
    return {"rules":applicable}


def _dependencies(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in {"variable", "column", "other_column"}:
                yield value
            elif key == "group_by":
                yield from value
            else:
                yield from _dependencies(value)
    elif isinstance(node, list):
        for item in node:
            yield from _dependencies(item)


def profile(version):
    frame = version.data
    result = data_quality.missing_values(frame).join(data_quality.distinct_values(frame))
    result["storage"] = frame.dtypes.astype(str)
    for field in ("label", "analytical_type", "units", "missing_codes", "categories", "valid_range"):
        result[field] = [str(version.metadata["variables"][name].get(field, ""))[:150] for name in frame]
    return result.reset_index(names="variable")


def _observed(version):
    data = version.data.copy()
    for name, info in version.metadata["variables"].items():
        if info.get("missing_codes"):
            data[name] = data[name].mask(data[name].isin(info["missing_codes"]))
    return data


def quality(version, identifiers, variable, method, checks):
    data = version.data
    if not identifiers and version.disclosure:
        identifiers = list(version.disclosure["qis"][:1])
    fields(identifiers, list(data), 2)
    choice(variable, version.numeric)
    choice(method, ["iqr", "mad", "zscore"])
    groups = {"Bounds":["range"], "Permitted responses":["categories"], "Logic":["logic", "group_consistency"],
              "Skip patterns":["skip","conditional_required"], "Required":["required"]}
    fields(checks, groups, 5, 0)
    wanted = {t for key in checks for t in groups[key]}
    rules = [rule for rule in rules_for(version)["rules"] if rule["type"] in wanted]
    if not rules and "employment_status" in data:
        raise ValueError("Select at least one applicable questionnaire check for this version.")
    totals = (validate(_observed(version), {"rules":rules})["summary"] if rules else
              pd.DataFrame(columns=["failed","not_assessed"]))
    exact = data_quality.exact_duplicates(data)
    repeated = data_quality.duplicate_identifiers(data, identifiers)
    counts = []
    for label, item in (("All fields", exact), (" + ".join(identifiers), repeated)):
        counts.append({"Key":label,"Groups":item["group_count"],"Records involved":item["involved_count"],
                       "Excess records":item["excess_count"],"Incomplete keys":item.get("missing_identifier_count",0)})
    result = {"Duplicates":pd.DataFrame(counts), "Missingness and storage":profile(version),
              "Validation":totals.sort_values("failed",ascending=False),
              "Outlier review":detect_outliers(data,[variable], method=method)["summary"]}
    return result, {"failed":int(totals.failed.sum()), "rules":len(rules),
                    "complete":bool(rules) and len(rules)==len(rules_for(version)["rules"])}


def describe(version, method, variable, group=None, statistics=None):
    frame = _observed(version)
    choice(method, ("Mode", "Summary", "Frequencies", "Cross-tabulation", "Group comparison"))
    if method in ("Summary", "Group comparison"):
        args = ([variable],)
        choice(variable,version.numeric)
        if method == "Group comparison":
            args += ([choice(group,version.categories)],)
            table = analysis.subgroup_statistics(frame,*args, percentiles=[10,90])
        else:
            table = analysis.descriptive_statistics(frame,*args, percentiles=[10,90])
        selected = fields(statistics, list(table.statistic.unique()), 6)
        table = table.loc[table.statistic.isin(selected)]
        if method=="Group comparison" and frame[group].nunique()*len(selected)>120:
            raise ValueError("Choose fewer groups or fewer statistics.")
    elif method == "Mode":
        table = analysis.frequency_distribution(frame, choice(variable,version.categories))
        counts = table[table.statistic.eq("count")]
        table = counts[counts.estimate.eq(counts.estimate.max())]
    elif method == "Frequencies":
        table = analysis.frequency_distribution(frame, choice(variable,version.categories))
    else:
        choice(variable,version.categories)
        choice(group,version.categories)
        if variable == group or frame[variable].nunique()*frame[group].nunique() > 48:
            raise ValueError("Select distinct categories with at most 48 combinations.")
        table = analysis.contingency_table(frame, variable, group)
    return {method:table.reset_index(drop=True)}, {}


def binary(version):
    return [name for name in version.data if name not in IDENTIFIERS and
            set(version.data[name].dropna().unique()) == {False,True}]


def regression_spec(version, kind, outcome, predictors, factor=None, covariance="nonrobust"):
    choice(kind, ("ols","logit"))
    choice(outcome, version.numeric if kind == "ols" else binary(version))
    fields(predictors, version.numeric, 3)
    if outcome in predictors or factor == outcome or factor in predictors:
        raise ValueError("Choose separate outcome, predictor and group fields.")
    choice(covariance, ["nonrobust","HC0"] if kind == "logit" else ["nonrobust","HC0","HC3"])
    parameters = {"outcome":outcome,"predictors":predictors,"covariance":covariance}
    if factor is not None:
        choice(factor, version.categories)
        levels = version.data[factor].dropna().unique().tolist()
        if not 2 <= len(levels) <= 5:
            raise ValueError("Select a factor with two to five observed levels.")
        parameters["categorical"] = {factor:levels}
    return {"type":kind,"parameters":parameters}


def _binary_outcome(frame, name):
    if not set(frame[name].dropna().unique()) <= {True,False}:
        raise ValueError("Choose a binary outcome coded as zero and one.")
    return frame.assign(**{name:frame[name].astype(float)})


def weighted(version, method, variable, predictors, variance, confidence, factor=None, reference=None, intercept=True):
    if "respondent_id" in version.data or not set(DESIGN_FIELDS).issubset(version.data):
        raise ValueError("Load the probability sample to use confirmed design information.")
    extras = ["weighted_summary","weighted_frequency","weighted_indicator","weighted_subgroup",
              "weighted_subgroup_frequency","weighted_contingency"]
    choice(method, ["mean", "total", "proportion", "linear", "logistic", *extras])
    choice(variance, ["srswor","ultimate_cluster_wr"])
    bounded(confidence, 90, 99, integer=True)
    choice(variable, ["employed"] if method in ("proportion","logistic","weighted_frequency","weighted_indicator",
                                                "weighted_subgroup_frequency","weighted_contingency") else ["income","education","age"])
    data = _observed(version)
    config = configuration("survey_design")["design"]
    if variance != config["variance_method"]:
        config.pop("fpc")
        config["variance_method"] = variance
    if method in extras:
        group = "stratum"
        if method in ("weighted_subgroup","weighted_subgroup_frequency","weighted_contingency"):
            group = choice(factor, ["stratum","employed"]) if variable!="employed" else choice(factor, ["stratum"])
        if method=="weighted_summary":
            table = survey_design.weighted_descriptive(data,config,[variable],quantiles=[.1,.9])
        elif method=="weighted_frequency":
            table = survey_design.weighted_frequency(data,config,variable)
        elif method=="weighted_indicator":
            table = survey_design.weighted_indicator(data,config,variable,positive=1,negative=0)
        elif method=="weighted_subgroup":
            table = survey_design.weighted_subgroup(data,config,[variable],group)
        elif method=="weighted_subgroup_frequency":
            table = survey_design.weighted_subgroup_frequency(data,config,variable,group,levels=[0,1])
        else:
            table = survey_design.weighted_contingency(data,config,variable,group)
        return {"Design-based results":table, "Weight diagnostics":survey_design.weight_diagnostics(data,config)}, {}
    if type(intercept) is not bool:
        raise ValueError("Choose whether to include the intercept.")
    if method in ("linear","logistic"):
        fields(predictors, ["education","age","income"], 2, 0 if factor else 1)
        categorical = {}
        if factor is not None:
            from .sandbox_statistics import factor_options
            choice(factor,["stratum"])
            categorical = factor_options(data,factor,reference)
        if variable in predictors:
            raise ValueError("Choose predictors different from the outcome.")
        result = survey_design.survey_regression(data, config, variable, predictors, categorical,
                                                family=method, intercept=intercept, confidence=confidence/100)
        simple = (analysis.linear_regression if method == "linear" else analysis.logistic_regression)(data, variable, predictors, categorical, intercept=intercept, confidence=confidence/100)
    else:
        params = {"confidence":confidence/100}
        if method == "proportion":
            params.update(positive=1,negative=0)
        result = survey_design.survey_estimate(data,config,variable,method,**params)
        simple = analysis.descriptive_statistics(data,[variable])
        simple = simple[simple.statistic.eq("mean" if method == "proportion" else method)]
        if method == "total":
            simple = pd.DataFrame([{"statistic":"sample_sum", "estimate":data[variable].sum(), "n_used":len(data)}])
    tables = {"Design-based results":result, "Unweighted benchmark":simple,
              "Weight diagnostics":survey_design.weight_diagnostics(data,config)}
    if method in ("mean","proportion"):
        variance = float(data[variable].var(ddof=1))/len(data)
        tables["Estimator design effect"] = survey_design.estimator_design_effect(
            result, srs_reference_variance=variance,
            reference_description="Illustrative unweighted sample variance divided by n, SRS with replacement.")
    return tables, {}


def utility(candidate, reference, measure, group, outcome, predictors, tolerance, factor=None):
    if candidate is reference or candidate.key == reference.key:
        raise ValueError("Choose distinct versions from the same session.")
    bounded(tolerance,0,1e6)
    choice(measure, reference.numeric)
    choice(group, reference.categories)
    spec = regression_spec(reference, "ols",outcome,predictors,factor)
    for term in [measure, group, outcome, *predictors] + ([factor] if factor else []):
        if any(reference.metadata["variables"][term].get(attr)!=candidate.metadata["variables"].get(term,{}).get(attr)
               for attr in ("units","missing_codes")):
            raise ValueError("The definitions differ between versions. Check retained fields, units and missing codes.")
    keys = (reference.lineage, candidate.lineage)
    original, after = _observed(reference), _observed(candidate)
    comparable = harmonize(original,[c for c in candidate.transformed if c not in reference.transformed])
    if measure in candidate.transformed and measure not in reference.transformed:
        raise ValueError("This measure is grouped in the candidate. Select a comparable numerical variable.")
    if factor and factor in set(candidate.transformed)-set(reference.transformed):
        raise ValueError("Select a categorical predictor with unchanged levels across versions.")
    if any(name not in candidate.numeric for name in [measure, outcome, *predictors]):
        raise ValueError("Choose numerical terms still available in both versions.")
    if group not in candidate.categories or (factor and factor not in candidate.categories):
        raise ValueError("Choose retained subgroup and model categories.")
    specs = [{"type":"descriptive","parameters":{"columns":[measure]}}, spec]
    estimates = utility_engine.compare_utility(comparable, after, specs, row_keys=keys)
    columns = ["key", "statistic", "estimate_before", "estimate_after", "change", "n_used_before", "n_used_after",
               "status_before", "status_after", "common_estimate_before", "common_estimate_after", "common_rows",
               "common_change", "before_sample_selection_change", "after_sample_selection_change"]
    selected = estimates.loc[estimates.statistic.isin(["mean","coefficient"]), columns].copy()
    if selected.empty:
        raise ValueError("Choose an estimable model.")
    selected["tolerance_result"] = [utility_engine.tolerance_result(value,tolerance) for value in selected.change]
    selected["common_tolerance"] = [utility_engine.tolerance_result(value,tolerance) for value in selected.common_change]
    changes = utility_engine.structural_loss(original,after,row_keys=keys)
    differences = utility_engine.distribution_preservation(comparable,after,numerical=[measure],categorical=[group])
    retained = utility_engine.subgroup_retention(comparable,after,group,keys)
    tables = {"Estimate comparison":selected, "Distribution shifts":differences["summary"],
              "Subgroup retention":retained, "Field changes":changes["variables"],
              "Record and variable retention":pd.DataFrame([changes["summary"]])}
    if selected.statistic.nunique() < 2:
        raise ValueError("The comparison needs an estimable regression. Try a different predictor.")
    return tables, {"unmet":int(selected.tolerance_result.eq("unmet").sum()),
                    "unknown":int(selected.tolerance_result.eq("unevaluable").sum()), "baseline":reference.key,
                    "tolerance":tolerance}
