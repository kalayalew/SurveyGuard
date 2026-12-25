"""Compile small, explicit synthetic scenarios into the library's validated plans."""

from copy import deepcopy

import pandas as pd

from surveyguard.anonymization import anonymization_workflow, generalize
from surveyguard.cleaning import clean_data
from surveyguard.disclosure_risk import assess_k_anonymity, assess_sensitive_attributes

from .public_data import configuration
from .sandbox import IDENTIFIERS, bounded, choice, fields

CLEANING = ("Remove exact duplicates", "Normalize missing codes", "Impute", "Recode",
            "Logical correction", "Derive a variable", "Reviewed cleaning plan")
QI_OPTIONS = ("district", "age", "gender", "education_level", "region", "residence_type",
              "marital_status", "household_size", "population_group", "employment_status")
SENSITIVE = ("food_insecurity", "receives_assistance", "bank_account", "employment_status")
GENERALIZABLE = ("age", "district", "education_level")
EARNINGS_RATIO = "earnings_per_weekly_hour"


def cleaning_plan(version, operation, variable=None, method=None, code=None, source=None, target=None):
    if "employment_status" not in version.data or version.disclosure:
        raise ValueError("Apply cleaning to a survey version before disclosure control.")
    choice(operation, CLEANING)
    reviewed = configuration("cleaning_config")
    if operation == "Reviewed cleaning plan":
        if version.parent is not None or len(version.data)!=5025:
            raise ValueError("Run the documented plan from the initial survey.")
        return reviewed
    op = {"id": "reviewed", "reason": operation + " for the synthetic data exercise."}
    if operation == "Remove exact duplicates":
        op.update(reviewed["operations"][0])
    elif operation == "Normalize missing codes":
        choice(variable, version.data.columns.difference(IDENTIFIERS))
        if variable == "gender" and code is None:
            op.update(reviewed["operations"][2])
        else:
            allowed = version.metadata["variables"][variable].get("missing_codes", [])
            bounded(code, -9999, 9999)
            if code not in allowed:
                raise ValueError("Declare this numeric missing code in metadata first.")
            op.update(type="standardize_missing", variable=variable, values=[code], max_cells=200)
    elif operation == "Impute":
        choice(variable, ["hours_worked", "monthly_earnings", "savings_amount", "loan_amount"])
        choice(method, ["mean", "median", "mode"])
        op.update(type="impute", variable=variable, method=method, max_cells=200)
    elif operation == "Recode":
        choice(variable, ["gender", "marital_status", "residence_type"])
        categories = list(version.data[variable].dropna().unique())
        choice(source, categories)
        choice(target, categories)
        if (version.data[variable] == source).sum()>2000:
            raise ValueError("Choose a less common code. The sandbox permits up to 2,000 recoded cells.")
        if source == target:
            raise ValueError("Choose different source and destination codes.")
        op.update(type="recode", variable=variable, target=variable, overwrite=True,
                  mapping=[[source, target]], unmatched="keep", max_cells=2000)
    elif operation == "Logical correction":
        choice(variable, ["hours_worked", "monthly_earnings", "unemployment_duration"])
        op.update(type="correct", rules=[{"id":"skip", "variable":variable, "value":None,
                                        "reason":"Clear responses outside the documented question route.",
                                        "failure_rule":"pending"}], max_cells=200)
    else:
        op.update(type="derive", target=EARNINGS_RATIO, max_cells=5025,
                  expression={"op":"divide","left":{"column":"monthly_earnings"},"right":{"column":"hours_worked"}})
    return {"protected":list(IDENTIFIERS[:2]), "operations":[op]}


def clean(version, **options):
    from .sandbox_analysis import rules_for
    plan = cleaning_plan(version, **options)
    rules = rules_for(version)
    if options["operation"] == "Logical correction":
        correction = plan["operations"][0]["rules"][0]
        correction["failure_rule"] = next(r["id"] for r in rules["rules"]
                                           if r["variable"] == options["variable"] and r["type"] == "skip")
    result = clean_data(version.data, plan, preview=True, validation_rules=rules)
    data = result["data"]
    if data.shape[1] > 34:
        raise ValueError("The derived column limit has been reached.")
    audit = result["audit"]
    changes = result["validation_changes"]
    transitions = changes.transition.value_counts().rename_axis("transition").reset_index(name="checks") if len(changes) else pd.DataFrame()
    counts = pd.DataFrame({"Stage":["Before", "After"], "Records":[len(version.data),len(data)],
                           "Missing cells":[version.data.isna().sum().sum(), data.isna().sum().sum()]})
    summary = audit[["operation_id","operation","affected_cells","removed_records","imputed_cells"]].copy()
    metadata = deepcopy(version.metadata)
    if EARNINGS_RATIO in data:
        metadata["variables"][EARNINGS_RATIO] = {"label":"Monthly earnings per weekly hour",
                                                 "analytical_type":"numeric_continuous",
                                                 "derived_definition":"Monthly earnings divided by weekly hours"}
    keys = tuple(version.lineage[i] for i in result["row_references"])
    tables = {"Quality indicators":counts, "Transformation audit":summary, "Validation transitions":transitions}
    return tables, {"preview": ("Cleaned", data, {"lineage":keys,"metadata":metadata})}


def _assess(frame, qis, k, sensitive):
    risk = assess_k_anonymity(frame,qis,k)
    details = assess_sensitive_attributes(frame,qis,[sensitive],l=2,concentration_threshold=.8)["summary"]
    return risk["summary"], risk["distribution"].head(50), details


def risk(version, qis, k, sensitive):
    fields(qis, QI_OPTIONS, 4)
    bounded(k, 2, 10, integer=True)
    choice(sensitive, SENSITIVE)
    if sensitive in qis:
        raise ValueError("Select a sensitive response outside the grouping variables.")
    counts, sizes, attributes = _assess(version.data, qis, k, sensitive)
    below = int(counts.below_k_count.item())
    return {"Sample disclosure":counts, "Equivalence class sizes":sizes,
            "Sensitive response":attributes}, {"below_k":below, "k":k, "qis":qis}


def harmonize(data, selected):
    rules = [r for r in configuration("generalization")["rules"] if r["variable"] in selected]
    return generalize(data, {"rules":rules})["data"] if rules else data


def protect(version, qis, k, sensitive, generalized, eligible, budget):
    if version.disclosure or "respondent_id" not in version.data:
        raise ValueError("Start from an employment survey or its cleaned version.")
    fields(qis, QI_OPTIONS, 4)
    fields(generalized, set(GENERALIZABLE).intersection(qis), 3, 0)
    fields(eligible, set(qis).intersection(QI_OPTIONS[1:]), 3, 0)
    choice(sensitive, SENSITIVE)
    if sensitive in qis:
        raise ValueError("Keep sensitive responses separate from the grouping variables.")
    bounded(k, 2, 10, integer=True)
    bounded(budget, 0, 60, integer=True)
    if not generalized and not (eligible and budget):
        raise ValueError("Choose generalization or a positive suppression budget and an eligible field.")
    if not eligible and budget:
        raise ValueError("Select eligible fields or set the suppression limit to zero.")
    plan = configuration("generalization")
    rules = [r for r in plan["rules"] if r["variable"] in generalized]
    workflow = {"quasi_identifiers":qis, "direct_identifiers":plan["direct_identifiers"], "k":k,
                "generalization":{"rules":rules, "remove_columns":plan["remove_columns"]},
                "sensitive":{**plan["sensitive"],"attributes":[sensitive]}}
    if eligible and budget:
        costs = plan["suppression"]["costs"]
        workflow["suppression"] = {"eligible":eligible, "max_cells":budget, "max_iterations":6,
                                   "costs":{name:costs.get(name,1) for name in eligible}}
    result = anonymization_workflow(version.data,workflow)
    candidate = result["candidate"]
    details = result["internal"]
    summary = details["suppression"]
    cells = int(summary["summary"]["newly_suppressed_cells"]) if summary else 0
    rows = []
    tables = {}
    for stage, frame in (("Original",version.data),("Candidate",candidate)):
        counts, sizes, attributes = _assess(frame, qis, k, sensitive)
        rows.append(counts.assign(stage=stage))
        tables[stage + " class sizes"] = sizes
    comparison = pd.concat(rows, ignore_index=True)
    tables = {"Records below the target":comparison, **tables,
              "Sensitive response after transformation":attributes}
    if summary:
        tables["Suppression by variable"] = summary["by_variable"]
    disclosure = {"qis":qis, "k":k, "sensitive":sensitive, "cells":cells,
                  "below_k":int(comparison.below_k_count.iloc[-1]),
                  "max_below_l":int(attributes.below_l_records.max()),
                  "status":result["status"]["candidate_status"], "generalized":generalized}
    metadata = deepcopy(version.metadata)
    metadata["variables"] = {name:metadata["variables"][name] for name in candidate}
    for name in generalized:
        metadata["variables"][name] = {"label":name.replace("_"," ").capitalize()+" (grouped)",
                                      "analytical_type":"ordinal" if name=="age" else "categorical"}
    return tables, {"preview": ("Disclosure candidate", candidate, {
        "metadata":metadata,"transformed":tuple(generalized),"disclosure":disclosure})}
