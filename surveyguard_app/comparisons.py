"""Connect reviewed managed versions to the existing utility estimators."""

import pandas as pd

from surveyguard.data_management import aligned_dataset_keys
from surveyguard.managed_analysis import compare_managed_utility
from surveyguard.utility import structural_loss, distribution_preservation, subgroup_retention, tolerance_result
from surveyguard.survey_design import weighted_distribution_comparison, weighted_subgroup_retention
from surveyguard.disclosure_risk import assess_k_anonymity


def compatible_columns(original, candidate, columns):
    """Conservatively exclude changed analytical definitions from distribution comparisons."""
    selected, unavailable = [], []
    for column in columns:
        if column not in original.data or column not in candidate.data:
            unavailable.append({"variable": column, "status": "unavailable", "reason": "Variable absent from one dataset."})
            continue
        before = original.metadata["variables"].get(column, {})
        after = candidate.metadata["variables"].get(column, {})
        changed = [field for field in ("units", "categories", "value_labels", "analytical_type", "derived_definition", "applicable_when") if before.get(field) != after.get(field) and not (field == "analytical_type" and all(info.get("field_sources", {}).get(field) == "inferred" for info in (before, after)))]
        if before.get("transformation_history") != after.get("transformation_history"):
            for item in after.get("transformation_history", []):
                operation = item.get("operation")
                if isinstance(operation, dict) and operation.get("type") in ("interval", "recode", "geography", "unit_conversion", "derive"):
                    changed.append("transformation definition")
        if changed:
            unavailable.append({"variable": column, "status": "unavailable", "reason": f"Changed definitions: {', '.join(changed)}. Harmonize explicitly."})
        else:
            selected.append(column)
    return selected, unavailable


def compare_versions(ws, config):
    original, candidate = ws.datasets[config["original"]], ws.datasets[config["candidate"]]
    paired = config["paired"]
    keys = aligned_dataset_keys(original, candidate) if paired else None
    suppression, transformations = None, None
    saved = ws.audits.get(config["candidate"])
    if paired and saved and saved["operation"] == "anonymization" and ws.versions[config["candidate"]]["parents"] == [config["original"]]:
        internal = saved["result"]["internal"]
        if internal.get("suppression") is not None:
            suppression = internal["suppression"]["mask"]
        transformations = internal["comparison"].get("transformations")
    structural = structural_loss(original.data, candidate.data, row_keys=keys, audit=transformations, suppression_mask=suppression)
    first_design, second_design = config.get("original_design"), config.get("candidate_design")
    specs = config["specifications"]
    analyses = compare_managed_utility(original, candidate, specs, paired=paired, original_design=first_design, candidate_design=second_design) if specs else pd.DataFrame()
    tolerances = config.get("tolerances", {})
    if not analyses.empty:
        analyses["tolerance"] = [tolerances.get("analyses", {}).get(row.analysis_id, {}).get(getattr(row, "statistic", "")) for row in analyses.itertuples()]
        analyses["tolerance_status"] = [tolerance_result(getattr(row, "change", float("nan")), row.tolerance if pd.notna(row.tolerance) else None) for row in analyses.itertuples()]
    categorical, unavailable_cat = compatible_columns(original, candidate, config.get("categorical", []))
    numerical, unavailable_num = compatible_columns(original, candidate, config.get("numerical", []))
    distributions = distribution_preservation(original.data, candidate.data, categorical=categorical, numerical=numerical)
    distributions["summary"] = pd.concat([distributions["summary"], pd.DataFrame(unavailable_cat + unavailable_num)], ignore_index=True)
    checks = []
    for row in distributions["summary"].to_dict("records"):
        for metric, limit in tolerances.get("distributions", {}).get(row["variable"], {}).items():
            checks.append({"variable": row["variable"], "metric": metric, "value": row.get(metric), "limit": limit,
                           "status": tolerance_result(row.get(metric), limit)})
    result = {"structural": structural, "analyses": analyses, "distributions": distributions, "distribution_tolerances": pd.DataFrame(checks), "subgroups": pd.DataFrame()}
    subgroup = config.get("subgroup")
    if subgroup and keys is not None:
        selected, unavailable = compatible_columns(original, candidate, [subgroup])
        result["subgroups"] = subgroup_retention(original.data, candidate.data, subgroup, keys, suppression_mask=suppression) if selected else pd.DataFrame(unavailable)
    if first_design is not None and second_design is not None:
        try:
            result["survey_distributions"] = weighted_distribution_comparison(original.data, candidate.data, first_design, second_design, categorical=categorical, numerical=numerical)
            if subgroup and keys and compatible_columns(original, candidate, [subgroup])[0]:
                result["survey_subgroups"] = weighted_subgroup_retention(original.data, candidate.data, first_design, second_design, subgroup, keys)
        except (ValueError, TypeError, KeyError) as exc:
            result["survey_warnings"] = [str(exc)]
    return result


def privacy_utility_rows(ws, config):
    original = ws.datasets[config["original"]]
    rows = []
    for identifier in config["candidates"]:
        candidate = ws.datasets[identifier]
        row = {"version": identifier, "candidate_status": ws.versions[identifier].get("candidate_status")}
        try:
            risk = assess_k_anonymity(candidate.data, config["quasi_identifiers"], config["k"], missing=config["missing"])["summary"].iloc[0]
            row.update(assessed_records=risk.assessed_records, below_k_count=risk.below_k_count, sample_unique_count=risk.sample_unique_count)
        except (ValueError, TypeError, KeyError) as exc:
            row["risk_unavailability"] = str(exc)
        try:
            comparison = compare_managed_utility(original, candidate, [config["specification"]], paired=config["paired"])
            rows_for_metric = comparison.loc[comparison.statistic.eq(config["statistic"])] if "statistic" in comparison else comparison
            if len(rows_for_metric) != 1 or rows_for_metric.iloc[0].comparison_status != "comparable":
                raise ValueError("Choose one comparable statistic and key; check variable representations.")
            metric = rows_for_metric.iloc[0]
            row.update(estimate_before=metric.estimate_before, estimate_after=metric.estimate_after, change=metric.change, common_change=metric.get("common_change"))
        except (ValueError, TypeError, KeyError) as exc:
            row["utility_unavailability"] = str(exc)
        rows.append(row)
    return pd.DataFrame(rows)
