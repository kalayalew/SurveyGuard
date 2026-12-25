"""Generate local Phase 10 reports from existing fictional analytical evidence."""

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from surveyguard.analysis import run_analysis
from surveyguard.survey_design import run_survey_analysis
from surveyguard.validation import validate
from surveyguard.reporting import (Report, add_quality_report, quality_results, add_cleaning_report, add_statistical_report,
                                   add_disclosure_report, add_utility_report, export_report, json_value)
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".pytest_cache" / "matplotlib"))
from surveyguard.visualization import create_figure, export_figure
from surveyguard.publication_readiness import assess_publication_readiness, add_readiness_report
from surveyguard.reproducibility import create_research_package, verify_package

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXAMPLES = ROOT / "examples"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(folder, name):
    return pd.read_csv(DATA / folder / f"{name}.csv")


def source_hashes():
    names = [DATA / name for name in ("synthetic_survey_clean.csv", "synthetic_survey_corrupted.csv", "error_manifest.csv")]
    for folder in ("anonymization_demo", "cleaning_demo", "utility_demo", "survey_design_demo", "data_management_demo"):
        names.extend(path for path in (DATA / folder).rglob("*") if path.is_file())
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(names)}


def write_json(path, value):
    path.write_text(json.dumps(json_value(value), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def cleaning_evidence():
    folder = "cleaning_demo/reports"
    overview = table(folder, "quality_three_way").set_index("stage")
    return {"dimensions": {"before": overview.loc["corrupted", ["records", "variables"]].to_dict(),
                           "after": overview.loc["cleaned", ["records", "variables"]].to_dict()},
            "structural": {"summary": table(folder, "structural_summary").iloc[0].to_dict(), "variables": table(folder, "structural_variables")},
            **{name: table(folder, name) for name in ("missingness", "duplicates", "outliers", "validation_transitions", "tolerances", "operation_summary")}}


def disclosure_evidence(k):
    folder = "anonymization_demo/internal"
    prefix = f"k{k}_incomplete_candidate_"
    status = table(folder, prefix + "status").iloc[0].to_dict()
    comparison = {name: table(folder, prefix + name) for name in ("summary", "distribution", "missingness", "transformations")}
    comparison["compatibility"] = {"summary": table(folder, prefix + "compatibility_summary")}
    suppression = {"summary": status, "by_variable": table(folder, prefix + "suppression_by_variable")}
    sensitive = {f"sensitive_{stage}": {policy: {"summary": table(folder, prefix + stage + "_" + policy + "_sensitive_summary")}
            for policy in ("exact_pattern", "complete_case")} for stage in ("before", "after")}
    return {"status": status, "internal": {"comparison": comparison, "suppression": suppression, **sensitive}}


def utility_evidence(k):
    folder = "utility_demo"
    prefix = f"k{k}_incomplete_"
    return {"structural": {"summary": table(folder, prefix + "structure_summary").iloc[0].to_dict(), "variables": table(folder, prefix + "structure")},
            "distributions": {"summary": table(folder, prefix + "distributions"), "categories": table(folder, prefix + "categories")},
            **{name: table(folder, prefix + name) for name in ("analyses", "subgroups", "privacy", "raw_analyses")},
            "distribution_tolerances": table(folder, prefix + "tolerances")}


def figure(report, section, output, name, data, kind, config):
    result = create_figure(data, kind, config, mode=report.mode)
    for extension in ("png", "svg"):
        export_figure(result, output / f"{name}.{extension}", overwrite=True)
    report.add_figure(section, config.get("title", name), result["png"], public=True, caption=result["caption"])
    return result


def report_set(output, name, report, formats=("html",)):
    suffixes = {"html": "html", "markdown": "md", "json": "json", "excel": "xlsx", "csv": "tables"}
    for kind in formats:
        export_report(report, output / f"{name}.{suffixes[kind]}", format=kind, overwrite=True)


def reviewed_component(path, kind, content, **kwargs):
    return {"path": path, "kind": kind, "content": content, "reviewed": True, **kwargs}


def build_package(output, config, survey_report, sample, design_config, survey_spec, expected):
    subset = sample[config["package"]["sample_columns"]].copy()
    analysis = {"id": "income_unweighted", "type": "descriptive", "parameters": {"columns": ["income"]}}
    rules = {"rules": [{"id": "income_range", "type": "range", "variable": "income", "description": "Fictional nonnegative income", "min": 0}]}
    components = [reviewed_component("inputs/synthetic_sample.parquet", "dataset", subset, data_license=config["package"]["data_license"]),
                  reviewed_component("config/descriptive.json", "analysis_config", analysis),
                  reviewed_component("config/survey.json", "survey_design_config", design_config),
                  reviewed_component("config/weighted_analysis.json", "analysis_config", survey_spec),
                  reviewed_component("config/validation.json", "validation_config", rules),
                  reviewed_component("config/metadata.json", "metadata", {"variables": {"income": {"label": "Fictional income", "units": "fictional currency", "analytical_type": "numeric_continuous"},
                                                                                        "sampling_weight": {"roles": ["weight"], "confirmed_roles": ["weight"]},
                                                                                        "psu": {"roles": ["psu"], "confirmed_roles": ["psu"]},
                                                                                        "stratum": {"roles": ["stratum"], "confirmed_roles": ["stratum"]}}}),
                  reviewed_component("results/weighted_income.csv", "result_table", expected),
                  reviewed_component("reports/survey.html", "report", survey_report),
                  reviewed_component("documentation/survey_design.md", "methodology", (ROOT / "docs/survey_design.md").read_text()),
                  reviewed_component("reference/cleaning.json", "cleaning_config", read_json(EXAMPLES / "synthetic_cleaning_config.json")),
                  reviewed_component("reference/anonymization.json", "anonymization_config", read_json(EXAMPLES / "synthetic_generalization.json")),
                  reviewed_component("reference/utility.json", "utility_config", read_json(EXAMPLES / "synthetic_utility_comparison.json")),
                  reviewed_component("reference/version.json", "version_manifest", read_json(DATA / "data_management_demo/internal/versions/generalized/manifest.json"))]
    workflow = {"tasks": [
        {"id": "descriptive", "kind": "analysis", "input": "inputs/synthetic_sample.parquet", "config": "config/descriptive.json"},
        {"id": "weighted", "kind": "survey", "input": "inputs/synthetic_sample.parquet", "config": "config/weighted_analysis.json", "design": "config/survey.json"},
        {"id": "validation", "kind": "validation", "input": "inputs/synthetic_sample.parquet", "config": "config/validation.json"}]}
    package = output / "research_package"
    with TemporaryDirectory(dir=output, prefix=".package-check-") as temporary:
        proposed = Path(temporary) / "package"
        manifest = create_research_package(proposed, components, workflow=workflow, include_data=config["package"]["include_data"])
        if package.exists():
            if verify_package(package) != manifest:
                raise ValueError("Existing package differs from the reviewed components; select a fresh demo output directory.")
        else:
            proposed.rename(package)
    reproduced = output / "reproduced"
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    subprocess.run([sys.executable, str(package / "reproduce.py"), "--output", str(reproduced)], cwd=ROOT, env=env, check=True)
    actual = pd.read_csv(reproduced / "weighted.csv")
    for key in ("estimate", "n_used", "weighted_denominator", "standard_error", "ci_lower", "ci_upper", "design_df"):
        np.testing.assert_allclose(actual[key], expected[key])
    descriptive = pd.read_csv(reproduced / "descriptive.csv")
    expected_descriptive = run_analysis(subset, analysis)
    np.testing.assert_allclose(descriptive.estimate, expected_descriptive.estimate, equal_nan=True)
    expected_validation = validate(subset, rules)["summary"]
    pd.testing.assert_frame_equal(pd.read_csv(reproduced / "validation.csv"), expected_validation, check_dtype=False)
    assert manifest["reproduction_status"] == "packaged_inputs_available"
    return manifest, actual


def main(output=None):
    output = DATA / "reporting_demo" if output is None else Path(output)
    output.mkdir(parents=True, exist_ok=True)
    graphs = output / "figures"
    graphs.mkdir(exist_ok=True)
    hashes = source_hashes()
    cfg = read_json(EXAMPLES / "synthetic_reporting_config.json")
    ready_cfg = read_json(EXAMPLES / "synthetic_readiness_config.json")
    rules = read_json(EXAMPLES / "synthetic_validation_rules.json")
    original = pd.read_csv(DATA / "synthetic_survey_clean.csv")
    corrupted = pd.read_csv(DATA / "synthetic_survey_corrupted.csv")
    variables = cfg["public_variables"]
    reports = []
    quality = quality_results(corrupted, rules=rules, identifiers=cfg["identifiers"], outlier_specs=cfg["outliers"])
    assert quality["validation"]["summary"].failed.sum() == 299
    cleaning = cleaning_evidence()
    overview = table("cleaning_demo/reports", "quality_three_way")
    for mode in ("internal", "public"):
        report = Report("Synthetic data quality", mode=mode, configurations={"validation": rules, "outliers": cfg["outliers"]})
        section = add_quality_report(report, quality, title="Corrupted reference survey", public_variables=variables)
        report.add_table(section, "Three-stage quality overview", overview, public=True)
        missing = quality["profile"].loc[quality["profile"].variable.isin(variables)]
        figure(report, section, graphs, f"missingness_{mode}", missing, "missingness", {"title": "Missing responses by selected variable", "reviewed_aggregate": True})
        report_set(output, f"quality_{mode}", report)
        if mode == "public": reports.append(report)
        report = Report("Controlled cleaning", mode=mode, configurations={"cleaning": read_json(EXAMPLES / "synthetic_cleaning_config.json")})
        section = add_cleaning_report(report, cleaning, public_variables=variables)
        report.add_table(section, "Quality overview", overview, public=True)
        figure(report, section, graphs, f"validation_failures_{mode}", overview, "bar", {"category": "stage", "value": "validation_failures", "ylabel": "Failed rule × record checks", "reviewed_aggregate": True, "title": "Validation failures by stage"})
        report_set(output, f"cleaning_{mode}", report)
        if mode == "public": reports.append(report)

    specs = read_json(EXAMPLES / "synthetic_utility_analyses.json") + read_json(EXAMPLES / "synthetic_hypothesis_tests.json") + cfg["additional_analyses"]
    stats = {spec["id"]: run_analysis(original, spec) for spec in specs}
    report = Report("Unweighted statistical analysis", description="Fictional SSES reference sample")
    section = add_statistical_report(report, stats, public_tables=list(stats), specifications=specs, public_config=True, notes=["All included statistical specifications and aggregate results were selected for this fictional demonstration. Regression categorical reference levels are specified in the saved configurations."])
    figure(report, section, graphs, "earnings_histogram", original, "histogram", {"x": "monthly_earnings", "numerical": ["monthly_earnings"], "bins": cfg["earnings_bins"], "xlabel": "Monthly earnings (fictional currency)", "title": "Distribution of recorded monthly earnings"})
    frequency = stats["residence_frequency"].query("statistic == 'count'").assign(category=lambda frame: frame.key.map(lambda key: key[0]))
    figure(report, section, graphs, "residence_frequency", frequency, "bar", {"category": "category", "value": "estimate", "ylabel": "Records", "reviewed_aggregate": True, "title": "Residence frequency"})
    corr = stats["correlation_matrix"]
    columns = cfg["additional_analyses"][1]["parameters"]["columns"]
    matrix = pd.DataFrame(np.nan, index=columns, columns=columns)
    for row in corr.itertuples():
        first, second = row.key
        matrix.loc[first, second] = matrix.loc[second, first] = row.estimate
    figure(report, section, graphs, "correlation_heatmap", matrix, "heatmap", {"columns": columns, "reviewed_aggregate": True, "title": "Pairwise correlation estimates"})
    coefficients = stats["earnings_model"].query("statistic == 'coefficient'").assign(term=lambda frame: frame.key.map(str))
    figure(report, section, graphs, "earnings_coefficients", coefficients, "coefficient", {"category": "term", "reviewed_aggregate": True, "title": "Earnings regression coefficients and confidence intervals"})
    report_set(output, "statistical_public", report)
    reports.append(report)
    internal = Report("Internal statistical analysis", mode="internal", configurations={"analyses": specs})
    section = add_statistical_report(internal, stats, specifications=specs)
    figure(internal, section, graphs, "earnings_box_internal", original, "box", {"x": "monthly_earnings", "numerical": ["monthly_earnings"], "title": "Recorded earnings box plot"})
    figure(internal, section, graphs, "earnings_scatter_internal", original, "scatter", {"x": "hours_worked", "y": "monthly_earnings", "numerical": ["hours_worked", "monthly_earnings"], "title": "Recorded hours and earnings"})
    report_set(output, "statistical_internal", internal)

    design_config = read_json(EXAMPLES / "synthetic_survey_design.json")
    sample = pd.read_csv(DATA / "survey_design_demo/sample.csv")
    survey_spec = design_config["analyses"][0]
    weighted = run_survey_analysis(sample, design_config["design"], survey_spec)
    weighted_mean = float((sample.income * sample.sampling_weight).sum() / sample.sampling_weight.sum())
    assert np.isclose(weighted.estimate.iloc[0], weighted_mean)
    recorded = table("survey_design_demo", "survey_estimates")
    reference = recorded.query("analysis_id == 'income_mean'")
    for key in ("estimate", "standard_error", "weighted_denominator", "ci_lower", "ci_upper"):
        np.testing.assert_allclose(weighted[key], reference[key])
    survey_tables = {"Survey estimators": recorded, "Design diagnostics": table("survey_design_demo", "design_summary"),
                     "Weight diagnostics and Kish ESS": table("survey_design_demo", "weight_diagnostics"), "Estimator-specific design effect": table("survey_design_demo", "income_design_effect")}
    survey_report = Report("Survey-design analysis", description="Independent fictional probability sample")
    section = add_statistical_report(survey_report, survey_tables, public_tables=list(survey_tables), specifications=design_config["analyses"], public_config=True, notes=["Sampling-weighted estimates with first-stage stratified SRSWOR inference. Kish effective sample size and estimator-specific design effect use different definitions."])
    survey_report.add_table(section, "Selected survey design configuration", pd.DataFrame([design_config["design"]]), public=True)
    figure(survey_report, section, graphs, "weighted_income", sample, "weighted_histogram", {"x": "income", "weight": "sampling_weight", "numerical": ["income"], "bins": cfg["weighted_income_bins"], "xlabel": "Income (fictional currency)", "title": "Weighted income distribution"})
    report_set(output, "survey_public", survey_report)
    reports.append(survey_report)

    disclosure_cfg = read_json(EXAMPLES / "synthetic_generalization.json")
    risk_results, utility_results, readiness_results = {}, {}, {}
    for k in cfg["candidate_thresholds"]:
        risk = disclosure_evidence(k)
        utility = utility_evidence(k)
        risk_results[k], utility_results[k] = risk, utility
        candidate = pd.read_csv(DATA / f"anonymization_demo/candidates/k{k}_incomplete_candidate.csv")
        sizes = candidate.groupby(disclosure_cfg["quasi_identifiers"], dropna=False, observed=True).size()
        independently_below = int(sizes[sizes < k].sum())
        assert independently_below == risk["status"]["below_k"]
        assert risk["status"]["candidate_status"] == "incomplete_candidate"
        expected_columns = [column for column in original if column not in disclosure_cfg["direct_identifiers"] + disclosure_cfg["remove_columns"]]
        assert candidate.columns.tolist() == expected_columns and len(candidate) == len(original)
        workflow_config = {**disclosure_cfg, "k": k, "suppression": {**disclosure_cfg["suppression"], "max_cells": disclosure_cfg["candidate_budget"]}}
        for mode in ("internal", "public"):
            report = Report(f"Disclosure and anonymization (k={k})", mode=mode, configurations={"workflow": workflow_config})
            section = add_disclosure_report(report, risk, workflow_config, public_variables=variables)
            counts = risk["internal"]["comparison"]["summary"].query("cohort == 'available' and missing_policy == 'exact_pattern'")
            figure(report, section, graphs, f"risk_k{k}_{mode}", counts, "bar", {"category": "stage", "value": "below_k_count", "reviewed_aggregate": True, "ylabel": f"Records below k={k}", "title": f"Exact-pattern disclosure targets (k={k})"})
            report_set(output, f"disclosure_k{k}_{mode}", report)
            if mode == "public": reports.append(report)
        utility["survey_analyses"] = table("survey_design_demo", "anonymized_utility")
        utility["survey_distributions"] = table("survey_design_demo", "anonymized_distributions")
        utility["survey_subgroups"] = table("survey_design_demo", "anonymized_subgroups")
        report = Report(f"Analytical utility (k={k})")
        section = add_utility_report(report, utility, public_tables=["structural_variables", "distribution_summary", "distribution_categories", "analyses", "subgroups", "distribution_tolerances", "privacy", "raw_analyses", "survey_analyses", "survey_distributions", "survey_subgroups"], notes=["Unweighted comparisons concern the SSES candidate; weighted comparisons concern the separate Phase 8 sampling demonstration and must not be combined as a single estimand."])
        figure(report, section, graphs, f"retention_k{k}", utility["subgroups"], "bar", {"category": "group", "value": "retention_percent", "ylabel": "Retained membership (%)", "reviewed_aggregate": True, "title": f"Subgroup retention (k={k})"})
        distributions = utility["distributions"]["categories"].query("variable == 'district'")
        grouped = distributions.melt(id_vars="category", value_vars=["proportion_before", "proportion_after"], var_name="stage", value_name="estimate")
        figure(report, section, graphs, f"distribution_k{k}", grouped, "grouped", {"category": "category", "group": "stage", "ylabel": "Share of records", "reviewed_aggregate": True, "title": "Harmonized geographic distribution"})
        comparisons = utility["analyses"]
        indicators = comparisons.query("statistic == 'proportion'").copy()
        if not indicators.empty:
            indicators["category"] = indicators.analysis_id + " " + indicators.key
            grouped = indicators.melt(id_vars="category", value_vars=["estimate_before", "estimate_after"], var_name="stage", value_name="estimate")
            figure(report, section, graphs, f"indicators_k{k}", grouped, "grouped", {"category": "category", "group": "stage", "ylabel": "Proportion", "reviewed_aggregate": True, "title": "Indicator comparison"})
        coefficients = comparisons.query("statistic == 'coefficient'")
        if not coefficients.empty:
            sides = [coefficients[["key", f"estimate_{side}", f"ci_lower_{side}", f"ci_upper_{side}"]].rename(columns={f"{field}_{side}": field for field in ("estimate", "ci_lower", "ci_upper")}).assign(term=lambda frame: frame.key + f" ({side})") for side in ("before", "after")]
            figure(report, section, graphs, f"coefficients_k{k}", pd.concat(sides, ignore_index=True), "coefficient", {"category": "term", "reviewed_aggregate": True, "title": "Coefficient comparison with reported uncertainty"})
        report_set(output, f"utility_k{k}_public", report)
        reports.append(report)
        evidence = {"below_k": independently_below, "max_below_l": int(risk["internal"]["sensitive_after"]["exact_pattern"]["summary"].below_l_records.max()),
                    "unmet_utility_tolerances": int(utility["analyses"].tolerance_status.eq("unmet").sum() + utility["distribution_tolerances"].status.eq("unmet").sum()),
                    "documentation_available": True, "candidate_schema_verified": True, "export_verified": True}
        readiness = assess_publication_readiness(ready_cfg, evidence, candidate_status=risk["status"]["candidate_status"])
        readiness_results[k] = readiness
        assert readiness["summary"]["review_status"] == "incomplete_candidate" and not readiness["summary"]["release_authorized"]
        report = Report(f"Publication readiness review (k={k})")
        add_readiness_report(report, readiness, include_public_explanations=True)
        report_set(output, f"readiness_k{k}_public", report)
        reports.append(report)

    consolidated = Report(cfg["title"], description="Local reporting demonstration using only fictional data and existing analytical evidence.")
    summary_section = consolidated.add_section("Candidate risk and utility overview", public=True, notes=["Separate metrics are presented for researcher review. Candidates are not ranked by a composite score."])
    cross = pd.DataFrame([{"candidate": f"k={k}", "below_k_count": risk_results[k]["status"]["below_k"], "suppressed_cells": risk_results[k]["status"]["newly_suppressed_cells"],
                           "unmet_utility_tolerances": int(utility_results[k]["analyses"].tolerance_status.eq("unmet").sum()+utility_results[k]["distribution_tolerances"].status.eq("unmet").sum()),
                           "review_status": readiness_results[k]["summary"]["review_status"]} for k in cfg["candidate_thresholds"]])
    consolidated.add_table(summary_section, "Risk and utility metrics", cross, public=True)
    consolidated.add_table(summary_section, "Dataset and configuration references", pd.DataFrame([
        {"version": "reference / corrupted / cleaned", "configuration": "synthetic_validation_rules.json; synthetic_cleaning_config.json"},
        {"version": "k3 and k5 incomplete candidates", "configuration": "synthetic_generalization.json; synthetic_utility_comparison.json"},
        {"version": "Phase 8 fictional sample", "configuration": "synthetic_survey_design.json"}]), public=True)
    figure(consolidated, summary_section, graphs, "risk_utility_comparison", cross, "scatter", {"x": "below_k_count", "y": "suppressed_cells", "numerical": ["below_k_count", "suppressed_cells"], "authorize_individual": True, "unit_label": "candidates", "xlabel": "Records below selected k", "ylabel": "Suppressed cells (structural utility loss)", "title": "Aggregate candidate risk and suppression trade-off"})
    for report in reports:
        offset = len(consolidated.sections)
        sections = copy.deepcopy(report.sections)
        for section in sections:
            if section["parent"] is not None:
                section["parent"] += offset
        consolidated.sections.extend(sections)
    report_set(output, "consolidated_public", consolidated, cfg["formats"])
    manifest, reproduced = build_package(output, cfg, survey_report, sample, design_config["design"], survey_spec, weighted)
    assert source_hashes() == hashes
    write_json(output / "source_checksums.json", hashes)
    summary = {"source_files_verified": len(hashes), "source_unchanged": True, "quality_failed_checks": int(quality["validation"]["summary"].failed.sum()),
               "cleaning": overview.to_dict("records"), "cleaning_tolerances": cleaning["tolerances"].to_dict("records"),
               "candidate_results": cross.to_dict("records"), "readiness": {str(k): result["summary"] for k, result in readiness_results.items()},
               "weighted_income_mean": weighted_mean, "weighted_income_se": float(weighted.standard_error.iloc[0]), "weighted_denominator": float(weighted.weighted_denominator.iloc[0]),
               "package_files": len(manifest["included"]) + 1, "reproduced_weighted_mean": float(reproduced.estimate.iloc[0]), "package_tasks_verified": 3,
               "reports": sorted(path.name for path in output.glob("*.html")), "figures": len(list(graphs.glob("*.png")))}
    write_json(output / "summary.json", summary)
    print(json.dumps(json_value(summary), indent=2))
    return summary


if __name__ == "__main__":
    main()
