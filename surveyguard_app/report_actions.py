"""Assemble report and package content from explicitly selected session evidence."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from surveyguard.cleaning import cleaning_assessment
from surveyguard.data_dictionary import generate_dictionary
from surveyguard.reporting import (Report, add_quality_report, add_cleaning_report, add_statistical_report,
                                   add_disclosure_report, add_utility_report, export_report)
from surveyguard.publication_readiness import add_readiness_report
from surveyguard.reproducibility import create_research_package, run_package_workflow, verify_package
from .common import archive_directory
from .state import ROOT


REPORTABLE = {"quality", "outliers", "cleaning_assessment", "descriptive", "statistical", "survey", "design_validation", "design_effect", "disclosure", "utility", "privacy_utility", "readiness"}


def available_evidence(ws, version):
    names = [name for name in ws.results.get(version, {}) if name in REPORTABLE or name.endswith("_figure") or name == "missingness_chart"]
    saved = ws.audits.get(version)
    if saved and saved["operation"] in ("cleaning", "anonymization"):
        names.append(f"executed_{saved['operation']}")
    return names


def build_report(ws, config):
    version, mode = config["version"], config["mode"]
    selections = config["selections"]
    reviewed = config["reviewed"]
    if mode == "public" and not reviewed:
        raise ValueError("Public report content requires explicit researcher review.")
    entries = ws.results.get(version, {})
    report = Report(config["title"], description=config.get("description", ""), mode=mode,
                    dataset_versions={version: ws.store.manifest(version)}, configurations={name: entries[name]["configuration"] for name in selections if name in entries and not name.endswith("figure")})
    overview = report.add_section("Dataset overview", public=True, commentary=[config["commentary"]] if config.get("commentary") else [],
                                  notes=["Release decisions require contextual disclosure and institutional review."])
    manifest = ws.versions[version]
    report.add_table(overview, "Dataset version", pd.DataFrame([{key: manifest.get(key) for key in ("version_id", "kind", "rows", "columns", "candidate_status")}]), public=True)
    public_variables = config.get("public_variables", [])
    for name in selections:
        if name not in available_evidence(ws, version):
            raise ValueError(f"Selected evidence is unavailable for this version: {name}.")
        entry = entries.get(name)
        result = entry["result"] if entry else None
        if name == "quality":
            add_quality_report(report, result, public_variables=public_variables)
        elif name == "cleaning_assessment":
            add_cleaning_report(report, result, public_variables=public_variables)
        elif name == "executed_cleaning":
            saved = ws.audits[version]
            parent = ws.datasets[manifest["parents"][0]]
            evaluation = cleaning_assessment(parent.data, saved["result"]["audit"], {})
            add_cleaning_report(report, evaluation, public_variables=public_variables)
        elif name == "executed_anonymization":
            saved = ws.audits[version]
            add_disclosure_report(report, saved["result"], saved["configuration"], public_variables=public_variables)
        elif name in ("descriptive", "statistical", "survey"):
            add_statistical_report(report, {name.title(): result}, public_tables=[name.title()], specifications=[entry["configuration"]["specification"]], public_config=reviewed)
        elif name == "design_validation":
            tables = {"Design diagnostics": pd.DataFrame([result["diagnostics"]]), "Weight diagnostics": pd.DataFrame([result["weights"]]) if isinstance(result["weights"], dict) else result["weights"]}
            add_statistical_report(report, tables, title="Survey design diagnostics", public_tables=list(tables))
        elif name == "outliers":
            section = report.add_section("Potential outliers", public=True, notes=["Statistical flags require review."])
            table = result["summary"]
            if mode == "public":
                table = table.loc[table.variable.isin(public_variables)].groupby(["variable", "method", "threshold", "log_transform"], dropna=False, sort=False)[["observations", "assessed", "excluded", "unevaluable", "flagged"]].sum().reset_index()
            report.add_table(section, "Summary", table, public=True)
        elif name == "disclosure":
            section = report.add_section("Disclosure risk", public=True, notes=["Reciprocal class sizes are sample-based proxies. Contextual review remains necessary."])
            report.add_table(section, "Sample risk summary", result["summary"], public=True)
            report.add_table(section, "Class size distribution", result["distribution"], public=True)
            if "sensitive" in result:
                report.add_table(section, "Sensitive attribute summary", result["sensitive"]["summary"].loc[lambda frame: frame.sensitive_attribute.isin(public_variables)] if mode == "public" else result["sensitive"]["summary"], public=True)
        elif name == "utility":
            comparison = entry["configuration"]
            add_utility_report(report, result, public_tables=["structural_variables", "distribution_summary", "distribution_categories", "analyses", "subgroups", "distribution_tolerances", "survey_subgroups"], notes=[f"Comparison baseline {comparison['original']}; candidate {comparison['candidate']}."])
        elif name == "readiness":
            add_readiness_report(report, result)
        elif name.endswith("_figure") or name == "missingness_chart":
            if mode == "public" and entry["configuration"].get("mode") != "public":
                report.sections[overview]["warnings"].append(f"Figure {name} is internal and was excluded from public rendering.")
            else:
                report.add_figure(overview, name.replace("_", " ").title(), result["png"], caption=result["caption"], public=True)
        else:
            section = report.add_section(name.replace("_", " ").title(), public=True)
            report.add_table(section, "Selected aggregate evidence", result if isinstance(result, pd.DataFrame) else pd.DataFrame([result]), public=True)
    return report


def report_bytes(ws, report, format):
    suffix = {"html": "html", "markdown": "md", "excel": "xlsx", "json": "json", "csv": "zip"}[format]
    with TemporaryDirectory(dir=ws.path) as directory:
        path = Path(directory) / ("tables" if format == "csv" else f"report.{suffix}")
        export_report(report, path, format=format)
        return {"bytes": archive_directory(path) if format == "csv" else path.read_bytes(), "filename": f"report.{suffix}"}


def readiness_evidence(ws, version):
    evidence = {}
    saved = ws.audits.get(version)
    if saved and saved["operation"] == "anonymization":
        result = saved["result"]
        evidence["below_k"] = result["status"]["below_k"]
        attributes = result["internal"]["sensitive_after"]["exact_pattern"]["summary"]
        if len(attributes):
            evidence["max_below_l"] = int(attributes.below_l_records.max())
    for entries in ws.results.values():
        entry = entries.get("utility")
        if entry and entry["configuration"]["candidate"] == version:
            result = entry["result"]
            statuses = pd.concat([result["analyses"].get("tolerance_status", pd.Series(dtype=str)), result["distribution_tolerances"].get("status", pd.Series(dtype=str))])
            if statuses.isin(["met", "unmet"]).any():
                evidence["unmet_utility_tolerances"] = int(statuses.eq("unmet").sum())
    quality = ws.result("quality", version=version)
    if quality and quality["result"]["validation"] is not None:
        evidence["candidate_validation_failures"] = int(quality["result"]["validation"]["summary"].failed.sum())
    return evidence


def package_parts(ws, config, report=None):
    version = config["version"]
    entries = ws.results.get(version, {})
    dataset = ws.datasets[version]
    components, tasks = [], []
    def add(path, kind, content, **extra):
        components.append({"path": path, "kind": kind, "content": content, "reviewed": True, **extra})
    input_path = "inputs/dataset.parquet"
    for kind in config["tasks"]:
        task = {"id": kind, "kind": "profile" if kind == "profile" else "analysis" if kind in ("descriptive", "statistical") else "survey" if kind == "survey" else "validation", "input": input_path}
        if kind in ("descriptive", "statistical", "survey"):
            entry = entries[kind]
            add(f"config/{kind}.json", "analysis_config", entry["configuration"]["specification"])
            task["config"] = f"config/{kind}.json"
            if kind == "survey":
                add("config/design.json", "survey_design_config", entry["configuration"]["design"])
                task["design"] = "config/design.json"
            if "Aggregate result tables" in config["components"]:
                add(f"results/{kind}.csv", "result_table", entry["result"])
        elif kind == "validation":
            add("config/validation.json", "validation_config", entries["quality"]["configuration"]["rules"])
            task["config"] = "config/validation.json"
        tasks.append(task)
    if config["include_data"]:
        add(input_path, "dataset", dataset.data[config["columns"]], data_license=config["data_license"])
    if "Reviewed metadata" in config["components"]:
        add("config/metadata.json", "metadata", config["metadata"])
    if "Version manifest" in config["components"]:
        add("reference/version.json", "version_manifest", ws.store.manifest(version))
    if "Methodology" in config["components"]:
        add("documentation/methodology.md", "methodology", (ROOT / "docs" / "reporting_and_reproducibility.md").read_text())
    if "Transformation configuration" in config["components"]:
        saved = ws.audits.get(version)
        if saved and saved["operation"] in ("cleaning", "anonymization"):
            add(f"reference/{saved['operation']}.json", f"{saved['operation']}_config", saved["configuration"])
    if "Reviewed public report" in config["components"] and report is not None and report.mode == "public":
        add("reports/report.html", "report", report)
    return components, {"tasks": tasks}


def build_package(ws, config, report=None):
    components, workflow = package_parts(ws, config, report)
    with TemporaryDirectory(dir=ws.path) as directory:
        package = Path(directory) / "research_package"
        manifest = create_research_package(package, components, workflow=workflow, include_data=config["include_data"])
        verify_package(package)
        replay = None
        if config.get("replay") and config["include_data"]:
            replay = run_package_workflow(package, Path(directory) / "reproduced")
        return {"manifest": manifest, "archive": archive_directory(package), "replay": replay}
