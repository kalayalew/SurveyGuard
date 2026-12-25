"""Structured local reports and format-specific rendering."""

import base64
import html
import importlib.metadata
import json
import math
import os
import platform
import re
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .data_io import _formula_like


def json_value(value):
    """Convert analytical scalars and nested results without losing labels."""
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_value(item) for item in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return str(value)
    raise TypeError(f"Unsupported report value type: {type(value).__name__}")


def software_versions():
    packages = ("pandas", "numpy", "scipy", "statsmodels", "matplotlib", "openpyxl", "pyarrow", "pyreadstat")
    versions = {"python": platform.python_version()}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    return versions


def _text(value):
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _spreadsheet(value):
    value = _text(value) if isinstance(value, (dict, list)) else value
    return "'" + value if _formula_like(value) else value


def _escape(value):
    return html.escape(_text(value), quote=True)


def _markdown(value):
    # Escape punctuation before rendering so user-supplied links and markup stay text.
    return re.sub(r"([\\`*_{}\[\]()#+.!|>~-])", r"\\\1", _escape(value)).replace("\n", " ")


@dataclass
class Report:
    title: str
    description: str = ""
    mode: str = "public"
    project: dict = field(default_factory=dict)
    dataset_versions: dict = field(default_factory=dict)
    configurations: dict = field(default_factory=dict)
    sections: list = field(default_factory=list, init=False)

    def __post_init__(self):
        if self.mode not in ("internal", "public") or not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("Specify a title and internal or public report mode.")
        self.project = json_value(self.project) if self.mode == "internal" else {}
        self.dataset_versions = json_value(self.dataset_versions) if self.mode == "internal" else {}
        self.configurations = json_value(self.configurations) if self.mode == "internal" else {}

    def add_section(self, title, *, notes=(), warnings=(), commentary=(), parent=None, public=False):
        if self.mode == "public" and not public:
            return None
        if parent is not None and parent not in range(len(self.sections)):
            raise ValueError("Unknown parent section.")
        section = {"title": str(title), "parent": parent, "notes": list(map(str, notes)),
                   "warnings": list(map(str, warnings)), "commentary": list(map(str, commentary)), "tables": [], "figures": []}
        self.sections.append(section)
        return len(self.sections) - 1

    def add_table(self, section, title, table, *, public=False, caption=""):
        if section is None or (self.mode == "public" and not public):
            return
        if not isinstance(table, pd.DataFrame) or not table.columns.is_unique:
            raise ValueError("Report tables require a DataFrame with unique columns.")
        # Public callers explicitly select reviewed aggregates. Known internal fields are rejected as a second check.
        if self.mode == "public" and any(_private_field(column) for column in table):
            raise ValueError("Public tables cannot include internal record-level fields.")
        columns = [str(column) for column in table]
        if len(set(columns)) != len(columns):
            raise ValueError("Table column names must remain unique when rendered.")
        self.sections[section]["tables"].append({"title": str(title), "caption": str(caption), "columns": columns,
                                                "rows": [json_value(list(row)) for row in table.itertuples(index=False, name=None)]})

    def add_figure(self, section, title, png, *, public=False, caption=""):
        if section is None or (self.mode == "public" and not public):
            return
        if not isinstance(png, bytes) or not png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Embedded figures must be PNG bytes.")
        self.sections[section]["figures"].append({"title": str(title), "caption": str(caption),
                                                 "png_base64": base64.b64encode(png).decode("ascii")})

    def document(self):
        return json_value({"title": self.title, "description": self.description, "mode": self.mode,
                           "project": self.project, "dataset_versions": self.dataset_versions,
                           "configurations": self.configurations, "software": software_versions(), "sections": self.sections})


def _private_field(column):
    name = str(column).lower()
    safe_ids = {"analysis_id", "rule_id", "operation_id", "criterion_id", "version_id"}
    return (name in {"record_ref", "record_reference", "row_reference", "row_position", "row_positions", "origins", "observed_value",
                    "original_value", "replacement_value", "corrupted_value", "suppression_mask", "missing_identifier_positions", "id"}
            or name.endswith("_record_ref") or (name.endswith("_id") and name not in safe_ids))


def _html_document(document):
    esc = _escape
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
             '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; style-src \'unsafe-inline\'; base-uri \'none\'; form-action \'none\'">',
             f"<title>{esc(document['title'])}</title>",
             '<style>body{font:16px system-ui,sans-serif;color:#203044;background:#f6f8fa;margin:0}main{max-width:1180px;margin:auto;padding:36px}h1,h2,h3{color:#17375b}section{padding:18px;background:white;margin:20px 0;border:1px solid #d8e0e8;border-radius:6px}.table{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:7px 10px;border-bottom:1px solid #d8e0e8;text-align:left;vertical-align:top}th{background:#eaf0f6}tr:nth-child(even){background:#f7f9fb}img{max-width:100%;height:auto}figcaption,caption{color:#40536a;text-align:left;padding:6px}pre{white-space:pre-wrap;overflow-wrap:anywhere}.warning{color:#77420b}</style></head><body><main>',
             f"<h1>{esc(document['title'])}</h1><p>{esc(document['description'])}</p><p>Report mode: {esc(document['mode'])}</p>"]
    for field_name in ("project", "dataset_versions", "configurations", "software"):
        if document[field_name]:
            parts.append(f"<details><summary>{esc(field_name.replace('_', ' ').title())}</summary><pre>{esc(document[field_name])}</pre></details>")
    for section in document["sections"]:
        tag = "h2" if section["parent"] is None else "h3"
        parts.append(f"<section><{tag}>{esc(section['title'])}</{tag}>")
        for kind in ("notes", "warnings", "commentary"):
            for note in section[kind]:
                parts.append(f'<p class="{kind.rstrip("s")}">{esc(note)}</p>')
        for table in section["tables"]:
            parts.append(f"<h3>{esc(table['title'])}</h3><div class=\"table\"><table><caption>{esc(table['caption'])}</caption><thead><tr>" + "".join(f"<th scope=\"col\">{esc(column)}</th>" for column in table["columns"]) + "</tr></thead><tbody>")
            for row in table["rows"]:
                parts.append("<tr>" + "".join(f"<td>{esc(value)}</td>" for value in row) + "</tr>")
            parts.append("</tbody></table></div>")
        for figure in section["figures"]:
            parts.append(f'<figure><img alt="{esc(figure["title"])}" src="data:image/png;base64,{figure["png_base64"]}"><figcaption>{esc(figure["title"])}. {esc(figure["caption"])}</figcaption></figure>')
        parts.append("</section>")
    return "\n".join(parts + ["</main></body></html>\n"])


def _markdown_document(document):
    md = _markdown
    lines = [f"# {md(document['title'])}", "", md(document["description"]), "", f"Report mode: {md(document['mode'])}", ""]
    for key in ("project", "dataset_versions", "configurations", "software"):
        if document[key]:
            lines.extend([f"## {key.replace('_', ' ').title()}", "", md(document[key]), ""])
    for section in document["sections"]:
        lines.extend([f"{'##' if section['parent'] is None else '###'} {md(section['title'])}", ""])
        for kind in ("notes", "warnings", "commentary"):
            lines.extend([f"- {md(note)}" for note in section[kind]])
        for table in section["tables"]:
            lines.extend(["", f"#### {md(table['title'])}", "", md(table["caption"]), "",
                          "| " + " | ".join(map(md, table["columns"])) + " |",
                          "| " + " | ".join(["---"] * len(table["columns"])) + " |"])
            lines.extend("| " + " | ".join(map(md, row)) + " |" for row in table["rows"])
        for figure in section["figures"]:
            lines.extend(["", f"![{md(figure['title'])}](data:image/png;base64,{figure['png_base64']})", md(figure["caption"])])
        lines.append("")
    return "\n".join(lines)


def _tables(document):
    return [(section["title"], table) for section in document["sections"] for table in section["tables"]]


def export_report(report, path, *, format=None, overwrite=False):
    """Render a report to HTML, Markdown, JSON, XLSX or a directory of CSV tables."""
    if "://" in str(path):
        raise ValueError("Reports require local output paths.")
    path = Path(path)
    kind = format or {".html": "html", ".md": "markdown", ".json": "json", ".xlsx": "excel", ".csv": "csv"}.get(path.suffix.lower())
    if kind not in ("html", "markdown", "json", "excel", "csv"):
        raise ValueError("Unsupported report export format.")
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    document = report.document()
    if document["mode"] == "public" and any(_private_field(column) for _, table in _tables(document) for column in table["columns"]):
        raise ValueError("Public tables cannot include internal record-level fields.")
    if kind == "csv":
        path.mkdir(parents=True, exist_ok=True)
        expected = {"index.csv"} | {f"table_{number:03}.csv" for number in range(1, len(_tables(document))+1)}
        if any(child.name not in expected or child.is_symlink() or not child.is_file() for child in path.iterdir()):
            raise ValueError("CSV output directory contains unlisted or unsafe entries; use a new directory.")
        index = []
        for number, (section, table) in enumerate(_tables(document), 1):
            filename = f"table_{number:03}.csv"
            frame = pd.DataFrame([[_spreadsheet(value) for value in row] for row in table["rows"]], columns=[_spreadsheet(column) for column in table["columns"]])
            frame.to_csv(path / filename, index=False)
            index.append({"file": filename, "section": _spreadsheet(section), "title": _spreadsheet(table["title"]), "caption": _spreadsheet(table["caption"])})
        pd.DataFrame(index, columns=["file", "section", "title", "caption"]).to_csv(path / "index.csv", index=False)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        if kind == "excel":
            from openpyxl import Workbook
            from openpyxl.styles import Font
            workbook = Workbook()
            summary = workbook.active
            summary.title = "Report"
            def append(sheet, row):
                cells = [_text(value) if isinstance(value, (dict, list)) else value for value in row]
                long_cells = [(column, value) for column, value in enumerate(cells) if isinstance(value, str) and len(value) > 32767]
                if long_cells and sheet != summary:
                    raise ValueError("Excel cell exceeds the 32,767-character limit; use JSON or HTML.")
                for column, value in long_cells:
                    cells[column] = f"Long text in continuation rows for field {column+1}"
                sheet.append(cells)
                for cell in sheet[sheet.max_row]:
                    if isinstance(cell.value, str):
                        cell.data_type = "s"
                for column, value in long_cells:
                    for start in range(0, len(value), 32000):
                        append(sheet, [f"Field {column+1}, continuation {start//32000+1}", value[start:start+32000]])
            for row in (("Title", document["title"]), ("Description", document["description"]), ("Mode", document["mode"]),
                        ("Software", document["software"]), ("Project", document["project"]), ("Versions", document["dataset_versions"]), ("Configurations", document["configurations"])):
                append(summary, row)
            for section in document["sections"]:
                append(summary, ["Section", section["title"]])
                for name in ("notes", "warnings", "commentary"):
                    for note in section[name]:
                        append(summary, [name, note])
            for number, (section, table) in enumerate(_tables(document), 1):
                sheet = workbook.create_sheet(f"Table {number}")
                append(summary, [sheet.title, section, table["title"], table["caption"]])
                append(sheet, table["columns"])
                for cell in sheet[1]:
                    cell.font = Font(bold=True)
                for row in table["rows"]:
                    append(sheet, row)
                sheet.freeze_panes = "A2"
            workbook.save(temporary)
        else:
            output = _html_document(document) if kind == "html" else _markdown_document(document) if kind == "markdown" else json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False)
            temporary.write_text(output, encoding="utf-8")
        if overwrite:
            temporary.replace(path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _table_columns(table, columns):
    return table.loc[:, [column for column in columns if column in table]].copy()


def quality_results(data, *, rules=None, identifiers=(), outlier_specs=(), cardinality_min=50, cardinality_ratio=0.5):
    """Assemble quality evidence through the existing analytical functions."""
    from .data_quality import (dataset_dimensions, infer_variable_types, missing_values, distinct_values,
                               exact_duplicates, duplicate_identifiers, constant_variables, entirely_missing_variables, high_cardinality_variables)
    from .validation import validate
    from .outliers import detect_outliers

    profile = infer_variable_types(data).join(missing_values(data)).join(distinct_values(data)).reset_index(names="variable")
    duplicate_rows = []
    for index, result in enumerate([exact_duplicates(data), *(duplicate_identifiers(data, columns) for columns in identifiers)]):
        duplicate_rows.append({"check": "exact" if index == 0 else f"identifier {index}",
                               **{key: result[key] for key in ("group_count", "involved_count", "excess_count", "missing_identifier_count") if key in result}})
    checks = validate(data, rules) if rules is not None else None
    missing = []
    for column in data:
        blank = set(np.flatnonzero(data[column].isna()))
        structural, unexpected, unknown = set(), set(), set()
        if checks is not None:
            selected = checks["checks"].loc[checks["checks"].variable.eq(column)]
            structural = set(selected.loc[selected.rule_type.eq("skip") & selected.status.eq("passed"), "row_position"]) & blank
            unexpected = set(selected.loc[selected.rule_type.isin(["required", "conditional_required"]) & selected.status.eq("failed"), "row_position"]) & blank
            unknown = set(selected.loc[selected.rule_type.isin(["skip", "conditional_required"]) & selected.status.eq("unevaluable"), "row_position"]) & blank
        conflict = structural & unexpected
        structural -= conflict
        unexpected -= conflict
        unknown = (unknown | conflict) - structural - unexpected
        missing.append({"variable": column, "missing": len(blank), "structural": len(structural), "unexpected_required": len(unexpected),
                        "unevaluable": len(unknown), "unclassified": len(blank - structural - unexpected - unknown)})
    outliers = [detect_outliers(data, **spec)["summary"].assign(assessment=i + 1) for i, spec in enumerate(outlier_specs)]
    flags = {"constant": constant_variables(data), "entirely_missing": entirely_missing_variables(data),
             "high_cardinality": high_cardinality_variables(data, min_distinct=cardinality_min, min_ratio=cardinality_ratio)}
    return {"dimensions": dataset_dimensions(data), "profile": profile, "duplicates": pd.DataFrame(duplicate_rows), "variable_flags": flags,
            "missingness": pd.DataFrame(missing, columns=["variable", "missing", "structural", "unexpected_required", "unevaluable", "unclassified"]),
            "validation": checks, "outliers": pd.concat(outliers, ignore_index=True) if outliers else pd.DataFrame()}


def add_quality_report(report, results, *, title="Data quality", public_variables=()):
    section = report.add_section(title, public=True, notes=["Missingness is observational. Structural and unexpected counts require explicit skip or required-response evidence. Unclassified blanks have no conclusive configured classification.",
        "Flags are detected findings. Statistical outliers are potential anomalies requiring review. Duplicate groups distinguish involved and excess records."])
    report.add_table(section, "Dimensions", pd.DataFrame([results["dimensions"]]), public=True)
    for key, label in (("profile", "Variable types and missingness"), ("missingness", "Missingness classification")):
        table = results[key]
        if report.mode == "public":
            table = table.loc[table.variable.isin(public_variables)]
        report.add_table(section, label, table, public=True)
    report.add_table(section, "Duplicate counts", results["duplicates"], public=True)
    if results["validation"] is not None:
        summary = results["validation"]["summary"]
        statuses = ["passed", "failed", "not_applicable", "unevaluable"]
        report.add_table(section, "Validation by rule type", summary.groupby("rule_type", sort=False)[statuses].sum().reset_index(), public=True,
                         caption="Units are rule-by-record checks; one record may violate several rules.")
        report.add_table(section, "Rule detail", summary, public=False)
    else:
        report.sections[section]["warnings"].append("No validation rules supplied.")
    if not results["outliers"].empty:
        table = results["outliers"]
        if report.mode == "public":
            table = table.loc[table.variable.isin(public_variables)].groupby(["assessment", "variable", "method", "threshold", "log_transform"], dropna=False, sort=False)[["observations", "assessed", "excluded", "unevaluable", "flagged"]].sum().reset_index()
        report.add_table(section, "Potential statistical anomalies", table, public=True)
    return section


def add_cleaning_report(report, assessment, *, title="Controlled cleaning", public_variables=()):
    """Render aggregate cleaning assessment evidence without raw correction values."""
    section = report.add_section(title, public=True, notes=["Operations are configured and authorized corrections or statistical substitutions. Resolving a validation violation does not establish recovery of the true response.",
        "Validation transitions include unresolved and newly introduced failures. Statistical flags remain potential anomalies."])
    report.add_table(section, "Dimensions", pd.DataFrame([{"stage": stage, **values} for stage, values in assessment["dimensions"].items()]), public=True)
    report.add_table(section, "Structural retention", pd.DataFrame([assessment["structural"]["summary"]]), public=True)
    operations = assessment["operation_summary"]
    safe = ["sequence", "operation", "affected_cells", "affected_records", "removed_records", "information_change", "imputation_method", "imputed_cells", "before_rows", "after_rows", "before_columns", "after_columns"]
    report.add_table(section, "Authorized operations", operations if report.mode == "internal" else _table_columns(operations, safe), public=True)
    for key, label in (("missingness", "Missingness changes"), ("outliers", "Potential anomaly changes")):
        table = assessment[key]
        if report.mode == "public" and "variable" in table:
            table = table.loc[table.variable.isin(public_variables)]
        report.add_table(section, label, table, public=True)
    duplicates = assessment["duplicates"]
    if report.mode == "public":
        duplicates = _table_columns(duplicates, ["stage", "group_count", "involved_count", "excess_count", "missing_identifier_count", "status"])
    report.add_table(section, "Duplicate comparison", duplicates, public=True)
    for key, label in (("validation_transitions", "Validation transitions"), ("tolerances", "Configured quality tolerances")):
        report.add_table(section, label, assessment[key], public=True)
    changes = assessment["structural"]["variables"]
    if report.mode == "public":
        changes = changes.loc[changes.original_variable.isin(public_variables) | changes.candidate_variable.isin(public_variables)]
    report.add_table(section, "Variable changes and removal", changes, public=True)
    return section


def add_statistical_report(report, tables, *, title="Statistical analysis", public_tables=(), notes=(), specifications=(), public_config=False):
    """Use estimator outputs unchanged; public aggregate tables require explicit selection."""
    section = report.add_section(title, public=True, notes=[
        "Estimation method, sample counts, weighted denominators, confidence intervals and underlying statuses are retained where supplied. Unweighted inference and supported design-adjusted inference have different assumptions.",
        "Descriptive associations and model coefficients do not establish causation.", *notes])
    for name, table in tables.items():
        report.add_table(section, name, table, public=name in public_tables)
    if specifications:
        configs = pd.DataFrame([{"analysis_id": spec.get("id", spec["type"]), "type": spec["type"],
                                 "parameters": spec.get("parameters", {}), "applicability": spec.get("when")} for spec in specifications])
        report.add_table(section, "Analytical specifications", configs, public=public_config)
        references = [{"analysis_id": spec.get("id", spec["type"]), "variable": name, "reference_category": levels[0]}
                      for spec in specifications for name, levels in (spec.get("parameters", {}).get("categorical") or {}).items() if levels]
        if references:
            report.add_table(section, "Model reference categories", pd.DataFrame(references), public=public_config)
    return section


def add_disclosure_report(report, result, config, *, title="Disclosure risk and anonymization", public_variables=()):
    """Consume workflow summaries, never record-level classes or suppression masks."""
    section = report.add_section(title, public=True, notes=[
        "The selected quasi-identifiers and thresholds define the assessment scope. Reciprocal class sizes are sample-based proxies, not population reidentification probabilities.",
        "Exact-pattern and complete-case k-anonymity results use different assessed denominators. Suppression-aware compatibility is a separate diagnostic; compatible sets are not equivalence classes.",
        "K-anonymity and sensitive-attribute diversity or concentration checks cover selected risks. Contextual and institutional release review remains necessary."])
    status = result["status"]
    report.add_table(section, "Candidate status", pd.DataFrame([{key: status[key] for key in ("k", "target_met", "candidate_status", "below_k") if key in status}]), public=True)
    if status.get("candidate_status") == "incomplete_candidate":
        report.sections[section]["warnings"].append("Incomplete candidate: the selected exact-pattern k target remains unmet.")
    qis = config["quasi_identifiers"]
    suppression_config = config.get("suppression") or {}
    protected = suppression_config.get("protected", [])
    def visible(columns):
        return columns if report.mode == "internal" else [column for column in columns if column in public_variables]
    report.add_table(section, "Confirmed assessment configuration", pd.DataFrame([{
        "k": config["k"], "qi_count": len(qis), "quasi_identifiers": visible(qis), "suppression_budget": suppression_config.get("max_cells"),
        "protected_count": len(protected), "protected_variables": visible(protected), "l": config.get("sensitive", {}).get("l"),
        "concentration_threshold": config.get("sensitive", {}).get("concentration_threshold")}]), public=True)
    internal = result["internal"]
    comparison = internal["comparison"]
    safe_fields = {
        "summary": ["missing_policy", "k", "total_records", "assessed_records", "incomplete_records", "excluded_records", "class_count", "sample_unique_count", "sample_unique_percent", "below_k_count", "below_k_percent", "average_sample_risk_proxy", "maximum_sample_risk_proxy", "meets_k_among_assessed", "cohort", "stage"],
        "distribution": ["class_size", "class_count", "record_count", "cohort", "stage", "missing_policy"],
        "transformations": ["variable", "operation", "changed_cells", "affected_records", "unmatched_records"],
        "missingness": ["original_variable", "transformed_variable", "original_missing", "transformed_missing", "missing_change", "original_missing_percent", "transformed_missing_percent", "suppressed_cells"],
    }
    for name, fields in safe_fields.items():
        table = comparison.get(name)
        if isinstance(table, pd.DataFrame):
            table = _table_columns(table, fields)
            if report.mode == "public" and name in ("transformations", "missingness"):
                column = "variable" if name == "transformations" else "original_variable"
                table = table.loc[table[column].isin(public_variables)]
            report.add_table(section, name.replace("_", " ").title(), table, public=True)
    compatibility = comparison.get("compatibility")
    if isinstance(compatibility, dict) and isinstance(compatibility.get("summary"), pd.DataFrame):
        report.add_table(section, "Suppression-aware compatibility diagnostic", _table_columns(compatibility["summary"], ["diagnostic", "records", "incomplete_records", "missingness_patterns", "minimum_compatibility_count", "maximum_compatibility_count", "k", "wildcard_below_k", "visible_pattern_below_k"]), public=True)
    suppression = internal.get("suppression")
    if suppression is not None:
        fields = ["newly_suppressed_cells", "eligible_observed_cells", "suppression_percent", "affected_records", "affected_percent", "below_k_before", "below_k_after", "iterations", "stopping_reason"]
        report.add_table(section, "Suppression totals", pd.DataFrame([{key: suppression["summary"][key] for key in fields if key in suppression["summary"]}]), public=True)
        table = _table_columns(suppression["by_variable"], ["variable", "eligible_observed_cells", "suppressed_cells", "suppression_percent", "missing_before", "missing_after"])
        if report.mode == "public":
            table = table.loc[table.variable.isin(public_variables)]
        report.add_table(section, "Suppression by variable", table, public=True)
    for stage in ("before", "after"):
        for policy, evidence in internal.get(f"sensitive_{stage}", {}).items():
            table = evidence["summary"]
            if report.mode == "public":
                table = table.loc[table.sensitive_attribute.isin(public_variables)]
            report.add_table(section, f"Sensitive attribute diagnostics — {stage}, {policy}", table, public=True)
    return section


def add_utility_report(report, results, *, title="Analytical utility", public_tables=(), notes=()):
    """Render aligned comparison evidence; each detailed public table requires review."""
    section = report.add_section(title, public=True, notes=[
        "Comparison statuses identify unavailable or incompatible estimates. Available-case changes can reflect both composition and changed retained values; verified common-sample comparisons isolate changes on the common eligible records.",
        "Weighted comparisons retain design-specific denominators and uncertainty where available. Tolerances are researcher-selected and apply to individual metrics; no composite utility score or candidate ranking is calculated.", *notes])
    for name in ("structural", "harmonization"):
        if name in results:
            structure = results[name]
            report.add_table(section, f"{name.title()} summary", pd.DataFrame([structure["summary"]]), public=True)
            report.add_table(section, f"{name.title()} variables", structure["variables"], public=f"{name}_variables" in public_tables)
    distributions = results.get("distributions", {})
    tables = {"distribution_summary": distributions.get("summary"), "distribution_categories": distributions.get("categories"),
              **{name: results.get(name) for name in ("analyses", "subgroups", "distribution_tolerances", "privacy", "survey_analyses", "survey_distributions", "survey_subgroups", "raw_analyses")}}
    for name, table in tables.items():
        if isinstance(table, pd.DataFrame):
            report.add_table(section, name.replace("_", " ").title(), table, public=name in public_tables)
    # Unmet and unavailable counts remain visible even when detailed rows are not authorized.
    counts = []
    for source, field_name in (("analyses", "comparison_status"), ("analyses", "tolerance_status"),
                               ("distribution_tolerances", "status"), ("survey_analyses", "comparison_status"), ("raw_analyses", "comparison_status")):
        table = tables.get(source)
        if isinstance(table, pd.DataFrame) and field_name in table:
            for status, count in table[field_name].fillna("unspecified").value_counts(sort=False).items():
                counts.append({"evidence": source, "classification": field_name, "status": status, "count": int(count)})
    report.add_table(section, "Comparison and tolerance status counts", pd.DataFrame(counts, columns=["evidence", "classification", "status", "count"]), public=True)
    return section
