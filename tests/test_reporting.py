import json

import pandas as pd
import pytest

from surveyguard.reporting import Report, export_report


def test_report_formats_and_escaping(tmp_path):
    report = Report("<script>alert(1)</script>", mode="internal", project={"owner": "<img src=x>"})
    section = report.add_section("Table", notes=["[link](https://example.com)"])
    report.add_table(section, "Values", pd.DataFrame({"=header": ["=1+1", "<script>x</script>"], "count": [1, 2]}))
    for suffix in ("html", "md", "json", "xlsx"):
        path = tmp_path / f"report.{suffix}"
        export_report(report, path)
        assert path.exists()
    html = (tmp_path / "report.html").read_text()
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "default-src 'none'" in html
    from openpyxl import load_workbook
    workbook = load_workbook(tmp_path / "report.xlsx")
    assert workbook["Table 1"]["A1"].data_type == workbook["Table 1"]["A2"].data_type == "s"
    export_report(report, tmp_path / "csv", format="csv")
    assert pd.read_csv(tmp_path / "csv/table_001.csv").iloc[0, 0] == "'=1+1"
    assert json.loads((tmp_path / "report.json").read_text())["sections"][0]["tables"][0]["rows"][0][1] == 1
    with pytest.raises(ValueError, match="Unsupported"):
        export_report(report, tmp_path / "report.pdf")


def test_public_report_defaults_and_determinism(tmp_path):
    report = Report("Public", project={"secret": "PRIVATE"}, configurations={"secret": "PRIVATE"})
    assert report.add_section("PRIVATE") is None
    section = report.add_section("Aggregate", public=True)
    report.add_table(section, "Hidden", pd.DataFrame({"x": ["PRIVATE"]}))
    with pytest.raises(ValueError, match="internal"):
        report.add_table(section, "Internal", pd.DataFrame({"row_position": [3]}), public=True)
    report.add_table(section, "Summary", pd.DataFrame({"count": [2]}), public=True)
    first = export_report(report, tmp_path / "a.html")
    second = export_report(report, tmp_path / "b.html")
    assert first.read_bytes() == second.read_bytes()
    assert b"PRIVATE" not in first.read_bytes()
    empty = Report("Empty")
    assert export_report(empty, tmp_path / "empty.json").exists()


def test_quality_missingness_and_public_aggregates():
    from surveyguard.reporting import quality_results, add_quality_report
    data = pd.DataFrame({"id": ["SECRET", "SECRET", "OTHER"], "asked": [True, False, True], "value": [None, None, 5.]})
    rules = {"rules": [{"id": "skip", "type": "skip", "variable": "value", "description": "Skip", "when": {"column": "asked", "op": "eq", "value": True}},
                        {"id": "required", "type": "conditional_required", "variable": "value", "description": "Required", "when": {"column": "asked", "op": "eq", "value": True}}]}
    results = quality_results(data, rules=rules, identifiers=[["id"]])
    row = results["missingness"].set_index("variable").loc["value"]
    assert row.structural == row.unexpected_required == 1
    report = Report("Review")
    add_quality_report(report, results, public_variables=["value"])
    document = json.dumps(report.document())
    assert "SECRET" not in document and '"row_position"' not in document
    assert results["duplicates"].iloc[1].excess_count == 1


def test_cleaning_report_preserves_unmet_tolerance_without_audit():
    from surveyguard.cleaning import clean_data, cleaning_assessment
    from surveyguard.reporting import add_cleaning_report
    data = pd.DataFrame({"x": ["PRIVATE", "ok"]})
    result = clean_data(data, {"operations": [{"id": "remove", "type": "remove_records", "rows": [0], "reason": "PRIVATE"}]})
    assessment = cleaning_assessment(data, result, {"tolerances": {"removed_records": 0}})
    report = Report("Cleaning")
    add_cleaning_report(report, assessment, public_variables=["x"])
    document = json.dumps(report.document())
    assert "PRIVATE" not in document and "unmet" in document


def test_statistical_table_and_figures(tmp_path):
    from surveyguard.analysis import run_analysis
    from surveyguard.reporting import add_statistical_report
    from surveyguard.visualization import create_figure, export_figure
    data = pd.DataFrame({"x": [1., 2., 3., None], "y": [2., 4., 6., 8.], "w": [1., 2., 3., 4.]})
    result = run_analysis(data, {"type": "descriptive", "parameters": {"columns": ["x"]}})
    report = Report("Stats")
    add_statistical_report(report, {"Descriptive": result}, public_tables=["Descriptive"])
    table = report.document()["sections"][0]["tables"][0]
    assert any(row[table["columns"].index("estimate")] == 2 for row in table["rows"])
    config = {"x": "x", "numerical": ["x"], "bins": [0, 2, 4], "min_bin_records": 2}
    figure = create_figure(data, "histogram", config, mode="public")
    assert figure["available"] == 3 and "1 excluded" in figure["caption"]
    assert figure["png"].startswith(b"\x89PNG") and b"<svg" in figure["svg"]
    assert export_figure(figure, tmp_path / "figure.svg").exists()
    weighted = create_figure(data, "weighted_histogram", {**config, "weight": "w"})
    assert "Weighted denominator 6" in weighted["caption"]
    with pytest.raises(ValueError, match="authorization"):
        create_figure(data, "scatter", {"x": "x", "y": "y", "numerical": ["x", "y"]}, mode="public")
    with pytest.raises(ValueError, match="confirm"):
        create_figure(data, "box", {"x": "x"})
    empty = create_figure(data.iloc[:0], "histogram", {"x": "x", "numerical": ["x"]})
    assert empty["available"] == 0


def test_coefficient_missing_uncertainty_and_grouped():
    from surveyguard.visualization import create_figure
    table = pd.DataFrame({"term": ["a", "b"], "estimate": [1., None], "ci_lower": [None, None], "ci_upper": [None, None]})
    # Explicit numeric storage for all-missing uncertainty columns.
    table = table.astype({"ci_lower": "float64", "ci_upper": "float64"})
    result = create_figure(table, "coefficient", {"category": "term", "reviewed_aggregate": True}, mode="public")
    assert "0 reported confidence intervals" in result["caption"]
    groups = pd.DataFrame({"category": ["a", "a", "b", "b"], "stage": ["before", "after"]*2, "estimate": [1., 2., None, 3.]})
    assert create_figure(groups, "grouped", {"category": "category", "group": "stage"})["available"] == 3


def test_disclosure_public_excludes_class_and_mask_contents():
    from surveyguard.reporting import add_disclosure_report
    result = {"status": {"k": 3, "target_met": False, "below_k": 1, "candidate_status": "incomplete_candidate"},
              "internal": {"comparison": {"summary": pd.DataFrame({"k": [3], "below_k_count": [1], "PRIVATE": ["SECRET"]}),
                 "transformations": pd.DataFrame({"variable": ["age"], "operation": ["interval"], "row_positions": [(1, 2)]}),
                 "compatibility": {"summary": pd.DataFrame({"diagnostic": ["suppression_only_wildcard"], "wildcard_below_k": [1]}), "records": pd.DataFrame({"id": ["SECRET"]})}},
                 "suppression": {"summary": {"newly_suppressed_cells": 1}, "by_variable": pd.DataFrame({"variable": ["age"], "suppressed_cells": [1]}), "mask": pd.DataFrame({"SECRET": [True]})}}}
    report = Report("Risk")
    add_disclosure_report(report, result, {"quasi_identifiers": ["age"], "k": 3}, public_variables=["age"])
    document = json.dumps(report.document())
    assert "incomplete_candidate" in document and "suppression_only_wildcard" in document
    assert "SECRET" not in document and "row_positions" not in document


def test_utility_report_retains_comparison_status_and_common_values():
    from surveyguard.utility import compare_utility, structural_loss
    from surveyguard.reporting import add_utility_report
    before = pd.DataFrame({"x": [1., 2., 3.]})
    after = pd.DataFrame({"x": [1., 4.]})
    spec = [{"id": "mean", "type": "descriptive", "parameters": {"columns": ["x"]}}]
    result = compare_utility(before, after, spec, row_keys=([0, 1, 2], [0, 2]))
    result["tolerance_status"] = "unmet"
    report = Report("Utility")
    add_utility_report(report, {"structural": structural_loss(before, after, row_keys=([0, 1, 2], [0, 2])), "analyses": result}, public_tables=["analyses"])
    table = next(t for t in report.document()["sections"][0]["tables"] if t["title"] == "Analyses")
    rows = pd.DataFrame(table["rows"], columns=table["columns"])
    row = rows.loc[rows.statistic.eq("mean")].iloc[0]
    assert row.common_estimate_before == 2 and row.common_estimate_after == 2.5
    assert row.tolerance_status == "unmet"


def test_readiness_blockers_missing_evidence_and_human_review():
    from surveyguard.publication_readiness import assess_publication_readiness, add_readiness_report
    config = {"criteria": [
        {"id": "k", "domain": "disclosure_risk", "description": "Below k", "kind": "threshold", "operator": "le", "threshold": 0, "evidence": "below_k", "mandatory": True},
        {"id": "utility", "domain": "analytical_utility", "description": "Change", "kind": "threshold", "operator": "le", "threshold": 1, "evidence": "change", "blocker": True},
        {"id": "approval", "domain": "institutional_approval", "description": "Review", "kind": "human", "evidence": "approval", "mandatory": True},
    ]}
    result = assess_publication_readiness(config, {"below_k": 7}, candidate_status="incomplete_candidate")
    table = result["criteria"].set_index("criterion_id")
    assert table.at["k", "status"] == "unmet" and table.at["k", "blocking"]
    assert table.at["utility", "status"] == "unevaluable"
    assert table.at["approval", "status"] == "requires_human_review"
    assert result["summary"]["review_status"] == "incomplete_candidate"
    assert result["summary"]["release_authorized"] is False
    report = Report("Readiness")
    add_readiness_report(report, result)
    assert "incomplete_candidate" in json.dumps(report.document())
    with pytest.raises(ValueError, match="supported"):
        assess_publication_readiness({"criteria": [{**config["criteria"][0], "domain": "unknown"}]}, {})


def test_readiness_all_numerical_checks_satisfied_still_requires_human():
    from surveyguard.publication_readiness import assess_publication_readiness
    config = {"criteria": [{"id": "quality", "domain": "data_quality", "description": "No failed checks", "kind": "threshold", "operator": "eq", "threshold": 0, "evidence": "failures"}]}
    result = assess_publication_readiness(config, {"failures": 0})
    assert result["summary"]["met"] == 1 and result["summary"]["human_decisions_required"] == 2
    assert not result["summary"]["release_authorized"]
    with pytest.raises(ValueError, match="justification"):
        assess_publication_readiness({"criteria": [{"id": "na", "domain": "survey_design", "description": "NA", "kind": "not_applicable"}]}, {})


def test_reproducibility_package_and_script(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path
    from surveyguard.reproducibility import create_research_package, verify_package
    from surveyguard.analysis import run_analysis
    data = pd.DataFrame({"x": [1., 2., 3.]})
    spec = {"id": "x", "type": "descriptive", "parameters": {"columns": ["x"]}}
    components = [{"path": "inputs/data.parquet", "kind": "dataset", "content": data, "reviewed": True, "data_license": "synthetic"},
                  {"path": "configs/analysis.json", "kind": "analysis_config", "content": spec, "reviewed": True}]
    workflow = {"tasks": [{"id": "descriptive", "kind": "analysis", "input": "inputs/data.parquet", "config": "configs/analysis.json"}]}
    package = tmp_path / "package"
    with pytest.raises(ValueError, match="authorization"):
        create_research_package(package, components, workflow=workflow)
    manifest = create_research_package(package, components, workflow=workflow, include_data=True)
    assert verify_package(package) == manifest
    output = tmp_path / "reproduced"
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    subprocess.run([sys.executable, str(package / "reproduce.py"), "--output", str(output)], env=env, check=True)
    actual = pd.read_csv(output / "descriptive.csv")
    expected = run_analysis(data, spec)
    assert actual.estimate.tolist() == expected.estimate.tolist()
    (package / "configs/analysis.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        verify_package(package)


def test_package_private_metadata_missing_input_and_path_rejection(tmp_path):
    from surveyguard.reproducibility import create_research_package, run_package_workflow
    workflow = {"tasks": [{"id": "profile", "kind": "profile", "input": "external/data.csv"}]}
    for component in [{"path": "../bad.json", "kind": "metadata", "content": {}, "reviewed": True},
                      {"path": "metadata.json", "kind": "metadata", "content": {"variables": {"person": {"roles": ["direct_identifier"], "categories": ["SECRET"]}}}, "reviewed": True},
                      {"path": "metadata.json", "kind": "metadata", "content": {"label": "<script>alert(1)</script>"}, "reviewed": True}]:
        with pytest.raises(ValueError):
            create_research_package(tmp_path / "bad", [component], workflow=workflow)
    package = tmp_path / "missing"
    manifest = create_research_package(package, [], workflow=workflow)
    assert manifest["reproduction_status"] == "inputs_required"
    with pytest.raises(FileNotFoundError, match="Required local input"):
        run_package_workflow(package, tmp_path / "output")


def test_public_csv_refuses_stale_internal_files(tmp_path):
    report = Report("Public")
    section = report.add_section("Aggregate", public=True)
    report.add_table(section, "Counts", pd.DataFrame({"count": [1]}), public=True)
    directory = tmp_path / "csv"
    directory.mkdir()
    (directory / "old_audit.csv").write_text("PRIVATE")
    with pytest.raises(ValueError, match="unlisted"):
        export_report(report, directory, format="csv", overwrite=True)
    assert (directory / "old_audit.csv").read_text() == "PRIVATE"


def test_public_table_generic_identifier_and_model_reference():
    from surveyguard.reporting import add_statistical_report
    report = Report("Public")
    section = report.add_section("Summary", public=True)
    with pytest.raises(ValueError, match="internal"):
        report.add_table(section, "Key", pd.DataFrame({"participant_id": ["PRIVATE"]}), public=True)
    spec = {"id": "model", "type": "ols", "parameters": {"outcome": "x", "categorical": {"group": ["A", "B"]}}}
    add_statistical_report(report, {}, specifications=[spec], public_config=True)
    table = next(t for s in report.document()["sections"] for t in s["tables"] if t["title"] == "Model reference categories")
    assert table["rows"] == [["model", "group", "A"]]
