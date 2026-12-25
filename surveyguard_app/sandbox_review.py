"""Readiness decisions and session-bound aggregate output."""

import pandas as pd

from surveyguard.publication_readiness import assess_publication_readiness
from surveyguard.reporting import Report, _html_document, _spreadsheet

from .public_data import configuration
from .sandbox import choice, require_demo

APPROVED = {"paired":None, "saved":None,"quality": "Duplicates", "describe": None, "model": "Unweighted analysis",
            "weighted": "Design-based results", "risk": "Sample disclosure", "utility": "Estimate comparison"}
FORMAT_LIMIT = 160_000


def generate_report(version, sections):
    from .sandbox import fields
    fields(sections, [key for key in APPROVED if key in version.results], len(APPROVED), 0)
    plan = configuration("readiness_config")
    plan["scope"] = "Aggregate synthetic-session review. Context and institutional decisions remain open."
    if "sampling_weight" in version.data:
        plan["criteria"] = [item for item in plan["criteria"] if item["id"] != "design"]
    proof = {}
    status = None
    protection = version.disclosure
    if protection:
        proof.update(below_k=protection["below_k"], max_below_l=protection["max_below_l"],
                     candidate_schema_verified=not {"respondent_id","household_id"}.intersection(version.data))
        status = protection["status"]
    evaluations = [version.evidence[key] for key in ("saved","utility") if key in version.evidence]
    if evaluations and not any(item["unknown"] for item in evaluations):
        proof["unmet_utility_tolerances"] = sum(item["unmet"] for item in evaluations)
    if version.evidence.get("quality",{}).get("complete"):
        proof["candidate_validation_failures"] = version.evidence["quality"]["failed"]
    review = assess_publication_readiness(plan, proof, candidate_status=status)
    tables = {"Review criteria":review["criteria"][["description","status","blocking"]],
              "Decision summary":pd.DataFrame([review["summary"]])}
    if protection:
        tables["Candidate assessment"] = pd.DataFrame([{"Threshold":protection["k"],
            "Records below k":protection["below_k"],"Cells suppressed":protection["cells"],
            "Selected fields":", ".join(protection["qis"])}])
    for name in sections:
        results = version.results[name]
        if name=="model":
            params = version.evidence[name]["options"]
            tables["Analysis settings"] = pd.DataFrame([{"Setting":k,"Selection":str(v)} for k,v in params.items()])
        label = APPROVED[name] or next(iter(results))
        if name in ("saved","utility","paired","model","weighted"):
            for heading, result in results.items():
                tables[name.capitalize() + " · " + heading] = result.copy()
        else:
            tables[label] = results[label].copy()
    if any(key in sections for key in ("saved","utility")):
        tables["Comparison limits"] = pd.DataFrame([{"Scope":key,"Absolute limit":version.evidence[key]["tolerance"],
                       "Exceedances":version.evidence[key]["unmet"],"Unevaluable":version.evidence[key]["unknown"]}
                       for key in ("saved","utility") if key in version.evidence and key in sections])
    if "saved" in sections or "utility" in sections:
        tables["Comparison conventions"] = pd.DataFrame([{
            "Sample":"Available observations", "Definition":"Each fit uses its own eligible cases."},{
            "Sample":"Common observations","Definition":"Both fits use eligible aligned records with complete terms."}])
    return tables, review["summary"]


def aggregate_download(version, format):
    require_demo()
    choice(format, ("HTML","CSV"))
    tables = version.results.get("report")
    if tables is None:
        raise ValueError("Generate the report on this version first.")
    findings = version.evidence["report"]
    if findings["release_authorized"] is not False:
        raise ValueError("Review evidence unavailable.")
    report = Report("SurveyGuard · Synthetic research review",
                    description="Experimental preview. Synthetic results only. No release is authorized.")
    section = report.add_section(version.name, public=True,
                                 warnings=["Sample thresholds do not establish anonymity. Human review is required."],
                                 notes=[findings["review_status"].replace("_"," ")])
    for title, table in tables.items():
        report.add_table(section,title,table,public=True)
    if format == "HTML":
        data = _html_document(report.document()).encode()
    else:
        rows = pd.concat([table.assign(section=name) for name, table in tables.items()],ignore_index=True)
        for name in rows.select_dtypes(exclude="number"):
            rows[name] = rows[name].map(lambda value:_spreadsheet(str(value)) if isinstance(value,(str,tuple)) else value)
        rows["release_authorized"] = False
        rows["scope"] = "Synthetic illustration only"
        data = rows.to_csv(index=False).encode()
    if len(data) > FORMAT_LIMIT:
        raise ValueError("Report exceeds the aggregate download limit.")
    return data
