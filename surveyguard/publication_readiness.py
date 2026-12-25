"""Configured evidence review with explicit human decisions and release blockers."""

import math
import operator
from numbers import Real

import pandas as pd


DOMAINS = (
    "data_quality", "metadata", "documentation", "disclosure_risk", "sensitive_attribute_disclosure",
    "analytical_utility", "survey_design", "reproducibility", "audit_separation", "export_integrity",
    "contextual_disclosure", "institutional_approval",
)
_HUMAN_DOMAINS = {"contextual_disclosure", "institutional_approval"}
_OPERATORS = {"eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge}


def _scalar(value):
    return isinstance(value, (str, bool)) or isinstance(value, Real) and math.isfinite(value)


def _validate(config):
    if not isinstance(config, dict) or set(config) - {"scope", "limitations", "criteria"} or not isinstance(config.get("criteria"), list):
        raise ValueError("Readiness requires a criteria list and optional scope and limitations.")
    ids = set()
    for criterion in config["criteria"]:
        if not isinstance(criterion, dict) or set(criterion) - {"id", "domain", "description", "kind", "mandatory", "blocker", "evidence", "operator", "threshold", "explanation"}:
            raise ValueError("Unsupported readiness criterion fields.")
        identifier, domain, kind = criterion.get("id"), criterion.get("domain"), criterion.get("kind")
        if not isinstance(identifier, str) or not identifier.strip() or identifier in ids or domain not in DOMAINS:
            raise ValueError("Criterion IDs must be unique and domains supported.")
        ids.add(identifier)
        if kind not in ("threshold", "human", "not_applicable", "unspecified"):
            raise ValueError("Unsupported criterion kind.")
        if not isinstance(criterion.get("description"), str) or not criterion["description"].strip():
            raise ValueError("A criterion description is required.")
        for flag in ("mandatory", "blocker"):
            if type(criterion.get(flag, False)) is not bool:
                raise ValueError("Mandatory and blocker flags must be Boolean.")
        if domain in _HUMAN_DOMAINS and kind not in ("human", "unspecified", "not_applicable"):
            raise ValueError("Contextual and institutional review require human decisions.")
        if kind == "not_applicable" and not str(criterion.get("explanation", "")).strip():
            raise ValueError("A not-applicable criterion requires explicit justification.")
        if kind in ("threshold", "human") and not isinstance(criterion.get("evidence"), str):
            raise ValueError("Select an evidence reference for threshold or human criteria.")
        if kind == "threshold" and (criterion.get("operator") not in _OPERATORS or not _scalar(criterion.get("threshold"))):
            raise ValueError("Select an allowed comparison operator and finite scalar threshold.")
        if kind == "threshold" and criterion["operator"] not in ("eq", "ne") and (isinstance(criterion["threshold"], bool) or not isinstance(criterion["threshold"], Real)):
            raise ValueError("Ordered thresholds must be numeric.")


def assess_publication_readiness(config, evidence, *, candidate_status=None):
    """Evaluate individual criteria while preserving incomplete candidate and human-review states.

    Evidence is an explicit mapping of references to scalar values or documented
    human decisions. No missing evidence is inferred from unrelated metrics.
    """
    _validate(config)
    if not isinstance(evidence, dict):
        raise ValueError("Evidence must be a mapping.")
    criteria = list(config["criteria"])
    for domain in DOMAINS:
        if domain not in {item["domain"] for item in criteria}:
            criteria.append({"id": f"unconfigured:{domain}", "domain": domain, "description": "No criterion configured", "kind": "unspecified",
                             "mandatory": domain in _HUMAN_DOMAINS, "blocker": domain in _HUMAN_DOMAINS})
    rows = []
    for criterion in criteria:
        kind = criterion["kind"]
        reference = criterion.get("evidence")
        value = evidence.get(reference)
        explanation = criterion.get("explanation", "")
        observed = None
        status = "unspecified"
        missing_evidence = False
        if kind == "not_applicable":
            status = "not_applicable"
        elif kind == "human":
            status = "requires_human_review"
            if (isinstance(value, dict) and value.get("decision") in ("met", "unmet")
                    and isinstance(value.get("reviewer_reference"), str) and value["reviewer_reference"].strip()
                    and isinstance(value.get("explanation"), str) and value["explanation"].strip()):
                status = value["decision"]
                explanation = value["explanation"]
                observed = value["reviewer_reference"]
            else:
                missing_evidence = True
        elif kind == "threshold":
            threshold = criterion["threshold"]
            numeric = isinstance(value, Real) and not isinstance(value, bool)
            compatible = (numeric and isinstance(threshold, Real) and not isinstance(threshold, bool)) or type(value) is type(threshold)
            if not _scalar(value) or not compatible:
                status = "unevaluable"
                missing_evidence = not _scalar(value)
            else:
                observed = value
                status = "met" if _OPERATORS[criterion["operator"]](value, threshold) else "unmet"
        elif criterion["domain"] in _HUMAN_DOMAINS:
            status = "requires_human_review"
            missing_evidence = True
        outstanding = status not in ("met", "not_applicable")
        mandatory, blocker = criterion.get("mandatory", False), criterion.get("blocker", False)
        rows.append({"criterion_id": criterion["id"], "domain": criterion["domain"], "description": criterion["description"],
                     "kind": kind, "status": status, "mandatory": mandatory, "blocker": blocker,
                     "blocking": bool((mandatory or blocker) and outstanding), "evidence_reference": reference,
                     "observed": observed, "operator": criterion.get("operator"), "threshold": criterion.get("threshold"),
                     "missing_evidence": missing_evidence, "human_decision_required": status == "requires_human_review",
                     "explanation": explanation})
    table = pd.DataFrame(rows)
    counts = {status: int(table.status.eq(status).sum()) for status in ("met", "unmet", "unevaluable", "unspecified", "not_applicable", "requires_human_review")}
    if candidate_status == "incomplete_candidate":
        review_status = "incomplete_candidate"
    elif table.blocking.any():
        review_status = "blocked_pending_review"
    elif table.human_decision_required.any():
        review_status = "requires_human_review"
    elif table.status.isin(["unmet", "unevaluable", "unspecified"]).any():
        review_status = "unresolved_findings"
    else:
        review_status = "configured_checks_met_review_required"
    return {"criteria": table, "summary": {**counts, "blocking_criteria": int(table.blocking.sum()),
            "missing_evidence": int(table.missing_evidence.sum()), "human_decisions_required": int(table.human_decision_required.sum()),
            "candidate_status": candidate_status or "unspecified", "review_status": review_status, "release_authorized": False},
            "scope": config.get("scope", "Researcher-selected evidence and criteria"), "limitations": config.get("limitations", [])}


def add_readiness_report(report, result, *, title="Publication readiness review", include_public_explanations=False):
    section = report.add_section(title, public=True, notes=["This review supports researcher decisions. Individual configured checks cannot authorize publication or certify confidentiality.",
        "A justified not-applicable decision is distinct from missing evidence. Incomplete candidates retain their upstream classification."])
    report.add_table(section, "Review status", pd.DataFrame([result["summary"]]), public=True)
    table = result["criteria"]
    if report.mode == "public" and not include_public_explanations:
        table = table[["domain", "kind", "status", "mandatory", "blocker", "blocking", "missing_evidence", "human_decision_required"]]
    report.add_table(section, "Individual criteria", table, public=True)
    if report.mode == "internal" or include_public_explanations:
        report.sections[section]["notes"].append(str(result["scope"]))
        report.sections[section]["warnings"].extend(map(str, result["limitations"]))
    return section
