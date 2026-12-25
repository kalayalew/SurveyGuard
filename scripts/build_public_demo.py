"""Regenerate the release fixtures from the fictional generators and replay the fixed scenarios."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pandas as pd

from scripts.generate_data import generate_data
from scripts.inject_errors import inject_errors
from scripts.run_data_management_demo import fixtures
from scripts.run_survey_design_demo import generate
from surveyguard.anonymization import anonymization_workflow, generalize
from surveyguard.cleaning import clean_data
from surveyguard.data_quality import exact_duplicates
from surveyguard.disclosure_risk import assess_k_anonymity
from surveyguard.publication_readiness import assess_publication_readiness
from surveyguard.utility import privacy_utility_assessment
from surveyguard.validation import validate

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "demo_assets"


def example(name):
    return json.loads((ROOT / "examples" / f"synthetic_{name}.json").read_text(encoding="utf-8"))


def synthetic_files():
    clean = generate_data(seed=42).to_csv(index=False).encode()
    corrupted, _ = inject_errors(pd.read_csv(BytesIO(clean), dtype=str, keep_default_na=False), seed=43)
    _, sample = generate(example("survey_design"))
    people, households, _ = fixtures()
    return {
        "reference.csv": clean,
        "corrupted.csv": corrupted.to_csv(index=False).encode(),
        "design.csv": sample.to_csv(index=False).encode(),
        "individuals.csv": people.to_csv(index=False).encode(),
        "households.csv": households.to_csv(index=False).encode(),
    }


def cleaning_evidence(source, damaged):
    rules = example("validation_rules")
    result = clean_data(damaged, example("cleaning_config"), validation_rules=rules)
    transitions = result["validation_changes"]
    rows = []
    for name, frame in (("Reference", source), ("Corrupted", damaged), ("Cleaned", result["data"])):
        checks = validate(frame, rules)["summary"]
        rows.append({"Stage": name, "Records": len(frame),
                     "Exact copies beyond first": int(exact_duplicates(frame)["excess_count"]),
                     "Failed checks": int(checks.failed.sum()), "Unevaluable": int(checks.unevaluable.sum())})
    return {"stages": rows, "new_failures": int(transitions.transition.eq("new_failure").sum())}


def disclosure_evidence(original, k):
    plan = example("generalization")
    qis = plan["quasi_identifiers"]
    result = anonymization_workflow(original, {
        "quasi_identifiers": qis, "direct_identifiers": plan["direct_identifiers"], "k": k,
        "generalization": {key: plan[key] for key in ("rules", "remove_columns")},
        "sensitive": plan["sensitive"],
        "suppression": {**plan["suppression"], "max_cells": plan["candidate_budget"]},
    })
    candidate = result["candidate"]
    suppression = result["internal"]["suppression"]["summary"]
    sizes = candidate.groupby(qis, dropna=False, observed=True).size()
    below = int(sizes[sizes < k].sum())
    if below != result["status"]["below_k"]:
        raise ValueError("Independent group counts disagree with the disclosure assessment.")
    measures = []
    for stage, frame in (("Original", original), ("Candidate", candidate)):
        assessment = assess_k_anonymity(frame, qis, k)["summary"].iloc[0]
        measures.append({"Stage": stage, "Assessed": int(assessment.assessed_records),
                         "Sample unique": int(assessment.sample_unique_count),
                         "Records below k": int(assessment.below_k_count)})
    ids = original.respondent_id.tolist()
    harmonized = generalize(original, {"rules": plan["rules"]})["data"]
    report = privacy_utility_assessment(
        original, candidate, harmonized_original=harmonized, row_keys=(ids, ids),
        quasi_identifiers=qis, specifications=example("utility_analyses") + example("utility_harmonized"),
        audit=generalize(original, {key: plan[key] for key in ("rules", "remove_columns", "direct_identifiers")})["audit"], suppression_mask=result["internal"]["suppression"]["mask"],
        **example("utility_comparison"),
    )
    estimates = report["analyses"]
    distribution = estimates.query("analysis_id == 'earnings_distribution' and statistic == 'mean'").iloc[0]
    model = estimates.loc[estimates.analysis_id.eq("earnings_model") &
                          estimates.key.map(lambda key: key == ("numeric", "hours_worked"))].iloc[0]
    utility = []
    for label, row in (("Mean monthly earnings", distribution), ("Hours coefficient", model)):
        utility.append({"Estimate": label, "Original": round(float(row.estimate_before), 8),
                        "Candidate": round(float(row.estimate_after), 8), "Original n": int(row.n_used_before),
                        "Candidate n": int(row.n_used_after), "Common sample change": round(float(row.common_change), 8)})
    unmet = int(estimates.tolerance_status.eq("unmet").sum() +
                report["distribution_tolerances"].status.eq("unmet").sum())
    sensitive = result["internal"]["sensitive_after"]["exact_pattern"]["summary"]
    evidence = {"below_k": below, "max_below_l": int(sensitive.below_l_records.max()),
                "unmet_utility_tolerances": unmet, "documentation_available": True,
                "candidate_schema_verified": set(candidate) == set(original) - set(plan["direct_identifiers"] + plan["remove_columns"])}
    status = result["status"]["candidate_status"]
    review = assess_publication_readiness(example("readiness_config"), evidence, candidate_status=status)
    return {"k": k, "quasi_identifiers": qis, "risk": measures,
            "generalized_below": int(suppression["below_k_before"]),
            "budget": plan["candidate_budget"], "cells": int(suppression["newly_suppressed_cells"]),
            "affected": int(suppression["affected_records"]), "utility": utility,
            "unmet": unmet, "review": review["summary"],
            "criteria": review["criteria"][["description", "status", "blocking"]].to_dict("records")}


def build():
    files = synthetic_files()
    original = pd.read_csv(BytesIO(files["reference.csv"]))
    damaged = pd.read_csv(BytesIO(files["corrupted.csv"]))
    evidence = {"quality": cleaning_evidence(original, damaged),
                "scenarios": {str(k): disclosure_evidence(original, k) for k in (3, 5)},
                "design": example("survey_design")["design"]}
    files["evidence.json"] = (json.dumps(evidence, indent=2, allow_nan=False) + "\n").encode()
    hashes = {name: sha256(content).hexdigest() for name, content in files.items()}
    files["checksums.json"] = (json.dumps(hashes, indent=2, sort_keys=True) + "\n").encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create an entirely new demo_assets directory.")
    args = parser.parse_args()
    files = build()
    if args.write:
        ASSETS.mkdir()
        for name, content in files.items():
            (ASSETS / name).write_bytes(content)
    for name, content in files.items():
        if (ASSETS / name).read_bytes() != content:
            raise ValueError(f"Regenerated fixture differs: {name}")
    print(f"Reproduced {len(files)} demonstration files.")


if __name__ == "__main__":
    main()
