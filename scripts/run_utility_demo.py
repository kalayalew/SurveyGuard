"""Compare synthetic originals and Phase 5F candidates with verified replay alignment."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from surveyguard.analysis import run_analysis
from surveyguard.anonymization import generalize, anonymization_workflow
from surveyguard.utility import compare_utility, privacy_utility_assessment

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / "data/synthetic_survey_clean.csv"
    paths = [source, *sorted((ROOT / "data/anonymization_demo/candidates").glob("*.csv"))]
    hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    original = pd.read_csv(source)
    config = json.loads((ROOT / "examples/synthetic_generalization.json").read_text())
    specifications = json.loads((ROOT / "examples/synthetic_utility_analyses.json").read_text())
    harmonized_specs = json.loads((ROOT / "examples/synthetic_utility_harmonized.json").read_text())
    global_config = {key: config[key] for key in ("rules", "remove_columns")}
    generalization = generalize(original, {**global_config, "direct_identifiers": config["direct_identifiers"]})
    harmonized = generalize(original, {"rules": config["rules"]})["data"]
    qis = config["quasi_identifiers"]
    ids = original.respondent_id.tolist()
    output = ROOT / "data/utility_demo"
    output.mkdir(exist_ok=True)
    variants = [("original", original, original, None, None),
                ("generalized", generalization["data"], harmonized, generalization["audit"], None)]
    for k in (3, 5):
        workflow = anonymization_workflow(original, {
            "quasi_identifiers": qis, "direct_identifiers": config["direct_identifiers"], "k": k,
            "generalization": global_config, "sensitive": config["sensitive"],
            "suppression": {**config["suppression"], "max_cells": config["candidate_budget"]},
        })
        path = ROOT / f"data/anonymization_demo/candidates/k{k}_incomplete_candidate.csv"
        # Verify the actual exported byte-level row order against the deterministic replay.
        assert workflow["candidate"].to_csv(index=False).encode() == path.read_bytes()
        assert workflow["status"]["candidate_status"] == "incomplete_candidate"
        variants.append((f"k{k}_incomplete", pd.read_csv(path), harmonized,
                         generalization["audit"], workflow["internal"]["suppression"]["mask"]))

    comparison_config = json.loads((ROOT / "examples/synthetic_utility_comparison.json").read_text())
    for name, candidate, reference, audit, mask in variants:
        report = privacy_utility_assessment(
            original, candidate, harmonized_original=reference, row_keys=(ids, ids),
            quasi_identifiers=qis,
            specifications=specifications + (harmonized_specs if name != "original" else []),
            audit=audit, suppression_mask=mask, **comparison_config,
        )
        # Independent checks using elementary sums, grouping and NumPy least squares.
        paid = candidate.employment_type.isin(["Employee", "Self-employed"])
        model = candidate.loc[paid, ["monthly_earnings", "hours_worked", "work_experience", "gender"]].dropna()
        design = np.column_stack([np.ones(len(model)), model.hours_worked, model.work_experience,
                                  model.gender.eq("Man"), model.gender.eq("Nonbinary")])
        coefficient = np.linalg.lstsq(design, model.monthly_earnings.to_numpy(), rcond=None)[0]
        estimates = report["analyses"]
        match = estimates.loc[
            estimates.analysis_id.eq("earnings_model") &
            estimates.key.map(lambda key: key == ("numeric", "hours_worked"))
        ].iloc[0]
        assert match.n_used_after == len(model) and np.isclose(match.estimate_after, coefficient[1])
        paid_mean = candidate.loc[paid, "monthly_earnings"].mean()
        mean = estimates.query("analysis_id == 'earnings_distribution' and statistic == 'mean'").iloc[0]
        assert np.isclose(mean.estimate_after, paid_mean)
        sizes = candidate.groupby(qis, dropna=False, observed=True).size()
        for k in (3, 5):
            risk = report["privacy"].query(
                "stage == 'candidate' and missing_policy == 'exact_pattern' and k == @k"
            ).iloc[0]
            assert risk.below_k_count == sizes[sizes < k].sum()
            assert risk.class_count == len(sizes)
        raw = compare_utility(original, candidate, [
            {"id": "exact_age", "type": "descriptive", "parameters": {"columns": ["age"]}},
            {"id": "school_years", "type": "descriptive", "parameters": {"columns": ["years_of_schooling"]}},
        ])
        for table_name, table in (
            ("privacy", report["privacy"]), ("structure", report["structural"]["variables"]),
            ("structure_summary", pd.DataFrame([report["structural"]["summary"]])),
            ("harmonization", report["harmonization"]["variables"]),
            ("distributions", report["distributions"]["summary"]),
            ("categories", report["distributions"]["categories"]),
            ("analyses", report["analyses"]), ("subgroups", report["subgroups"]),
            ("tolerances", report["distribution_tolerances"]), ("raw_analyses", raw),
        ):
            table.to_csv(output / f"{name}_{table_name}.csv", index=False)
        print(name, report["structural"]["summary"], report["analyses"].tolerance_status.value_counts().to_dict())
    tests = json.loads((ROOT / "examples/synthetic_hypothesis_tests.json").read_text())
    pd.concat([run_analysis(original, test) for test in tests]).to_csv(output / "hypothesis_tests.csv", index=False)
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in hashes.items())


if __name__ == "__main__":
    main()
