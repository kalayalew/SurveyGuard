"""Run the authorized synthetic cleaning plan before opening benchmark labels."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from surveyguard.cleaning import clean_data, cleaning_assessment, replay_cleaning, _applicability, _equal
from surveyguard.data_quality import exact_duplicates, duplicate_identifiers
from surveyguard.utility import compare_utility, distribution_preservation
from surveyguard.validation import validate
from scripts.run_anonymization_demo import save_csv

ROOT = Path(__file__).resolve().parents[1]


def _reference(text):
    return int(text.split(":")[1])-1


def benchmark(clean, corrupted, result, manifest, rules):
    """Evaluate injected events only after cleaning and replay have finished."""
    candidate = result["data"].set_axis(result["row_references"])
    checks = validate(candidate,rules)["checks"]
    checks["row_reference"] = candidate.index.to_numpy()[checks.row_position]
    statuses = checks.set_index(["rule_id","row_reference"]).status.to_dict()
    id_group_sizes = candidate.respondent_id.value_counts()
    duplicate = exact_duplicates(candidate)["groups"]
    exact_refs = {candidate.index[position] for rows in duplicate.row_positions for position in rows}
    rows = []
    for event in manifest.itertuples():
        ref = _reference(event.record_ref)
        category = event.error_category
        variable = event.affected_variable
        if category == "exact_duplicate":
            resolved = ref not in candidate.index and _reference(event.source_record_ref) in candidate.index
            status = "resolved" if resolved else "unresolved"
            recovered = resolved
        elif ref not in candidate.index:
            status, recovered = "record_removed", False
        else:
            original_ref = _reference(event.clean_record_ref)
            recovered = _equal(clean.at[original_ref,variable],candidate.at[ref,variable])
            rule = event.rule_id
            if category == "duplicate_identifier":
                status = "resolved" if id_group_sizes.get(candidate.at[ref,variable],0) == 1 else "unresolved"
            elif category == "potential_outlier":
                status = "review_retained" if _equal(corrupted.at[ref,variable],candidate.at[ref,variable]) else "review_modified"
            else:
                if category == "unexpected_missing":
                    conditional = f"conditional_required.{variable}"
                    rule = conditional if (conditional,ref) in statuses else f"required.{variable}"
                elif category == "within_household_inconsistency":
                    rule = f"group_consistency.{variable}"
                elif rule == "logic.education_band":
                    rule = "logic.education_level"
                value = statuses.get((rule,ref),"unavailable")
                status = "resolved" if value in ("passed","not_applicable") else (
                    "unevaluable" if value == "unevaluable" else "unresolved"
                )
        rows.append({"event_id":event.event_id,"category":category,"row_reference":ref,
                     "rule_resolution":status,"true_value_recovered":recovered})
    events = pd.DataFrame(rows)
    assert len(events) == len(manifest)
    assert not exact_refs
    previous_correct = []
    existing = list(clean.columns)
    for ref in candidate.index.intersection(clean.index):
        for variable in existing:
            original = clean.at[ref,variable]
            if _equal(corrupted.at[ref,variable],original) and not _equal(candidate.at[ref,variable],original):
                previous_correct.append({"row_reference":ref,"variable":variable})
    return events,pd.DataFrame(previous_correct,columns=["row_reference","variable"])


def _verify_audit(source,result):
    candidate = result["data"].set_axis(result["row_references"])
    removed = set(result["removed_records"].row_reference)
    assert set(source.index)-set(candidate.index) == removed
    assert len(removed) == len(result["removed_records"])
    rebuilt = source.drop(index=list(removed)).copy()
    for column in candidate.columns.difference(rebuilt.columns,sort=False):
        rebuilt[column] = None
    for event in result["cell_audit"].itertuples():
        if event.row_reference in rebuilt.index:
            assert _equal(rebuilt.at[event.row_reference,event.variable],event.original_value)
            rebuilt[event.variable] = rebuilt[event.variable].astype(object)
            rebuilt.at[event.row_reference,event.variable] = event.replacement_value
    for column in candidate:
        assert all(_equal(a,b) for a,b in zip(rebuilt[column],candidate[column]))
    for column in result["configuration"]["protected"]:
        assert source.loc[candidate.index,column].equals(candidate[column])
    assert result["audit"].affected_cells.sum() == len(result["cell_audit"])+len(removed)*len(source.columns)
    assert exact_duplicates(candidate)["excess_count"] == 0
    assert int(candidate.respondent_id.duplicated().sum()) == duplicate_identifiers(candidate,["respondent_id"])["excess_count"]


def _assessment_specification():
    paid = {"column":"employment_type","op":"in","values":["Employee","Self-employed"]}
    known_gender = {"column":"gender","op":"in","values":["Woman","Man","Nonbinary"]}
    return {
        "identifiers":[["respondent_id"]],
        "categorical":["gender","employment_status","sector","bank_account"],
        "numerical":["hours_worked","savings_amount","loan_amount","monthly_earnings"],
        "subgroup":"gender",
        "outliers":[{"columns":["savings_amount"],"when":{"column":"savings","op":"eq","value":True}},
                    {"columns":["loan_amount"],"when":{"column":"borrowed","op":"eq","value":True}}],
        "analyses":[
            {"id":"earnings","type":"descriptive","parameters":{"columns":["monthly_earnings"]},"when":paid},
            {"id":"hours","type":"descriptive","parameters":{"columns":["hours_worked"]},"when":paid},
            {"id":"bank","type":"indicator","parameters":{"column":"bank_account","positive":True,"negative":False}},
            {"id":"earnings_by_gender","type":"subgroup","parameters":{"columns":["monthly_earnings"],"group_by":["gender"]},"when":paid},
            {"id":"earnings_hours","type":"correlation","parameters":{"columns":["monthly_earnings","hours_worked"]},"when":paid},
            {"id":"earnings_model","type":"ols","parameters":{"outcome":"monthly_earnings",
             "predictors":["hours_worked","work_experience"],"categorical":{"gender":["Woman","Man","Nonbinary"]}},
             "when":{"and":[paid,known_gender]}},
        ],
        "tolerances":{"removed_records":40,"new_validation_failures":0,"imputed_cells":80,
                      "analyses":{"earnings":{"mean":1},"bank":{"proportion":.01},"earnings_model":{"coefficient":2}}},
    }


def main():
    source = ROOT/"data/synthetic_survey_corrupted.csv"
    config = json.loads((ROOT/"examples/synthetic_cleaning_config.json").read_text())
    rules = json.loads((ROOT/"examples/synthetic_validation_rules.json").read_text())
    input_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    corrupted = pd.read_csv(source)
    result = clean_data(corrupted,config,validation_rules=rules)
    preview = clean_data(corrupted,config,validation_rules=rules,preview=True)
    replay = replay_cleaning(corrupted,result)
    pd.testing.assert_frame_equal(result["data"],preview["data"])
    pd.testing.assert_frame_equal(result["data"],replay["data"])
    pd.testing.assert_frame_equal(result["cell_audit"],replay["cell_audit"])
    _verify_audit(corrupted,result)

    # Benchmark inputs are opened only after the candidate and its replay are fixed.
    reference = ROOT/"data/synthetic_survey_clean.csv"
    clean_hash = hashlib.sha256(reference.read_bytes()).hexdigest()
    clean = pd.read_csv(reference)
    manifest = pd.read_csv(ROOT/"data/error_manifest.csv",keep_default_na=False)
    events, unintended = benchmark(clean,corrupted,result,manifest,rules)
    candidate = result["data"]
    config = _assessment_specification()
    report = cleaning_assessment(corrupted,result,config)
    output = ROOT/"data/cleaning_demo"
    for directory in (output/"internal",output/"reports",output/"candidate"):
        if not directory.resolve().is_relative_to(ROOT/"data"):
            raise ValueError("Cleaning outputs must remain in the data directory.")
        directory.mkdir(parents=True,exist_ok=True)
    save_csv(candidate,output/"candidate/synthetic_survey_cleaned.csv")
    for name in ("audit","cell_audit","removed_records","flags","schema_audit","validation_changes"):
        save_csv(result[name],output/"internal"/f"{name}.csv")
    save_csv(pd.DataFrame({"row_reference":result["row_references"]}),output/"internal/row_references.csv")
    save_csv(events,output/"internal/benchmark_events.csv")
    save_csv(unintended,output/"internal/previously_correct_changes.csv")
    metadata = {key:result[key] for key in ("input_checksum","output_checksum","lineage_checksum","configuration","validation_rules")}
    metadata["source_file_sha256"] = input_hash
    metadata["reference_file_sha256"] = clean_hash
    (output/"internal/replay_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    benchmark_summary = events.groupby(["category","rule_resolution"],sort=False).agg(
        events=("event_id","size"),true_value_recovered=("true_value_recovered","sum")).reset_index()
    save_csv(benchmark_summary,output/"reports/benchmark_summary.csv")
    for name in ("missingness","duplicates","outliers","validation_transitions","analyses","subgroups","tolerances","operation_summary"):
        save_csv(report[name],output/"reports"/f"{name}.csv")
    for name,table in report["distributions"].items():
        save_csv(table,output/"reports"/f"distribution_{name}.csv")
    save_csv(report["structural"]["variables"],output/"reports/structural_variables.csv")
    save_csv(pd.DataFrame([report["structural"]["summary"]]),output/"reports/structural_summary.csv")

    quality, missing = [], []
    for name,frame in (("reference",clean),("corrupted",corrupted),("cleaned",candidate)):
        failures = validate(frame,rules)["checks"].status.eq("failed").sum()
        exact = exact_duplicates(frame)
        ids = duplicate_identifiers(frame,["respondent_id"])
        quality.append({"stage":name,"records":len(frame),"variables":len(frame.columns),
                        "missing_cells":int(frame.isna().sum().sum()),"exact_groups":exact["group_count"],
                        "duplicate_id_groups":ids["group_count"],"validation_failures":int(failures)})
        for variable in clean.columns:
            applies = _applicability(frame,variable,rules)
            blank = frame[variable].isna()
            missing.append({"stage":name,"variable":variable,
                            "structural":int((blank & applies.eq(False).fillna(False)).sum()),
                            "applicable":int((blank & applies.fillna(False)).sum()),
                            "unknown":int((blank & applies.isna()).sum())})
    quality = pd.DataFrame(quality)
    save_csv(quality,output/"reports/quality_three_way.csv")
    save_csv(pd.DataFrame(missing),output/"reports/missingness_applicability.csv")
    for name,frame,refs in (("corrupted",corrupted,list(range(len(corrupted)))),
                            ("cleaned",candidate,result["row_references"])):
        comparison = compare_utility(clean,frame,config["analyses"],row_keys=(list(range(len(clean))),refs))
        save_csv(comparison,output/"reports"/f"reference_to_{name}_analyses.csv")
        distribution = distribution_preservation(clean,frame,categorical=config["categorical"],numerical=config["numerical"])
        save_csv(distribution["summary"],output/"reports"/f"reference_to_{name}_distributions.csv")

    assert len(candidate)==len(clean)
    # Verify that every pre-existing structural blank on a retained record stayed blank.
    retained = candidate.set_axis(result["row_references"])
    for variable in clean.columns:
        applicable = _applicability(corrupted,variable,rules)
        structural = corrupted.index[corrupted[variable].isna() & applicable.eq(False).fillna(False)]
        shared = structural.intersection(retained.index)
        assert retained.loc[shared,variable].isna().all()
    assert set(result["row_references"])==set(range(len(clean)))
    assert set(candidate.columns)==set(corrupted.columns)|{"employed_indicator"}
    assert hashlib.sha256(source.read_bytes()).hexdigest()==input_hash
    assert hashlib.sha256(reference.read_bytes()).hexdigest()==clean_hash
    print(quality.to_string(index=False))
    print(benchmark_summary.to_string(index=False))
    print("Previously correct original cells modified:",len(unintended))
    print("Verified both source checksums and deterministic replay.")


if __name__ == "__main__":
    main()
