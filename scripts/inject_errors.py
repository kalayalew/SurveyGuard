"""Inject controlled errors into the fictional SSES reference CSV."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "synthetic_survey_clean.csv"
COUNTS = {
    "unexpected_missing": 100,
    "exact_duplicate": 25,
    "duplicate_identifier": 15,
    "invalid_numerical": 30,
    "invalid_categorical": 20,
    "logical_inconsistency": 40,
    "skip_pattern_violation": 40,
    "potential_outlier": 25,
    "within_household_inconsistency": 20,
}


@dataclass
class Rule:
    variable: str
    rule_id: str
    description: str
    eligible: pd.Series
    replacements: tuple[str, ...]


def cell_rules(clean):
    employed = clean.employment_status.eq("Employed")
    unemployed = clean.employment_status.eq("Unemployed")
    employee = clean.employment_type.eq("Employee")
    always = clean.respondent_id.ne("")
    multi_adult = clean.household_id.duplicated(keep=False)
    earnings = pd.to_numeric(clean.monthly_earnings)
    household_earnings = earnings.groupby(clean.household_id).transform("sum")
    income_headroom = clean.household_income.astype(float) - household_earnings
    rules = {
        "unexpected_missing": [
            Rule(field, f"required.{field}", "An applicable response must be present.",
                 clean[field].ne(""), ("",))
            for field in (
                "gender", "literacy", "vocational_training", "bank_account",
                "sector", "hours_worked", "savings_amount", "loan_amount",
            )
        ],
        "invalid_numerical": [
            Rule("hours_worked", "range.hours_worked", "Weekly hours must be 1 to 80.",
                 employed, ("0", "96")),
            Rule("savings_amount", "range.savings_amount", "Reported savings must be positive.",
                 clean.savings.eq("True"), ("-80.5", "0")),
            Rule("loan_amount", "range.loan_amount", "Reported borrowing must be positive.",
                 clean.borrowed.eq("True"), ("-120", "0")),
        ],
        "invalid_categorical": [
            Rule("gender", "categories.gender", "Allowed values are Woman, Man, and Nonbinary.",
                 always, ("Womn", "Category 9")),
            Rule("marital_status", "categories.marital_status",
                 "Use a marital status listed in the SSES dictionary.",
                 ~clean.marital_status.eq("Married or partnered"), ("Widowd", "Status 9")),
            Rule("sector", "categories.sector",
                 "Allowed values are Agriculture, Industry, and Services.",
                 employed, ("Servicez", "Sector 9")),
        ],
        "logical_inconsistency": [
            Rule("job_search", "logic.job_search", "Job search is true exactly when unemployed.",
                 unemployed, ("False",)),
            Rule("job_search", "logic.job_search", "Job search is true exactly when unemployed.",
                 ~unemployed, ("True",)),
            Rule("education_level", "logic.education_band",
                 "Education level must match the completed schooling band.",
                 clean.years_of_schooling.astype(int).lt(15), ("Postsecondary",)),
        ],
        "skip_pattern_violation": [
            Rule(field, f"skip.{field}", description, inapplicable & clean[field].eq(""), values)
            for field, inapplicable, description, values in (
                ("employment_type", ~employed, "Class of worker is asked only of employed adults.",
                 ("Self-employed", "Unpaid family worker")),
                ("sector", ~employed, "Sector is asked only of employed adults.", ("Services",)),
                ("hours_worked", ~employed, "Hours are asked only of employed adults.", ("18", "40")),
                ("monthly_earnings", ~employed & income_headroom.ge(90),
                 "Earnings are asked only of employed adults.",
                 ("45", "90")),
                ("formal_contract", employed & ~employee, "Contract is asked only of employees.",
                 ("True", "False")),
                ("unemployment_duration", ~unemployed, "Duration is asked only of unemployed adults.",
                 ("1", "3")),
                ("savings_amount", clean.savings.eq("False"), "Amount is asked only if saving.",
                 ("25", "80")),
                ("loan_amount", clean.borrowed.eq("False"), "Amount is asked only if borrowing.",
                 ("70", "150")),
            )
        ],
        "potential_outlier": [],
        "within_household_inconsistency": [
            Rule("receives_assistance", "household.receives_assistance",
                 "Assistance must agree among members of the same household.",
                 multi_adult, ("True", "False")),
            Rule("food_insecurity", "household.food_insecurity",
                 "Food insecurity must agree among members of the same household.",
                 multi_adult, ("None or mild", "Moderate", "Severe")),
        ],
    }
    for field in ("savings_amount", "loan_amount"):
        observed = clean.loc[clean[field].ne(""), field].astype(float)
        q1, q3 = observed.quantile([0.25, 0.75])
        limit = max(observed.max(), q3 + 3 * (q3 - q1))
        rules["potential_outlier"].append(Rule(
            field, f"outlier.upper_tail.{field}",
            f"Exceeds the clean maximum and upper outer fence. Benchmark: {limit:.2f}.",
            clean[field].ne(""), tuple(f"{limit * factor:.2f}" for factor in (1.1, 1.2, 1.35)),
        ))
    return rules


def reference(index):
    return f"row:{index + 1}"


def manifest_event(events, clean, category, index, variable, before, after, rule_id,
                   description, related=(), source=None, additional=()):
    events.append({
        "event_id": f"E{len(events) + 1:04d}",
        "error_category": category,
        "label": "potential_outlier" if category == "potential_outlier" else "confirmed_error",
        "record_ref": reference(index),
        "clean_record_ref": reference(index) if index < len(clean) else "",
        "source_record_ref": reference(source) if source is not None else "",
        "related_record_refs": json.dumps([reference(peer) for peer in related]),
        "affected_variable": variable,
        "original_value": json.dumps(None if before == "" else before),
        "corrupted_value": json.dumps(None if after == "" else after),
        "rule_id": rule_id,
        "rule": description,
        "additional_violations": json.dumps(list(additional)),
    })


def inject_errors(clean, seed=43):
    rng = np.random.default_rng(seed)
    corrupted = clean.copy()
    events = []
    reserved_households = set()
    ids = clean.household_id.to_numpy()
    members = clean.groupby("household_id", sort=False).indices
    rules = cell_rules(clean)
    appended = []

    def pick_household_member(candidates):
        available = [index for index in candidates if ids[index] not in reserved_households]
        if not available:
            raise ValueError("Not enough eligible households to reach the requested counts.")
        index = int(rng.choice(available))
        reserved_households.add(ids[index])
        return index

    adult_count = clean.groupby("household_id").household_id.transform("size")
    duplicate_candidates = clean.index[
        adult_count.lt(clean.household_size.astype(int))
        & ~clean.relationship_to_head.isin(["Head", "Spouse or partner"])
        & clean.employment_status.ne("Employed")
    ]
    for _ in range(COUNTS["exact_duplicate"]):
        source = pick_household_member(duplicate_candidates)
        index = len(clean) + len(appended)
        record = clean.iloc[source].to_dict()
        appended.append(record)
        manifest_event(
            events, clean, "exact_duplicate", index, "__record__", None,
            {field: value if value != "" else None for field, value in record.items()},
            "duplicate.exact_record", "All survey fields equal an existing source record.",
            related=(source,), source=source, additional=({
                "rule_id": "identifier.respondent_id_unique",
                "affected_variable": "respondent_id",
                "record_refs": [reference(index), reference(source)],
                "reason": "The copied record also repeats the source respondent ID.",
            },),
        )

    for _ in range(COUNTS["duplicate_identifier"]):
        index = pick_household_member(clean.index)
        donor = pick_household_member(clean.index)
        old_id = clean.at[index, "respondent_id"]
        new_id = clean.at[donor, "respondent_id"]
        corrupted.at[index, "respondent_id"] = new_id
        manifest_event(
            events, clean, "duplicate_identifier", index, "respondent_id", old_id, new_id,
            "identifier.respondent_id_unique", "Distinct survey records must have unique IDs.",
            related=(donor,),
        )

    for category, options in rules.items():
        eligible = [clean.index[rule.eligible] for rule in options]
        for _ in range(COUNTS[category]):
            rule_index = int(rng.integers(len(options)))
            rule = options[rule_index]
            index = pick_household_member(eligible[rule_index])
            before = clean.at[index, rule.variable]
            after = str(rng.choice([value for value in rule.replacements if value != before]))
            corrupted.at[index, rule.variable] = after
            related = ()
            if category == "within_household_inconsistency":
                related = [peer for peer in members[ids[index]] if peer != index]
            manifest_event(
                events, clean, category, index, rule.variable, before, after,
                rule.rule_id, rule.description, related=related,
            )
    return pd.concat([corrupted, pd.DataFrame(appended)], ignore_index=True), pd.DataFrame(events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=43, help="nonnegative random seed")
    parser.add_argument("--output-dir", type=Path, default=CLEAN.parent)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    output = args.output_dir / "synthetic_survey_corrupted.csv"
    manifest = args.output_dir / "error_manifest.csv"
    paths = [CLEAN, output, manifest]
    for index, path in enumerate(paths):
        for other in paths[:index]:
            if path.resolve() == other.resolve() or (
                path.exists() and other.exists() and path.samefile(other)
            ):
                parser.error("The clean input and both outputs must be separate files.")

    clean = pd.read_csv(CLEAN, dtype=str, keep_default_na=False)
    corrupted, events = inject_errors(clean, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    corrupted.to_csv(output, index=False)
    events.to_csv(manifest, index=False)
    print(f"Wrote {len(corrupted):,} rows and {len(corrupted.columns)} columns to {output}")
    print(f"Wrote {len(events)} events to {manifest}")


if __name__ == "__main__":
    main()
