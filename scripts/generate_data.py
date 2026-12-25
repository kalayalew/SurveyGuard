"""Generate the clean Synthetic Socioeconomic and Employment Survey."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


RESPONDENT_COUNT = 5_000
REGIONS = {
    "Avenor": ("Avenor Vale", "Avenor Ridge", "Avenor Reach"),
    "Brelith": ("Brelith Vale", "Brelith Ridge", "Brelith Reach"),
    "Corvane": ("Corvane Vale", "Corvane Ridge", "Corvane Reach"),
    "Demerin": ("Demerin Vale", "Demerin Ridge", "Demerin Reach"),
    "Elarune": ("Elarune Vale", "Elarune Ridge", "Elarune Reach"),
}
OUTPUT = Path(__file__).resolve().parents[1] / "data" / "synthetic_survey_clean.csv"


def draw_households(rng):
    households = []
    remaining = RESPONDENT_COUNT
    while remaining:
        region = rng.choice(list(REGIONS), p=[0.24, 0.21, 0.19, 0.18, 0.18])
        district = rng.choice(REGIONS[region])
        urban = rng.random() < (0.68 if district.endswith("Vale") else 0.32)
        size = int(np.clip(1 + rng.poisson(2.4 if urban else 3.2), 1, 10))
        adults = min(1 + rng.binomial(size - 1, 0.64), remaining)
        income = round(float(rng.lognormal(np.log(250 + 90 * adults + 180 * urban), 0.68)), 2)
        low_resources = income / np.sqrt(size) < 220
        food_insecurity = rng.choice(
            ["None or mild", "Moderate", "Severe"],
            p=[0.47, 0.37, 0.16] if low_resources else [0.83, 0.14, 0.03],
        )
        characteristics = {
            "household_id": f"H{len(households) + 1:05d}",
            "region": region,
            "district": district,
            "residence_type": "Urban" if urban else "Rural",
            "population_group": rng.choice(
                ["Aster", "Brindle", "Celyn"], p=[0.57, 0.28, 0.15]
            ),
            "household_size": size,
            "household_income": income,
            "food_insecurity": food_insecurity,
            "receives_assistance": rng.random() < (
                0.34 if food_insecurity != "None or mild" else 0.08
            ),
        }
        households.append((characteristics, adults))
        remaining -= adults
    return households


def draw_adult_roster(rng, adults):
    head_age = int(np.clip(np.rint(rng.normal(46, 14)), 18, 90))
    has_spouse = adults > 1 and rng.random() < 0.64
    roster = [("Head", head_age, has_spouse)]
    if has_spouse:
        spouse_age = int(np.clip(head_age + np.rint(rng.normal(0, 5)), 18, 90))
        roster.append(("Spouse or partner", spouse_age, True))
    for _ in range(adults - len(roster)):
        if head_age >= 36 and rng.random() < 0.55:
            roster.append(("Adult child", int(rng.integers(18, head_age - 17)), False))
        else:
            relationship = rng.choice(["Other relative", "Non-relative"], p=[0.82, 0.18])
            age = int(np.clip(np.rint(rng.normal(39, 16)), 18, 90))
            roster.append((relationship, age, False))
    return roster


def draw_education(rng, age, urban):
    schooling = int(np.clip(
        np.rint(rng.normal(9 + 2 * urban - 0.07 * (age - 35), 4)),
        0,
        min(22, age - 6),
    ))
    level = np.searchsorted([1, 6, 12, 15], schooling, side="right")
    literacy_probability = 0.22 + 0.76 * (1 - np.exp(-schooling / 3))
    return {
        "education_level": [
            "No schooling", "Some primary", "Primary", "Secondary", "Postsecondary"
        ][level],
        "years_of_schooling": schooling,
        "literacy": rng.random() < literacy_probability,
        "vocational_training": rng.random() < min(0.48, 0.07 + 0.02 * schooling + 0.05 * urban),
    }


def draw_employment(rng, age, urban, schooling, trained, earnings_limit):
    potential_experience = max(0, age - max(15, 6 + schooling))
    participation = np.clip(
        0.82 - 0.22 * (age < 23) - 0.45 * (age >= 65)
        + 0.005 * (schooling - 8) + 0.07 * trained,
        0.05, 0.97,
    )
    unemployment = np.clip(
        0.20 + 0.09 * (age < 25) + 0.04 * urban - 0.008 * schooling - 0.04 * trained,
        0.03, 0.50,
    )
    employed = False
    status = "Outside labor force"
    search = False
    if potential_experience and rng.random() < participation:
        employed = rng.random() >= unemployment
        status = "Employed" if employed else "Unemployed"
        search = not employed
    duration = (
        min(int(rng.geometric(0.14) - 1), 12 * (age - 15))
        if status == "Unemployed" else pd.NA
    )
    experience = int(rng.binomial(potential_experience, 0.70))
    employment_type = sector = hours = earnings = contract = pd.NA
    if employed:
        employment_type = rng.choice(
            ["Employee", "Self-employed", "Unpaid family worker"],
            p=[0.72, 0.24, 0.04] if urban else [0.42, 0.46, 0.12],
        )
        sector = rng.choice(
            ["Agriculture", "Industry", "Services"],
            p=[0.08, 0.25, 0.67] if urban else [0.55, 0.16, 0.29],
        )
        hours = int(np.clip(np.rint(rng.normal(41, 10)), 1, 80))
        earnings = 0.0
        if employment_type != "Unpaid family worker":
            median = np.exp(4.7 + 0.07 * schooling + 0.008 * experience + 0.22 * urban)
            # Bound each adult's earnings so the household total fits its income.
            proposed = rng.lognormal(np.log(median * hours / 40), 0.65)
            earnings = round(float(earnings_limit * proposed / (earnings_limit + proposed)), 2)
        if employment_type == "Employee":
            contract = rng.random() < min(0.92, 0.25 + 0.03 * schooling + 0.14 * urban)
    return {
        "employment_status": status,
        "employment_type": employment_type,
        "sector": sector,
        "hours_worked": hours,
        "monthly_earnings": earnings,
        "formal_contract": contract,
        "job_search": search,
        "unemployment_duration": duration,
        "work_experience": experience,
    }


def draw_finances(rng, household, urban):
    resources = household["household_income"] / np.sqrt(household["household_size"])
    bank_account = rng.random() < min(0.94, 0.20 + 0.18 * urban + 0.0009 * resources)
    savings = rng.random() < min(0.88, 0.12 + 0.19 * bank_account + 0.0006 * resources)
    borrowed = rng.random() < (
        0.16 + 0.10 * bank_account + 0.10 * (household["food_insecurity"] != "None or mild")
    )
    return {
        "bank_account": bank_account,
        "savings": savings,
        "savings_amount": max(0.01, round(float(rng.lognormal(np.log(resources * 0.6), 0.85)), 2))
        if savings else pd.NA,
        "borrowed": borrowed,
        "loan_amount": max(0.01, round(float(rng.lognormal(np.log(resources * 0.9), 0.9)), 2))
        if borrowed else pd.NA,
    }


def generate_data(seed=42):
    rng = np.random.default_rng(seed)
    households = draw_households(rng)
    records = []
    for household, adults in households:
        urban = household["residence_type"] == "Urban"
        earnings_limit = household["household_income"] / adults
        for relationship, age, partnered in draw_adult_roster(rng, adults):
            marriage_probabilities = [0.78, 0.19, 0.02, 0.01] if age < 28 else [0.24, 0.57, 0.11, 0.08]
            education = draw_education(rng, age, urban)
            employment = draw_employment(
                rng, age, urban, education["years_of_schooling"],
                education["vocational_training"], earnings_limit,
            )
            records.append({
                "respondent_id": f"R{len(records) + 1:05d}",
                "household_id": household["household_id"],
                "region": household["region"],
                "district": household["district"],
                "residence_type": household["residence_type"],
                "age": age,
                "gender": rng.choice(["Woman", "Man", "Nonbinary"], p=[0.505, 0.49, 0.005]),
                "marital_status": "Married or partnered" if partnered else rng.choice(
                    ["Never married", "Married or partnered", "Separated or divorced", "Widowed"],
                    p=marriage_probabilities,
                ),
                "population_group": household["population_group"],
                "household_size": household["household_size"],
                "relationship_to_head": relationship,
                **education,
                **employment,
                **draw_finances(rng, household, urban),
                "household_income": household["household_income"],
                "food_insecurity": household["food_insecurity"],
                "receives_assistance": household["receives_assistance"],
            })
    return pd.DataFrame.from_records(records).astype({
        "hours_worked": "Int64",
        "unemployment_duration": "Int64",
        "formal_contract": "boolean",
        "monthly_earnings": "Float64",
        "savings_amount": "Float64",
        "loan_amount": "Float64",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="nonnegative random seed")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="destination CSV")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    data = generate_data(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)
    print(f"Wrote {len(data):,} rows and {len(data.columns)} columns to {args.output}")


if __name__ == "__main__":
    main()
