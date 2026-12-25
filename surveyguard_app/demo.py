"""Explicitly selected fictional data and demonstration configurations."""

import json
import pandas as pd
from .state import ROOT
from .mode import require_local

DEMOS = {
    "Synthetic survey — clean reference": "synthetic_survey_clean.csv",
    "Synthetic survey — corrupted": "synthetic_survey_corrupted.csv",
    "Synthetic survey design — probability sample": "survey_design_demo/sample.csv",
    "Synthetic individuals — small fixture": "data_management_demo/fixtures/individuals.csv",
    "Synthetic households — small fixture": "data_management_demo/fixtures/households.csv",
}


BUNDLED = dict(zip(DEMOS, ("reference.csv", "corrupted.csv", "design.csv", "individuals.csv", "households.csv"), strict=True))


def example(name):
    require_local()
    if name not in {"validation_rules", "cleaning_config", "readiness_config", "utility_analyses", "generalization", "survey_design"}:
        raise ValueError("Unknown synthetic configuration.")
    return json.loads((ROOT / "examples" / f"synthetic_{name}.json").read_text(encoding="utf-8"))


def load_demo(workspace, label):
    require_local()
    path = ROOT / "data" / DEMOS[label]
    if not path.exists():
        path = ROOT / "demo_assets" / BUNDLED[label]
    dtype = {"respondent_id": "string", "household_id": "string", "person_id": "string"}
    frame = pd.read_csv(path, dtype=dtype, dtype_backend="numpy_nullable")
    return workspace.add_source(frame, None, label, synthetic=True)
