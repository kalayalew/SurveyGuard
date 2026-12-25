"""Read bounded, verified synthetic tables and specifications for the public workflows."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from threading import BoundedSemaphore

import pandas as pd

from surveyguard.analysis import descriptive_statistics
from surveyguard.survey_design import run_survey_analysis

from .mode import mode

_ASSETS = Path(__file__).resolve().parents[1] / "demo_assets"
_MANIFEST_SHA = "32619c9cdda1320f9c1b6baec47c8a84f507fee2fed1148d876001bfa86b75fa"
_SHAPES = {"reference.csv": (5000, 32), "corrupted.csv": (5025, 32), "design.csv": (235, 10)}
_LIMITS = {name: 1_100_000 for name in _SHAPES}
_LIMITS.update({"design.csv": 16_384, "evidence.json": 32_768, "checksums.json": 1024})
MEASURES = {"Age": "age", "Household income": "household_income", "Years of schooling": "years_of_schooling"}
SCENARIOS = (5, 3)
RENDER_SLOTS = BoundedSemaphore(2)


def _read(name, digest):
    if mode() != "demo" or type(name) is not str or name not in _LIMITS:
        raise PermissionError("Unavailable in this demonstration.")
    path = _ASSETS / name
    if _ASSETS.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Invalid demonstration asset.")
    limit = _LIMITS[name]
    with path.open("rb") as source:
        contents = source.read(limit + 1)
    if len(contents) > limit or sha256(contents).hexdigest() != digest:
        raise ValueError("Unverified demonstration asset.")
    return contents


def asset(name):
    if type(name) is not str or (name not in _SHAPES and name != "evidence.json"):
        raise PermissionError("Only bundled fictional scenarios are available.")
    hashes = json.loads(_read("checksums.json", _MANIFEST_SHA))
    return _read(name, hashes[name])


def frame(name):
    if type(name) is not str or name not in _SHAPES:
        raise PermissionError("Unknown demonstration table.")
    rows, columns = _SHAPES[name]
    data = pd.read_csv(BytesIO(asset(name)), nrows=rows + 1, compression=None)
    if data.shape != (rows, columns):
        raise ValueError("Unexpected demonstration dimensions.")
    return data


def evidence(k):
    if type(k) is not int or k not in SCENARIOS:
        raise ValueError("Choose one of the reviewed thresholds.")
    report = json.loads(asset("evidence.json"))
    scenario = report["scenarios"][str(k)]
    if scenario["k"] != k or scenario["review"]["release_authorized"] is not False:
        raise ValueError("Unusable demonstration evidence.")
    return report["quality"], scenario


def describe(measure):
    if type(measure) is not str or measure not in MEASURES:
        raise ValueError("Choose a listed measurement.")
    column = MEASURES[measure]
    data = frame("reference.csv")
    estimates = descriptive_statistics(data, [column]).set_index("statistic").estimate
    counts = data.groupby("region")[column].agg(["mean", "size"])
    return estimates, counts


def design_mean():
    design = json.loads(asset("evidence.json"))["design"]
    data = frame("design.csv")
    specification = {"id": "income_mean", "type": "estimate",
                     "parameters": {"column": "income", "statistic": "mean"}}
    result = run_survey_analysis(data, design, specification).iloc[0]
    return result, data.income.mean(), len(data)


_CONFIGS = {
    'validation_rules': '3d8577b2b131da4a8c573d2e22e7ad1ee2c31e3f00fe3543c4b5b62a5ddb0340',
    'generalization': 'd7c70e093923f9f0d4e34b9ebc1c8aebe89cd04222bfe576a094aead77b83d10',
    'survey_design': '3f0fd5874c546d7f113d1879520f306a733fff073dffa2b45753b734b498e273',
    'readiness_config': 'd4416bc913bf30f9aaa153414cdc937228c4406ec31da56b1f9c402e6670d556',
    'cleaning_config': 'ba5f9393cc64d812226132a84db4745d8fc3a180d1f538df3ba41a837bf42f8d',
}


def configuration(key):
    """Resolve a reviewed scenario identifier before touching any files."""
    if mode() != "demo" or type(key) is not str or key not in _CONFIGS:
        raise PermissionError("Unsupported example settings.")
    folder = _ASSETS.parent / "examples"
    path = folder / f"synthetic_{key}.json"
    if folder.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Example specification unavailable.")
    with path.open("rb") as source:
        raw = source.read(32769)
    if len(raw) > 32768 or sha256(raw).hexdigest() != _CONFIGS[key]:
        raise ValueError("Unverified example specification.")
    return json.loads(raw)
