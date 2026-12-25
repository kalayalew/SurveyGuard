"""Bounded, session-owned versions and reviewed live operations on bundled examples."""

from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from secrets import token_hex
from threading import BoundedSemaphore, Lock
from time import monotonic

import pandas as pd

from surveyguard.metadata import create_metadata, edit_metadata

from .mode import mode
from . import public_data as assets


SOURCES = {"Corrupted employment survey": "corrupted.csv", "Original employment survey": "reference.csv",
           "Probability sample": "design.csv"}
MAX_VERSIONS = 6
MAX_BYTES = 48 * 1024**2
MAX_RESULTS = 768 * 1024
MAX_JOBS = 60
MAX_REPORTS = 4
HEAVY_SLOT = BoundedSemaphore(1)
IDENTIFIERS = ("respondent_id", "household_id", "record_id", "psu")
DESIGN_FIELDS = ("sampling_weight", "stratum", "psu", "population_psus")
TYPES = {"Continuous": "numeric_continuous", "Discrete": "numeric_discrete",
         "Category": "categorical", "Ordered category": "ordinal", "Binary": "boolean", "Text": "text"}


def require_demo():
    if mode() != "demo":
        raise PermissionError("This research example is restricted to demonstration mode.")


def choice(value, options):
    if type(value) not in (str, int, float, bool) or value not in options:
        raise ValueError("Choose one of the available options.")
    return value


def fields(values, options, limit=4, minimum=1):
    if type(values) is not list or not minimum <= len(values) <= limit:
        raise ValueError(f"Choose between {minimum} and {limit} different variables.")
    for value in values:
        choice(value, options)
    if len(set(values)) != len(values):
        raise ValueError("Choose each variable once.")
    return values


def bounded(number, low, high, *, integer=False):
    if type(number) not in ((int,) if integer else (int, float)) or not low <= number <= high or not math.isfinite(number):
        raise ValueError(f"Choose a value between {low} and {high}.")
    return number


def fingerprint(options):
    if type(options) is not dict or len(options) > 12:
        raise ValueError("Use the controls for one analysis.")
    for key, value in options.items():
        if type(key) is not str or len(key) > 36:
            raise ValueError("Unknown setting.")
        values = value if type(value) is list else [value]
        if len(values) > 6 or any(type(v) not in (int, float, str, bool, type(None)) or
                                  isinstance(v, str) and len(v) > 64 for v in values):
            raise ValueError("Use only the short listed choices.")
    return sha256(json.dumps(options, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass
class Version:
    key: str
    name: str
    data: pd.DataFrame
    metadata: dict
    lineage: tuple
    parent: str | None = None
    transformed: tuple = ()
    disclosure: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)

    @property
    def numeric(self):
        eligible = {"numeric_discrete", "numeric_continuous", "boolean"}
        return [c for c in self.data.select_dtypes(include="number") if c not in DESIGN_FIELDS and
                self.metadata["variables"][c]["analytical_type"] in eligible and c not in IDENTIFIERS]

    @property
    def categories(self):
        return [c for c in self.data if c not in IDENTIFIERS and self.data[c].nunique() <= 20]

    @property
    def size(self):
        tables = sum(t.memory_usage(deep=True).sum() for result in self.results.values() for t in result.values())
        return (int(self.data.memory_usage(index=True, deep=True).sum()) + len(json.dumps(self.metadata))
                + 48 * len(self.lineage) + int(tables))


def definitions(data, survey):
    entries = {name: {"label": name.replace("_", " ").capitalize()} for name in data}
    if survey:
        for rule in assets.configuration("validation_rules")["rules"]:
            entry = entries[rule["variable"]]
            kind = rule["type"]
            if kind == "range":
                entry["valid_range"] = {key: rule[key] for key in ("min", "max", "integer") if key in rule}
            elif kind == "categories":
                entry["categories"] = rule["values"]
            elif kind == "required":
                entry["required"] = True
            elif kind == "skip":
                entry["applicable_when"] = rule["when"]
            elif kind == "conditional_required":
                entry["required"] = True
            else:
                entry.setdefault("validation_rules", []).append(rule)
        entries["monthly_earnings"]["label"] = "Monthly earnings"
    else:
        for name, role in zip(DESIGN_FIELDS, ("weight", "stratum", "psu", "internal")):
            entries[name].update(roles=[role], confirmed_roles=[role])
    for name in data:
        if name in IDENTIFIERS:
            entries[name]["analytical_type"] = "text"
        elif pd.api.types.is_numeric_dtype(data[name]) and not pd.api.types.is_bool_dtype(data[name]):
            entries[name]["analytical_type"] = "numeric_continuous" if name != "employed" else "boolean"
    return create_metadata(data, imported={"variables": entries}, suggest_roles=False)["metadata"]


def update_definition(version, variable, label, analytical_type, minimum=None, maximum=None,
                      categories=None, missing_code=None, units=""):
    import re
    choice(variable, version.data.columns)
    for value in (label, units):
        if type(value) is not str or not re.fullmatch(r"[\w .()/%–-]{0,64}", value):
            raise ValueError("Use up to 64 letters, digits, spaces or simple punctuation.")
    if not label.strip() or variable in (*IDENTIFIERS, *DESIGN_FIELDS):
        raise ValueError("Select an editable variable and supply its label.")
    info = {"label": label.strip(), "analytical_type": TYPES[choice(analytical_type, TYPES)], "units": units}
    if minimum is not None or maximum is not None:
        if variable not in version.numeric:
            raise ValueError("Select an observed numerical field for limits.")
        info["valid_range"] = {key: bounded(val, -1e7, 1e7) for key, val in (("min",minimum), ("max",maximum)) if val is not None}
    if categories is not None:
        options = list(version.data[variable].dropna().unique())
        info["categories"] = fields(categories, options, 6)
    if missing_code is not None:
        info["missing_codes"] = [bounded(missing_code, -9999, 9999)]
    result = edit_metadata(version.data, version.metadata, {"variables": {variable: info}})
    result["metadata"]["variables_edited"] = True
    return result["metadata"]


class Sandbox:
    """One synthetic lineage per browser session. No disk snapshots or shared frames."""

    def __init__(self, source="Corrupted employment survey"):
        require_demo()
        self.source = choice(source, SOURCES)
        data = assets.frame(SOURCES[source])
        self.survey = SOURCES[source] != "design.csv"
        self.prefix = token_hex(8)
        self.versions = {}
        self.active = self.prefix + "-1"
        self.versions[self.active] = Version(self.active, "Original", data, definitions(data, self.survey),
                                             tuple(range(len(data))))
        self.preview = None
        self.last = None
        self.jobs = 0
        self.reports = 0
        self.expensive = 0
        self.previous_job = 0
        self.lock = Lock()

    @property
    def original(self):
        return next(iter(self.versions))

    @property
    def current(self):
        require_demo()
        return self.versions[self.active]

    def select(self, key):
        require_demo()
        choice(key, self.versions)
        if key != self.active:
            self.active = key
            self.preview = self.last = None

    def _capacity(self, extra=0):
        if len(self.versions) >= MAX_VERSIONS or sum(item.size for item in self.versions.values()) + extra > MAX_BYTES:
            raise ValueError("Session version or memory limit reached. Reset to start a new experiment.")

    def _save(self, version):
        self._capacity(version.size)
        self.versions[version.key] = version
        self.active = version.key
        self.last = self.preview = None

    def _version(self, kind, data, *, lineage=None, metadata=None, transformed=None, disclosure=None):
        parent = self.current
        number = len(self.versions) + 1
        return Version(f"{self.prefix}-{number}", kind, data,
                       metadata if metadata is not None else deepcopy(parent.metadata),
                       parent.lineage if lineage is None else lineage, parent.key,
                       parent.transformed if transformed is None else transformed,
                       parent.disclosure if disclosure is None else disclosure)

    def run(self, action, options, *, token=None):
        from . import sandbox_analysis as analysis
        from . import sandbox_changes as changes
        from .sandbox_review import generate_report
        from .sandbox_tour import earnings_example
        from . import sandbox_statistics as stats

        require_demo()
        commands = {"earnings":earnings_example, "quality": analysis.quality, "describe": analysis.describe, "model": stats.estimate,
                    "paired": stats.paired, "saved": stats.saved_comparison,
                    "weighted": analysis.weighted, "risk": changes.risk, "clean": changes.clean,
                    "protect": changes.protect, "utility": analysis.utility, "metadata": update_definition,
                    "report": generate_report}
        choice(action, commands)
        signature = (self.active, action, fingerprint(options))
        if not self.lock.acquire(blocking=False):
            raise ValueError("One operation is already running in this session.")
        try:
            if token is not None:
                if type(token) is not str or len(token) != 32:
                    raise ValueError("Review the exact changes before confirming.")
                return self._confirm(signature, token)
            if self.last and self.last[0] == signature and action != "metadata":
                return self.last[1]
            heavy = action in {"earnings","clean", "protect", "quality", "utility", "model", "saved", "weighted", "risk", "paired"}
            if self.jobs >= MAX_JOBS or (heavy and self.expensive >= 24):
                raise ValueError("Session calculation budget reached. Reset the sandbox to begin again.")
            if action == "report" and self.reports >= MAX_REPORTS:
                raise ValueError("Four reports per session. Reset to begin again.")
            if action in {"metadata","clean","protect"}:
                self._capacity()
            if monotonic() - self.previous_job < .25:
                raise ValueError("Please wait a moment before running another analysis.")
            if heavy and not HEAVY_SLOT.acquire(blocking=False):
                raise ValueError("Another calculation is running. Please try again shortly.")
            self.jobs += 1
            self.expensive += int(heavy)
            self.previous_job = monotonic()
            self.last = self.preview = None
            try:
                if action == "earnings" and (self.source!=list(SOURCES)[1] or self.active!=self.original):
                    raise ValueError("Choose the original reference for this guided calculation.")
                if action in {"utility","paired","saved"}:
                    baseline = choice(options.get("baseline"), self.versions)
                    if list(self.versions).index(baseline) >= list(self.versions).index(self.active):
                        raise ValueError("Select an earlier version as the baseline.")
                    parameters = {key:value for key,value in options.items() if key != "baseline"}
                    result = commands[action](self.current, self.versions[baseline], **parameters)
                else:
                    if action == "metadata" and self.current.disclosure:
                        raise ValueError("Edit metadata before disclosure control.")
                    result = commands[action](self.current, **options)
            finally:
                if heavy:
                    HEAVY_SLOT.release()
            if action == "metadata":
                self._save(self._version("Metadata", self.current.data, metadata=result))
                return
            tables, evidence = result
            proposed = evidence.pop("preview", None)
            candidate = self._version(proposed[0], proposed[1], **proposed[2]) if proposed else None
            if candidate is not None:
                self._capacity(candidate.size)
            if not all(type(table) is pd.DataFrame and len(table) <= 200 and len(table.columns) <= 64
                       for table in tables.values()):
                raise ValueError("Choose fewer categories to fit the public table limits.")
            if sum(t.memory_usage(deep=True).sum() for t in tables.values()) > MAX_RESULTS:
                raise ValueError("The aggregate results exceed the session budget.")
            if sum(item.size for item in self.versions.values()) + (candidate.size if candidate else 0) + sum(
                    t.memory_usage(deep=True).sum() for t in tables.values()) > MAX_BYTES:
                raise ValueError("The session memory limit has been reached. Reset and start again.")
            if candidate is not None:
                candidate.results[action] = tables
                self.preview = (signature, token_hex(16), candidate)
            else:
                if action != "report":
                    self.current.evidence.pop("report", None)
                    self.current.results.pop("report", None)
                self.current.evidence[action] = deepcopy(evidence)
                self.current.results[action] = tables
                if action == "report":
                    self.reports += 1
            self.last = (signature, tables)
            return tables
        except TypeError as exc:
            raise ValueError("Choose valid fields and parameters for this operation.") from exc
        finally:
            self.lock.release()

    def _confirm(self, signature, token):
        if not self.preview or self.preview[:2] != (signature, token):
            self.preview = self.last = None
            raise ValueError("This preview has expired. Preview these settings again.")
        self._save(self.preview[2])

