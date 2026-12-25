"""Session-owned datasets, version snapshots and reviewed execution state."""

import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from surveyguard.data_management import make_dataset
from surveyguard.dataset_versions import VersionStore
from .mode import require_local

ROOT = Path(__file__).resolve().parents[1]


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


class Workspace:
    def __init__(self, root=None):
        require_local()
        root = ROOT / "data" / "app_workspaces" if root is None else Path(root)
        root.mkdir(parents=True, exist_ok=True)
        self._directory = TemporaryDirectory(dir=root, prefix="session-")
        self.path = Path(self._directory.name)
        self.store = VersionStore(self.path / "versions")
        self.versions = {}
        self.datasets = {}
        self.active = None
        self.results = {}
        self.previews = {}
        self.configurations = {}
        self.audits = {}
        self.operations = []
        self.sequence = 0

    @property
    def dataset(self):
        return self.datasets.get(self.active)

    def select(self, identifier):
        if identifier not in self.versions:
            raise ValueError("Unknown dataset version.")
        if identifier != self.active:
            self.store.manifest(identifier)
            self.active = identifier
            self.previews.clear()

    def add(self, dataset, *, label, kind="original", parents=(), source_reference=None,
            reconstruction=None, candidate_status=None, synthetic=False, warnings=()):
        identifier = f"v{self.sequence+1:03}"
        manifest = self.store.save(identifier, dataset, kind=kind, parents=list(parents),
                                   source_reference=source_reference, reconstruction=reconstruction,
                                   description=label, candidate_status=candidate_status, warnings=list(warnings))
        self.sequence += 1
        self.versions[identifier] = {**manifest, "label": label, "synthetic": bool(synthetic)}
        self.datasets[identifier] = dataset
        self.operations.append({"version": identifier, "operation": kind, "description": label})
        self.active = identifier
        self.previews.clear()
        return identifier

    def add_source(self, data, metadata, label, *, synthetic=False):
        dataset = make_dataset(data, f"source-{uuid4().hex}", metadata=metadata)
        return self.add(dataset, label=label, source_reference=label, synthetic=synthetic)

    def record_result(self, name, config, result, *, version=None):
        version = version or self.active
        entry = {"version": version, "configuration": copy.deepcopy(config), "signature": signature(config), "result": result}
        self.results.setdefault(version, {})[name] = entry
        return entry

    def result(self, name, config=None, *, version=None):
        entry = self.results.get(version or self.active, {}).get(name)
        if entry is not None and (config is None or entry["signature"] == signature(config)):
            return entry
        return None

    def preview(self, operation, config, result, *, parents=None):
        parents = list(parents or [self.active])
        if self.active != parents[0] or any(parent not in self.versions for parent in parents):
            raise ValueError("Preview parents must be available and start with the active version.")
        entry = {"nonce": uuid4().hex, "parents": parents, "configuration": copy.deepcopy(config),
                 "signature": signature(config), "result": result}
        self.previews[operation] = entry
        return entry

    def current_preview(self, operation, config, *, parents=None):
        entry = self.previews.get(operation)
        parents = list(parents or [self.active])
        if entry is None:
            return None
        if entry["parents"] != parents or entry["signature"] != signature(config):
            self.previews.pop(operation, None)
            return None
        return entry

    def commit(self, operation, config, nonce, *, label, kind, parents=None, reconstruction=None):
        entry = self.current_preview(operation, config, parents=parents)
        if entry is None or entry["nonce"] != nonce or self.active != entry["parents"][0]:
            raise ValueError("Preview is stale or already executed; preview the current configuration again.")
        result = entry["result"]
        dataset = result["dataset"]
        if dataset is None:
            raise ValueError("Preview contains no candidate dataset.")
        synthetic = all(self.versions[parent]["synthetic"] for parent in entry["parents"])
        status = result.get("status", {}).get("candidate_status")
        if status is None and any(self.versions[parent].get("candidate_status")=="incomplete_candidate" for parent in entry["parents"]):
            status = "incomplete_candidate"
        identifier = self.add(dataset, label=label, kind=kind, parents=entry["parents"], reconstruction=reconstruction,
                              candidate_status=status, synthetic=synthetic, warnings=result.get("warnings", []))
        self.audits[identifier] = {"operation": operation, "configuration": entry["configuration"], "result": result}
        return identifier

    def close(self):
        self._directory.cleanup()
