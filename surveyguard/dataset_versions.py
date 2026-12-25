"""Immutable local snapshots with checksums and declarative replay."""

import hashlib
import json
import re
from datetime import date, datetime, time, timezone
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .cleaning import dataset_checksum
from .data_management import ManagedDataset, compare_datasets, generalize_dataset, transform_dataset, view_dataset
from .dataset_combination import append_datasets, merge_datasets


_KINDS = {"original", "cleaned", "generalized", "anonymized", "derived", "merged", "appended"}
_FILES = ("data.parquet", "metadata.json", "lineage.json", "configuration.json")


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write(path, value):
    path.write_text(_json(value), encoding="utf-8")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _lineage(dataset):
    return [{"record_ref": row.record_ref, "origins": list(row.origins)}
            for row in dataset.lineage.itertuples(index=False)]


# Parquet native storage can conflate Python object scalars and different missing markers.
_NUMPY_SCALARS = {kind.__name__: kind for kind in (np.bool_, np.int8, np.int16, np.int32, np.int64,
                 np.uint8, np.uint16, np.uint32, np.uint64, np.float16, np.float32, np.float64)}


def _encode_scalar(value):
    if value is None:
        tag, payload = "none", None
    elif value is pd.NA:
        tag, payload = "pandas_na", None
    elif value is pd.NaT:
        tag, payload = "pandas_nat", None
    elif isinstance(value, pd.Timestamp):
        tag, payload = "timestamp", [value.isoformat(), str(value.tz) if value.tz else None]
    elif isinstance(value, pd.Timedelta):
        tag, payload = "timedelta", value.isoformat()
    elif type(value) in (date, datetime, time):
        tag, payload = type(value).__name__, value.isoformat()
    elif type(value) is Decimal:
        tag, payload = "decimal", str(value)
    elif type(value) is str:
        tag, payload = "str", value
    elif type(value) is bool:
        tag, payload = "bool", value
    elif type(value) is int:
        tag, payload = "int", str(value)
    elif type(value) is float:
        tag, payload = "float", value.hex()
    elif type(value).__name__ in _NUMPY_SCALARS and type(value) is _NUMPY_SCALARS[type(value).__name__]:
        tag = "numpy:" + type(value).__name__
        payload = float(value).hex() if isinstance(value, np.floating) else str(int(value))
    else:
        raise ValueError(f"Unsupported object scalar in exact snapshot: {type(value).__name__}.")
    return json.dumps([tag, payload], ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _decode_scalar(encoded):
    tag, value = json.loads(encoded)
    if tag == "none":
        return None
    if tag == "pandas_na":
        return pd.NA
    if tag == "pandas_nat":
        return pd.NaT
    if tag == "timestamp":
        stamp = pd.Timestamp(value[0])
        return stamp.tz_convert(value[1]) if value[1] else stamp
    if tag == "timedelta":
        return pd.Timedelta(value)
    if tag in ("date", "datetime", "time"):
        return {"date":date, "datetime":datetime, "time":time}[tag].fromisoformat(value)
    if tag == "decimal":
        return Decimal(value)
    if tag == "str" and isinstance(value, str):
        return value
    if tag == "bool" and type(value) is bool:
        return value
    if tag == "int":
        return int(value)
    if tag == "float":
        return float.fromhex(value)
    if tag.startswith("numpy:") and tag[6:] in _NUMPY_SCALARS:
        kind = _NUMPY_SCALARS[tag[6:]]
        return kind(float.fromhex(value) if issubclass(kind, np.floating) else int(value))
    raise ValueError("Invalid tagged scalar snapshot encoding.")


def _read_snapshot(path, encoding):
    data = pd.read_parquet(path)
    if not isinstance(encoding, dict) or any(column not in data for column in encoding):
        raise ValueError("Unsupported snapshot storage encoding.")
    for column, kind in encoding.items():
        if kind == "tagged_scalar_v1":
            data[column] = pd.Series([_decode_scalar(value) for value in data[column]], dtype=object)
        elif isinstance(kind, str) and kind.startswith("datetime_dtype_v1:"):
            dtype = pd.api.types.pandas_dtype(kind.split(":", 1)[1])
            if not pd.api.types.is_datetime64_any_dtype(dtype) or not pd.api.types.is_datetime64_any_dtype(data[column]):
                raise ValueError("Unsupported datetime snapshot encoding.")
            data[column] = data[column].astype(dtype)
        else:
            raise ValueError("Unsupported snapshot storage encoding.")
    return data


def _write_snapshot(data, path):
    import pyarrow as pa
    checksum = dataset_checksum(data)
    # Native Parquet may round-trip timestamp seconds as milliseconds. Store its original resolution.
    temporal = {column: f"datetime_dtype_v1:{data[column].dtype}" for column in data
                if pd.api.types.is_datetime64_any_dtype(data[column])}
    try:
        data.to_parquet(path, index=False)
        restored = pd.read_parquet(path)
        if dataset_checksum(restored) == checksum:
            return {}
        changed_temporal = {column: kind for column, kind in temporal.items() if restored[column].dtype != data[column].dtype}
        if changed_temporal and dataset_checksum(_read_snapshot(path, changed_temporal)) == checksum:
            return changed_temporal
    except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError):
        pass
    # Fall back only for scalar object columns; verify exact logical equality after decoding.
    encoded = data.copy()
    object_columns = [column for column in data if pd.api.types.is_object_dtype(data[column])]
    if not object_columns:
        raise ValueError("Parquet cannot preserve this frame exactly; explicitly harmonize its storage types before versioning.")
    encoding = {**temporal, **{column: "tagged_scalar_v1" for column in object_columns}}
    for column in object_columns:
        encoded[column] = pd.Series([_encode_scalar(value) for value in data[column]], dtype="string")
    encoded.to_parquet(path, index=False)
    if dataset_checksum(_read_snapshot(path, encoding)) != checksum:
        raise ValueError("Snapshot cannot preserve this frame exactly; explicitly harmonize unsupported storage types.")
    return encoding


class VersionStore:
    """Store snapshots locally; a correction receives a new version identifier."""

    def __init__(self, root):
        if "://" in str(root):
            raise ValueError("Version stores require a local directory.")
        self.root = Path(root)

    def _path(self, version_id):
        if not isinstance(version_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", version_id):
            raise ValueError("Use a safe, nonempty version identifier.")
        path = self.root / version_id
        if path.is_symlink():
            raise ValueError("Version directories cannot be symbolic links.")
        return path

    def save(self, version_id, dataset, *, kind, parents=(), source_reference=None,
             reconstruction=None, description, warnings=(), candidate_status=None):
        path = self._path(version_id)
        if path.exists():
            raise FileExistsError(path)
        if kind not in _KINDS or not isinstance(description, str) or not description.strip():
            raise ValueError("Specify a version kind and transformation description.")
        if not isinstance(parents, (tuple, list)) or len(set(parents)) != len(parents):
            raise ValueError("Parent version IDs must be distinct.")
        if (kind == "original") != (not parents):
            raise ValueError("Originals have no parents; derived versions require parents.")
        if kind == "original" and not source_reference:
            raise ValueError("Record an original source reference.")
        if not isinstance(warnings, (list, tuple)) or any(not isinstance(w, str) for w in warnings):
            raise ValueError("Warnings must be text entries.")
        if kind in ("generalized", "anonymized") and candidate_status is None:
            candidate_status = "candidate_requires_review"
        parent_info, origins, references = {}, set(), {}
        for parent in parents:
            previous = self.load(parent)
            parent_info[parent] = _hash(self._path(parent) / "manifest.json")
            for row in previous.lineage.itertuples(index=False):
                origins.update(row.origins)
                if row.record_ref in references and references[row.record_ref] != row.origins:
                    raise ValueError("Parent record references have inconsistent origins.")
                references[row.record_ref] = row.origins
        if parents:
            for row in dataset.lineage.itertuples(index=False):
                if not set(row.origins) <= origins or (row.record_ref in references and references[row.record_ref] != row.origins):
                    raise ValueError("Version lineage is incompatible with its parents.")
        if reconstruction is not None:
            if not isinstance(reconstruction, dict) or set(reconstruction) != {"operation", "config"}:
                raise ValueError("Reconstruction needs an operation and configuration.")
            replayed = self._replay(parents, reconstruction)
            self._assert_same(dataset, replayed)
        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.root, prefix=".snapshot-") as temporary:
            staging = Path(temporary)
            encoding = _write_snapshot(dataset.data, staging / "data.parquet")
            checksum = dataset_checksum(dataset.data)
            _write(staging / "metadata.json", dataset.metadata)
            _write(staging / "lineage.json", _lineage(dataset))
            _write(staging / "configuration.json", reconstruction)
            manifest = {"version_id": version_id, "kind": kind, "parents": list(parents),
                        "parent_manifest_checksums": parent_info, "source_reference": source_reference,
                        "rows": len(dataset.data), "columns": len(dataset.data.columns),
                        "dataset_checksum": checksum, "metadata_checksum": _hash(staging / "metadata.json"),
                        "file_checksums": {name: _hash(staging / name) for name in _FILES},
                        "configuration_reference": "configuration.json" if reconstruction is not None else None,
                        "created_utc": datetime.now(timezone.utc).isoformat(), "description": description,
                        "warnings": list(warnings), "candidate_status": candidate_status}
            if encoding:
                manifest["storage_encoding"] = encoding
            _write(staging / "manifest.json", manifest)
            # Reserve the final name exclusively before publishing any snapshot files.
            path.mkdir()
            try:
                for name in (*_FILES, "manifest.json"):
                    (staging / name).replace(path / name)
            except BaseException:
                for name in (*_FILES, "manifest.json"):
                    (path / name).unlink(missing_ok=True)
                path.rmdir()
                raise
        return manifest

    def manifest(self, version_id):
        path = self._path(version_id)
        manifest = _read(path / "manifest.json")
        if manifest.get("version_id") != version_id or set(manifest.get("file_checksums", {})) != set(_FILES):
            raise ValueError("Invalid version manifest.")
        for name, expected in manifest["file_checksums"].items():
            if (path / name).is_symlink() or _hash(path / name) != expected:
                raise ValueError(f"Version checksum mismatch for {name}.")
        if manifest["metadata_checksum"] != manifest["file_checksums"]["metadata.json"]:
            raise ValueError("Metadata checksum mismatch.")
        for parent, expected in manifest["parent_manifest_checksums"].items():
            if _hash(self._path(parent) / "manifest.json") != expected:
                raise ValueError("Parent manifest checksum mismatch.")
        return manifest

    def load(self, version_id):
        manifest = self.manifest(version_id)
        path = self._path(version_id)
        data = _read_snapshot(path / "data.parquet", manifest.get("storage_encoding", {}))
        if data.shape != (manifest["rows"], manifest["columns"]) or dataset_checksum(data) != manifest["dataset_checksum"]:
            raise ValueError("Version data checksum or dimensions mismatch.")
        lineage = pd.DataFrame(_read(path / "lineage.json"), columns=["record_ref", "origins"])
        return ManagedDataset(data, _read(path / "metadata.json"), lineage)

    def _replay(self, parents, reconstruction):
        operation, config = reconstruction["operation"], reconstruction["config"]
        if not isinstance(config, dict):
            raise ValueError("Replay configuration must be an object.")
        data = [self.load(parent) for parent in parents]
        if operation in ("cleaning", "generalization", "view", "anonymization") and len(data) == 1:
            if operation == "cleaning":
                return transform_dataset(data[0], **config)["dataset"]
            if operation == "generalization":
                return generalize_dataset(data[0], config)["dataset"]
            if operation == "anonymization":
                from .managed_analysis import anonymize_dataset
                return anonymize_dataset(data[0], config)["dataset"]
            return view_dataset(data[0], **config)
        if operation in ("merge", "append") and len(data) == 2:
            function = merge_datasets if operation == "merge" else append_datasets
            return function(*data, **config)["dataset"]
        raise ValueError("Unsupported reconstruction operation or parent count.")

    @staticmethod
    def _assert_same(expected, actual):
        if (actual is None or dataset_checksum(expected.data) != dataset_checksum(actual.data)
                or expected.metadata != actual.metadata or _lineage(expected) != _lineage(actual)):
            raise ValueError("Configuration replay did not reproduce data, metadata and lineage.")

    def reconstruct(self, version_id):
        """Replay available parent snapshots and verify against the stored version."""
        expected = self.load(version_id)
        manifest = self.manifest(version_id)
        reconstruction = _read(self._path(version_id) / "configuration.json")
        if reconstruction is None:
            raise ValueError("No reproducible transformation configuration is available for this version.")
        result = self._replay(manifest["parents"], reconstruction)
        self._assert_same(expected, result)
        return result

    def compare(self, original, candidate, *, paired=False):
        return compare_datasets(self.load(original), self.load(candidate), paired=paired)
