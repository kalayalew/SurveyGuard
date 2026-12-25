"""Check the reviewed release allowlist and optionally make a fresh, history-free copy."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "release/public-files.txt"
PATTERNS = {
    "local identity": rb"(?:/Users/|/home/|[a-z]:\\\\Users\\\\|[\w.+-]{1,64}@[\w.-]{1,190}\.[a-z]{2,})",
    "institution or internal host": rb"world[ -]?bank|intranet\.|\.internal\b|\.corp\b|https?://(?:10\.|192\.168\.|172\.(?:1[6-9]|2[0-9]|3[01])\.)",
    "credential": rb"-----BEGIN [A-Z ]*PRIVATE KEY|\bAKIA[A-Z0-9]{16}|\bgh[pousr]_[a-z0-9]{30,}|\bsk-[a-z0-9_-]{20,}|(?:api[_-]?key|auth_token|access_token|password|secret_key)\s*[:=]\s*[\"']?[^\s\"']{6,}",
}
_ALLOWED = re.compile(
    r"(?:LICENSE|CITATION\.cff|(?:CHANGELOG|CONTRIBUTING|README|ROADMAP|SECURITY)\.md|app\.py|demo_app\.py|requirements\.txt|\.gitignore|\.gitattributes|"
    r"\.streamlit/config\.toml|\.github/workflows/tests\.yml|release/public-files\.txt|"
    r"(?:surveyguard|surveyguard_app(?:/pages)?|scripts|tests)/[a-z0-9_]+\.py|scripts/benchmark_survey_design\.R|"
    r"docs/[a-z0-9_]+\.md|docs/data_dictionary\.csv|examples/synthetic_[a-z0-9_]+\.json|"
    r"demo_assets/(?:(?:reference|corrupted|individuals|households|design)\.csv|(?:evidence|checksums)\.json))"
)


def public_files():
    names = MANIFEST.read_text(encoding="utf-8").splitlines()
    if not names or names != sorted(set(names)) or "release/public-files.txt" not in names:
        raise ValueError("Inventory must be sorted, unique and include itself.")
    for name in names:
        path = ROOT / name
        if (not _ALLOWED.fullmatch(name)
                or not path.is_file() or path.resolve() != path or path.stat().st_size > 2_000_000):
            raise ValueError(f"Unexpected release entry: {name}")
    return names


def check(contents, name):
    if b"\x00" in contents:
        raise ValueError(f"Unexpected binary: {name}")
    contents.decode("utf-8")
    # Avoid matching this scanner's own pattern declarations.
    if name == "scripts/release_inventory.py":
        contents = contents.split(b"PATTERNS = {", 1)[0] + contents.split(b"_ALLOWED = re.compile", 1)[1]
    for reason, pattern in PATTERNS.items():
        if re.search(pattern, contents, re.I):
            raise ValueError(f"Review {reason} in {name} before publishing.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracked", action="store_true", help="Require the Git index to match exactly.")
    parser.add_argument("--export", action="store_true", help="Write a new ignored build/public directory.")
    args = parser.parse_args()
    names = public_files()
    if args.tracked:
        tracked = subprocess.check_output(["git", "ls-files", "--cached", "-z"], cwd=ROOT)
        if sorted(tracked.decode().strip("\0").split("\0")) != names:
            raise ValueError("Index differs from inventory. Review git diff --cached --name-status.")
        if subprocess.run(["git", "diff", "--quiet", "--"], cwd=ROOT).returncode:
            raise ValueError("Worktree differs from index. Recheck reviewed files.")
    assets = json.loads((ROOT / "demo_assets/checksums.json").read_text())
    hashes = {}
    for name in names:
        contents = (ROOT / name).read_bytes()
        check(contents, name)
        hashes[name] = hashlib.sha256(contents).hexdigest()
        if name.startswith("demo_assets/") and not name.endswith("checksums.json"):
            if hashes[name] != assets[Path(name).name]:
                raise ValueError(f"Unverified release fixture: {name}")
    if args.export:
        destination = ROOT / "build/public"
        if destination.resolve() != destination or destination.exists():
            raise ValueError("Export requires a new, nonsymlinked build/public directory.")
        destination.mkdir(parents=True)
        for name in names:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            contents = (ROOT / name).read_bytes()
            if hashlib.sha256(contents).hexdigest() != hashes[name]:
                raise ValueError("Source changed during review. Quarantine this partial copy.")
            with target.open("xb") as handle:
                handle.write(contents)
        print("Created isolated build/public without Git history or working data.")
    print(f"Checked {len(names)} reviewed files. Inspect ownership and contents before publication.")


if __name__ == "__main__":
    main()
