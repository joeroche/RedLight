#!/usr/bin/env python3
"""Verify byte-preserved imports against their recorded source identities."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "upstream-manifest.json").read_text())
    errors = []
    for entry in manifest["files"]:
        path = root / entry["imported_path"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            errors.append(entry["imported_path"])
    if errors:
        raise SystemExit("Upstream identity mismatch: " + ", ".join(errors))
    print(f"Verified {len(manifest['files'])} imported files from {manifest['commit']}")


if __name__ == "__main__":
    main()
