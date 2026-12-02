"""Production source fingerprint for v46 (independent of v44/v45; excludes tests and docs)."""
from __future__ import annotations

import hashlib
from pathlib import Path

from qrokkun_ai.v40.fingerprint import ROOT, source_files as base_source_files

V46_DIR = ROOT / "qrokkun_ai" / "v46"


def source_files() -> list[Path]:
    files = set(base_source_files())
    for p in V46_DIR.glob("*.py"):
        if p.is_file():
            files.add(p)
    contract = V46_DIR / "contract.json"
    if contract.is_file():
        files.add(contract)
    return sorted(files, key=lambda p: str(p.relative_to(ROOT)))


def source_digest() -> str:
    h = hashlib.sha256()
    for p in source_files():
        h.update(str(p.relative_to(ROOT)).encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()
