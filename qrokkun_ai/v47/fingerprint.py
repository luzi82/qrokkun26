"""Pv47 production closure, including imported kernels and historical control validators."""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

from qrokkun_ai.v46.fingerprint import ROOT, source_files as base_source_files

V47_DIR = ROOT / "qrokkun_ai" / "v47"


def source_files() -> list[Path]:
    files = set(base_source_files())
    for p in V47_DIR.glob("*.py"):
        if p.is_file():
            files.add(p)
    contract = V47_DIR / "contract.json"
    if contract.is_file():
        files.add(contract)
    pending = list(files)
    visited = set()
    while pending:
        path = pending.pop()
        if path in visited or not path.is_file() or path.suffix != '.py': continue
        visited.add(path); files.add(path)
        parts = list(path.relative_to(ROOT).parts[:-1])
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import): names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = (parts[:len(parts)-node.level+1] if node.level else [])
                prefix += (node.module or '').split('.') if node.module else []
                names = ['.'.join(prefix)] + ['.'.join(prefix+[a.name]) for a in node.names]
            for name in names:
                if not name.startswith(('qrokkun_ai','qrokkun_env')): continue
                target = ROOT.joinpath(*name.split('.'))
                target = target.with_suffix('.py') if target.with_suffix('.py').is_file() else target/'__init__.py'
                if target.is_file() and 'tests' not in target.parts: pending.append(target)
    return sorted(files, key=lambda p: str(p.relative_to(ROOT)))


def source_digest() -> str:
    h = hashlib.sha256()
    for p in source_files():
        h.update(str(p.relative_to(ROOT)).encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()
