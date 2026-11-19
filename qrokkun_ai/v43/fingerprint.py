"""Pv42 dependency closure plus version-local production source and contract."""
import hashlib
from qrokkun_ai.v42.fingerprint import ROOT, source_files as base_files

def source_files():
    return sorted(set(base_files()) | set((ROOT/'qrokkun_ai/v43').glob('*.py')) | {ROOT/'qrokkun_ai/v43/contract.json'})

def source_digest():
    digest=hashlib.sha256()
    for path in source_files():
        digest.update(str(path.relative_to(ROOT)).encode()); digest.update(path.read_bytes())
    return digest.hexdigest()
