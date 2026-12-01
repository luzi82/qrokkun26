"""All 75 base closure files plus v45 production Python and contract."""
import hashlib
from qrokkun_ai.v40.fingerprint import ROOT, source_files as base_files


def source_files():
    return sorted(
        set(base_files())
        | set((ROOT / "qrokkun_ai/v45").glob("*.py"))
        | {ROOT / "qrokkun_ai/v45/contract.json"}
    )


def source_digest():
    digest = hashlib.sha256()
    for path in source_files():
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
