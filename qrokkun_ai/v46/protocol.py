"""Pv46 schedules, source archival (v46 closure), and preserved Pv37 control pin verification."""
from __future__ import annotations

import re
import tarfile

from qrokkun_ai.v35.protocol import FINAL_SEEDS, better, paired
from qrokkun_ai.v38.protocol import validate_record
from qrokkun_ai.v40.protocol import (
    OLD_COMMIT,
    OLD_DIGEST,
    checked_hash,
    consume_control,
    expected_control_names,
    freeze_control,
    main as _v40_protocol_main,
    prepare_control,
    read,
    read_pinned_json,
    require_coverage,
)

from .fingerprint import ROOT, source_files

SCHEDULE = list(range(0, 1001, 10))
RL_SCHEDULE = list(range(10, 1001, 10))


def training_seeds(update: int, episodes: int = 20) -> list[int]:
    u = int(update)
    ep = int(episodes)
    return list(range(100000 + (u - 1) * ep, 100000 + u * ep))


def archive_source(commit: str, destination) -> None:
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("explicit 40-hex source commit required")
    paths = source_files()
    with tarfile.open(destination, "x", pax_headers={"qrokkun.source_commit": commit}) as archive:
        for p in paths:
            archive.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)


def main(argv=None) -> int:
    return _v40_protocol_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
