"""Original Pv37 pins, disjoint warmup/RL seed schedules, and v45 source archive."""
from qrokkun_ai.v40.protocol import *
from .fingerprint import ROOT, source_files

RL_SCHEDULE = list(range(10, 1001, 10))
WARMUP_SEED_BASE = 80000


def warmup_seeds(warmup_update: int, episodes: int = 20) -> list[int]:
    if warmup_update <= 0 or episodes <= 0:
        raise ValueError("positive warmup_update and episodes required")
    start = WARMUP_SEED_BASE + (warmup_update - 1) * episodes
    return list(range(start, start + episodes))


def rl_training_seeds(update: int, episodes: int = 20) -> list[int]:
    if update <= 0 or episodes <= 0:
        raise ValueError("positive update and episodes required")
    start = 100000 + (update - 1) * episodes
    return list(range(start, start + episodes))


def archive_source(commit, destination):
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("explicit source commit required")
    paths = source_files()
    with tarfile.open(destination, "x", pax_headers={"qrokkun.source_commit": commit}) as archive:
        for p in paths:
            archive.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)


if __name__ == "__main__":
    raise SystemExit(main())
