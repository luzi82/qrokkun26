"""Pv46 pool adapter: injects PlayerV46, unfiltered v21 episode loop, and v46 source_digest into parent & spawned workers."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from qrokkun_ai.v31 import core
from qrokkun_ai.v37 import adapter as old
from qrokkun_ai.v39.adapter import bindings

from . import episode
from .fingerprint import source_digest
from .model import PlayerV46

_ORIGINAL_WORKER = old.worker


def _build_player_v46(hidden: int = 256) -> PlayerV46:
    return PlayerV46(hidden=int(hidden))


@contextmanager
def runtime(search: bool = False, root: str | None = None):
    if search:
        raise ValueError("v46 runtime forbids death-search sidecars")
    with old.runtime(False, root):
        with bindings(
            core,
            PlayerV21=_build_player_v46,
            source_digest=source_digest,
            run_episode=episode.run_episode,
        ):
            yield


class _StatsEnricher:
    """Annotates worker stats payload with the child's verified v46 source_tree_sha."""

    def __init__(self, conn, digest: str) -> None:
        self._conn = conn
        self._digest = digest

    def send(self, obj):
        if isinstance(obj, tuple) and len(obj) == 2 and obj[0] == "stats" and isinstance(obj[1], dict):
            enriched = dict(obj[1])
            enriched["source_tree_sha"] = self._digest
            return self._conn.send(("stats", enriched))
        return self._conn.send(obj)

    def __getattr__(self, name: str):
        return getattr(self._conn, name)


def _pool_worker_v46(conn, *args, search: bool, root: str):
    """Top-level spawn worker target: binds v46 runtime in child before entering v37/v31 worker loop."""
    original = old.runtime

    @contextmanager
    def nested(*a, **kw):
        old.runtime = original
        try:
            with runtime(*a, **kw):
                yield
        finally:
            old.runtime = nested

    with bindings(old, runtime=nested):
        return _ORIGINAL_WORKER(_StatsEnricher(conn, source_digest()), *args, search=search, root=root)


class EpisodePool(old.EpisodePool):
    def __init__(self, *args, stats_path=None, **kwargs):
        self.stop_check = kwargs.get("stop_check", lambda: False)
        self.stats_path = (
            Path(stats_path) if stats_path is not None else Path(kwargs["root"]).parent / "workers.json"
        )
        with runtime(False, str(kwargs.get("root"))):
            with bindings(old, worker=_pool_worker_v46):
                super().__init__(*args, **kwargs)

    def collect(self, *args, **kwargs):
        from qrokkun_ai.v32.pool import EpisodePool as Lifecycle

        with runtime(self.search, self.root):
            return Lifecycle.collect(self, *args, **kwargs)

    def shutdown_and_stats(self):
        from qrokkun_ai.v37.run import json_write

        stats = []
        errors = []
        expected = []
        try:
            for conn, proc in self.children:
                try:
                    if not proc.is_alive():
                        raise RuntimeError(f"worker pid={proc.pid} terminated before shutdown request")
                    conn.send(None)
                    expected.append((conn, proc))
                except BaseException as exc:
                    errors.append(exc)
            for conn, proc in expected:
                try:
                    kind, rest = self._recv_one(conn, proc, self.stop_check)
                    if kind != "stats" or rest[0]["pid"] != proc.pid:
                        raise RuntimeError(f"worker pid={proc.pid} invalid shutdown stats")
                    stats.append(rest[0])
                except BaseException as exc:
                    errors.append(exc)
                    if isinstance(exc, InterruptedError):
                        break
            if not errors:
                validate_worker_coverage(
                    stats, self.workers_count, [info["pid"] for info in self.worker_init_info]
                )
            json_write(self.stats_path, stats)
        except BaseException as exc:
            errors.append(exc)
        try:
            self.close()
        except BaseException as exc:
            errors.append(exc)
        if errors:
            raise BaseExceptionGroup("v46 shutdown failed", errors)
        return stats


def validate_worker_coverage(stats: list[dict], count: int, pids: list[int]) -> None:
    actual = [row.get("pid") for row in stats]
    if (
        len(pids) != count
        or len(set(pids)) != count
        or len(actual) != count
        or len(set(actual)) != count
        or set(actual) != set(pids)
    ):
        raise ValueError("training worker stats coverage")
