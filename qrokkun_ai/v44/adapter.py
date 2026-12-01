"""Pv44 pool adapter binding v44.episode.run_episode (shaped_reward_v44) and v44 source_digest."""
from contextlib import contextmanager

from qrokkun_ai.v31 import core
from qrokkun_ai.v37 import adapter as old
from qrokkun_ai.v39.adapter import bindings
from qrokkun_ai.v40 import adapter as base
from qrokkun_ai.v40.adapter import EpisodePool as BasePool
from . import episode
from .fingerprint import source_digest

_ORIGINAL_WORKER = old.worker


@contextmanager
def runtime(search: bool = False, root=None):
    if search:
        raise ValueError("Pv44 runtime forbids search")
    with old.runtime(False, root):
        with bindings(core, source_digest=source_digest, run_episode=episode.run_episode):
            yield


class _IdentityConnection:
    def __init__(self, conn):
        self.conn = conn

    def __getattr__(self, key):
        return getattr(self.conn, key)

    def send(self, message):
        if message[0] in ("ready", "stats"):
            message = (message[0], dict(message[1], source_tree_sha=core.source_digest()))
        return self.conn.send(message)


def worker(conn, *args, search, root):
    # old.worker re-enters old.runtime; hook it so spawned workers bind v44.episode.run_episode.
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
        return _ORIGINAL_WORKER(_IdentityConnection(conn), *args, search=search, root=root)


class EpisodePool(BasePool):
    def __init__(self, *args, stats_path=None, **kwargs):
        with bindings(base, worker=worker):
            super().__init__(*args, stats_path=stats_path, **kwargs)
        try:
            if any(row.get("source_tree_sha") != source_digest() for row in self.worker_init_info):
                raise ValueError("worker source identity")
        except BaseException:
            self.close()
            raise

    def collect(self, *args, **kwargs):
        from qrokkun_ai.v32.pool import EpisodePool as Lifecycle

        with runtime(self.search, self.root):
            return Lifecycle.collect(self, *args, **kwargs)


def validate_worker_coverage(stats, count, pids):
    actual = [row.get("pid") for row in stats]
    if (
        len(pids) != count
        or len(set(pids)) != count
        or len(actual) != count
        or len(set(actual)) != count
        or set(actual) != set(pids)
    ):
        raise ValueError("training worker stats coverage")
