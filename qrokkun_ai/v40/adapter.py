"""Normal v37 pool lifecycle with attributed v39 shutdown coverage implementation."""
from contextlib import contextmanager
from qrokkun_ai.v31 import core
from qrokkun_ai.v37 import adapter as old
from . import episode
from .fingerprint import source_digest
from qrokkun_ai.v39.adapter import bindings, validate_worker_coverage
_ORIGINAL_WORKER = old.worker

@contextmanager
def runtime(search=False, root=None):
    if search: raise ValueError('teacher-free runtime forbids search')
    with old.runtime(False, root):
        with bindings(core, source_digest=source_digest, run_episode=episode.run_episode):
            yield

def worker(conn, *args, search, root):
    # old.worker enters old.runtime again. Hook that runtime before delegation.
    original = old.runtime
    @contextmanager
    def nested(*a, **kw):
        old.runtime = original
        try:
            with runtime(*a, **kw): yield
        finally:
            old.runtime = nested
    with bindings(old, runtime=nested):
        return _ORIGINAL_WORKER(conn, *args, search=search, root=root)

class EpisodePool(old.EpisodePool):
    def __init__(self, *args, stats_path=None, **kwargs):
        from pathlib import Path
        self.stop_check = kwargs.get('stop_check', lambda:False)
        self.stats_path = Path(stats_path) if stats_path is not None else Path(kwargs['root']).parent/'workers.json'
        with bindings(old, worker=worker):
            super().__init__(*args, **kwargs)
    def collect(self, *args, **kwargs):
        # Bypass old.collect's extra runtime; lifecycle/shm stays unchanged.
        from qrokkun_ai.v32.pool import EpisodePool as Lifecycle
        with runtime(self.search, self.root):
            return Lifecycle.collect(self, *args, **kwargs)
    def shutdown_and_stats(self):
        # Snapshot requests: a successful reply may already be queued after exit.
        from qrokkun_ai.v37.run import json_write
        stats=[]; errors=[]; expected=[]
        try:
            for conn,proc in self.children:
                try:
                    if not proc.is_alive():
                        raise RuntimeError(f'worker pid={proc.pid} terminated before shutdown request')
                    conn.send(None)
                    expected.append((conn,proc))
                except BaseException as exc: errors.append(exc)
            for conn,proc in expected:
                try:
                    kind,rest=self._recv_one(conn,proc,self.stop_check)
                    if kind!='stats' or rest[0]['pid']!=proc.pid:
                        raise RuntimeError(f'worker pid={proc.pid} invalid shutdown stats')
                    stats.append(rest[0])
                except BaseException as exc:
                    errors.append(exc)
                    if isinstance(exc, InterruptedError): break
            if not errors:
                validate_worker_coverage(stats, self.workers_count,
                    [info['pid'] for info in self.worker_init_info])
            json_write(self.stats_path,stats)
        except BaseException as exc: errors.append(exc)
        try: self.close()
        except BaseException as exc: errors.append(exc)
        if errors: raise BaseExceptionGroup('teacher-free shutdown failed',errors)
        return stats


def validate_worker_coverage(stats, count, pids):
    actual=[row.get('pid') for row in stats]
    if (len(pids)!=count or len(set(pids))!=count
        or len(actual)!=count or len(set(actual))!=count or set(actual)!=set(pids)):
        raise ValueError('training worker stats coverage')
