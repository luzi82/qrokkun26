"""Original Pv37 pins and v42 source archive."""
from qrokkun_ai.v40.protocol import *
from .fingerprint import ROOT, source_files

def archive_source(commit, destination):
    if not re.fullmatch('[0-9a-f]{40}',commit): raise ValueError('explicit source commit required')
    paths=source_files()
    with tarfile.open(destination,'x',pax_headers={'qrokkun.source_commit':commit}) as archive:
        for p in paths: archive.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)

