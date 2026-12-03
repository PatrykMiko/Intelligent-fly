"""Pobranie i audyt pełnego MaleCNS v1.0; przerwane pobranie wznawia się.
python -m scripts.prepare_connectome
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
import json
from pathlib import Path
import tempfile
import urllib.request

import numpy as np

from graphs import GraphSpec
from graphs.connectome import BASE_URL, FILES, POLICY, file_sha256, import_graph
from graphs.diagnostics import graph_report

# Exact official snapshot inspected on 2026-11-21. Filled with upstream file hashes.
PINNED = {
    'annotations': {'size': 14483314, 'sha256': '2177e246113e4cfbf1e7772ec37c6da1955ff22e8063d0b1f833101f99a9a3b2'},
    'neurotransmitters': {'size': 43282834, 'sha256': '95c9289220663abeb3409f3ad9e5a7f8a53f8093f5139d15502cd08da8879621'},
    'weights': {'size': 1051241946, 'sha256': 'e35da783d1c686b2b58b3b87cd6a403ae43bfcfba8bff28e08ef752c1a56afc1'},
}


@contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as f:
        if os.name == 'nt':
            import msvcrt
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f'Inny proces używa {path}') from exc
        else:
            import fcntl
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f'Inny proces używa {path}') from exc
        # Closing the descriptor releases the lock, including after process exit.
        yield


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)


def download(url, destination, expected_size, expected_sha256):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != expected_size or file_sha256(destination) != expected_sha256:
            raise ValueError(f'Istniejący plik nie zgadza się z opublikowanym snapshotem: {destination}')
        return
    part = destination.with_suffix(destination.suffix+'.part')
    start = part.stat().st_size if part.exists() else 0
    if start > expected_size: raise ValueError(f'Za duży częściowy plik: {part}')
    if start < expected_size:
        request = urllib.request.Request(url, headers={'Range': f'bytes={start}-'} if start else {})
        with urllib.request.urlopen(request, timeout=120) as response:
            status = response.status
            if start and status == 206:
                if response.headers.get('Content-Range') != f'bytes {start}-{expected_size-1}/{expected_size}':
                    raise ValueError('Serwer zwrócił inny zakres pobierania')
            elif status == 200:
                start = 0  # Server ignored Range: replace only our incomplete .part.
            else: raise ValueError(f'HTTP {status}')
            done, last_print = start, start
            with part.open('ab' if start else 'wb') as f:
                while block := response.read(4*1024*1024):
                    f.write(block); done += len(block)
                    if done-last_print >= 64*1024*1024:
                        print(f'{destination.name}: {done/1e6:.0f}/{expected_size/1e6:.0f} MB', flush=True); last_print=done
    if part.stat().st_size != expected_size or file_sha256(part) != expected_sha256:
        raise ValueError(f'Niezgodny rozmiar/hash pobrania: {part}. Usuń tylko ten plik .part i ponów.')
    part.replace(destination)


def validate_processed(directory):
    directory = Path(directory)
    m = read_json(directory/'manifest.json')
    if m['policy'] != POLICY: raise ValueError('Inny protokół importu; wybierz nowy katalog danych')
    for name, digest in m['artifacts'].items():
        if file_sha256(directory/name) != digest: raise ValueError(f'Zmieniony artefakt {name}')
    return m


def prepare(root, *, offline=False):
    root=Path(root).resolve(); root.mkdir(parents=True,exist_ok=True)
    with lock(root/'.prepare.lock'):
        raw=root/'raw'; processed=root/'processed'
        if processed.exists(): return validate_processed(processed)
        for key,name in FILES.items():
            if offline:
                p=raw/name
                if p.stat().st_size != PINNED[key]['size'] or file_sha256(p) != PINNED[key]['sha256']:
                    raise ValueError(f'Niezgodne lokalne dane {p}')
            else: download(BASE_URL+name,raw/name,PINNED[key]['size'],PINNED[key]['sha256'])
        with tempfile.TemporaryDirectory(prefix='.import-',dir=root) as tmp:
            tmp=Path(tmp)
            graph,ids=import_graph(raw)
            print(f'Graf: {graph.n:,} neuronów, {graph.n_edges:,} krawędzi. Sprawdzam osiągalność.',flush=True)
            report=graph_report(graph,8)
            graph.save(tmp/'graph.npz'); np.save(tmp/'body_ids.npy',ids,allow_pickle=False)
            write_json(tmp/'graph_report.json',report)
            manifest={'policy':POLICY,'sources':graph.meta['sources'],'import_summary':graph.meta['import_summary'],
                      'graph_sha256':graph.fingerprint(), 'artifacts':{name:file_sha256(tmp/name) for name in
                        ('graph.npz','body_ids.npy','graph_report.json')}}
            write_json(tmp/'manifest.json',manifest)
            # TemporaryDirectory can no longer remove this renamed completed directory.
            tmp.rename(processed)
        return manifest


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('data/malecns_v1'))
    ap.add_argument('--offline',action='store_true')
    a=ap.parse_args(); m=prepare(a.root,offline=a.offline)
    print(json.dumps(m['import_summary'],indent=2,ensure_ascii=False))
    print(f'Gotowe: {a.root}/processed/graph.npz')


if __name__=='__main__': main()
