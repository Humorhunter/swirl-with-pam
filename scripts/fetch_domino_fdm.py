#!/usr/bin/env python3
"""Download pinned SWIRL FDM with HTTP Range resume and upstream LFS SHA256 checks.

Uses GET instead of relying on HEAD metadata (some cluster proxies strip HF HEAD headers).
Never creates provenance until every required artifact is verified.
"""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from domino.data import SOURCE, REVISION, sha256, write_json


def get_with_retry(*args, **kwargs):
    """Bounded retries for transient connection/SSL setup errors; no polling queue."""
    for attempt in range(3):
        try:
            return requests.get(*args, **kwargs)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise


def fetch_range(job, endpoint, source, revision, attempts=5):
    name, begin, end, chunk = job
    expected = end - begin + 1
    for attempt in range(attempts):
        size = chunk.stat().st_size if chunk.exists() else 0
        if size > expected:
            raise ValueError(f'Oversized chunk: {chunk}')
        if size == expected:
            return
        resume = begin + size
        url = f'{endpoint}/{source}/resolve/{revision}/{name}?download=true&chunk={resume}'
        try:
            with get_with_retry(url, headers={'Range': f'bytes={resume}-{end}', 'Accept-Encoding': 'identity'},
                                stream=True, timeout=(30, 120)) as r:
                r.raise_for_status()
                if r.status_code != 206 or not r.headers.get('Content-Range', '').startswith(f'bytes {resume}-{end}/'):
                    raise ValueError('Server did not honor byte range; existing bytes preserved')
                print(f'{name}: endpoint={endpoint} host={urlparse(r.url).hostname} '
                      f'range={resume}-{end} preserved_bytes={size} attempt={attempt+1}/{attempts}', flush=True)
                with open(chunk, 'ab') as out:
                    for block in r.iter_content(1024**2):
                        if size + len(block) > expected:
                            raise ValueError('Response exceeds requested range')
                        out.write(block); size += len(block)
            if chunk.stat().st_size != expected:
                raise requests.exceptions.ChunkedEncodingError('Short response body')
            print(f'{name}: verified range length {begin}-{end}', flush=True)
            return
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as exc:
            print(f'{name}: range {begin}-{end} interrupted ({type(exc).__name__}); '
                  f'saved_bytes={chunk.stat().st_size if chunk.exists() else 0}; attempt={attempt+1}/{attempts}', flush=True)
            if attempt + 1 == attempts:
                raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output_dir', required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--chunk_mb', type=int, default=256)
    p.add_argument('--verify_only', action='store_true')
    p.add_argument('--source', default=SOURCE)
    p.add_argument('--revision', default=REVISION)
    p.add_argument('--training_origin', default='SWIRL SFT+GRPO FDM')
    p.add_argument('--endpoint', default=os.environ.get('HF_ENDPOINT', 'https://huggingface.co'))
    p.add_argument('--metadata_file', type=Path, help='Reuse previously fetched pinned upstream file hashes')
    a = p.parse_args()
    if a.workers < 1 or a.chunk_mb < 1:
        p.error('workers and chunk_mb must be positive')
    root = Path(a.output_dir); root.mkdir(parents=True, exist_ok=True)
    source, revision = a.source, a.revision
    endpoint = a.endpoint.rstrip('/')
    if urlparse(endpoint).scheme != 'https' or not urlparse(endpoint).netloc:
        raise ValueError('HTTPS endpoint required')
    if a.metadata_file:
        info = json.loads(a.metadata_file.read_text())
    else:
        response = get_with_retry(f'{endpoint}/api/models/{source}/revision/{revision}?blobs=true', timeout=60)
        response.raise_for_status()
        info = response.json()
    if info['sha'] != revision:
        raise ValueError('Remote revision mismatch')
    if info.get('id') != source:
        raise ValueError('Remote repository mismatch')
    print(json.dumps({'endpoint': endpoint, 'repository': source, 'revision': revision,
                      'metadata_file': str(a.metadata_file) if a.metadata_file else None}), flush=True)
    files = [f for f in info['siblings'] if f['rfilename'].endswith(('.json', '.safetensors'))]
    groups, jobs = {}, []
    for f in files:
        name = f['rfilename']; path = root / name
        if Path(name).name != name:
            raise ValueError('Unexpected nested checkpoint file')
        if path.exists() or a.verify_only:
            continue
        if not name.endswith('.safetensors'):
            r = get_with_retry(f'{endpoint}/{source}/resolve/{revision}/{name}?download=true', timeout=120)
            r.raise_for_status()
            temp = path.with_suffix(path.suffix + '.partial'); temp.write_bytes(r.content); temp.replace(path)
            continue
        partial = Path(str(path) + '.partial')
        start = partial.stat().st_size if partial.exists() else 0
        if start > f['size']:
            raise ValueError(f'Oversized partial: {partial}')
        chunks = []
        for begin in range(start, f['size'], a.chunk_mb * 1024**2):
            end = min(f['size'], begin + a.chunk_mb * 1024**2)-1
            chunk = Path(str(path) + f'.chunk-{begin}')
            chunks.append(chunk); jobs.append((name, begin, end, chunk))
        groups[name] = (partial, chunks)

    with ThreadPoolExecutor(a.workers) as pool:
        for result in as_completed([pool.submit(fetch_range, job, endpoint, source, revision) for job in jobs]):
            try:
                result.result()
            except Exception as exc:
                print(f'Range download failed: {type(exc).__name__}; completed/partial files retained', flush=True)
                raise
    for name, (partial, chunks) in groups.items():
        with open(partial, 'ab') as out:
            for chunk in chunks:
                with open(chunk, 'rb') as inp:
                    for block in iter(lambda: inp.read(8 * 1024**2), b''):
                        out.write(block)
        f = next(f for f in files if f['rfilename'] == name)
        if partial.stat().st_size != f['size'] or sha256(partial) != f['lfs']['sha256']:
            raise ValueError(f'Upstream weight hash mismatch: {partial}')
        partial.replace(root / name)
        for chunk in chunks:
            chunk.unlink()
    hashes = {}
    for f in files:
        path = root / f['rfilename']
        if path.stat().st_size != f['size']:
            raise ValueError(f'File size mismatch: {path}')
        digest = sha256(path); hashes[path.name] = digest
        if f.get('lfs'):
            if digest != f['lfs']['sha256']:
                raise ValueError(f'Weight hash mismatch: {path}')
        elif f.get('blobId'):
            blob = path.read_bytes()
            if hashlib.sha1(b'blob ' + str(len(blob)).encode() + b'\0' + blob).hexdigest() != f['blobId']:
                raise ValueError(f'Metadata hash mismatch: {path}')
    write_json(root / 'source_provenance.json', {'repository': source, 'revision': revision,
               'training_origin': a.training_origin, 'download_endpoint': endpoint,
               'files': files, 'verified_sha256': hashes})
    print(json.dumps({'repository': source, 'revision': revision, 'verified_files': len(files)}, indent=2))

if __name__ == '__main__':
    main()
