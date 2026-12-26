"""Download CelebA with --original; legacy parquet recovery is diagnostic only.

The original JPEG archive and annotations are verified against mirror hashes
and torchvision's canonical MD5 values. No experiment is run by this script.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

from PIL import Image
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data' / 'celeba'
REPO = 'huggan/CelebA-faces-with-attributes'
REV = 'b47e27a7c6bc578361ce132da8c8dad573b98d9e'
HOST = 'https://hf-mirror.com'
OFFICIAL_MD5 = {
    'img_align_celeba.zip': '00d2c5bc6d35e252742224ab0c1e8fcb',
    'list_attr_celeba.txt': '75e246fa4810816ffd6ee81facbd244c',
    'identity_CelebA.txt': '32bd1bd63d3c78cd57e08160ec5ed1e2',
    'list_bbox_celeba.txt': '00566efa6fedff7a56946cd1c10f1c16',
    'list_landmarks_align_celeba.txt': 'cc24ecafdb5b50baae59b03474781f8c',
    'list_eval_partition.txt': 'd32c9cbf5e040fd4025c592c306e6668',
}


def verify_official_md5(dest):
    checked = {}
    for name, expected in OFFICIAL_MD5.items():
        digest = hashlib.md5()
        with (dest / name).open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(block)
        actual = digest.hexdigest()
        if actual != expected:
            raise ValueError('Canonical MD5 mismatch: ' + name)
        checked[name] = actual
    return checked


def download_chunks(url, path, size, expected_hash):
    chunks = path.parent / (path.name + '.chunks')
    chunks.mkdir(exist_ok=True)
    with session().get(url, stream=True, timeout=(25, 40)) as r:
        r.raise_for_status()
        cdn = r.url
    block_size = 8 * 1024 * 1024
    specs = [(i, start, min(start + block_size, size) - 1)
             for i, start in enumerate(range(0, size, block_size))]
    def fetch_part(spec):
        i, start, end = spec
        part = chunks / f'{i:05d}'
        if part.exists() and part.stat().st_size == end - start + 1:
            return
        error = ''
        for attempt in range(5):
            try:
                with session().get(cdn, headers={'Range': f'bytes={start}-{end}'},
                                   stream=True, timeout=(20,40)) as r:
                    if r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                        raise ValueError(f'Unexpected range response {r.status_code}: {r.headers.get("Content-Range")}')
                    with part.with_suffix('.partial').open('wb') as out:
                        for block in r.iter_content(256*1024):
                            out.write(block)
                temp = part.with_suffix('.partial')
                assert temp.stat().st_size == end-start+1
                temp.replace(part)
                return
            except Exception as exc:
                error = f'{type(exc).__name__}: {str(exc)[:100]}'
        raise RuntimeError(f'Chunk {i} failed: {error}')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for done, _ in enumerate(pool.map(fetch_part, specs), 1):
            if done % 12 == 0 or done == len(specs):
                print(f'{path.name}: {done}/{len(specs)} chunks verified by size', flush=True)
    temp = path.with_name(path.name + '.assembled')
    with temp.open('wb') as out:
        for i, _, _ in specs:
            with (chunks/f'{i:05d}').open('rb') as source:
                for block in iter(lambda: source.read(1024*1024), b''):
                    out.write(block)
    assert temp.stat().st_size == size
    assert sha256(temp) == expected_hash, 'Whole-archive SHA256 mismatch'
    temp.replace(path)


def download_original():
    repo = 'Yuehao/celeba'
    revision = '35ebb31405e9da028409199a494f2e77eb10f253'
    dest = DEST / 'original'
    dest.mkdir(parents=True, exist_ok=True)
    response = session().get(f'{HOST}/api/datasets/{repo}?blobs=true', timeout=30)
    response.raise_for_status()
    manifest = response.json()
    assert manifest['sha'] == revision
    (dest / 'source_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    items = [f for f in manifest['siblings'] if f['rfilename'] != '.gitattributes']
    def fetch(item):
        name = item['rfilename']
        path = dest / name
        expected = item.get('lfs', {}).get('sha256')
        if path.exists() and path.stat().st_size == item['size'] and expected and sha256(path) == expected:
            print('Verified existing ' + name, flush=True)
            return
        if name.endswith('.zip'):
            download_chunks(f'{HOST}/datasets/{repo}/resolve/{revision}/{name}', path, item['size'], expected)
            print('Downloaded and verified ' + name, flush=True)
            return
        temp = path.with_name(path.name + '.partial')
        for attempt in range(4):
            try:
                offset = temp.stat().st_size if temp.exists() else 0
                if offset != item['size']:
                    headers = {'Range': f'bytes={offset}-'} if offset else {}
                    with session().get(f'{HOST}/datasets/{repo}/resolve/{revision}/{name}', headers=headers, stream=True, timeout=(25, 90)) as r:
                        r.raise_for_status()
                        if r.status_code == 206:
                            assert r.headers.get('Content-Range', '').startswith(f'bytes {offset}-')
                        else:
                            offset = 0
                        last = offset
                        with temp.open('ab' if offset else 'wb') as out:
                            for block in r.iter_content(1024 * 1024):
                                out.write(block)
                                offset += len(block)
                                if offset - last >= 100 * 1024 * 1024:
                                    print(f'{name}: {offset / 1e6:.0f}/{item["size"] / 1e6:.0f} MB', flush=True)
                                    last = offset
                assert temp.stat().st_size == item['size'], 'size mismatch'
                if expected:
                    assert sha256(temp) == expected, 'SHA256 mismatch'
                else:
                    content = temp.read_bytes()
                    assert hashlib.sha1(f'blob {len(content)}\0'.encode() + content).hexdigest() == item['blobId']
                temp.replace(path)
                print('Downloaded and verified ' + name, flush=True)
                return
            except Exception as exc:
                print(f'{name} attempt {attempt+1}: {type(exc).__name__}: {str(exc)[:120]}', flush=True)
        raise RuntimeError('Download failed: ' + name)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, items))
    canonical_hashes = verify_official_md5(dest)
    print('Verifying archive images and official metadata', flush=True)
    attrs = {}
    with (dest / 'list_attr_celeba.txt').open() as f:
        assert int(next(f)) == 202599
        names = next(f).split()
        assert len(names) == 40
        for line in f:
            parts = line.split(); vals = list(map(int, parts[1:]))
            assert len(vals) == 40 and set(vals) <= {-1, 1}
            assert parts[0] not in attrs
            attrs[parts[0]] = vals
    splits = {}
    with (dest / 'list_eval_partition.txt').open() as f:
        for line in f:
            name, split = line.split()
            assert name not in splits
            splits[name] = int(split)
    expected_ids = {f'{i:06d}.jpg' for i in range(1, 202600)}
    assert set(attrs) == set(splits) == expected_ids
    counts = [sum(v == s for v in splits.values()) for s in (0, 1, 2)]
    assert counts == [162770, 19867, 19962], counts
    decoded = 0
    with zipfile.ZipFile(dest / 'img_align_celeba.zip') as archive:
        entries = [e for e in archive.infolist() if not e.is_dir()]
        assert len(entries) == 202599
        assert {Path(e.filename).name for e in entries} == expected_ids
        for entry in entries:
            with Image.open(io.BytesIO(archive.read(entry))) as im:
                im.load()
                assert im.size == (178, 218)
            decoded += 1
            if decoded % 50000 == 0:
                print(f'Decoded {decoded}/202599 images (ZIP CRC checked)', flush=True)
    yi, qi = names.index('Blond_Hair'), names.index('Male')
    groups = {s: [0]*4 for s in ('train', 'validation', 'test')}
    for name, values in attrs.items():
        s = ('train','validation','test')[splits[name]]
        groups[s][2*int(values[yi]==1)+int(values[qi]==1)] += 1
    report = {'repo': repo, 'revision': revision, 'decoded_images': decoded,
              'canonical_md5_verified': canonical_hashes,
              'image_dimensions': [178,218], 'attributes': names,
              'split_counts': dict(zip(('train','validation','test'),counts)),
              'blond_hair_male_group_counts': groups,
              'image_storage': 'img_align_celeba.zip; read members directly without extraction',
              'files': [{'name': f['rfilename'], 'size': (dest/f['rfilename']).stat().st_size,
                         'sha256': sha256(dest/f['rfilename'])} for f in items]}
    (dest / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


def session():
    s = requests.Session()
    s.trust_env = False
    return s


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def valid(path, item):
    if not path.exists() or path.stat().st_size != item['size']:
        return False
    if sha256(path) != item['lfs']['sha256']:
        return False
    try:
        pq.ParquetFile(path).metadata.num_rows
    except Exception:
        return False
    return True


def restore(item):
    rel = item['rfilename']
    dst = DEST / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if valid(dst, item):
        return {'file': rel, 'status': 'verified_existing'}
    partial = dst.with_suffix('.parquet.partial')
    error = ''
    for attempt in range(3):
        try:
            with session().get(f'{HOST}/datasets/{REPO}/resolve/{REV}/{rel}',
                               stream=True, timeout=(20, 60)) as response:
                response.raise_for_status()
                with partial.open('wb') as f:
                    for block in response.iter_content(1024 * 1024):
                        f.write(block)
            if not valid(partial, item):
                raise ValueError('size, SHA256 or parquet validation failed')
            if dst.exists():
                backup = DEST / '_replaced' / f'{dst.name}.{time.time_ns()}'
                backup.parent.mkdir(parents=True, exist_ok=True)
                dst.replace(backup)
            partial.replace(dst)
            print(f'Downloaded and verified {rel}', flush=True)
            return {'file': rel, 'status': 'downloaded_verified'}
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            print(f'Retry {attempt + 1}: {rel}: {error[:160]}', flush=True)
    return {'file': rel, 'status': 'failed', 'error': error}


def audit(items, decode_images):
    ids = []
    counts = [0] * 4
    decoded = 0
    attrs = None
    for item in items:
        p = DEST / item['rfilename']
        pf = pq.ParquetFile(p)
        current_attrs = [n for n in pf.schema_arrow.names if n not in ('image', 'label', 'image_id')]
        if attrs is None:
            attrs = current_attrs
        assert attrs == current_attrs and len(attrs) == 40, p
        columns = ['image_id'] + attrs + (['image'] if decode_images else [])
        for batch in pf.iter_batches(batch_size=256, columns=columns):
            data = batch.to_pydict()
            ids.extend(data['image_id'])
            for name in attrs:
                assert set(data[name]) <= {-1, 1}, (p, name)
            for y, q in zip(data['Blond_Hair'], data['Male']):
                counts[2 * int(y == 1) + int(q == 1)] += 1
            if decode_images:
                for cell in data['image']:
                    with Image.open(io.BytesIO(cell['bytes'])) as im:
                        im.load()
                        assert im.size == (178, 218), im.size
                    decoded += 1
    assert len(ids) == len(set(ids)) == 202599, (len(ids), len(set(ids)))
    assert set(ids) == {f'{i:06d}.jpg' for i in range(1, 202600)}
    return {'images': len(ids), 'unique_image_ids': len(set(ids)),
            'attributes': attrs, 'blond_hair_male_group_counts': counts,
            'decoded_images': decoded,
            'official_split': 'not yet supplied by this merged mirror'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--decode-images', action='store_true')
    parser.add_argument('--discover', action='store_true')
    parser.add_argument('--inspect-repos', nargs='+')
    parser.add_argument('--original', action='store_true')
    args = parser.parse_args()
    if args.original:
        download_original()
        return
    if args.inspect_repos:
        def inspect(repo):
            r = session().get(f'{HOST}/api/datasets/{repo}?blobs=true', timeout=30)
            r.raise_for_status()
            d = r.json()
            print(json.dumps({'repo': repo, 'revision': d['sha'], 'files': [(f['rfilename'],f.get('size')) for f in d['siblings']]}), flush=True)
            card = session().get(f"{HOST}/datasets/{repo}/resolve/{d['sha']}/README.md", timeout=30)
            print(repo, card.status_code, card.text[:10000], flush=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(inspect, args.inspect_repos))
        return
    if args.discover:
        r = session().get(f'{HOST}/api/datasets', params={'search': 'celeba', 'limit': 30, 'sort': 'downloads', 'direction': -1}, timeout=30)
        r.raise_for_status()
        for entry in r.json():
            print(entry['id'], flush=True)
        return
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = DEST / 'source_manifest.json'
    if args.verify_only:
        source = json.loads(manifest.read_text(encoding='utf-8'))
    else:
        response = session().get(f'{HOST}/api/datasets/{REPO}/revision/{REV}?blobs=true', timeout=30)
        response.raise_for_status()
        source = response.json()
        assert source['sha'] == REV
        manifest.write_text(json.dumps(source, indent=2), encoding='utf-8')
    items = [f for f in source['siblings'] if f['rfilename'].endswith('.parquet')]
    assert len(items) == 132
    if args.verify_only:
        results = [{'file': f['rfilename'], 'status': 'verified_existing' if valid(DEST/f['rfilename'], f) else 'failed'} for f in items]
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(restore, items))
    report = {'repo': REPO, 'revision': REV, 'files': results}
    failed = [r for r in results if r['status'] == 'failed']
    if not failed:
        report['audit'] = audit(items, args.decode_images)
    (DEST / 'download_verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'failed': len(failed), 'audit': report.get('audit')}, indent=2), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
