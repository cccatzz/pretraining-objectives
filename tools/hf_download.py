"""HF 镜像分块下载器（本机网络受限时的保命工具）

用途：从 hf-mirror.com 下载大文件。分块 + 并发 + 逐块校验 + 失败重试，
拼装后再校验总大小（可选 parquet 可读性），最后原子替换。

用法：
    python tools/hf_download.py <repo> <repo内相对路径> [<本地子目录>]

例：
    python tools/hf_download.py eurecom-ds/shapes3d data/train-00000-of-00004.parquet shapes3d

坑（都踩过）：
  1. 本地路径必须和 repo 内相对路径分开存，否则 URL 会多拼一层目录 -> 404 "Entry not found"(15 字节)
  2. HEAD 在这条链路上不可靠，探测大小要用 GET
  3. 只校验文件大小不够：上游 parquet 可能是坏的，必须用 pyarrow 读 footer
"""
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

MIRROR = "https://hf-mirror.com/datasets/{repo}/resolve/main/{path}"
CHUNK = 16 * 1024 * 1024
WORKERS = 4
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def probe(url, tries=8):
    """GET（不是 HEAD）拿最终 URL 和总大小。"""
    for _ in range(tries):
        try:
            with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
                if r.status_code == 200 and r.headers.get("content-length"):
                    return r.url, int(r.headers["content-length"])
        except Exception:
            pass
        time.sleep(3)
    return None, 0


def parquet_ok(path):
    if not path.endswith(".parquet"):
        return True
    try:
        import pyarrow.parquet as pq
        pq.ParquetFile(path).metadata.num_rows
        return True
    except Exception:
        return False


def get_chunk(cdn, start, end, out, tries=10):
    want = end - start + 1
    if os.path.exists(out) and os.path.getsize(out) == want:
        return True
    for _ in range(tries):
        try:
            with requests.get(cdn, headers={"Range": f"bytes={start}-{end}"},
                              stream=True, timeout=180) as r:
                if r.status_code != 206:
                    time.sleep(2)
                    continue
                with open(out, "wb") as f:
                    for ch in r.iter_content(1 << 16):
                        f.write(ch)
            if os.path.getsize(out) == want:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def download(repo, rel, sub):
    url = MIRROR.format(repo=repo, path=rel)
    dst = os.path.join(ROOT, sub, *rel.split("/"))
    os.makedirs(os.path.dirname(dst), exist_ok=True)

    if os.path.exists(dst) and parquet_ok(dst):
        print(f"[skip] {rel} 已存在且可读")
        return True

    cdn, total = probe(url)
    if not cdn or total < 100_000:
        print(f"[ABORT] {rel}: 探测失败（检查 repo/路径是否写对）")
        return False

    cdir = dst + ".chunks"
    os.makedirs(cdir, exist_ok=True)
    chunks = [(i, s, min(s + CHUNK - 1, total - 1))
              for i, s in enumerate(range(0, total, CHUNK))]
    print(f"[grab] {rel}  {total/1e6:.1f}MB  {len(chunks)} chunks")
    t0 = time.time()

    bad = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(get_chunk, cdn, s, e, os.path.join(cdir, f"{i:05d}")): i
                for i, s, e in chunks}
        for f in as_completed(futs):
            if not f.result():
                bad.append(futs[f])
    if bad:
        print(f"[incomplete] {rel}  {len(bad)} 块失败，分片已保留可续传")
        return False

    tmp = dst + ".dl"
    with open(tmp, "wb") as w:
        for i, s, e in chunks:
            with open(os.path.join(cdir, f"{i:05d}"), "rb") as r:
                shutil.copyfileobj(r, w, 4 * 1024 * 1024)
    if os.path.getsize(tmp) != total or not parquet_ok(tmp):
        print(f"[BAD] {rel} 拼装后校验不通过（源文件可能本身就是坏的）")
        os.remove(tmp)
        return False
    os.replace(tmp, dst)
    shutil.rmtree(cdir, ignore_errors=True)
    print(f"[done] {rel}  {total/1e6:.1f}MB  {time.time()-t0:.0f}s")
    return True


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    repo, rel = sys.argv[1], sys.argv[2]
    sub = sys.argv[3] if len(sys.argv) > 3 else rel.split("/")[0]
    sys.exit(0 if download(repo, rel, sub) else 2)
