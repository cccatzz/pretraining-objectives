"""Small, resumable HTTP Range downloads for this workspace's flaky network.

The dataset and model hosts used here drop long-lived connections after about
10 MB.  Downloading bounded 4 MiB ranges avoids that limit, and each completed
range is kept on disk so an interrupted run can be resumed.  Every final file
is checked against the size (and, when available, a SHA-256 or MD5 digest)
from the source API before it is placed at its destination.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


CHUNK_SIZE = 4 * 1024 * 1024
USER_AGENT = "Mozilla/5.0 (research-asset-fetch)"


class DownloadError(RuntimeError):
    """Raised when a file cannot be fetched or fails validation."""


_SESSION_LOCAL = threading.local()


def _session() -> requests.Session:
    """Keep one HTTP session per worker thread so TLS connections can be reused."""
    session = getattr(_SESSION_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})
        _SESSION_LOCAL.session = session
    return session


def _reset_session() -> None:
    """Drop a broken pooled connection before the next retry."""
    session = getattr(_SESSION_LOCAL, "session", None)
    if session is not None:
        try:
            session.close()
        except Exception:
            pass
    _SESSION_LOCAL.session = None


def _log(message: str) -> None:
    print(message, flush=True)


def _probe_total(url: str, retries: int = 6) -> int:
    """Ask for a one-byte range to obtain ``total`` from Content-Range."""
    for attempt in range(retries):
        try:
            with requests.get(
                url,
                headers={"Range": "bytes=0-0", "User-Agent": USER_AGENT},
                stream=True,
                timeout=(30, 60),
            ) as response:
                if response.status_code in (200, 206):
                    content_range = response.headers.get("content-range", "")
                    if "/" in content_range and content_range.rsplit("/", 1)[1].isdigit():
                        return int(content_range.rsplit("/", 1)[1])
                if response.status_code == 200 and response.headers.get("content-length"):
                    return int(response.headers["content-length"])
        except requests.RequestException:
            pass
        if attempt + 1 < retries:
            time.sleep(min(2 * (attempt + 1), 10))
    raise DownloadError(f"could not probe total size for {url}")


def _fetch_chunk(
    url: str,
    start: int,
    end: int,
    out: Path,
    *,
    retries: int,
) -> bool:
    """Fetch one inclusive byte range; return True on a complete chunk."""
    want = end - start + 1
    if out.is_file() and out.stat().st_size == want:
        return True
    tmp = out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    for attempt in range(retries):
        try:
            with _session().get(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                },
                stream=True,
                timeout=(30, 60),
            ) as response:
                content_range = response.headers.get("content-range", "")
                # ModelScope answers a small-file Range request with HTTP 200
                # plus the requested partial body and Content-Range.  A normal
                # 200 that ignores Range fails the Content-Length check below.
                if response.status_code not in (200, 206):
                    raise DownloadError(f"HTTP {response.status_code}, expected partial content")
                if content_range and not content_range.startswith(f"bytes {start}-{end}/"):
                    raise DownloadError(f"unexpected Content-Range: {content_range!r}")
                if response.status_code == 200:
                    length = response.headers.get("content-length")
                    if length is not None and int(length) != want:
                        raise DownloadError(
                            f"HTTP 200 length {length}, expected requested range length {want}"
                        )
                written = 0
                with tmp.open("wb") as handle:
                    for block in response.iter_content(256 * 1024):
                        if block:
                            handle.write(block)
                            written += len(block)
                if written == want and tmp.stat().st_size == want:
                    os.replace(tmp, out)
                    return True
                raise DownloadError(f"short chunk ({written}/{want} bytes)")
        except (requests.RequestException, OSError, DownloadError) as exc:
            tmp.unlink(missing_ok=True)
            _reset_session()
            if attempt + 1 < retries:
                # Back off harder on rate limiting; rapid retries from many
                # workers would otherwise keep the office image host at 429.
                delay = min(2 * (attempt + 1), 12)
                if "HTTP 429" in str(exc):
                    delay = min(15 * (attempt + 1), 60)
                time.sleep(delay)
            else:
                _log(f"    chunk {out.name} failed after {retries} attempts: {exc}")
    return False


def _file_digests(path: Path, *, sha256: bool, md5: bool) -> tuple[str | None, str | None]:
    h256 = hashlib.sha256() if sha256 else None
    hmd5 = hashlib.md5() if md5 else None
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            if h256 is not None:
                h256.update(block)
            if hmd5 is not None:
                hmd5.update(block)
    return (h256.hexdigest() if h256 is not None else None, hmd5.hexdigest() if hmd5 is not None else None)


def download_file(
    url: str,
    dest: str | Path,
    *,
    expected_size: int,
    sha256: str | None = None,
    md5: str | None = None,
    workers: int = 6,
    chunk_size: int = CHUNK_SIZE,
    retries: int = 8,
    probe_total: bool = True,
    log=_log,
) -> bool:
    """Download ``url`` to ``dest`` with resumable bounded-range requests.

    Returns ``True`` if a transfer happened and ``False`` if an already
    validated file was reused.  Raises :class:`DownloadError` on failure.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Check an existing final file first.  A wrong-sized file is stale, not a
    # resume source: partial data lives in the sibling ``.chunks`` directory.
    if dest.is_file():
        if dest.stat().st_size == expected_size:
            good = True
            if sha256 or md5:
                got256, gotmd5 = _file_digests(dest, sha256=bool(sha256), md5=bool(md5))
                good = (not sha256 or got256 == sha256) and (not md5 or gotmd5 == md5)
            if good:
                # A previous process can have stopped just after publishing the
                # verified file but before deleting its now-redundant chunks.
                shutil.rmtree(Path(str(dest) + ".chunks"), ignore_errors=True)
                log(f"[skip] verified existing {dest.name} ({expected_size:,} bytes)")
                return False
        log(f"[warn] existing {dest.name} is invalid; replacing it")
        dest.unlink()

    total = _probe_total(url) if probe_total else expected_size
    if total != expected_size:
        raise DownloadError(
            f"remote size {total:,} != expected {expected_size:,} for {dest.name}"
        )

    for verification_pass in range(2):
        chunk_dir = Path(str(dest) + ".chunks")
        chunk_dir.mkdir(parents=True, exist_ok=True)
        chunks = [
            (index, start, min(start + chunk_size - 1, total - 1))
            for index, start in enumerate(range(0, total, chunk_size))
        ]
        pending = []
        for index, start, end in chunks:
            out = chunk_dir / f"{index:06d}.bin"
            want = end - start + 1
            if out.is_file() and out.stat().st_size == want:
                continue
            if out.exists():
                out.unlink()
            pending.append((index, start, end, out))

        if pending:
            log(
                f"[get] {dest.name}: {total / 1e6:.1f} MB, "
                f"{len(pending)}/{len(chunks)} chunks to fetch, {workers} workers"
            )
            started = time.time()
            failed: list[int] = []
            done = 0
            interval = max(1, len(pending) // 20)
            if workers == 1:
                # In particular for Office-Home's many small files, avoid a
                # second, short-lived thread pool for every single file.
                for index, start, end, out in pending:
                    ok = _fetch_chunk(url, start, end, out, retries=retries)
                    if not ok:
                        failed.append(index)
                    done += 1
                    if done % interval == 0 or done == len(pending):
                        elapsed = max(time.time() - started, 1e-6)
                        log(
                            f"[progress] {dest.name}: {done}/{len(pending)} "
                            f"({done / len(pending):.0%}), "
                            f"{len(failed)} failed, {elapsed:.0f}s"
                        )
            else:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = {
                        executor.submit(
                            _fetch_chunk, url, start, end, out, retries=retries
                        ): index
                        for index, start, end, out in pending
                    }
                    for future in as_completed(futures):
                        index = futures[future]
                        try:
                            ok = future.result()
                        except Exception as exc:  # defensive: keep results well-defined
                            _log(f"    chunk {index:06d} raised {type(exc).__name__}: {exc}")
                            ok = False
                        if not ok:
                            failed.append(index)
                        done += 1
                        if done % interval == 0 or done == len(pending):
                            elapsed = max(time.time() - started, 1e-6)
                            log(
                                f"[progress] {dest.name}: {done}/{len(pending)} "
                                f"({done / len(pending):.0%}), "
                                f"{len(failed)} failed, {elapsed:.0f}s"
                            )
            if failed:
                raise DownloadError(
                    f"{len(failed)} chunks still missing for {dest.name}; "
                    "completed chunks are kept, rerun to resume"
                )

        tmp = Path(str(dest) + ".dl")
        h256 = hashlib.sha256() if sha256 else None
        hmd5 = hashlib.md5() if md5 else None
        written = 0
        with tmp.open("wb") as target:
            for index, start, end in chunks:
                chunk = chunk_dir / f"{index:06d}.bin"
                want = end - start + 1
                if not chunk.is_file() or chunk.stat().st_size != want:
                    raise DownloadError(f"missing or wrong-sized chunk {chunk}")
                with chunk.open("rb") as source:
                    for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                        target.write(block)
                        written += len(block)
                        if h256 is not None:
                            h256.update(block)
                        if hmd5 is not None:
                            hmd5.update(block)
        if written != total:
            raise DownloadError(f"assembled size {written:,} != expected {total:,}")
        good = True
        if h256 is not None and h256.hexdigest() != sha256:
            good = False
            reason = f"sha256 {h256.hexdigest()} != {sha256}"
        elif hmd5 is not None and hmd5.hexdigest() != md5:
            good = False
            reason = f"md5 {hmd5.hexdigest()} != {md5}"
        if good:
            os.replace(tmp, dest)
            shutil.rmtree(chunk_dir, ignore_errors=True)
            log(f"[ok] {dest.name}: {total:,} bytes verified")
            return True
        tmp.unlink(missing_ok=True)
        if verification_pass == 0:
            log(f"[warn] {dest.name}: {reason}; discarding chunks and retrying once")
            shutil.rmtree(chunk_dir, ignore_errors=True)
        else:
            raise DownloadError(f"checksum mismatch for {dest.name}: {reason}")
    raise DownloadError(f"unreachable verification loop for {dest.name}")
