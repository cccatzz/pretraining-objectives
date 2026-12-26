"""Fetch the pinned Office-Home image snapshot and build a tidy image index.

Source: https://huggingface.co/datasets/Voxel51/Office-Home
The repository keeps the original ``samples.json`` and image paths.  Images
are fetched one file at a time through hf-mirror.com; bounded-range downloads
and per-file SHA-256 checks come from :mod:`chunked_download`.

Run from anywhere:
    python tools/fetch_office_home.py
    python tools/fetch_office_home.py --workers 10
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from chunked_download import CHUNK_SIZE, DownloadError, download_file


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "office_home"
CACHED_METADATA = ROOT / "data" / "office_home_source_metadata.json"
MIRROR = "https://hf-mirror.com"
REVISION = "abe52f3c0a0bb57bbc6b4965d16a1c422b6dfedc"
REPO = "Voxel51/Office-Home"
EXPECTED_IMAGES = 15_588
EXPECTED_CLASSES = 65
EXPECTED_DOMAINS = {"Art", "Clipart", "Product", "Real World"}
METADATA_FILES = ("README.md", "metadata.json", "samples.json", "fiftyone.yml")


def _quiet(*_args, **_kwargs) -> None:
    pass


def _get_metadata(retries: int = 6) -> dict:
    url = f"{MIRROR}/api/datasets/{REPO}/revision/{REVISION}?blobs=true"
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=(30, 60))
            response.raise_for_status()
            metadata = response.json()
            if metadata.get("sha") != REVISION:
                raise DownloadError(
                    f"metadata sha {metadata.get('sha')} != pinned {REVISION}"
                )
            if metadata.get("siblings"):
                CACHED_METADATA.parent.mkdir(parents=True, exist_ok=True)
                CACHED_METADATA.write_text(
                    json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
                )
                return metadata
            raise DownloadError("metadata has no siblings")
        except (requests.RequestException, ValueError, DownloadError) as exc:
            last_error = exc
            print(
                f"  metadata attempt {attempt + 1}/{retries}: {exc}", flush=True
            )
            if attempt + 1 < retries:
                time.sleep(min(2 * (attempt + 1), 10))
    if CACHED_METADATA.is_file():
        print("  using cached source metadata", flush=True)
        metadata = json.loads(CACHED_METADATA.read_text(encoding="utf-8"))
        if metadata.get("sha") == REVISION and metadata.get("siblings"):
            return metadata
    raise DownloadError(f"could not obtain HF dataset metadata: {last_error}")


def _file_url(name: str) -> str:
    return f"{MIRROR}/datasets/{REPO}/resolve/{REVISION}/{name}"


def _fetch_one(sibling: dict, *, quiet: bool = False) -> None:
    name = sibling["rfilename"]
    size = int(sibling["size"])
    lfs = sibling.get("lfs") or {}
    download_file(
        _file_url(name),
        DEST.joinpath(*name.split("/")),
        expected_size=size,
        sha256=lfs.get("sha256"),
        workers=1,
        chunk_size=CHUNK_SIZE,
        retries=6,
        probe_total=False,
        log=_quiet if quiet else print,
    )


def build_index() -> None:
    samples_path = DEST / "samples.json"
    if not samples_path.is_file():
        raise DownloadError("samples.json is missing; cannot build index.csv")
    samples = json.loads(samples_path.read_text(encoding="utf-8")).get("samples", [])
    if len(samples) != EXPECTED_IMAGES:
        raise DownloadError(
            f"samples.json has {len(samples)} entries, expected {EXPECTED_IMAGES}"
        )
    rows = []
    domains = Counter()
    classes = Counter()
    missing = []
    for sample in samples:
        relative_path = sample["filepath"]
        domain = sample["domain"]["label"]
        class_name = sample["object"]["label"]
        if not (DEST.joinpath(*relative_path.split("/"))).is_file():
            missing.append(relative_path)
        rows.append((relative_path, domain, class_name))
        domains[domain] += 1
        classes[class_name] += 1
    if missing:
        raise DownloadError(f"{len(missing)} images missing from {DEST}, e.g. {missing[:3]}")
    if len(classes) != EXPECTED_CLASSES or set(domains) != EXPECTED_DOMAINS:
        raise DownloadError(
            f"label sanity failed: {len(classes)} classes, domains={dict(domains)}"
        )
    index_path = DEST / "index.csv"
    tmp = index_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("relative_path", "domain", "class"))
        writer.writerows(rows)
    tmp.replace(index_path)
    summary = {
        "source": f"https://huggingface.co/datasets/{REPO}",
        "revision": REVISION,
        "images": len(rows),
        "classes": len(classes),
        "domains": dict(sorted(domains.items())),
        "note": (
            "Index covers the HF Voxel51/Office-Home snapshot; it is not an "
            "official few-shot split. The paper must define its own splits."
        ),
    }
    (DEST / "prepared.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[index] {index_path} ({len(rows)} images)", flush=True)
    print(f"[counts] domains={dict(sorted(domains.items()))}", flush=True)
    print(f"[counts] classes={len(classes)}", flush=True)


def fetch(workers: int) -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    metadata = _get_metadata()
    siblings = {item["rfilename"]: item for item in metadata["siblings"]}
    images = sorted(
        (
            item
            for name, item in siblings.items()
            if name.startswith("data/") and name.lower().endswith((".jpg", ".jpeg", ".png"))
        ),
        key=lambda item: item["rfilename"],
    )
    if len(images) != EXPECTED_IMAGES:
        raise DownloadError(
            f"source lists {len(images)} image files, expected {EXPECTED_IMAGES}"
        )
    print(f"[source] {REPO} @ {REVISION}, {len(images)} images", flush=True)
    for filename in METADATA_FILES:
        sibling = siblings.get(filename)
        if sibling is None:
            raise DownloadError(f"source metadata is missing {filename}")
        _fetch_one(sibling)

    started = time.time()
    failures: list[str] = []
    done = 0
    interval = max(1, len(images) // 30)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_fetch_one, sibling, quiet=True): sibling["rfilename"]
            for sibling in images
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                future.result()
            except Exception as exc:
                failures.append(name)
                if len(failures) <= 10:
                    print(f"  [failed] {name}: {type(exc).__name__}: {exc}", flush=True)
            done += 1
            if done % interval == 0 or done == len(images):
                elapsed = max(time.time() - started, 1e-6)
                print(
                    f"[progress] {done}/{len(images)} checked, "
                    f"{len(failures)} failed, {elapsed:.0f}s",
                    flush=True,
                )
    if failures:
        print(
            f"[incomplete] {len(failures)} files failed; rerun to resume.",
            flush=True,
        )
        return 1
    build_index()
    print(f"[ok] Office-Home ready at {DEST}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers", type=int, default=8, help="parallel file downloads"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    try:
        return fetch(args.workers)
    except DownloadError as exc:
        print(f"[FAILED] {exc}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
