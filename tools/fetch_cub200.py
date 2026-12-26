"""Download and unpack the official CUB-200-2011 archive (thesis Part I).

The direct stream from Caltech is cut after roughly 10 MB on this machine.
This script therefore downloads resumable 4 MiB ranges, reuses the prefix of
the earlier ``.tgz.part`` attempt, checks the official MD5 and size, and only
then atomically moves the archive into place and extracts it.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
from pathlib import Path

from chunked_download import CHUNK_SIZE, download_file


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "cub200"
ARCHIVE = DEST / "CUB_200_2011.tgz"
EXTRACTED = DEST / "CUB_200_2011"
URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"
EXPECTED_SIZE = 1_150_585_339
EXPECTED_MD5 = "97eceeb196236b17998738112f37df78"


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def archive_ok(path: Path) -> bool:
    return (
        path.exists()
        and path.stat().st_size == EXPECTED_SIZE
        and md5(path) == EXPECTED_MD5
    )


def seed_from_prefix() -> None:
    """Turn complete chunks of the earlier streaming .part into range chunks."""
    part = Path(str(ARCHIVE) + ".part")
    if not part.is_file():
        return
    part_size = part.stat().st_size
    if part_size > EXPECTED_SIZE:
        print("[warn] ignoring oversized .part file", flush=True)
        return
    chunk_dir = Path(str(ARCHIVE) + ".chunks")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    full_chunks = part_size // CHUNK_SIZE
    reused = 0
    with part.open("rb") as source:
        for index in range(full_chunks):
            target = chunk_dir / f"{index:06d}.bin"
            if target.is_file() and target.stat().st_size == CHUNK_SIZE:
                continue
            tmp = target.with_suffix(".seedtmp")
            remaining = CHUNK_SIZE
            with tmp.open("wb") as sink:
                while remaining:
                    block = source.read(min(8 * 1024 * 1024, remaining))
                    if not block:
                        break
                    sink.write(block)
                    remaining -= len(block)
            if remaining == 0 and tmp.stat().st_size == CHUNK_SIZE:
                os.replace(tmp, target)
                reused += 1
            else:
                tmp.unlink(missing_ok=True)
    if reused:
        print(
            f"[resume] reused {reused} complete 4 MiB chunks "
            f"({reused * CHUNK_SIZE / 1e6:.1f} MB) from earlier .part",
            flush=True,
        )


def download(workers: int) -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    if archive_ok(ARCHIVE):
        print(f"[skip] archive already verified: {ARCHIVE}", flush=True)
        return
    seed_from_prefix()
    download_file(
        URL,
        ARCHIVE,
        expected_size=EXPECTED_SIZE,
        md5=EXPECTED_MD5,
        workers=workers,
        chunk_size=CHUNK_SIZE,
    )
    Path(str(ARCHIVE) + ".part").unlink(missing_ok=True)
    print(f"[ok] CUB-200-2011 archive verified (md5={EXPECTED_MD5})", flush=True)


def extract() -> None:
    needed = [
        EXTRACTED / "images.txt",
        EXTRACTED / "image_class_labels.txt",
        EXTRACTED / "train_test_split.txt",
        EXTRACTED / "classes.txt",
        EXTRACTED / "bounding_boxes.txt",
        EXTRACTED / "images",
        EXTRACTED / "parts",
        EXTRACTED / "parts" / "parts.txt",
        EXTRACTED / "parts" / "part_locs.txt",
        EXTRACTED / "attributes",
        EXTRACTED / "attributes" / "image_attribute_labels.txt",
        EXTRACTED / "attributes" / "class_attribute_labels_continuous.txt",
        EXTRACTED / "attributes" / "certainties.txt",
    ]
    if all(path.exists() for path in needed):
        print("[skip] CUB_200_2011 already extracted", flush=True)
        return
    print("[extract] CUB_200_2011.tgz ...", flush=True)
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        archive.extractall(DEST, filter="data")
    print("[ok] extracted", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers", type=int, default=6, help="parallel HTTP range requests"
    )
    parser.add_argument(
        "--skip-extract", action="store_true", help="download and verify only"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    download(args.workers)
    if not args.skip_extract:
        extract()
        print(f"Dataset ready at {EXTRACTED}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
