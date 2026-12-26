"""Fetch the pinned pretrained checkpoints used in thesis Part I (first paper).

Run from anywhere:
    python tools/fetch_weights.py
    python tools/fetch_weights.py --only clip_base ijepa_h14_1k --workers 8

Only the PyTorch weights plus the small config/tokenizer files are fetched.
Each snapshot is pinned to a Hugging Face commit so a later re-run cannot
silently get a different checkpoint.

This machine's direct connection to huggingface.co is unreliable and the
huggingface_hub Xet client stalls, so metadata and small files come from
hf-mirror.com.  Large files use the faster ModelScope mirror where mapped
below; every one is still checked against the size and SHA-256 reported by the
pinned Hugging Face commit.  Transfers use resumable 4 MiB HTTP ranges.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
import time
from pathlib import Path

import requests

from chunked_download import CHUNK_SIZE, DownloadError, download_file


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
MIRROR = "https://hf-mirror.com"

# local key -> (HF repo, pinned commit, local folder, allowed basenames/globs)
SNAPSHOTS = {
    "dinov2_small": (
        "facebook/dinov2-small",
        "ed25f3a31f01632728cabb09d1542f84ab7b0056",
        "dinov2/small",
        ["*.json", "model.safetensors", "README.md"],
    ),
    "dinov2_base": (
        "facebook/dinov2-base",
        "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
        "dinov2/base",
        ["*.json", "model.safetensors", "README.md"],
    ),
    "dinov2_large": (
        "facebook/dinov2-large",
        "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
        "dinov2/large",
        ["*.json", "model.safetensors", "README.md"],
    ),
    # CLIP: the full checkpoint is kept, although the first paper only reads
    # the image tower. Base has only a .bin release; large is safetensors-first.
    "clip_base": (
        "openai/clip-vit-base-patch16",
        "57c216476eefef5ab752ec549e440a49ae4ae5f3",
        "clip/base",
        ["*.json", "merges.txt", "pytorch_model.bin", "README.md"],
    ),
    "clip_large": (
        "openai/clip-vit-large-patch14",
        "32bd64288804d66eefd0ccbe215aa642df71cc41",
        "clip/large",
        ["*.json", "merges.txt", "model.safetensors", "README.md"],
    ),
    # MAE: base has a safetensors release; large only ships pytorch_model.bin.
    "mae_base": (
        "facebook/vit-mae-base",
        "25b184bea5538bf5c4c852c79d221195fdd2778d",
        "mae/base",
        ["*.json", "model.safetensors", "README.md"],
    ),
    "mae_large": (
        "facebook/vit-mae-large",
        "142cb8c25e1b1bc1769997a919aa1b5a2345a6b8",
        "mae/large",
        ["*.json", "pytorch_model.bin", "README.md"],
    ),
    # I-JEPA: no public ViT-B checkpoint; use the released ViT-H/14 (IN-1k).
    "ijepa_h14_1k": (
        "facebook/ijepa_vith14_1k",
        "f157467ea509bc356ff9f61fd3c0d840eec5e04e",
        "ijepa/h14-1k",
        ["*.json", "model.safetensors", "README.md"],
    ),
}

# Optional bulk-transfer mirrors.  They are only another route for files whose
# bytes are pinned by the Hugging Face revision above: download_file still
# checks the expected size and LFS SHA-256 from that HF snapshot.  If a mirror
# fails or changes a file, fetch_snapshot falls back to the pinned HF URL.
# CLIP-base lives under openai-mirror on ModelScope; the other entries were
# verified to match the HF hashes on 2026-12-26.  DINOv2 already downloaded
# through HF before this fallback was added, so it is intentionally not mapped.
MODELSCOPE = {
    "clip_base": ("openai-mirror/clip-vit-base-patch16", "master"),
    "clip_large": ("openai-mirror/clip-vit-large-patch14", "master"),
    "mae_base": ("facebook/vit-mae-base", "master"),
    "mae_large": ("facebook/vit-mae-large", "master"),
    "ijepa_h14_1k": ("facebook/ijepa_vith14_1k", "master"),
}


def _get_metadata(repo: str, revision: str, retries: int = 6) -> dict:
    url = f"{MIRROR}/api/models/{repo}/revision/{revision}?blobs=true"
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=(30, 60))
            response.raise_for_status()
            metadata = response.json()
            if metadata.get("sha") != revision:
                raise DownloadError(
                    f"metadata sha {metadata.get('sha')} != pinned {revision} for {repo}"
                )
            if not metadata.get("siblings"):
                raise DownloadError(f"no siblings in metadata for {repo}")
            return metadata
        except (requests.RequestException, ValueError, DownloadError) as exc:
            print(f"  metadata attempt {attempt + 1}/{retries}: {exc}", flush=True)
            if attempt + 1 < retries:
                time.sleep(min(2 * (attempt + 1), 10))
    raise DownloadError(f"could not obtain HF metadata for {repo} @ {revision}")


def fetch_snapshot(key: str, *, workers: int) -> None:
    repo, revision, rel, patterns = SNAPSHOTS[key]
    target = WEIGHTS / rel
    target.mkdir(parents=True, exist_ok=True)
    print(f"[fetch] {key}: {repo} @ {revision[:12]} -> {target}", flush=True)
    metadata = _get_metadata(repo, revision)
    selected = []
    for sibling in metadata["siblings"]:
        name = sibling["rfilename"]
        # Patterns live in the repository root for these snapshot repos.
        if any(fnmatch.fnmatch(name, pattern) for pattern in patterns):
            selected.append(sibling)
    if not selected:
        raise DownloadError(f"no files matched {patterns} for {key}")
    print(f"  {len(selected)} files selected from pinned snapshot", flush=True)
    for sibling in sorted(selected, key=lambda item: item["rfilename"]):
        name = sibling["rfilename"]
        size = int(sibling["size"])
        lfs = sibling.get("lfs") or {}
        sha256 = lfs.get("sha256")
        url = f"{MIRROR}/{repo}/resolve/{revision}/{name}"
        destination = target.joinpath(*name.split("/"))
        print(f"  - {name} ({size / 1e6:.1f} MB)", flush=True)
        scope = MODELSCOPE.get(key)
        if scope is not None:
            scope_repo, scope_revision = scope
            scope_url = (
                f"https://www.modelscope.cn/models/{scope_repo}/resolve/"
                f"{scope_revision}/{name}"
            )
            print(
                f"    transfer via ModelScope {scope_repo}; "
                "size/SHA-256 are checked against the pinned Hugging Face snapshot",
                flush=True,
            )
            try:
                download_file(
                    scope_url,
                    destination,
                    expected_size=size,
                    sha256=sha256,
                    workers=workers,
                    chunk_size=CHUNK_SIZE,
                    retries=5,
                )
                continue
            except DownloadError as exc:
                print(
                    f"    ModelScope transfer incomplete ({exc}); "
                    "falling back to the pinned Hugging Face URL",
                    flush=True,
                )
        download_file(
            url,
            destination,
            expected_size=size,
            sha256=sha256,
            workers=workers,
            chunk_size=CHUNK_SIZE,
        )
    print(f"[done]  {key}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        nargs="+",
        choices=sorted(SNAPSHOTS),
        help="fetch only these snapshots (default: all)",
    )
    parser.add_argument(
        "--workers", type=int, default=8, help="parallel HTTP range requests per file"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    keys = args.only or list(SNAPSHOTS)
    failures: list[str] = []
    for key in keys:
        try:
            fetch_snapshot(key, workers=args.workers)
        except Exception as exc:
            print(f"[FAILED] {key}: {type(exc).__name__}: {exc}", flush=True)
            failures.append(key)
    if failures:
        print(f"Failed snapshots: {', '.join(failures)}; rerun to resume.", flush=True)
        return 1
    print("All requested snapshots are present and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
