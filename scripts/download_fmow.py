"""Download WILDS FMoW (appendix external-domain check).

Source: `jbourcier/fmow-rgb-baseline` -- the public RGB baseline release for
WILDS FMoW. Contents are tar.gz archives, not parquet, so extraction and
conversion are separate steps (see docs/data-preparation.md).

IMPORTANT: this release ships **train and val only, no test split**.
WILDS' `val` is itself an OOD split (different years/regions), so it can serve
as the external-domain evaluation set, but any table must say "OOD val" rather
than "OOD test". The parquet mirror that does contain test (`danielz01/fMoW`)
is access-restricted and cannot be fetched without an approved HF account.

Usage:
    python scripts/download_fmow.py               # metadata + splits + images
    python scripts/download_fmow.py --meta-only   # ~390 MB, validates layout first

Re-running is safe: finished files are skipped, partial blocks resume.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from hf_download import download  # noqa: E402

REPO = "jbourcier/fmow-rgb-baseline"
SUB = "fmow"

# small first so the layout can be checked before spending 11 GB
META = [
    "splits/train.txt",
    "splits/val.txt",
    "splits/val-w-false.txt",
    "train-metadata.tar.gz",
    "val-metadata.tar.gz",
]
IMAGES = [
    "val-images.tar.gz",
    "train-images.tar.gz",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta-only", action="store_true",
                    help="download splits + metadata only (~390 MB)")
    args = ap.parse_args()

    todo = META if args.meta_only else META + IMAGES
    ok = 0
    for i, rel in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {rel}", flush=True)
        if download(REPO, rel, SUB):
            ok += 1
        else:
            print(f"  !! failed: {rel}", flush=True)
    print(f"[finished] {ok}/{len(todo)}")
    return 0 if ok == len(todo) else 1


if __name__ == "__main__":
    sys.exit(main())
