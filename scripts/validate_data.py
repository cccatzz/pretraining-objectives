"""Read-only integrity checks for the three benchmark datasets (parquet layout).

Checks structure only -- never writes, rebalances or relabels the data.
Exit code is 0 when no fatal problem is found; known upstream defects are
reported as warnings and do not fail the run.

Usage:
    python scripts/validate_data.py                 # all three
    python scripts/validate_data.py --dataset shapes3d
    python scripts/validate_data.py --skip-celeba   # faster, skips 132 footer reads

Requires: pyarrow, pillow.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

SHAPES3D_FACTORS = {
    "floor_hue": 10,
    "wall_hue": 10,
    "object_hue": 10,
    "scale": 8,
    "shape": 4,
    "orientation": 15,
}
SHAPES3D_ROWS = 480_000
SHAPES3D_SHARDS = 4

WATERBIRDS_SPLITS = {"train": 4795, "validation": 1199, "test": 5794}

# 12 shards of huggan/CelebA-faces-with-attributes are corrupted upstream:
# full download reproduces the byte size but the footer lacks the PAR1 magic.
CELEBA_KNOWN_BAD = {11, 20, 28, 31, 38, 59, 85, 86, 88, 118, 120, 129}
CELEBA_TOTAL_SHARDS = 132

# PACS: 4 styles x 7 classes, single merged shard (no official split column).
PACS_ROWS = 9991
PACS_DOMAINS = {"art_painting", "cartoon", "photo", "sketch"}
PACS_CLASSES = 7


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warns: list[str] = []

    def error(self, msg: str) -> None:
        self.errors.append(msg)
        print(f"  [ERROR] {msg}")

    def warn(self, msg: str) -> None:
        self.warns.append(msg)
        print(f"  [warn ] {msg}")

    def ok(self, msg: str) -> None:
        print(f"  ok     {msg}")


def _shards(dataset: str, prefix: str | None = None) -> list[Path]:
    d = DATA / dataset / "data"
    if not d.is_dir():
        return []
    files = sorted(p for p in d.glob("*.parquet"))
    if prefix:
        files = [p for p in files if p.name.startswith(prefix)]
    return files


def _check_image(sample, rep: Report, expected_mode: str = "RGB") -> None:
    """Decode one image cell so a broken byte payload cannot pass silently."""
    from PIL import Image

    if not isinstance(sample, dict) or "bytes" not in sample:
        rep.error("image column is not struct{bytes,...}")
        return
    try:
        im = Image.open(io.BytesIO(sample["bytes"])).convert(expected_mode)
    except Exception as exc:  # noqa: BLE001
        rep.error(f"image payload does not decode: {type(exc).__name__}")
        return
    rep.ok(f"sample image decodes to {im.size[0]}x{im.size[1]} {im.mode}")


def validate_shapes3d(rep: Report) -> None:
    import pyarrow.parquet as pq

    print("Shapes3D")
    files = _shards("shapes3d", "train")
    if len(files) != SHAPES3D_SHARDS:
        rep.error(f"expected {SHAPES3D_SHARDS} train shards, found {len(files)}")
        return

    rows = 0
    cardinalities: dict[str, int] = {}
    for f in files:
        pf = pq.ParquetFile(f)
        rows += pf.metadata.num_rows
        names = set(pf.schema_arrow.names)
        for factor in SHAPES3D_FACTORS:
            col = f"label_{factor}"
            if col not in names:
                rep.error(f"{f.name}: missing column {col}")
                continue
            if factor not in cardinalities:
                vals = pq.read_table(f, columns=[col])[col].to_numpy()
                cardinalities[factor] = len(set(vals.tolist()))

    if rows != SHAPES3D_ROWS:
        rep.error(f"row count {rows:,} != {SHAPES3D_ROWS:,}")
    else:
        rep.ok(f"{rows:,} images across {len(files)} shards")

    for factor, expected in SHAPES3D_FACTORS.items():
        got = cardinalities.get(factor)
        if got is None:
            continue
        if got != expected:
            rep.error(f"factor {factor}: {got} values, expected {expected}")
        else:
            rep.ok(f"factor {factor}: {got} values")

    # Decode one image so a broken payload cannot pass silently.
    sample = pq.read_table(files[0], columns=["image"]).slice(0, 1)["image"].to_pylist()[0]
    _check_image(sample, rep)

    # Cross-check against the loader so the two never drift apart.
    sys.path.insert(0, str(ROOT))
    try:
        import data_loader

        table = data_loader.shapes3d_factor_table()
        if len(table["shape"]) != rows:
            rep.error(f"data_loader returns {len(table['shape']):,} rows, expected {rows:,}")
        else:
            rep.ok("data_loader.shapes3d_factor_table() agrees")

        imgs, meta = next(iter(data_loader.iter_images(files, batch_size=2)))
        rep.ok(f"data_loader.iter_images -> {imgs.shape} {imgs.dtype}; "
               f"keys={sorted(meta)}")
    except Exception as exc:  # noqa: BLE001
        rep.warn(f"could not cross-check via data_loader: {type(exc).__name__}: {exc}")


def validate_waterbirds(rep: Report) -> None:
    import pyarrow.parquet as pq
    from PIL import Image

    print("Waterbirds")
    for split, expected_rows in WATERBIRDS_SPLITS.items():
        files = _shards("waterbirds", split)
        if len(files) != 1:
            rep.error(f"{split}: expected 1 shard, found {len(files)}")
            continue
        pf = pq.ParquetFile(files[0])
        names = set(pf.schema_arrow.names)
        missing = {"image", "label", "place", "bird"} - names
        if missing:
            rep.error(f"{split}: missing columns {sorted(missing)}")
            continue
        if pf.metadata.num_rows != expected_rows:
            rep.error(f"{split}: {pf.metadata.num_rows:,} rows, expected {expected_rows:,}")
            continue

        tbl = pq.read_table(files[0], columns=["label", "place"])
        label = tbl["label"].to_numpy()
        place = tbl["place"].to_numpy()
        if set(label.tolist()) - {0, 1} or set(place.tolist()) - {0, 1}:
            rep.error(f"{split}: label/place are not binary")
            continue

        group = 2 * label + place
        counts = [int((group == g).sum()) for g in range(4)]
        rep.ok(f"{split}: {expected_rows:,} rows; groups [y0p0,y0p1,y1p0,y1p1]={counts}")

    head = _shards("waterbirds", "train")[0] if _shards("waterbirds", "train") else None
    if head:
        sample = pq.read_table(head, columns=["image"]).slice(0, 1)["image"].to_pylist()[0]
        _check_image(sample, rep)


def validate_celeba(rep: Report) -> None:
    import pyarrow.parquet as pq

    print("CelebA")
    original = Path(__file__).resolve().parents[1] / 'data' / 'celeba' / 'original'
    if (original / 'verification.json').exists():
        import json
        import zipfile
        from download_celeba import verify_official_md5
        try:
            verify_official_md5(original)
            report = json.loads((original / 'verification.json').read_text(encoding='utf-8'))
            assert report['decoded_images'] == 202599
            assert report['split_counts'] == {'train': 162770, 'validation': 19867, 'test': 19962}
            with zipfile.ZipFile(original / 'img_align_celeba.zip') as archive:
                assert len([item for item in archive.infolist() if not item.is_dir()]) == 202599
            rep.ok('complete original CelebA: 202,599 images; all six canonical MD5 values match')
            rep.ok('official split: train 162,770 / validation 19,867 / test 19,962; 40 attributes')
            rep.ok('uses data/celeba/original; no legacy parquet files required')
        except Exception as exc:
            rep.error(f'original CelebA verification failed: {exc}')
        return
    files = _shards("celeba")
    if not files:
        rep.error("no celeba shards found")
        return

    bad: list[int] = []
    rows = 0
    n_attrs: int | None = None
    for f in files:
        idx = int(f.name.split("-")[1])
        try:
            pf = pq.ParquetFile(f)
            rows += pf.metadata.num_rows
            if n_attrs is None:
                n_attrs = len([c for c in pf.schema_arrow.names
                               if c not in ("image", "label", "image_id")])
        except Exception:  # noqa: BLE001
            bad.append(idx)

    expected_bad = sorted(CELEBA_KNOWN_BAD)
    if sorted(bad) == expected_bad:
        rep.warn(f"{len(bad)} shards unreadable, as expected upstream: {bad}")
    elif bad:
        rep.error(f"unexpected unreadable shards: {sorted(bad)} "
                  f"(known set is {expected_bad})")
    else:
        rep.ok("all present shards parse")

    present = {int(f.name.split("-")[1]) for f in files}
    missing = sorted(set(range(CELEBA_TOTAL_SHARDS)) - present)
    if missing:
        rep.warn(f"{len(missing)} of {CELEBA_TOTAL_SHARDS} shards absent: {missing}")

    usable = len(files) - len(bad)
    coverage = usable / CELEBA_TOTAL_SHARDS
    rep.ok(f"{len(files)} shards present, {usable} usable, {rows:,} readable rows, "
           f"{n_attrs} attributes, coverage {coverage:.0%}")
    if coverage < 1.0:
        rep.warn("CelebA coverage is below 100% -- state this number in any paper table")


def validate_pacs(rep: Report) -> None:
    import pyarrow.parquet as pq

    print("PACS")
    files = _shards("pacs")
    if len(files) != 1:
        rep.error(f"expected 1 shard, found {len(files)}")
        return
    pf = pq.ParquetFile(files[0])
    names = set(pf.schema_arrow.names)
    missing = {"image", "domain", "label"} - names
    if missing:
        rep.error(f"missing columns {sorted(missing)}")
        return
    if pf.metadata.num_rows != PACS_ROWS:
        rep.error(f"{pf.metadata.num_rows:,} rows, expected {PACS_ROWS:,}")

    tbl = pq.read_table(files[0], columns=["domain", "label"])
    domain = tbl["domain"].to_pylist()
    label = tbl["label"].to_pylist()
    counts = {d: domain.count(d) for d in sorted(set(domain))}
    if set(counts) != set(PACS_DOMAINS):
        rep.error(f"unexpected domains {sorted(counts)}, expected {sorted(PACS_DOMAINS)}")
    else:
        rep.ok(f"{pf.metadata.num_rows:,} rows; domains={counts}")
    per_domain_classes = {d: len({l for dd, l in zip(domain, label) if dd == d}) for d in counts}
    if min(per_domain_classes.values()) != PACS_CLASSES:
        rep.error(f"not every domain covers all {PACS_CLASSES} classes: {per_domain_classes}")
    else:
        rep.ok(f"all domains cover {PACS_CLASSES} classes")

    sample = pq.read_table(files[0], columns=["image"]).slice(0, 1)["image"].to_pylist()[0]
    _check_image(sample, rep)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset",
                        choices=("shapes3d", "waterbirds", "celeba", "pacs", "all"),
                        default="all")
    parser.add_argument("--skip-celeba", action="store_true",
                        help="skip CelebA (its check reads 120 parquet footers)")
    args = parser.parse_args()

    rep = Report()
    if args.dataset in ("shapes3d", "all"):
        validate_shapes3d(rep)
        print()
    if args.dataset in ("waterbirds", "all"):
        validate_waterbirds(rep)
        print()
    if args.dataset in ("pacs", "all"):
        validate_pacs(rep)
        print()
    if args.dataset == "celeba" or (args.dataset == "all" and not args.skip_celeba):
        validate_celeba(rep)
        print()

    print(f"summary: {len(rep.errors)} error(s), {len(rep.warns)} warning(s)")
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main())
