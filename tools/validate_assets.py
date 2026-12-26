"""Validate the thesis Part I image datasets and pretrained checkpoints.

Examples from the repository root:
    python tools/validate_assets.py --data
    python tools/validate_assets.py --weights
    python tools/validate_assets.py --weights --only dinov2_base clip_base

The checks deliberately open and decode every image and run one real forward
pass for every checkpoint.  A filename or directory existing on disk is not
enough to call an asset ready.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


class AssetError(RuntimeError):
    """An asset is missing, malformed, or failed its readiness check."""


# ------------------------------- image data -------------------------------

CUB_DIR = ROOT / "data" / "cub200"
CUB_EXTRACTED = CUB_DIR / "CUB_200_2011"
CUB_ARCHIVE = CUB_DIR / "CUB_200_2011.tgz"
CUB_ARCHIVE_SIZE = 1_150_585_339
CUB_ARCHIVE_MD5 = "97eceeb196236b17998738112f37df78"
CUB_IMAGES = 11_788
CUB_CLASSES = 200
CUB_TRAIN = 5_994
CUB_TEST = 5_794

OFFICE_DIR = ROOT / "data" / "office_home"
OFFICE_IMAGES = 15_588
OFFICE_CLASSES = 65
OFFICE_DOMAIN_COUNTS = {
    "Art": 2_427,
    "Clipart": 4_365,
    "Product": 4_439,
    "Real World": 4_357,
}


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _decode_images(paths: list[Path], label: str) -> tuple[int, int]:
    """Fully decode every image; return (smallest side, largest side)."""
    failures: list[tuple[Path, str]] = []
    smallest = 10**9
    largest = 0
    started = time.perf_counter()
    for number, path in enumerate(paths, 1):
        try:
            with Image.open(path) as image:
                if image.format != "JPEG":
                    raise ValueError(f"expected JPEG, got {image.format}")
                image.load()
                width, height = image.size
            if width < 1 or height < 1:
                raise ValueError(f"invalid dimensions {width}x{height}")
            smallest = min(smallest, width, height)
            largest = max(largest, width, height)
        except Exception as exc:  # report bad files, keep checking the rest
            failures.append((path, f"{type(exc).__name__}: {exc}"))
        if number % 2500 == 0 or number == len(paths):
            elapsed = time.perf_counter() - started
            print(
                f"    decoded {number:,}/{len(paths):,} {label} images "
                f"({elapsed:.0f}s, {len(failures)} failed)",
                flush=True,
            )
    if failures:
        examples = "; ".join(f"{p}: {why}" for p, why in failures[:5])
        raise AssetError(f"{len(failures)} {label} images failed: {examples}")
    return smallest, largest


def _read_cub_table(path: Path, expected_fields: int) -> list[tuple[int, str]]:
    if not path.is_file():
        raise AssetError(f"missing CUB annotation file: {path}")
    rows: list[tuple[int, str]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        fields = line.split(maxsplit=expected_fields - 1)
        if len(fields) != expected_fields:
            raise AssetError(f"{path}:{line_number}: unexpected format {raw!r}")
        try:
            key = int(fields[0])
        except ValueError as exc:
            raise AssetError(f"{path}:{line_number}: non-integer id {fields[0]!r}") from exc
        rows.append((key, fields[1]))
    return rows


def _existing_images(directory: Path) -> set[str]:
    if not directory.is_dir():
        raise AssetError(f"missing image directory: {directory}")
    return {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }


def validate_cub() -> dict:
    print("[data] CUB-200-2011", flush=True)
    if not CUB_ARCHIVE.is_file():
        raise AssetError(f"missing CUB archive: {CUB_ARCHIVE}")
    if CUB_ARCHIVE.stat().st_size != CUB_ARCHIVE_SIZE:
        raise AssetError(
            f"CUB archive has {CUB_ARCHIVE.stat().st_size:,} bytes, "
            f"expected {CUB_ARCHIVE_SIZE:,}"
        )
    digest = _md5(CUB_ARCHIVE)
    if digest != CUB_ARCHIVE_MD5:
        raise AssetError(f"CUB archive MD5 mismatch: {digest} != {CUB_ARCHIVE_MD5}")
    print(f"    archive OK: {CUB_ARCHIVE_SIZE:,} bytes, md5={digest}", flush=True)

    image_rows = _read_cub_table(CUB_EXTRACTED / "images.txt", 2)
    class_rows = _read_cub_table(CUB_EXTRACTED / "classes.txt", 2)
    label_rows = _read_cub_table(CUB_EXTRACTED / "image_class_labels.txt", 2)
    split_rows = _read_cub_table(CUB_EXTRACTED / "train_test_split.txt", 2)
    # The official tarball stores the part/attribute metadata in subfolders;
    # there is no root-level parts.txt or attributes.txt in that archive.
    for name in (
        "bounding_boxes.txt",
        "parts/parts.txt",
        "parts/part_locs.txt",
        "attributes/image_attribute_labels.txt",
        "attributes/class_attribute_labels_continuous.txt",
        "attributes/certainties.txt",
    ):
        if not (CUB_EXTRACTED / name).is_file():
            raise AssetError(f"missing CUB annotation file: {name}")
    if not (CUB_EXTRACTED / "parts").is_dir() or not (CUB_EXTRACTED / "attributes").is_dir():
        raise AssetError("missing CUB parts/ or attributes/ directory")

    if len(image_rows) != CUB_IMAGES or len(label_rows) != CUB_IMAGES or len(split_rows) != CUB_IMAGES:
        raise AssetError(
            f"CUB annotation counts: images={len(image_rows)}, "
            f"labels={len(label_rows)}, splits={len(split_rows)}; expected {CUB_IMAGES}"
        )
    if len(class_rows) != CUB_CLASSES:
        raise AssetError(f"CUB has {len(class_rows)} classes, expected {CUB_CLASSES}")
    expected_ids = set(range(1, CUB_IMAGES + 1))

    images: dict[int, str] = {}
    for image_id, relative in image_rows:
        if image_id in images:
            raise AssetError(f"duplicate CUB image id {image_id}")
        relative = relative.replace("\\", "/")
        if relative.startswith("/") or ".." in relative.split("/"):
            raise AssetError(f"unsafe CUB image path {relative!r}")
        images[image_id] = relative
    if set(images) != expected_ids:
        raise AssetError("CUB images.txt ids are not contiguous 1..11788")

    classes: dict[int, str] = {}
    for class_id, name in class_rows:
        if class_id in classes:
            raise AssetError(f"duplicate CUB class id {class_id}")
        # classes.txt encodes the folder name as "001.Black_footed_Albatross";
        # strip the numeric prefix once so the folder is not prefixed twice.
        prefix = f"{class_id:03d}."
        if not name.startswith(prefix):
            raise AssetError(f"CUB class {class_id} name lacks expected folder prefix: {name!r}")
        classes[class_id] = name[len(prefix):]
    if set(classes) != set(range(1, CUB_CLASSES + 1)):
        raise AssetError("CUB classes.txt ids are not contiguous 1..200")

    labels: dict[int, int] = {}
    for image_id, class_text in label_rows:
        try:
            class_id = int(class_text)
        except ValueError as exc:
            raise AssetError(f"non-integer CUB class for image {image_id}") from exc
        if image_id in labels:
            raise AssetError(f"duplicate CUB label for image {image_id}")
        if class_id not in classes:
            raise AssetError(f"CUB image {image_id} uses unknown class {class_id}")
        labels[image_id] = class_id
    splits: dict[int, str] = {}
    for image_id, value in split_rows:
        if image_id in splits:
            raise AssetError(f"duplicate CUB split for image {image_id}")
        if value not in {"0", "1"}:
            raise AssetError(f"unexpected CUB split flag {value!r} for image {image_id}")
        splits[image_id] = "train" if value == "1" else "test"
    if set(labels) != expected_ids or set(splits) != expected_ids:
        raise AssetError("CUB labels/splits do not cover all image ids")

    split_counts = Counter(splits.values())
    if split_counts != {"train": CUB_TRAIN, "test": CUB_TEST}:
        raise AssetError(
            f"CUB official split counts are {dict(split_counts)}, "
            f"expected train={CUB_TRAIN}, test={CUB_TEST}"
        )

    actual = _existing_images(CUB_EXTRACTED / "images")
    expected = set(images.values())
    if len(expected) != CUB_IMAGES:
        raise AssetError(f"CUB images.txt lists {len(expected)} distinct paths, expected {CUB_IMAGES}")
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise AssetError(
            f"CUB images on disk differ from images.txt: missing={len(missing)} "
            f"e.g. {missing[:3]}, extra={len(extra)} e.g. {extra[:3]}"
        )

    rows = []
    class_counts = Counter()
    for image_id in sorted(expected_ids):
        relative = images[image_id]
        class_id = labels[image_id]
        class_name = classes[class_id]
        folder = f"{class_id:03d}.{class_name}"
        if relative.split("/", 1)[0] != folder:
            raise AssetError(
                f"CUB path/class mismatch for id {image_id}: {relative!r} vs {folder!r}"
            )
        rows.append((relative, str(class_id), class_name, splits[image_id]))
        class_counts[class_name] += 1

    decode_order = [CUB_EXTRACTED / "images" / relative for relative in sorted(expected)]
    smallest, largest = _decode_images(decode_order, "CUB")

    index_path = CUB_DIR / "index.csv"
    tmp = index_path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("relative_path", "class_id", "class_name", "official_split"))
        writer.writerows(rows)
    tmp.replace(index_path)
    print(
        f"    OK: {CUB_IMAGES:,} JPEGs decoded; 200 classes; "
        f"official train={CUB_TRAIN:,}, test={CUB_TEST:,}; "
        f"image sides {smallest}..{largest}px; wrote {index_path.relative_to(ROOT)}",
        flush=True,
    )
    return {
        "images": CUB_IMAGES,
        "classes": CUB_CLASSES,
        "train": CUB_TRAIN,
        "test": CUB_TEST,
        "min_side": smallest,
        "max_side": largest,
        "class_counts": dict(class_counts),
        "archive_md5": digest,
    }


def validate_office_home() -> dict:
    print("[data] Office-Home (Voxel51 snapshot)", flush=True)
    samples_path = OFFICE_DIR / "samples.json"
    if not samples_path.is_file():
        raise AssetError(f"missing Office-Home samples.json: {samples_path}")
    samples = json.loads(samples_path.read_text(encoding="utf-8")).get("samples", [])
    if len(samples) != OFFICE_IMAGES:
        raise AssetError(
            f"samples.json has {len(samples)} entries, expected {OFFICE_IMAGES}"
        )
    rows: list[tuple[str, str, str]] = []
    domains = Counter()
    classes = Counter()
    classes_by_domain: dict[str, set[str]] = {}
    for number, sample in enumerate(samples, 1):
        try:
            relative = sample["filepath"].replace("\\", "/")
            domain = sample["domain"]["label"]
            class_name = sample["object"]["label"]
        except (KeyError, TypeError) as exc:
            raise AssetError(f"samples.json entry {number} lacks filepath/domain/class: {exc}") from exc
        if relative.startswith("/") or ".." in relative.split("/"):
            raise AssetError(f"unsafe Office-Home path {relative!r}")
        rows.append((relative, domain, class_name))
        domains[domain] += 1
        classes[class_name] += 1
        classes_by_domain.setdefault(domain, set()).add(class_name)
    if len({row[0] for row in rows}) != OFFICE_IMAGES:
        raise AssetError("samples.json contains duplicate file paths")
    if len(classes) != OFFICE_CLASSES:
        raise AssetError(f"Office-Home has {len(classes)} classes, expected {OFFICE_CLASSES}")
    if dict(domains) != OFFICE_DOMAIN_COUNTS:
        raise AssetError(
            f"Office-Home domain counts are {dict(domains)}, expected {OFFICE_DOMAIN_COUNTS}"
        )
    for domain in OFFICE_DOMAIN_COUNTS:
        if len(classes_by_domain.get(domain, ())) != OFFICE_CLASSES:
            raise AssetError(
                f"Office-Home domain {domain!r} has {len(classes_by_domain.get(domain, ()))} classes, "
                f"expected {OFFICE_CLASSES}"
            )

    # samples.json paths are relative to the dataset root and start with
    # "data/"; keep the same base here instead of stripping that prefix.
    actual = _existing_images(OFFICE_DIR)
    expected = {row[0] for row in rows if row[0].startswith("data/")}
    if len(expected) != OFFICE_IMAGES:
        raise AssetError(
            f"samples.json has {len(expected)} paths under data/, expected {OFFICE_IMAGES}"
        )
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise AssetError(
            f"Office-Home images on disk differ from samples.json: missing={len(missing)} "
            f"e.g. {missing[:3]}, extra={len(extra)} e.g. {extra[:3]}"
        )

    decode_order = [OFFICE_DIR / relative for relative in sorted(expected)]
    smallest, largest = _decode_images(decode_order, "Office-Home")
    # build_index checks the same counts and writes the tidy CSV + prepared.json.
    from fetch_office_home import build_index

    build_index()
    print(
        f"    OK: {OFFICE_IMAGES:,} JPEGs decoded; 65 classes; domains="
        f"{dict(sorted(domains.items()))}; image sides {smallest}..{largest}px",
        flush=True,
    )
    return {
        "images": OFFICE_IMAGES,
        "classes": OFFICE_CLASSES,
        "domains": dict(sorted(domains.items())),
        "min_side": smallest,
        "max_side": largest,
        "class_counts": dict(classes),
    }


def validate_data() -> dict:
    started = time.perf_counter()
    summary = {
        "validated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cub200": validate_cub(),
        "office_home": validate_office_home(),
    }
    print(f"[data] ALL OK in {time.perf_counter() - started:.0f}s", flush=True)
    return summary


# --------------------------------- weights ---------------------------------

# key, local directory relative to weights/, model family, required main file
MODEL_SPECS = [
    ("dinov2_small", "dinov2/small", "dinov2", "model.safetensors"),
    ("dinov2_base", "dinov2/base", "dinov2", "model.safetensors"),
    ("dinov2_large", "dinov2/large", "dinov2", "model.safetensors"),
    ("clip_base", "clip/base", "clip", "pytorch_model.bin"),
    ("clip_large", "clip/large", "clip", "model.safetensors"),
    ("mae_base", "mae/base", "mae", "model.safetensors"),
    ("mae_large", "mae/large", "mae", "pytorch_model.bin"),
    ("ijepa_h14_1k", "ijepa/h14-1k", "ijepa", "model.safetensors"),
]
WEIGHTS_DIR = ROOT / "weights"


def _model_for(family: str, directory: Path):
    from transformers import (
        CLIPModel,
        Dinov2Model,
        IJepaModel,
        ViTMAEModel,
    )

    classes = {
        "dinov2": Dinov2Model,
        "clip": CLIPModel,
        "mae": ViTMAEModel,
        "ijepa": IJepaModel,
    }
    return classes[family].from_pretrained(str(directory), local_files_only=True)


def validate_weights(*, only: list[str] | None = None, device: str = "auto") -> dict:
    import torch
    import transformers

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise AssetError("CUDA was requested but torch.cuda.is_available() is False")
    target = torch.device(device)
    print(
        f"[weights] torch={torch.__version__} transformers={transformers.__version__} "
        f"device={target}"
        + (f" ({torch.cuda.get_device_name(0)})" if target.type == "cuda" else ""),
        flush=True,
    )
    known = {spec[0]: spec for spec in MODEL_SPECS}
    if only:
        unknown = sorted(set(only) - set(known))
        if unknown:
            raise AssetError(f"unknown model key(s): {unknown}")
        selected = [known[key] for key in only]
    else:
        selected = MODEL_SPECS

    results: dict[str, dict] = {}
    failures: list[tuple[str, str]] = []
    for key, local, family, main_file in selected:
        directory = WEIGHTS_DIR / local
        weight_file = directory / main_file
        if not weight_file.is_file() or weight_file.stat().st_size < 10_000_000:
            failures.append((key, f"missing or implausibly small main file: {weight_file}"))
            print(f"[FAIL] {key}: missing or implausibly small {weight_file}", flush=True)
            continue
        print(
            f"[load] {key}: {directory.relative_to(ROOT)} "
            f"({weight_file.name}, {weight_file.stat().st_size:,} bytes)",
            flush=True,
        )
        started = time.perf_counter()
        model = None
        try:
            model = _model_for(family, directory)
            params = sum(parameter.numel() for parameter in model.parameters())
            # In Transformers 5.27, ViTMAEModel.forward always samples the
            # pretraining mask from config.mask_ratio and returns only the
            # visible tokens by default (49 patches + CLS = 50).  Disable that
            # random mask and give an increasing noise order so downstream
            # diagnostics receive all 196 patch tokens + CLS in spatial order.
            if family == "mae":
                model.config.mask_ratio = 0.0
            model = model.to(target).eval()
            x = torch.zeros((1, 3, 224, 224), device=target)
            with torch.inference_mode():
                if family == "clip":
                    out = model.get_image_features(pixel_values=x)
                    if isinstance(out, torch.Tensor):
                        shape = tuple(out.shape)
                        output_name = "image_embeds"
                    elif getattr(out, "pooler_output", None) is not None:
                        # Transformers 5.27 projects the pooled vision feature
                        # into the joint image-text space and exposes it as
                        # pooler_output; last_hidden_state is unprojected.
                        shape = tuple(out.pooler_output.shape)
                        output_name = "image_embeds"
                    elif getattr(out, "image_embeds", None) is not None:
                        shape = tuple(out.image_embeds.shape)
                        output_name = "image_embeds"
                    else:
                        shape = tuple(out.last_hidden_state.shape)
                        output_name = "last_hidden_state"
                elif family == "mae":
                    side = x.shape[-1] // model.config.patch_size
                    patches = side * side
                    noise = torch.arange(patches, device=target, dtype=torch.float32).unsqueeze(0)
                    out = model(pixel_values=x, noise=noise)
                    shape = tuple(out.last_hidden_state.shape)
                    output_name = "last_hidden_state"
                else:
                    out = model(pixel_values=x)
                    shape = tuple(out.last_hidden_state.shape)
                    output_name = "last_hidden_state"
                if target.type == "cuda":
                    torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            results[key] = {
                "parameters": params,
                "device": str(target),
                "input_shape": [1, 3, 224, 224],
                "output_name": output_name,
                "output_shape": list(shape),
                "seconds": round(elapsed, 2),
                "main_file": main_file,
                "main_file_bytes": weight_file.stat().st_size,
            }
            print(
                f"[ok] {key}: params={params:,}; {output_name}={list(shape)}; "
                f"{elapsed:.1f}s",
                flush=True,
            )
        except Exception as exc:  # continue to report every checkpoint
            failures.append((key, f"{type(exc).__name__}: {exc}"))
            print(f"[FAIL] {key}: {type(exc).__name__}: {exc}", flush=True)
        finally:
            model = None
            gc.collect()
            if target.type == "cuda":
                torch.cuda.empty_cache()

    if failures:
        detail = "; ".join(f"{key}: {why}" for key, why in failures)
        raise AssetError(f"{len(failures)} checkpoint(s) failed: {detail}")
    print(f"[weights] ALL {len(results)} CHECKPOINTS OK", flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="store_true", help="validate both image datasets")
    parser.add_argument("--weights", action="store_true", help="load and forward all checkpoints")
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="KEY",
        help="limit --weights to these keys (e.g. dinov2_base clip_base)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="forward device for --weights (default: CUDA if available, else CPU)",
    )
    args = parser.parse_args()
    if args.only and not args.weights:
        parser.error("--only requires --weights")
    run_data = args.data or not args.weights
    run_weights = args.weights or not args.data
    try:
        if run_data:
            validate_data()
        if run_weights:
            validate_weights(only=args.only, device=args.device)
    except AssetError as exc:
        print(f"[FAILED] {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
