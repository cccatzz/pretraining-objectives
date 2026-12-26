"""representation-diagnostics 数据读取层

三个数据集都以 parquet 存放（图片是 bytes 列，标签同表），不展开成图片文件夹。
用法见文件末尾 __main__ 的自检。

    shapes3d  480,000 张 64x64 RGB，6 个因子各 15/10/8/4 档
    waterbirds   train 4795 / val 1199 / test 5794，place(0陆地/1水面) x bird(物种) -> 4 组
    celeba    202,599 张 178x218 RGB，40 个属性（-1/1）
"""
import io
import os
from typing import Iterator, Sequence

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

SHAPES3D_FACTORS = [
    "floor_hue", "wall_hue", "object_hue", "scale", "shape", "orientation",
]


def _files(dataset: str, split: str | None = None) -> list[str]:
    d = os.path.join(ROOT, dataset, "data")
    fs = sorted(f for f in os.listdir(d) if f.endswith(".parquet"))
    if split:
        fs = [f for f in fs if f.startswith(split)]
    return [os.path.join(d, f) for f in fs]


def shapes3d_factor_table() -> dict[str, np.ndarray]:
    """只读 6 个因子标签（不碰图片），返回 {factor: int array(480000)}。

    切域就是在这张表上做，比读图快两个数量级。
    """
    cols = [f"label_{k}" for k in SHAPES3D_FACTORS]
    out = {k: [] for k in SHAPES3D_FACTORS}
    for f in _files("shapes3d"):
        t = pq.read_table(f, columns=cols)
        for k in SHAPES3D_FACTORS:
            out[k].append(np.asarray(t[f"label_{k}"].to_numpy()))
    return {k: np.concatenate(v) for k, v in out.items()}


def iter_images(files: Sequence[str], batch_size: int = 256
                ) -> Iterator[tuple[np.ndarray, dict[str, np.ndarray]]]:
    """按 row group 流式读图，产出 (uint8 NHWC, 其它列 dict)。不会把全量读进内存。"""
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg)
            cols = t.column_names
            img_col = t["image"].to_pylist()
            imgs = np.stack([
                np.asarray(Image.open(io.BytesIO(d["bytes"])).convert("RGB"))
                for d in img_col
            ])
            others = {}
            for c in cols:
                if c == "image":
                    continue
                try:
                    others[c] = np.asarray(t[c].to_numpy())
                except Exception:
                    pass
            for s in range(0, len(imgs), batch_size):
                e = min(s + batch_size, len(imgs))
                yield imgs[s:e], {k: v[s:e] for k, v in others.items()}


def waterbirds_table(split: str) -> dict[str, np.ndarray]:
    """返回 label(0陆地鸟/1水鸟) / place(0陆地/1水面) / bird(物种 id)。

    spurious 分组：group = 2*label + place
      label=1,place=1 -> 水鸟在水里（多数组）
      label=1,place=0 -> 水鸟在陆地（少数组）
      label=0,place=0 -> 陆鸟在陆地（多数组）
      label=0,place=1 -> 陆鸟在水面（少数组）
    """
    out = {"label": [], "place": [], "bird": []}
    for f in _files("waterbirds", split):
        t = pq.read_table(f, columns=["label", "place", "bird"])
        for k in out:
            out[k].append(np.asarray(t[k].to_numpy()))
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["group"] = 2 * res["label"] + res["place"]
    return res


def celeba_attribute_table() -> tuple[list[str], dict[str, np.ndarray]]:
    """只读 40 个属性，返回 (属性名列表, {attr: int8 array})。"""
    files = _files("celeba")
    first = pq.ParquetFile(files[0])
    names = [c for c in first.schema_arrow.names if c not in ("image", "label", "image_id")]
    out = {k: [] for k in names}
    for f in files:
        t = pq.read_table(f, columns=names)
        for k in names:
            out[k].append(np.asarray(t[k].to_numpy()))
    return names, {k: np.concatenate(v) for k, v in out.items()}


def pacs_table() -> dict[str, np.ndarray]:
    """PACS：4 个域 × 7 类，共 9,991 张 227x227 RGB。

    返回 domain(str array, 4 种取值) / label(int array 0-6)。
    域即风格，可直接当"未见域"做 leave-one-domain-out。

    注意它只有一个 parquet（原始 train+val+test 已合并），
    没有官方 split —— 域泛化靠按 domain 留一，而不是靠 split 列。
    """
    out = {"domain": [], "label": []}
    for f in _files("pacs"):
        t = pq.read_table(f, columns=["domain", "label"])
        out["domain"].append(np.asarray(t["domain"].to_pylist(), dtype=object))
        out["label"].append(np.asarray(t["label"].to_numpy()))
    return {k: np.concatenate(v) for k, v in out.items()}


def make_domains(factor: np.ndarray, n_bins: int) -> np.ndarray:
    """把连续/多档因子切成 n_bins 个域（等频切，保证每域样本数接近）。"""
    qs = np.quantile(factor, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.digitize(factor, qs)


if __name__ == "__main__":
    print("== shapes3d 因子表 ==")
    tab = shapes3d_factor_table()
    for k, v in tab.items():
        print(f"  {k:12s} n={len(v)} unique={len(np.unique(v))} range=[{v.min()},{v.max()}]")

    print("== shapes3d 按 orientation 切 3 个域 ==")
    dom = make_domains(tab["orientation"], 3)
    print("  每域样本数:", np.bincount(dom).tolist())

    print("== shapes3d 抽样读图 ==")
    for imgs, meta in iter_images(_files("shapes3d")[:1], batch_size=8):
        print("  batch:", imgs.shape, imgs.dtype, "| shape 标签:", meta["label_shape"])
        break

    print("== waterbirds ==")
    for sp in ("train", "validation", "test"):
        t = waterbirds_table(sp)
        print(f"  {sp:11s} n={len(t['label'])} 组分布={np.bincount(t['group'], minlength=4).tolist()}")

    print("== celeba ==")
    names, attrs = celeba_attribute_table()
    print(f"  属性数={len(names)} 样本数={len(attrs[names[0]])}")
    print("  前 5 个:", names[:5])

    print("== pacs ==")
    p = pacs_table()
    doms, cnts = np.unique(p["domain"], return_counts=True)
    print("  域分布:", dict(zip(doms.tolist(), cnts.tolist())))
    print("  类别数:", len(np.unique(p["label"])))
