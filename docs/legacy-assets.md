# 历史资产（不属于当前小论文）

下列副本来自更早的 Shapes3D calibration、Waterbirds feature-editing 和 D/I 诊断方向。它们仍保存在本机 `data/`（被 `.gitignore` 排除），用于追溯旧准备工作和可能的后续实验；**当前第一篇小论文不以它们为数据**。

| 本地路径 | 内容 | 来源 / 读取说明 |
| --- | --- | --- |
| `data/shapes3d/` | 原始 HDF5 与 `data/` 下四个 Parquet 分片 | `eurecom-ds/shapes3d`；旧校验器与因子读取代码使用 Parquet 分片 |
| `data/waterbirds/data/` | train / validation / test Parquet | `grodino/waterbirds`；保留原划分，坐标标签与背景元数据不能混用 |
| `data/celeba/original/` | 对齐图像 ZIP、属性、官方划分与身份文件 | 来自 CelebA 原归档及旧的核验清单；旧 `data_loader.py` 期待的是另一种 Parquet 布局，不能直接套用 |
| `data/fmow/`（若存在） | 旧下载脚本的本地副本 | `scripts/download_fmow.py` 属历史工具，不在当前数据清单内 |

旧校验脚本仍可通过以下命令检查已存在副本（仅针对旧数据）：

```powershell
python scripts/validate_data.py --dataset shapes3d
python scripts/validate_data.py --dataset waterbirds
python scripts/validate_data.py --dataset celeba
```

保留的旧脚本：`scripts/download_celeba.py`、`scripts/download_fmow.py`、`scripts/validate_data.py`、`tools/hf_download.py`；旧顶层 `data_loader.py` 文件头仍有 `representation-diagnostics` 旧仓库名，属于 legacy 格式助手，不要把它当作新数据管线入口。旧的 Shape3D 专用说明与旧的 DINOv2 shapes3d 分辨率建议不再作为当前研究方案。

旧资产的原始来源、归属和许可仍以各数据发布页面为准。复用前应重新确认条款，并把“旧副本存在”与“新实验划分已冻结”分开记录。
