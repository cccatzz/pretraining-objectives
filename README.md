# pretraining-objectives

> 学位论文第一部分 · 第一篇小论文《预训练目标如何影响模型对新样例的需求？》的工作区。
> 仓库原名 `representation-diagnostics`，2026-12-26 更名为 `pretraining-objectives`。旧名只对应保留的实验资产，不再代表当前主线。

## 这篇小论文要回答什么

两种视觉表征在标注较多时可能表现相近，只给少量标注时却拉开差距。**学习曲线告诉我们差距有多大；“同样多给一张标注，补哪一种图最能缩小差距”用于追问差距从哪里来。** 当前先比较四条代表性预训练路线：DINOv2（自蒸馏）、CLIP（图文对齐）、MAE（掩码像素重建）和 I-JEPA（潜表征预测）。

- **先固定表征，再谈适配。** 公开数据实验从冻结特征开始，用最近类别原型和正则化线性分类器比较；之后才看小型残差适配能否改变结论。
- **目标是解释，而不是只排榜。** 学习曲线、易混类别混淆和“补充哪种样例更有效”的对照用于区分候选解释，例如视角覆盖与细粒度细节辨别。
- **解释有边界。** 公开检查点同时携带预训练目标、数据、骨干规模和分辨率的差异，因此它们支持的是 *模型/配方比较*，不能单独证明“某个预训练目标导致某种能力”。只有在同一小型骨干上控制其他因素后，才把解释推进到目标本身；阴性或不稳定的结果也要如实记录。

详细的研究逻辑见上级工作区的 `小论文研究主线.md` 与 `学位论文研究主线.md`；本仓库只放代码、资产清单与可复现说明。

## 数据与评价协议（数据已就绪，评价协议待冻结）

| 数据集 | 规模 | 在当前小论文中的用途 | 本地入口 |
| --- | --- | --- | --- |
| **CUB-200-2011** | 200 类鸟、11,788 张；官方划分 5,994 train / 5,794 test | 主要数据。细粒度学习曲线、易混类别，以及可核验时的视角/部位对照 | `data/cub200/CUB_200_2011/`；见 [数据准备](docs/data-preparation.md) |
| **Office-Home** | 65 类、15,588 张；Art 2,427 / Clipart 4,365 / Product 4,439 / Real World 4,357 | 主要数据。类别不变时的域内与跨域学习曲线、目标环境少量标注 | `data/office_home/`；见 [数据准备](docs/data-preparation.md) |

**协议边界。** 公开数据实验优先做五分类回合；每类支持集标注数按 1、2、5、10、20 张扫描，所有模型共享同一支持集与独立查询集。CUB 的官方 train/test 文件只作为保留下来的来源划分；Office-Home 没有官方 few-shot split，必须由小论文自己固定生成规则并记录随机种子。**数据已就绪，但目前还没有冻结小论文的少样本划分或运行分类实验**：本阶段只准备图像、标签和索引，不能把“数据就绪”写成“已经验证了某个预训练目标的因果作用”。

## 模型与预训练路线

| 预训练目标 | 公开模型（本工作区） | 本地目录 | 备注 |
| --- | --- | --- | --- |
| 自蒸馏 DINOv2 | ViT-S/14、ViT-B/14、ViT-L/14 | `weights/dinov2/{small,base,large}/` | 保留 S 作为低成本诊断；B/L 是主比较规模 |
| 图文对齐 CLIP | ViT-B/16、ViT-L/14 | `weights/clip/{base,large}/` | 只读取图像塔做下游比较；完整 checkpoint 保留 |
| 掩码像素重建 MAE | ViT-B/16、ViT-L/16 | `weights/mae/{base,large}/` | 下游用编码器特征；预训练解码器随公开 checkpoint 提供 |
| 潜表征预测 I-JEPA | ViT-H/14（IN-1k） | `weights/ijepa/h14-1k/` | 官方未发布 ViT-B 版本；仅此单档，注意规模/数据不可与别的路线一一对齐 |

这些目录保存的是 **Transformers 格式**权重。每个快照都固定到 Hugging Face commit（见 [模型与权重清单](docs/models.md)），并由 `tools/fetch_weights.py` 重新下载时核对。**2026-12-26：8 个快照已全部在本机就绪；`tools/validate_assets.py --weights` 在 RTX 4060 Laptop 8GB 上真实 GPU 前向 8/8 通过。** 不同路线的可用规模、patch 大小和预训练数据并不完全相同；CLIP 的 B/L patch 分别为 16/14，I-JEPA 只有 H/14。因此跨路线差异只能先作为线索，不能直接当作单一目标的效应。

## 当前本地资产

- **数据**：CUB-200-2011 与 Voxel51/Office-Home 的图像及标签准备脚本见 `tools/fetch_cub200.py`、`tools/fetch_office_home.py`。原始图像受 `.gitignore` 排除；`docs/data-preparation.md` 记录路径、来源、计数与核验方法。**两套数据均已通过全量解码核验并生成索引**：CUB 11,788 张、200 类、官方 train 5,994 / test 5,794；Office-Home 15,588 张、65 类、四域计数与镜像样本记录一致，0 张解码失败。
- **权重**：大文件不入库，配置、README 和清单入库。`tools/fetch_weights.py` 优先经 ModelScope（五项适用的公开 checkpoint）或 hf-mirror 用可续传的 4 MiB Range 请求下载，并校验 pinned HF 快照的大小及 LFS SHA-256；`docs/models.md` 给出 pinned revisions、规模限制、实测参数量/输出形状，以及 MAE/CLIP 在当前 Transformers 版本下的接口注意事项。
- **验证**：`tools/validate_assets.py --weights` 已实际加载 8 个本地 checkpoint 各做一次 GPU 前向；`--data` 检查图像可读性、标签与划分计数并构造索引。它们只证明资产可用，不产生模型性能结论。
- **旧资产**：`data/shapes3d/`、`data/waterbirds/`、`data/celeba/`、旧校验脚本和 `data_loader.py` 保留为历史数据准备资产，**不用于当前第一篇小论文**，也不应被当作已冻结的新实验设置。DINOv2 的旧笔记 `weights/dinov2/MODELS.md` 已更新；旧视角的 Shapes3D 实验说明不再作为当前方案。

## 环境与常用命令

本机环境：Windows、Python 3.12、PyTorch 2.13.0+cu126、Transformers 5.27.1、NumPy 2.2.6、SciPy 1.18.1，单卡 RTX 4060 Laptop 8GB。若重装环境，先装与本机 CUDA 匹配的 PyTorch，再装 `transformers`、`safetensors`、`requests`、`pillow` 与**与 NumPy 2 兼容的 SciPy**。本轮曾因 SciPy 1.13.1 还是 NumPy 1.x 编译版本而无法导入 Transformers，升级到 SciPy 1.18.1 后解决。`huggingface_hub` 是早期尝试留下的可选依赖；本仓库当前下载脚本不依赖它。当前机器直连 Hugging Face 不稳定：权重来源身份固定到 Hugging Face revision，适用的五个快照优先经 ModelScope 镜像传输，否则回退 `hf-mirror.com`；最后仍用 **Hugging Face 固定 revision 报告的大小与 LFS SHA-256** 验收。数据经其固定来源下载，Office-Home 使用 `hf-mirror.com`。所有大文件传输按 4 MiB 分块并可续传。

```powershell
# 在仓库根目录运行；可加 --only/--workers 指定子集与并发
python tools/fetch_weights.py
python tools/fetch_cub200.py
python tools/fetch_office_home.py
python tools/validate_assets.py --weights
python tools/validate_assets.py --data
```

`python tools/fetch_weights.py --only dinov2_large clip_base` 只补指定快照；中断后重跑会复用已完成的块与已校验文件。下载缓存、原始数据和模型大文件均不进 Git。

## 文档导航

- [数据准备与本地目录](docs/data-preparation.md)
- [模型选择、pinned revisions 与使用限制](docs/models.md)
- [DINOv2 权重与预处理约定](weights/dinov2/MODELS.md)
- [旧的本地资产说明](docs/legacy-assets.md)

**当前阶段结论**：研究问题、模型/数据选择、本地资产与验证工具已经对齐到第一篇小论文。8 个 checkpoint 已通过实际 GPU 前向；两套图像数据（CUB 11,788 张、Office-Home 15,588 张）均逐张完整解码通过并已生成索引，逐项记录见 [数据准备与本地目录](docs/data-preparation.md)。尚未冻结小论文的少样本划分、尚未运行分类实验，也没有可以写进论文的性能结果。
