# 数据准备与本地目录

本页只记录**第一篇小论文（学位论文第一部分）**当前使用的数据。旧版 Shapes3D / Waterbirds / CelebA 资产仍留在磁盘上，见 [历史资产](legacy-assets.md)；它们不是当前实验数据。

## 数据选择

| 数据集 | 本地位置 | 计数与标签 | 在本论文中的用途 |
| --- | --- | --- | --- |
| **CUB-200-2011** | `data/cub200/CUB_200_2011/` | 200 类鸟类、11,788 张 JPG；官方划分 train 5,994 / test 5,794；另有类别、边界框、部位与属性文件 | 细粒度主数据：学习曲线、易混种混淆；视点/部位标注与构造对照可用时再开展机制检验 |
| **Office-Home** | `data/office_home/` | 65 类、15,588 张；域计数 Art 2,427、Clipart 4,365、Product 4,439、Real World 4,357 | 同域/跨域学习曲线与目标环境少量标注；类别不变、环境风格变化 |

### 评价协议尚未冻结的部分

当前已准备的是**图像与原始标签**，不是最终实验 split。小论文的公开数据实验拟优先采用五分类回合，支持集每类标注数 1、2、5、10、20 张，所有模型共享同一个支持集和独立的查询集。具体生成规则、随机种子与固定文件尚未创建；不能把下面的官方划分或镜像仓库存成“小论文的 few-shot 划分”。

- CUB 的 `train_test_split.txt` 是原数据集的官方划分，只作为来源信息保留。若采用五分类回合，必须另行从允许的类别池中抽取类别并固定样本，不能把官方 test 中的剩余图像当作与类别选择无关的查询集。
- Office-Home 没有官方 few-shot 划分。Voxel51/Office-Home 镜像提供图像、域标签和 65 类标签，不提供小论文所需 episode。每次支持集采样只能看支持集；查询集和调参过程要隔离记录。

## CUB-200-2011

- **来源**：Caltech Data 记录 <https://data.caltech.edu/records/65de6-vp158>，官方归档 URL 为 `https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1`。引用原数据集：Wah et al., *The Caltech-UCSD Birds-200-2011 Dataset*, 2011。使用时遵守原页面条款并保留出处。
- **下载与完整性（2026-12-26 已核验）**：`tools/fetch_cub200.py` 将归档保存为 `data/cub200/CUB_200_2011.tgz`，核对大小 `1,150,585,339` 字节与官方 MD5 `97eceeb196236b17998738112f37df78` 后解压到 `data/cub200/CUB_200_2011/`。归档、11,788 个图像文件、标签与两份划分的完整性已实测通过；下载缓存已清理。
- **目录**：`data/cub200/CUB_200_2011/images.txt` 给出 `image_id` 到相对图像路径的映射；`classes.txt`、`image_class_labels.txt`、`train_test_split.txt` 分别给出类别名、类别标签与官方划分；`bounding_boxes.txt`、`parts/`、`attributes/` 等为原归档的附加标注。图像路径相对 `images/`，例如 `001.Black_footed_Albatross/...jpg`。
- **方便读取的索引（已生成）**：`tools/validate_assets.py --data` 实读 `images.txt` 等表并逐张用 Pillow 解码全部 11,788 张 JPEG，0 失败；200 类、官方 train 5,994 / test 5,794，全部一致。图像短/长边范围 120–500 px。脚本写出 `data/cub200/index.csv`，列为 `relative_path,class_id,class_name,official_split`；路径相对 `CUB_200_2011/images/`。这只整理官方标注，不构造小论文 split。
- **本机网络坑**：直接长连接约 10–15 MB 后断开；脚本改用 4 MiB Range 分块与并发、逐块续传，并在拼装时再次核对总 MD5。归档解压得到 11,788 张图，不能仅凭目录存在就宣称齐全，必须运行验证。

## Office-Home

- **数据集原页**：<https://www.hemanthdv.org/officeHomeDataset.html>。引用：Venkateswara et al., *Deep Hashing Network for Unsupervised Domain Adaptation*, CVPR 2017。原页面条款适用；HF 镜像卡标注的 license 为 `other`，不能据此推定可无条件再分发。
- **本工作区采用的快照**：Hugging Face 数据集 [`Voxel51/Office-Home`](https://huggingface.co/datasets/Voxel51/Office-Home)，commit `abe52f3c0a0bb57bbc6b4965d16a1c422b6dfedc`。`tools/fetch_office_home.py` 从这个不可变 revision 经 `hf-mirror.com` 取图。选择镜像是因为本机到原 Google Drive 的直连未验证稳定；下载后用 HF API 报告的逐文件大小和 LFS SHA-256 核对。
- **本地目录**：`data/office_home/samples.json` 保存原始样本清单；每个样本的 `filepath` 是相对数据集根目录的路径（形如 `data/data_12/00057-30.jpg`），`domain.label` 是四个域之一，`object.label` 是 65 个类名之一。`data/office_home/data/data_*/` 是按原路径保存的 JPG。
- **整理后的索引（已生成）**：`data/office_home/index.csv` 列 `relative_path,domain,class`（相对 `data/office_home/`），由 `tools/validate_assets.py --data` 在核对 15,588 张图与 65 类后生成；`data/office_home/prepared.json` 记录来源 revision 与域计数。索引不是训练/测试划分。
- **与论文数字的差别**：论文常说约 15,500 张；本快照有 15,588 个文件与 15,588 条样本记录，实际采用时应报告快照和精确计数。这里不把不同镜像或原始发布版本混用。

### Office-Home 实测结果（2026-12-26 已核验）

- 下载器从 pinned revision 逐文件取完 15,588 张图；该轮最终日志为 `[progress] 15588/15588 checked, 0 failed`，随后 `build_index()` 成功。最终磁盘计数、`samples.json` 与索引一致，无残留下载缓存。
- `tools/validate_assets.py --data` 实际校验：15,588 张 JPEG 逐张完整解码，0 失败；65 个类、四个域的计数分别为 Art 2,427、Clipart 4,365、Product 4,439、Real World 4,357，每个域均覆盖 65 类。磁盘文件集合与 `samples.json` 的 `data/...` 相对路径完全一致（15,588 个，无缺失、无多余）。
- **预处理不能忽略图像尺度差异**：该快照实测“最短边的最小值=4 px、最长边的最大值=6,500 px”，即同时存在极小与很大的图像。训练/推理代码必须使用并记录各 backbone 的官方 resize/crop 与插值配置；仅凭文件名或平均尺寸写“都是 224×224”不成立。

## 下载与校验命令

在仓库根目录执行（本机已安装 `requests`、`pillow`；Windows 路径以原始工作区为准）：

```powershell
python tools/fetch_cub200.py --workers 6
python tools/fetch_office_home.py --workers 24
python tools/validate_assets.py --data
```

`--data` 会检查每个数据集的图像文件计数、同类映射、可解码性（Pillow 全量打开验证）与预期标签，并生成上面的索引；任何缺失或坏图都会以非零状态报告。模型验证单独见 [模型与权重清单](models.md)。下载中断时重跑会从 `.chunks` 或已验证文件续传；`data/` 整体不进入 Git。

## 旧资产

`data/shapes3d/`、`data/waterbirds/`、`data/celeba/` 以及对应的旧下载器/校验器属于更早的 calibration、feature-editing 和 D/I 诊断方向，保留以便查旧结果但不参与当前小论文。详见 [历史资产](legacy-assets.md)。
