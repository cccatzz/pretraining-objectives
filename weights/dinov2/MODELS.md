# DINOv2 权重与预处理约定（第一篇小论文）

本目录服务当前 DINOv2 自蒸馏路线。**模型文件本身不入 Git**（`.gitignore` 排除大权重），入 Git 的是配置、小清单、下载与校验脚本。2026-12-26 经 `tools/validate_assets.py --weights` 用真实 GPU 前向复核了三档。

## 当前本地权重

| 本地目录（相对仓库根） | Hugging Face repo | 固定 commit | 主要文件 | 文件字节数 | 测得参数量（含位置嵌入缓冲等全部 `nn.Parameter`） | 本机 224×224 前向 |
| --- | --- | --- | --- | ---: | ---: | --- |
| `weights/dinov2/small/` | `facebook/dinov2-small` | `ed25f3a31f01632728cabb09d1542f84ab7b0056` | `model.safetensors` | 88,249,960 | 22,056,576 | 通过：`(1, 257, 384)` |
| `weights/dinov2/base/` | `facebook/dinov2-base` | `f9e44c814b77203eaa57a6bdbbd535f21ede1415` | `model.safetensors` | 346,345,912 | 86,580,480 | 通过：`(1, 257, 768)` |
| `weights/dinov2/large/` | `facebook/dinov2-large` | `47b73eefe95e8d44ec3623f8890bd894b6ea2d6c` | `model.safetensors` | 1,217,522,888 | 304,368,640 | 通过：`(1, 257, 1024)` |

- 三档都是 **ViT、`patch_size=14`、hidden 维度分别为 384 / 768 / 1024**。`config.json` 的 `image_size=518` 是预训练图像尺寸配置；`preprocessor_config.json` 给的是评估时 `shortest_edge=256 → center crop 224`，两者不矛盾。
- 表中前向是 `model(pixel_values=torch.zeros(1,3,224,224, device="cuda")).last_hidden_state.shape` 的实测。输入除 CLS 外有 16×16=256 个 patch token，所以输出序列长 1+256=257。
- 这三档由 `tools/fetch_weights.py` 经 `hf-mirror.com` 按 pinned revision 取得；主文件下载时核对源 API 的大小与 LFS SHA-256。写入或更新权重后，用根目录的 `python tools/validate_assets.py --weights` 复核所有已选模型。
- `giant`、`with-registers-*` 等变体没有加入本轮下载，不应当作已经具备的对照。

## 为什么用三档、又如何解读

S 先用于低成本调试代码；B 和 L 是主比较规模。把同一目标家族的多个规模放在同一条学习曲线上，可以检查结论是否只在某个宽度下碰巧出现，但**模型规模本身不是论文的受控自变量**。DINOv2 与 CLIP/MAE/I-JEPA 的预训练数据、分辨率、宽度/patch 甚至老师网络都不同（例如 CLIP 是图文监督，I-JEPA 目前只备 H/14）。因此本项目的公开 checkpoint 结果应写成“目标相关的模型/配方差异”，不能直接写成“自蒸馏必然更好”；真正的因果归因需要同骨干、同数据和同预算的受控预训练，详见 [模型与权重清单](../../docs/models.md)。

## 官方 eval 预处理（来自各目录的 `preprocessor_config.json`）

本机三档使用同一份配置（以实际文件为准）：

1. 转 RGB；将**短边**缩到 256，保持长宽比，插值 `resample=3` 即 BICUBIC。
2. 中心裁剪 224×224（不是直接压成 224×224）。
3. 转 tensor、除以 255；按 ImageNet 统计量归一化：均值 `[0.485, 0.456, 0.406]`、标准差 `[0.229, 0.224, 0.225]`。

因此 DINOv2 的 224×224 输入来自上述 `AutoImageProcessor`，不要自己写直接 resize。其他路线有自己的配置，不能全部默认为同一套 ImageNet 均值或同一裁剪。Shapes3D 旧的 64×64→放大建议属于 [历史资产](../../docs/legacy-assets.md)，不用于本轮 CUB/Office-Home。

## 加载示例（本机环境已实测）

2026-12-26 实测环境：Python 3.12、PyTorch `2.13.0+cu126`、Transformers `5.27.1`、NumPy `2.2.6`、SciPy `1.18.1`，GPU 为 RTX 4060 Laptop（8GB 显存）。**依赖兼容性注意**：此前残留的 SciPy `1.13.1` 是用 NumPy 1.x 编译的，NumPy 2.2.6 下导入 Transformers 会报 `numpy.core.multiarray failed to import`；本轮升级 SciPy 后模型类导入与前向通过。若以后重建环境，固定兼容的 NumPy/SciPy 对，并在换 Transformers 版本后重跑验证。仓库级完整版本见根 [README](../../README.md)。

```python
from pathlib import Path
from PIL import Image
from transformers import AutoImageProcessor, Dinov2Model
import torch

root = Path(r"D:\研究生\论文阅读\pretraining-objectives")
folder = root / "weights" / "dinov2" / "base"   # small/base/large 改这里
processor = AutoImageProcessor.from_pretrained(folder, local_files_only=True)
model = Dinov2Model.from_pretrained(folder, local_files_only=True).eval().to("cuda")
image = Image.open(some_jpeg_path).convert("RGB")
batch = processor(images=[image], return_tensors="pt").to("cuda")
with torch.inference_mode():
    outputs = model(pixel_values=batch["pixel_values"])
cls = outputs.last_hidden_state[:, 0]       # (B, hidden) 全局 [CLS] 表征
patches = outputs.last_hidden_state[:, 1:]  # (B, N, hidden) 局部 patch token
```

- `local_files_only=True` 确保离线可复现；换用 `AutoModel` 也会按配置得到 DINOv2 模型，但这里写明确类便于阅读。
- `eval()` 与 `inference_mode()`/`no_grad()` 应显式保留。DINOv2 没有 BatchNorm 的批次统计问题，但这不替代关闭 dropout/避免建图。
- 本机 `Transformers 5.27.1` 的 `Dinov2Model.forward` **没有名为 `interpolate_pos_encoding` 的显式参数**；上面的 224 输入直接用默认位置插值并通过。版本间的位置编码插值 API 曾变化，若改用其他分辨率（如 112/518）或在别的环境运行，先 `inspect.signature` 并做一次形状检查，不要照抄旧版博客里的参数。
- 权重是 Hugging Face Transformers 格式，不是 timm 权重命名；timm 用户需要另下 timm 对应 checkpoint，不能把这里的 key 硬塞给 timm。

## 特征接口边界

三档 CLS 维度分别为 384 / 768 / 1024；拼接/池化前的 patch token 序列长为 256（224 输入时）。这些小论文下游的**具体探针输入口径尚未最终冻结**；一旦写实验代码，需要把“取 CLS 还是池化、是否标准化、哪一层”写进共享配置并让所有模型一致记录。不要为了统一维度先做 PCA 再比较“可解码性”，因为降维本身就改变了信息量。详见 [模型清单](../../docs/models.md) 与 [数据准备](../../docs/data-preparation.md)。
