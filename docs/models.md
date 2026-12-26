# 模型与权重清单（第一篇小论文）

本页回答：**为什么选这些模型、每个目录里放什么、哪些差异使其只能作为线索而不能直接作因果结论。** 实际本地文件由 `tools/validate_assets.py --weights` 检查；模型大文件不进 Git，`config.json` 等小文件与清单入库。

## 四条路线与可用的公开规模

| 预训练目标（训练时要预测/对齐什么） | 型号 | 本地目录 | checkpoint | 选择理由与限制 |
| --- | --- | --- | --- | --- |
| **DINOv2**：学生网络匹配教师的整图/局部预测（自蒸馏） | ViT-S/14 | `weights/dinov2/small/` | `model.safetensors` | S 是低成本诊断与实现 sanity check，不作为主要跨路线结论 |
| 同上 | ViT-B/14、ViT-L/14 | `weights/dinov2/base/`、`weights/dinov2/large/` | `model.safetensors` | B/L 用于主规模对照；与 CLIP/MAE 的 patch 大小不同，不能把差异全归因于目标 |
| **CLIP**：图像与该图的文本描述在候选中配对（图文对比对齐） | ViT-B/16、ViT-L/14 | `weights/clip/base/`、`weights/clip/large/` | 前者仅 `.bin`，后者 `.safetensors` | 下游只用图像塔；保留完整 checkpoint 便于核验。B/L 的 patch 分别 16/14 |
| **MAE**：遮盖图块后，用可见图块重建被遮像素（预训练带解码器） | ViT-B/16、ViT-L/16 | `weights/mae/base/`、`weights/mae/large/` | 前者 `.safetensors`，后者仅 `.bin` | 下游读取编码器表征；重建外观细节是否有利于细粒度识别正是要检验的问题之一 |
| **I-JEPA**：根据可见上下文预测被遮目标区域的潜表征（不是像素） | ViT-H/14（IN-1k） | `weights/ijepa/h14-1k/` | `model.safetensors` | 官方未发布 ViT-B；只有这一档，规模/预训练数据与别的路线不完全匹配，因此是探索性对照而非等规模五组比较 |

CLIP 的完整 checkpoint 同时包含文本塔与图像塔；小论文的公开数据任务只使用图像塔，但这不等于丢弃文本塔或声称使用了文本监督做下游适配。若以后要用文本塔，必须另立研究问题。

**解读边界。** 公开 checkpoint 的比较同时受到预训练目标、预训练数据、骨干宽度/深度、patch 大小、输入分辨率等影响。即使冻结特征的学习曲线出现稳定差异，它也是“模型/配方差异”的证据；只有控制骨干、数据、增强、可见区域、预测位置和训练预算的受控预训练，才可能进一步支持目标本身的因果解释。I-JEPA 的 H/14 与 DINOv2 的 B/L、MAE 的 B/L 尤其不能直接排成同一规模梯度。

## 固定 revision 与文件

下载日期：2026-12-26（DINOv2 small/base 原已有，本轮复验；其余为本轮补齐）。**截至当日，清单内 8 个快照均已在本机就绪，`tools/validate_assets.py --weights` 的实际 GPU 前向 8/8 通过。** 来源与身份以 Hugging Face 官方仓库的固定 commit 为准，经 `hf-mirror.com` 访问元数据、小文件或回退传输。后来发现 `hf-mirror.com` 的跨境大文件吞吐较慢，因此 `tools/fetch_weights.py` 对 CLIP-base、CLIP-large、MAE-base、MAE-large、I-JEPA 还配置了 ModelScope 镜像加速；对应仓库清单见脚本 `MODELSCOPE`。**验收不看镜像自述，而看 pinned HF revision 报告的大小与 LFS SHA-256**；2026-12-26 已逐项核对这五个快照在两个镜像上的大文件大小与 SHA-256 相同。ModelScope 失败或内容变化时脚本回退 `hf-mirror.com` 的 pinned URL；它的小文件 Range 请求可能返回 HTTP 200（而不是 206）但正文和 Content-Range 仍是所请求的一段，共享下载器已按这一行为处理。若上游不可达或文件大小/哈希不符，不把该文件标为可用。

| 本地 key | HF repo | pinned revision | 主要权重文件 |
| --- | --- | --- | --- |
| `dinov2_small` | `facebook/dinov2-small` | `ed25f3a31f01632728cabb09d1542f84ab7b0056` | `model.safetensors`（88,249,960 B） |
| `dinov2_base` | `facebook/dinov2-base` | `f9e44c814b77203eaa57a6bdbbd535f21ede1415` | `model.safetensors`（346,345,912 B） |
| `dinov2_large` | `facebook/dinov2-large` | `47b73eefe95e8d44ec3623f8890bd894b6ea2d6c` | `model.safetensors`（1,217,522,888 B） |
| `clip_base` | `openai/clip-vit-base-patch16` | `57c216476eefef5ab752ec549e440a49ae4ae5f3` | `pytorch_model.bin`（598,641,023 B） |
| `clip_large` | `openai/clip-vit-large-patch14` | `32bd64288804d66eefd0ccbe215aa642df71cc41` | `model.safetensors`（1,710,540,580 B） |
| `mae_base` | `facebook/vit-mae-base` | `25b184bea5538bf5c4c852c79d221195fdd2778d` | `model.safetensors`（447,670,680 B） |
| `mae_large` | `facebook/vit-mae-large` | `142cb8c25e1b1bc1769997a919aa1b5a2345a6b8` | `pytorch_model.bin`（1,318,371,301 B） |
| `ijepa_h14_1k` | `facebook/ijepa_vith14_1k` | `f157467ea509bc356ff9f61fd3c0d840eec5e04e` | `model.safetensors`（2,523,108,984 B） |

每个目录只取权重、`*.json` 配置（含预处理器/分词器配置）、README 与 tokenizer 所需小文件；不取同一仓库里的重复权重格式（例如 DINOv2 的 `.bin` 或 CLIP large 的 TensorFlow/Flax 副本）。主要权重之外的 `config.json`、`preprocessor_config.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt` 等小文件由脚本一并保留，方便离线加载与固定预处理。

## 下载、校验与不进入 Git 的大文件

```powershell
# 根目录运行；默认全部快照，可用 --only dinov2_large clip_base 指定
python tools/fetch_weights.py --workers 10
python tools/validate_assets.py --weights
```

本机直连 `huggingface.co` 的握手/长传输不稳定，`huggingface_hub` 的 Xet 传输也会卡住。`tools/fetch_weights.py` 因此不依赖 Hub 下载器：选择 ModelScope（适用时）或 `hf-mirror.com` 的 `/resolve/` 路径发 4 MiB Range 请求、逐块落盘、失败续传，最后核对 pinned HF API 给出的总大小与 LFS SHA-256；成功后原子替换目标文件。`tools/chunked_download.py` 是共享实现，CUB 和 Office-Home 也使用它；它按 worker 线程复用 HTTP session，连接异常后丢弃 session 再重试。断点续跑时已完成的块和已经通过校验的最终文件会跳过，所以从一条镜像切到另一条仍可复用此前完成的字节块，并最终整体重算哈希。

大文件由 `.gitignore` 排除（`weights/**/*.safetensors`、`*.bin`、`*.pt`、`*.pth` 与下载缓存）；配置、tokenizer 小文件、本清单与下载脚本入库。不要用 `git add -f` 把权重加入仓库；推送前用 `git status --short` 与 `git check-ignore -v weights/.../model.safetensors` 确认。

## 预处理、加载与特征接口

- 每个 checkpoint 的 `preprocessor_config.json`（CLIP 还包括 `preprocessor_config.json` / tokenizer 配置）是当前版本的预处理依据。DINOv2 的细节与实测加载示例见 [DINOv2 权重与预处理约定](../weights/dinov2/MODELS.md)；其他模型也必须在实验代码中记录 resize/crop、插值、均值和方差，不能默认“都是 ImageNet 224”。
- 使用 `AutoModel.from_pretrained(local_dir, local_files_only=True)` / `AutoImageProcessor.from_pretrained(...)`（CLIP 用 `CLIPModel` 或等价的图文模型类，再取图像塔）离线加载。加载后 `.eval()`，特征提取放在 `torch.inference_mode()` / `torch.no_grad()` 下，避免 dropout/BN 或梯度状态改变结果。也要记录 `transformers`、`torch` 版本；位置编码插值参数曾随 Transformers 版本改变，升级后要重新验证输出形状。
- 下游特征究竟取 CLS、池化/投影向量还是 patch token 聚合，**尚未在实验协议中最终冻结**。在写分类器代码时先做一次只读的接口确认，把每个模型的维度与选择写入实验配置；不要为了“对齐维度”而擅自做会改变信息量的 PCA，更不要在一个模型上用一个特征、另一个模型上用另一种而未记录。
- `tools/validate_assets.py --weights` 只做一次输入 `(1,3,224,224)` 的全零张量真实前向，报告参数量/输出形状并按 GPU 显存顺序释放模型。前向通过只说明本地 checkpoint 可以加载和运行，不代表任何数据集上的性能，也不构成目标因果证据。若某个模型的前向接口与当前 Transformers 版本不兼容，应记录为待修项而不是跳过不提。

### 本轮实测的接口形状（不是最终实验协议）

2026-12-26 用本机 RTX 4060 Laptop 8GB、PyTorch 2.13.0+cu126、Transformers 5.27.1 执行 `python tools/validate_assets.py --weights`，结果为 `[weights] ALL 8 CHECKPOINTS OK`。下表是**该验证脚本**在一条全零输入上的输出，便于确认 checkpoint 能运行；不指定以后实验只用哪一种池化/token 特征。

| key | 参数量 | 本脚本报告的字段 | 形状 `[batch, tokens, dim]` 或 `[batch, dim]` |
| --- | ---: | --- | --- |
| `dinov2_small` | 22,056,576 | `last_hidden_state`（CLS + patch tokens） | `[1,257,384]` |
| `dinov2_base` | 86,580,480 | `last_hidden_state` | `[1,257,768]` |
| `dinov2_large` | 304,368,640 | `last_hidden_state` | `[1,257,1024]` |
| `clip_base` | 149,620,737 | `image_embeds`（视觉池化后经投影） | `[1,512]` |
| `clip_large` | 427,616,513 | `image_embeds` | `[1,768]` |
| `mae_base` | 85,798,656 | `last_hidden_state`（CLS + 196 patches，全可见） | `[1,197,768]` |
| `mae_large` | 303,301,632 | `last_hidden_state`（全可见） | `[1,197,1024]` |
| `ijepa_h14_1k` | 630,762,240 | `last_hidden_state`（256 patches） | `[1,256,1280]` |

读表时注意三点。第一，CLIP 的参数量是 `CLIPModel` 载入的**完整图文模型**，但本脚本取的是 `get_image_features(pixel_values=...)` 的图像投影输出；在 Transformers 5.27 该返回对象的 `pooler_output` 就是投影后的 `image_embeds`（`last_hidden_state` 则是未投影的视觉 token）。第二，`ViTMAEModel` 只载入编码器，所以参数量不含预训练解码器；并且该版本默认随机遮挡 75% patch、只返回可见 token（实测为 50 个），不能直接把这条默认输出当作全图特征。验证脚本对 MAE 将 `config.mask_ratio` 设为 `0.0` 并传入递增的 `noise` 顺序，才得到上表全部 197 个 token；实际写特征提取/适配代码时要显式固定这一行为。第三，I-JEPA 这条输出是 256 个 patch token，没有 CLS；不同模型的 token 数/维度不同是设计事实，不能直接把原始维度拼接成同一分类器输入而不记录对齐方式。

## 历史说明

`weights/dinov2/MODELS.md` 原先只覆盖 small/base，并带有 Shapes3D 64×64 放大的旧实验建议；本轮已更新为当前三档 DINOv2 的预处理/加载笔记，旧建议见 [历史资产](legacy-assets.md) 的说明。其他旧模型笔记若存在，仅作查阅，不代替本页清单。
