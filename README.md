# autosem

用于扫描电子显微图像的颗粒实例分割与测量工作台。工作台使用 SEM 微调的 cyto3 v2（epoch 100）分割颗粒。可在浏览器中识别标尺、手动标定、复核轮廓，并导出 CSV、JSON、叠加图和原始坐标下的 uint32 实例掩膜。

## 安装与启动

安装后可用 `import autosem` 导入 Python 包，也可通过 `autosem-train`、`autosem-evaluate` 和 `autosem-sample` 运行训练、评估和单图推理。

从仓库根目录执行，使用 Linux 和 Python 3.10 或 3.11。本机的部署权重是 `weights/cyto3-sem-26000-decoder-epoch100-6471c52a9e51`。新克隆的仓库需先将同名文件复制到 `weights/`。安装脚本读取 `weights/manifest.json` 并校验 SHA-256。Cellpose 3.1.1.3 的源码和 BSD 许可随仓库提供。

```bash
bash scripts/setup.sh
source .venv/bin/activate
SEM_DEVICE=auto python scripts/serve.py --port 8787
```

安装脚本默认使用 CPU Torch，并安装适用于无图形界面服务器的 OpenCV。需要 CUDA 时，可设置 `SEM_TORCH_INDEX_URL` 选择与驱动兼容的 PyTorch 2.5.1 wheel 源。已有适配环境时可直接运行 `python -m pip install -e .`。

在服务器上可用 `python scripts/service.py start --device cuda:0` 后台启动，用 `python scripts/service.py status` 查询状态。通过 SSH 访问时先运行 `ssh -N -L 8787:127.0.0.1:8787 YOUR_SSH_ALIAS`，再打开[本地工作台](http://127.0.0.1:8787/)。运行 `python scripts/build_html.py` 可将独立 HTML 客户端导出到 `exports/`。

## 模型、源码与目录

cyto3 使用残差卷积编码器和带风格向量的解码器，共 6,600,845 个参数。灰度图归一化为双通道输入。网络输出每个像素的纵向流、横向流与前景 logit；Cellpose 动力学将流场还原为带独立 ID 的实例。网页和单图 CLI 共用裁剪、缩放、原坐标恢复与仪器标记剔除逻辑。物理单位来自用户确认的 nm/px，报告的是二维投影面积及等效圆直径。

| 路径 | 内容 |
| --- | --- |
| `weights/` | 当前部署权重及其 SHA-256 清单 |
| `configs/model/cyto3.yaml` | 原始 CPnet 通道数、输出数与卷积核参数 |
| `configs/data/dataset.yaml`、`configs/train.yaml` | 严格数据导出目录、裁剪与批大小、优化器、调度、精度、保存间隔 |
| `src/autosem/models/cellpose/` | 复制的完整上游源码、GUI 资源与许可。包内使用相对导入，版本固定为 3.1.1.3 |
| `src/autosem/models/`、`losses/` | 包内的 CPnet 构造、原始网络层及流场 MSE/2 + 前景 BCE 损失 |
| `src/autosem/data/`、`engine/`、`utils/` | 数据集与增强、训练和推理、标尺与测量、配置及 checkpoint 校验 |
| `src/autosem/web/` | FastAPI 接口、原始前端与静态资源 |
| `scripts/`、`scripts/data/` | 训练、评估、推理、服务、GPU benchmark 和合成数据生成入口 |
| `data/raw/`、`data/processed/`、`data/fixtures/tiny/` | 原始数据、训练导出、四幅 64 × 64 像素的合成测试样本 |
| `notebooks/`、`tests/` | 样本可视化与回归测试 |

网络、增强、损失和动力学沿用 Cellpose 上游实现。Git 跟踪部署清单，忽略权重本体、训练数据、环境和运行结果。分发时请同时提供权重文件和清单。

## 单图推理

```bash
python scripts/sample.py data/fixtures/tiny/test/test_00_img.png \
  --device cpu --output outputs/example.npy
```

输出与原图同高、同宽，背景 ID 为 0，检测到的独立标尺和字符默认剔除。可指定 `--content-height` 裁去底栏、`--diameter` 设置原图像素直径、`--max-side 0` 使用原始分辨率。计数和权重 SHA-256 输出到终端。需导出标定尺寸或修改剔除记录时使用网页。

## 数据与训练

训练读取严格的 cyto3 导出，包含 `dataset.json`、`summary.json`、`train.jsonl`、`val.jsonl`、`test.jsonl` 以及对应的灰度图、整数实例掩膜和每图校验记录。划分沿用清单。正式训练默认读取 `data/processed/cyto3/`；本机交付目录通过 Git 忽略的本地链接指向既有的 20,530 对样本。也可用 `--dataset /path/to/export` 指定数据。

下面的命令用随仓库提供的小样本跑通训练、评估和恢复。每次新实验使用新的输出目录。

```bash
python scripts/train.py --dataset data/fixtures/tiny --device cpu \
  --epochs 1 --crop 64 --batch-size 2 --workers 0 --output runtime/tiny
python scripts/evaluate.py --dataset data/fixtures/tiny --device cpu \
  --checkpoint runtime/tiny/sem_cyto3_best --output runtime/tiny/test.json
```

默认从部署的 epoch 100 权重开始新一轮 decoder 微调。冻结编码器参数和 BatchNorm 统计量，训练解码器及输出头；使用 FP32、AdamW、5 轮预热与余弦衰减、224 像素裁剪、每 GPU 批大小 8。可显式选择 `--train-scope full` 或 `--precision bf16`。CLI 参数覆盖 YAML；自定义 `--config` 中 `model_config`、`data_config` 相对该 YAML 定位，数据与输出默认相对项目根目录。普通 wheel 安装可用 `SEM_PROJECT_DIR` 指定本地工作目录。

```bash
python scripts/train.py --check-only
python -m torch.distributed.run --standalone --nproc-per-node=4 scripts/train.py --config configs/train.yaml
# 同一实验中断后，在相同命令末尾加 --resume
```

按训练配置保存 `last.pt`（含优化器）及 `sem_cyto3_best` 和其 JSON 清单，完成时另存 `sem_cyto3_last`。模型选择依据合成验证集损失，初始权重也参与选择。断点恢复校验源码、数据指纹和训练设置；旧版运行的完整断点需用对应旧版源码恢复。旧版导出的推理权重及其清单可直接用于新 repo 的推理和微调。全图评估报告逐图 AP50、AP75、前景 IoU、计数 MAE/RMSE 和偏差。AP 为指定 IoU 阈值下的 TP/(TP+FP+FN)。合成测试样本用于检查流程，材料测量精度需独立真实标注评估。

自行生成并导出一批配对训练数据：

```bash
python scripts/data/generate_reference_dataset.py --num-images 10 --workers 2 \
  --output data/raw/example --export-cyto3
python scripts/train.py --dataset data/raw/example/cyto3 --check-only --device cpu
```

短杆、混合颗粒和堆叠短杆的配置与生成器也在 `scripts/data/` 中。旧版四面体渲染入口需要 `pip install -e '.[generator]'`。已有严格导出可用 `scripts/merge_cyto3_datasets.py` 合并，保留实例与划分并校验文件哈希。

## 测试

```bash
python -m pip install -e '.[dev]'
ruff check .
python -m pytest -q
SCALEBAR_REAL_OCR=1 python -m pytest -q
python scripts/benchmark_gpu.py
```

测试覆盖张量形状与有限值、单批过拟合与编码器冻结、权重校验、网页接口、标尺及导出。在有 CUDA 的机器上运行 GPU benchmark，可测量 CPnet 对 224 × 224 合成输入的批量前向延迟。

## 引用与许可

- Stringer, C., Wang, T., Michaelos, M. & Pachitariu, M. *Cellpose: a generalist algorithm for cellular segmentation*. Nature Methods 18, 100–106 (2021). [论文](https://doi.org/10.1038/s41592-020-01018-x)
- Stringer, C. & Pachitariu, M. *Cellpose3: one-click image restoration for improved segmentation*. Nature Methods (2025). [论文](https://doi.org/10.1038/s41592-025-02595-5)

Cellpose 的 BSD-3-Clause 许可保存在源码目录。第三方来源及工作台代码的授权范围见 [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) 和 [Cellpose 许可证](src/autosem/models/cellpose/LICENSE)。
