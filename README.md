# autosem

An interactive particle instance segmentation and measurement workbench for scanning electron microscopy (SEM) images. Powered by an SEM-fine-tuned Cellpose `cyto3` v2 model, `autosem` detects scale bars and supports manual calibration and contour review in the browser.

![autosem Web Workbench](docs/workbench.jpg)

## Installation

Requires **Linux** and **Python 3.10 or 3.11**. Run from the repository root:

```bash
bash scripts/setup.sh
source .venv/bin/activate
```

Before running setup on a fresh clone, place the deployment checkpoint (`cyto3-sem-26000-decoder-epoch100-6471c52a9e51`) inside `weights/`; the setup script verifies it against `weights/manifest.json`.

- **CUDA support**: `setup.sh` installs CPU-only PyTorch (`2.5.1`) and headless OpenCV by default. Set `SEM_TORCH_INDEX_URL` to a CUDA-enabled PyTorch 2.5.1 wheel index if needed.
- **Existing environment**: Run `python -m pip install -e .` to install the package and CLI entry points (`autosem-train`, `autosem-evaluate`, `autosem-sample`).

## Quick Start

### Web Workbench

Start the local server and open `http://127.0.0.1:8787/` in your browser:

```bash
SEM_DEVICE=auto python scripts/serve.py --port 8787
```

For remote servers, run as a background service and forward the port over SSH:

```bash
python scripts/service.py start --device cuda:0
python scripts/service.py status
ssh -N -L 8787:127.0.0.1:8787 YOUR_SSH_ALIAS
```

To export a standalone HTML client to `exports/`:

```bash
python scripts/build_html.py
```

### Single-Image CLI Inference

```bash
python scripts/sample.py path/to/image.png --device cpu --output outputs/mask.npy
```

Outputs a `uint32` instance mask matching the input dimensions (`0` = background), with detected scale bars and text labels removed by default. Common options:

- `--content-height` — Crop out a bottom instrument info bar before inference
- `--diameter` — Expected particle diameter in original image pixels
- `--max-side 0` — Run at native resolution without resizing

Use the web workbench to export physically calibrated measurements (2D projected area and equivalent circular diameter in `nm`) or edit removed instrument marks.

## Training & Data

### Fine-Tuning

Default training starts from the deployed epoch 100 checkpoint, freezes the encoder, and fine-tunes the decoder and output head (`224 × 224` crops, FP32, AdamW, cosine schedule with 5-epoch warmup). It reads `data/processed/cyto3/` by default, or pass `--dataset /path/to/export`.

```bash
# Validate config and dataset before launching
python scripts/train.py --check-only

# Distributed training (4 GPUs)
python -m torch.distributed.run --standalone --nproc-per-node=4 scripts/train.py --config configs/train.yaml

# Resume an interrupted run by appending --resume to the same command
```

Key overrides: `--train-scope full` (unfreeze encoder), `--precision bf16`, and `--output <dir>`. Training saves `last.pt`, `sem_cyto3_best`, and `sem_cyto3_last` (selected by validation loss). Evaluate a checkpoint with:

```bash
python scripts/evaluate.py --dataset /path/to/export --checkpoint runtime/run/sem_cyto3_best --output runtime/run/eval.json
```

### Synthetic Data Generation

Generate paired SEM training data and export it in `cyto3` format:

```bash
python scripts/data/generate_reference_dataset.py --num-images 10 --workers 2 \
  --output data/raw/example --export-cyto3
```

Additional generators for short rods, mixed particles, and stacked rods are in `scripts/data/` (legacy tetrahedron rendering requires `pip install -e '.[generator]'`). Combine existing exports with `scripts/merge_cyto3_datasets.py`.

## Project Structure

| Path | Purpose |
| --- | --- |
| `src/autosem/` | Core package: `models/` (vendored Cellpose 3.1.1.3 & `CPnet`), `losses/`, `data/`, `engine/`, `utils/`, `web/` (FastAPI & UI) |
| `configs/` | Model (`model/cyto3.yaml`), dataset (`data/dataset.yaml`), and training (`train.yaml`) configs |
| `scripts/` | CLI entry points for serving, training, evaluation, inference, and synthetic data generation |
| `weights/` | Deployment checkpoint (git-ignored) and `manifest.json` |
| `data/` | Raw datasets, processed `cyto3` exports, and test fixtures |
| `notebooks/` | Sample inspection notebook |

## References & Licensing

- Stringer, C., Wang, T., Michaelos, M. & Pachitariu, M. *Cellpose: a generalist algorithm for cellular segmentation*. Nature Methods **18**, 100–106 (2021). [DOI](https://doi.org/10.1038/s41592-020-01018-x)
- Stringer, C. & Pachitariu, M. *Cellpose3: one-click image restoration for improved segmentation*. Nature Methods (2025). [DOI](https://doi.org/10.1038/s41592-025-02595-5)
- Kirillov, A. et al. *Segment Anything (SAM)* (used in synthetic data generation). Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 4015–4026 (2023). [DOI](https://doi.org/10.1109/ICCV51070.2023.00371)

Cellpose 3.1.1.3 is licensed under BSD-3-Clause ([LICENSE](src/autosem/models/cellpose/LICENSE)). See [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) for third-party notices and workbench licensing scope.
