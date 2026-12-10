# Small Targets at Speed: Input Resolution and RPN Anchor Scale Sensitivity in Vision-Based Anti-UAV Detection

Pure-PyTorch single-class object detection (`UAV` vs. background) on the **DUT Anti-UAV Detection** benchmark.

---

## 1. Research Question & Controlled Experimental Design

**Research Question:** How do input resolution (`min_size=800` vs. `480`) and Region Proposal Network (RPN) anchor scales affect **Tiny-UAV recall** (measured strictly in original image pixel coordinates), false-positive rate, and single-image inference latency in a lightweight two-stage detector (`Faster R-CNN MobileNetV3-Large-FPN`)?

| Run Name (`run_name`) | Role | Config File | Input Resize (`min_size`, `max_size`) | RPN `anchor_sizes` |
| --- | --- | --- | --- | --- |
| `res_800` | Baseline | `configs/res_800.yaml` | `(800, 1333)` | `(32, 64, 128, 256, 512)` |
| `res_480` | Variant 1 | `configs/res_480.yaml` | `(480, 800)` | `(32, 64, 128, 256, 512)` |
| `res_480_small_anchor` | Variant 2 | `configs/res_480_small_anchor.yaml` | `(480, 800)` | `(16, 32, 64, 128, 256)` |

**Controlled Constants Across All Runs** (enforced by `src/config.py`):
- Architecture: TorchVision `fasterrcnn_mobilenet_v3_large_fpn` (COCO pretrained weights; `trainable_backbone_layers=3`; 2-class `FastRCNNPredictor`).
- Optimization & Schedule: `AdamW`, `lr=2e-4`, `weight_decay=1e-4`, `epochs=12`, `batch_size=8`, `warmup_steps=200` + cosine decay, `grad_clip_norm=10.0`, CUDA AMP mixed precision, `seed=42`.
- Augmentation & Thresholds: box-safe `hflip_prob=0.5`, `aspect_ratios=(0.5, 1.0, 2.0)`, fixed-threshold evaluation at `score_thresh=0.50`, `iou_thresh=0.50`.
- Best checkpoint selected strictly by validation `AP50`; scale bins (`tiny`, `small`, `medium_large`) defined strictly in original image coordinates from `train + val` EDA only.

---

## 2. Environment & Dependency Versions

Verified locally on Linux (x86_64) in `.venv` for CPU evaluation, figure regeneration, test-pack inference, packaging, and automated testing. Full 12-epoch GPU training and T4 latency benchmarking were executed on Google Colab Linux with an NVIDIA T4 GPU under CUDA Automatic Mixed Precision (AMP) using Colab's PyTorch/TorchVision CUDA runtime satisfying `requirements.txt` (exact Colab patch numbers were not logged in the raw training CSVs or evaluation JSONs).

| Package / Runtime | Minimum (`requirements.txt`) | Verified Local `.venv` Version | Role |
| --- | --- | --- | --- |
| `Python` | `>= 3.12` | `3.12.16` | Core runtime |
| `torch` | `>= 2.2.0` | `2.15.0+cpu` | Pure-PyTorch detector training & inference |
| `torchvision` | `>= 0.17.0` | `0.29.2+cpu` | Faster R-CNN MobileNetV3-Large-FPN & transforms |
| `numpy` | `>= 1.26.0` | `2.5.4` | Array metrics, IoU, and AP computation |
| `Pillow` | `>= 10.0.0` | `13.0.0` | Image I/O |
| `PyYAML` | `>= 6.0.1` | `6.0.4` | Controlled YAML configuration loading |
| `matplotlib` | `>= 3.8.0` | `3.11.2` | Loss curves, scale/latency plots, and overlays |
| `huggingface-hub` | `>= 0.23.0` | `2.4.0` | DUT Anti-UAV mirror download |
| `python-docx` | `>= 1.1.0` | `1.2.0` | Optional `.docx` report generation |
| `pytest` | `>= 8.0.0` | `9.2.0` | Automated test suite |

### Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 3. Dataset & Checkpoint Locations

### Dataset — DUT Anti-UAV Detection
- **Source:** DUT Anti-UAV Detection benchmark (Zhao et al., IEEE TITS 2022; Apache-2.0), retrieved byte-for-byte from the Hugging Face mirror [`aegean-ai/dut-anti-uav`](https://huggingface.co/datasets/aegean-ai/dut-anti-uav).
- **Official Splits:** `5,200` train (`5,243` boxes, 3 empty images) / `2,600` val (`2,620` valid boxes after removing 1 zero-area box) / `2,200` test (`2,245` boxes), Pascal VOC XML annotations (`img/` + `xml/`).
- **Local / Cloud Storage:** Stored locally under `data/dut_anti_uav/`. In `notebooks/run_experiments.ipynb` on Google Colab, the dataset is extracted onto local SSD at `/content/data/dut_anti_uav` to avoid Drive FUSE small-file overhead across ~20,000 JPEG/XML files, while outputs (checkpoints, CSV logs, metrics, figures, and test-pack predictions) are saved under `MyDrive/CV_project/` (on Kaggle, `/kaggle/working/data/dut_anti_uav` and `/kaggle/working/CV_project/`).

### Trained Model Checkpoints (`.pt`)
To keep the repository and project archive compact, full-state FP32 checkpoints (`216.54 MiB` / `227.06 MB` each, containing `model_state_dict`, optimizer, and scheduler state for `--resume`) are hosted via public read-only Google Drive links and indexed in `checkpoints_manifest.json` with SHA-256 checksums:

| Run Name | Checkpoint | Size | Download Link | SHA-256 |
| --- | --- | --- | --- | --- |
| `res_800` | `res_800_best.pt` | `216.54 MiB` (`227.06 MB`) | [Google Drive](https://drive.google.com/file/d/194mwB_4aQ2TRUvg_dST3CU2eW0MGzjrl/view?usp=sharing) | `8cfea819fb83a37d2196c8fadc7c208e8532f0f7744e6eb62c1a4bfc207960e5` |
| `res_480` | `res_480_best.pt` | `216.54 MiB` (`227.06 MB`) | [Google Drive](https://drive.google.com/file/d/1pnCVO0ut1IbTOIs6yHiPbVdOiemrHgFr/view?usp=sharing) | `bf3d5de79922b472ffa7079099effece461729934e8fd5963004e7bf4e6da7b8` |
| `res_480_small_anchor` | `res_480_small_anchor_best.pt` | `216.54 MiB` (`227.06 MB`) | [Google Drive](https://drive.google.com/file/d/1XjNkwxsq9lLFl4T90Ou9hkDZ50f0TFBO/view?usp=sharing) | `4ea2facc4803c7f0389f46c24a30078b3e1a5f328852cdcbe8d608c6c1ba6908` |

Download and checksum-verify all checkpoints with one command:

```bash
python -m scripts.download_checkpoints --manifest checkpoints_manifest.json --out-dir checkpoints
```

Download a single run or validate already-downloaded files:

```bash
python -m scripts.download_checkpoints --manifest checkpoints_manifest.json --out-dir checkpoints --runs res_800
python -m scripts.download_checkpoints --manifest checkpoints_manifest.json --out-dir checkpoints --verify-only
```

---

## 4. Exact CLI Commands

### 4.1 Download Dataset & Run `train + val` EDA

Downloads DUT Anti-UAV from `aegean-ai/dut-anti-uav`, checks Pascal VOC XML annotations, and writes `results/metrics/eda_train_val.json` plus `results/metrics/scale_bins.json` (without touching `test/`):

```bash
python -m src.prepare_data --data-dir data/dut_anti_uav --eda-out results/metrics/eda_train_val.json
```

If the dataset is already present locally:

```bash
python -m src.prepare_data --data-dir data/dut_anti_uav --eda-out results/metrics/eda_train_val.json --skip-download
```

### 4.2 Train All 3 Controlled Models (Explicit PyTorch Loop)

Full 12-epoch training runs (writes step/epoch CSV logs to `results/logs/` and saves `<run>_last.pt` and best-val-AP50 `<run>_best.pt` to `checkpoints/`):

```bash
python -m src.train --config configs/res_800.yaml --data-dir data/dut_anti_uav --log-dir results/logs --checkpoint-dir checkpoints
python -m src.train --config configs/res_480.yaml --data-dir data/dut_anti_uav --log-dir results/logs --checkpoint-dir checkpoints
python -m src.train --config configs/res_480_small_anchor.yaml --data-dir data/dut_anti_uav --log-dir results/logs --checkpoint-dir checkpoints
```

Resume an interrupted run from `checkpoints/<run>_last.pt` without duplicating prior CSV rows (restoring model, optimizer, scheduler, AMP scaler, and RNG state):

```bash
python -m src.train --config configs/res_800.yaml --data-dir data/dut_anti_uav --log-dir results/logs --checkpoint-dir checkpoints --resume
```

Fast 1-epoch smoke pass (8 train / 4 val samples; add `--no-pretrained` for offline CPU runs). Always write smoke-test artifacts into an isolated directory such as `smoke_runs/` — `src.train` includes a built-in overwrite guard (`FileExistsError`) that refuses to overwrite existing multi-epoch CSV logs or non-smoke checkpoints:

```bash
python -m src.train --config configs/res_800.yaml --data-dir data/dut_anti_uav --log-dir smoke_runs/logs --checkpoint-dir smoke_runs/checkpoints --smoke-test --no-pretrained
```

### 4.3 Evaluate on Held-Out `test` Split (Original-Coordinate Scale Bins + Latency)

```bash
python -m src.eval --config configs/res_800.yaml --checkpoint checkpoints/res_800_best.pt --data-dir data/dut_anti_uav --split test --scale-bins results/metrics/scale_bins.json --out results/metrics/res_800_test.json
python -m src.eval --config configs/res_480.yaml --checkpoint checkpoints/res_480_best.pt --data-dir data/dut_anti_uav --split test --scale-bins results/metrics/scale_bins.json --out results/metrics/res_480_test.json
python -m src.eval --config configs/res_480_small_anchor.yaml --checkpoint checkpoints/res_480_small_anchor_best.pt --data-dir data/dut_anti_uav --split test --scale-bins results/metrics/scale_bins.json --out results/metrics/res_480_small_anchor_test.json
```

To evaluate directly on the bundled 9-image small test pack without downloading the full dataset, pass `--split-dir submission_pack/test_pack`:

```bash
python -m src.eval --config configs/res_800.yaml --checkpoint checkpoints/res_800_best.pt --split-dir submission_pack/test_pack --scale-bins results/metrics/scale_bins.json --out outputs/res_800_test_pack.json --device cpu
```

### 4.4 Regenerate Decomposed Training Curves, Scale-Recall / Latency Chart & Stride-32 Schematic

Generates the 2×2 decomposed loss and validation `AP50` figure (`results/figures/training_loss_curves.png`), the scale-stratified recall and latency chart (`results/figures/scale_recall_and_latency.png`), and the optional finest-FPN stride-32 anchor geometry schematic (`results/figures/stride32_anchor_schematic.png`):

```bash
python -m src.plot_curves --logs results/logs/res_800_epoch_log.csv results/logs/res_480_epoch_log.csv results/logs/res_480_small_anchor_epoch_log.csv --loss-out results/figures/training_loss_curves.png --x-axis epoch --eval-jsons results/metrics/res_800_test.json results/metrics/res_480_test.json results/metrics/res_480_small_anchor_test.json --compare-out results/figures/scale_recall_and_latency.png --stride-schematic-out results/figures/stride32_anchor_schematic.png
```

### 4.5 Run Predictions & Visual Overlays on Small Test Pack

```bash
python -m src.predict_pack --run configs/res_800.yaml checkpoints/res_800_best.pt --run configs/res_480.yaml checkpoints/res_480_best.pt --run configs/res_480_small_anchor.yaml checkpoints/res_480_small_anchor_best.pt --test-pack-dir submission_pack/test_pack --out-csv submission_pack/predictions/test_pack_predictions.csv --visuals-dir submission_pack/predictions/visuals
```

### 4.6 Single-Image Inference

```bash
python -m src.predict_single --config configs/res_800.yaml --checkpoint checkpoints/res_800_best.pt --image <path_to_image> --score-thresh 0.50 --out-image outputs/sample_overlay.png
```

### 4.7 Package Compact Project Archive

Validates controlled-variable and `run_name` consistency across configs, raw logs, and predictions, excludes model weight files (`.pt`/`.pth`), hidden files, datasets, and temporary directories, and writes the compact project zip atomically under the configured size limit:

```bash
python -m src.build_submission --repo-root . --report-pdf submission_build/report/AntiUAV_Detection_Report.pdf --out-zip submission_build/AntiUAV_Detection_Submission.zip
```

*(When running from an extracted project archive root where the PDF sits beside `README.md`, pass `--report-pdf AntiUAV_Detection_Report.pdf`.)*

### 4.8 Notebook Execution (Local / Google Colab / Kaggle)

Open `notebooks/run_experiments.ipynb` locally (automatically anchoring paths to the repository root even when launched from `notebooks/`), in Google Colab (extracting DUT Anti-UAV onto local SSD at `/content/data/dut_anti_uav` while mounting `/content/drive/MyDrive/CV_project` for persistent outputs), or in Kaggle Notebooks (`/kaggle/working/data/dut_anti_uav` and `/kaggle/working/CV_project`). On cloud runtimes, the notebook automatically uses project source files placed in `STORAGE_ROOT` (or `STORAGE_ROOT/code`) or clones an optional repository set via the `ANTI_UAV_REPO_URL` environment variable, and includes an optional checkpoint-download cell (`scripts.download_checkpoints`) for running evaluation and prediction without retraining.

---

## 5. Results & Reference Sample Output

### 5.1 Official Held-Out Test Split Summary (2,200 images, 2,245 GT UAV boxes; `score >= 0.50`, `IoU >= 0.50`)

| Run Name | Best Val Epoch (`val_AP50`) | Test `AP50` | Test `AP75` | Precision / Recall (TP / FP / FN) | Tiny Recall (`< 0.031%`) | Small Recall | Medium/Large Recall | T4 Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `res_800` | Epoch 11 (`0.8552`) | **0.9132** | **0.6004** | 0.8913 / **0.9060** (2034 / 248 / 211) | **0.7895** (375/475) | **0.9055** (527/582) | **0.9529** (1132/1188) | 18.81 ms (53.2 FPS) |
| `res_480` | Epoch 10 (`0.7321`) | 0.8310 | 0.4333 | 0.8578 / 0.8089 (1816 / 301 / 429) | 0.6126 (291/475) | 0.7560 (440/582) | 0.9133 (1085/1188) | **15.76 ms (63.4 FPS)** |
| `res_480_small_anchor` | Epoch 12 (`0.7327`) | 0.8064 | 0.4149 | 0.8466 / 0.7991 (1794 / 325 / 451) | 0.6084 (289/475) | 0.7423 (432/582) | 0.9032 (1073/1188) | 16.03 ms (62.4 FPS) |

### 5.2 Reference Sample Expected Output (`sample_id = 01065`)

The 9-image held-out test pack in `submission_pack/test_pack/` (`00045`, `00548`, `00554`, `01065`, `01541`, `01808`, `01902`, `01982`, `02137`) has saved multi-model predictions in `submission_pack/predictions/test_pack_predictions.csv` and side-by-side comparison panels in `submission_pack/predictions/visuals/`. Note that `src.predict_single` outputs JSON fields (`run_name`, `checkpoint`, `image`, `orig_size`, `score_thresh`, `num_detections`, `boxes`, `scores`, `inference_ms`) without ground-truth labels, while `src.predict_pack` additionally matches detections against VOC XML ground truth to record `TP`, `FP`, and `FN` counts in `test_pack_predictions.csv`:

| Run / Source | `src.predict_single` JSON Output (`01065.jpg`, `1280 x 720`, `score >= 0.50`) | `src.predict_pack` GT Match (`GT = [[502.0, 224.0, 769.0, 349.0]]`) |
| --- | --- | --- |
| `res_800` (`res_800_best.pt`) | `num_detections=1`, `boxes=[[496.3224, 220.8343, 766.4027, 354.7534]]`, `scores=[0.999953]` | `TP=1, FP=0, FN=0` |
| `res_480` (`res_480_best.pt`) | `num_detections=1`, `boxes=[[501.9165, 223.488, 766.2946, 357.0057]]`, `scores=[0.999668]` | `TP=1, FP=0, FN=0` |
| `res_480_small_anchor` (`res_480_small_anchor_best.pt`) | `num_detections=1`, `boxes=[[506.8465, 220.3476, 766.6667, 356.6948]]`, `scores=[0.999816]` | `TP=1, FP=0, FN=0` |

*(Sample `01065` belongs to scale bin `medium_large`, original-coordinate relative box area ratio `0.036214`.)*

Exact command to reproduce the single-image JSON prediction and annotated overlay (written outside `results/figures/` under `outputs/`):

```bash
python -m src.predict_single --config configs/res_800.yaml --checkpoint checkpoints/res_800_best.pt --image submission_pack/test_pack/img/01065.jpg --score-thresh 0.50 --out-image outputs/sample_01065_pred.png
```

---

## 6. Project Layout

```text
configs/                     # Controlled YAML configs (res_800, res_480, res_480_small_anchor)
notebooks/
  run_experiments.ipynb      # Local / Colab (Google Drive) / Kaggle auto-detecting runner
results/
  logs/                      # Raw epoch and step CSV training logs
  metrics/                   # EDA summary, scale bins, and test-set evaluation JSONs
  figures/                   # 2x2 decomposed loss curves, scale/latency chart, stride-32 schematic
scripts/
  download_checkpoints.py    # Streaming SHA-256 checkpoint verifier & downloader
src/
  config.py                  # YAML config loader & cross-run controlled-variable validator
  prepare_data.py            # Hugging Face downloader, VOC XML validator, train+val EDA
  dataset.py                 # DUTAntiUAVDataset, box-safe hflip, deterministic seeding
  model.py                   # Controlled Faster R-CNN MobileNetV3-Large-FPN factory
  train.py                   # Explicit pure-PyTorch training loop, resume, raw CSV logs
  eval.py                    # Single-class AP50/AP75/AP50:95, original-coordinate scale bins, latency
  plot_curves.py             # Raw-log training curves, scale/latency chart & stride-32 schematic
  predict_pack.py            # Multi-model test-pack CSV exporter & GT/TP/FP/FN comparison overlays
  predict_single.py          # Single-image inference CLI
  build_submission.py        # Compact project archive packager & artifact consistency validator
submission_pack/
  test_pack/                 # 9 curated held-out test images (img/) and VOC ground truth (xml/)
  predictions/               # Multi-model prediction CSV and side-by-side comparison PNGs
checkpoints_manifest.json    # External checkpoint URLs, byte sizes & SHA-256 digests
requirements.txt             # Python dependencies
```

---

## 7. Citations & Borrowed Code / Assets

1. **DUT Anti-UAV Dataset:** Jie Zhao, Jingshu Zhang, Dongdong Li, and Dong Wang, *"Vision-Based Anti-UAV Detection and Tracking,"* IEEE Transactions on Intelligent Transportation Systems (TITS), vol. 23, no. 12, pp. 25323–25334, Dec. 2022. Licensed under Apache-2.0. Downloaded from the Hugging Face mirror `aegean-ai/dut-anti-uav`.
2. **Pretrained Detector Architecture & Weights:** PyTorch / TorchVision `fasterrcnn_mobilenet_v3_large_fpn` (`FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT`), `AnchorGenerator`, `FastRCNNPredictor`, and `GeneralizedRCNNTransform` (BSD-3-Clause license; PyTorch / TorchVision contributors).
3. **Project Code:** Data preparation, VOC XML validation, dataset/augmentation, controlled model factory, explicit PyTorch training/resume loop, AP50 & original-coordinate scale-bin evaluator, plotting, single-image and batch prediction CLIs, and packaging scripts in `src/` and `scripts/` were implemented directly in pure PyTorch without third-party trainer frameworks.

---

## 8. AI Assistance Disclosure

AI assistance was used during development in four areas: troubleshooting network and cloud connectivity issues, providing code completion and bug fixes, explaining and teaching deep learning training concepts and workflows, and assisting with searching and collecting candidate datasets. Experimental design, GPU training and evaluation runs, and final analysis were carried out and reviewed by the author. All code modules and reported outputs were verified via the automated `pytest` test suite, direct audits of the raw epoch/step CSV logs and test-set evaluation JSON files, figure regeneration from raw logs, streaming SHA-256 verification of all three checkpoints, and end-to-end reproduction of both single-image (`01065`) and 9-image test-pack predictions.
