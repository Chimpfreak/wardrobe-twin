# Wardrobe Twin — Checkpoint 1 (Data Preparation, Raw-Crop Baseline & Prototype)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Chimpfreak/wardrobe-twin/blob/main/wardrobe_twin_colab.ipynb)

**Course:** DL01 Deep Learning and Generative AI — MSc Data Science (Track C)  
**Team:** Hridai Metla, Nivetha Nazar, Saliha Mehaboob  
**Try-On Backbone:** [`yisol/IDM-VTON`](https://github.com/yisol/IDM-VTON) | **Benchmark Dataset:** [`VITON-HD`](https://github.com/shadow2496/VITON-HD)

---

## Repository Contents

| File | Purpose |
| --- | --- |
| `wardrobe_twin_colab.ipynb` | Turnkey Google Colab GPU notebook (Drive mount, setup, data prep, baseline inference + telemetry, Gradio live demo). |
| `viton_utils.py` | Auto-detects standard VITON-HD directory layouts (Google Drive or local) and loads `test_pairs.txt`, `vitonhd_test_tagged.json`, `agnostic-mask/`, and `image-densepose/`. |
| `prepare_data.py` | Locks **60 fixed paired VITON-HD test cases + 10 unpaired swap check cases** (`seed=42`), generates deterministic perturbed raw garment crops (framing shift + background clutter), and exports `preview_grid.png`. |
| `idm_vton_runner.py` | Real `yisol/IDM-VTON` inference wrapper with automatic auxiliary checkpoint verification/download (DensePose, SCHP Human Parsing, OpenPose), precomputed mask/DensePose fast path, auto-masking fallback, and low-VRAM T4 mode. |
| `baseline_infer.py` | Runs Setting 1 (**Raw Crop + `"upper body garment"`**) with real `IDM-VTON`, logging per-case latency & peak GPU VRAM (`telemetry.json`, `telemetry_summary.json`, and `comparison_grid.png`). |
| `app_gradio.py` | Interactive Gradio prototype with privacy/consent guardrail, in-memory session catalog, optional raw-crop simulator, auto-mask preview, and live latency/VRAM readout. |
| `tests/test_pipeline_smoke.py` | CPU smoke/unit test suite verifying layout auto-detection, deterministic data prep, telemetry logging, and consent enforcement. |
| `CONTEXT.md` | Full project specification, ablation settings, metrics, and Checkpoint 1–5 roadmap. |

---

## Quick Start in Google Colab (Recommended)

1. Place your **VITON-HD** dataset in Google Drive (e.g., `MyDrive/datasets/VITON-HD/` with `test/image/`, `test/cloth/`, and optionally `test/agnostic-mask/`, `test/image-densepose/`, `test_pairs.txt`).
2. Open [`wardrobe_twin_colab.ipynb`](https://colab.research.google.com/github/Chimpfreak/wardrobe-twin/blob/main/wardrobe_twin_colab.ipynb) in Google Colab and choose **Runtime → Change runtime type → T4 GPU** (or L4 / A100).
3. Update `DRIVE_VITON_ROOT` in Cell 1 if your Drive folder uses a custom path, then run the cells in order.

> **Low-VRAM Support:** On GPUs with ≤16.5 GB VRAM (such as Colab T4 15 GB), `IDMVTONRunner` automatically enables VAE slicing and offloads CLIP text encoders to CPU outside prompt encoding while keeping `unet`, `unet_encoder`, and `vae` on GPU.

---

## Local GPU Setup & CLI Usage

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Chimpfreak/wardrobe-twin.git
cd wardrobe-twin
git clone --depth 1 https://github.com/yisol/IDM-VTON.git

# Install PyTorch matching your CUDA version first, then:
pip install -r requirements.txt
# If running auto-DensePose on custom uploads (Gradio), ensure detectron2 is installed for your Python version:
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
```

### 2. Prepare Locked 60-Case Benchmark & Perturbed Raw Crops
```bash
python prepare_data.py \
  --viton_root /path/to/VITON-HD \
  --idm_vton_dir ./IDM-VTON \
  --out_dir ./data_prep \
  --num_cases 60 \
  --unpaired_cases 10 \
  --seed 42
```
Supports pointing `--viton_root` to either `VITON-HD/` or `VITON-HD/test/`.

### 3. Run Baseline Inference & Telemetry Smoke Test (Real IDM-VTON)
```bash
# Quick 5-case GPU smoke test
python baseline_infer.py \
  --viton_root /path/to/VITON-HD \
  --manifest ./data_prep/locked_benchmark_60.json \
  --out_dir ./outputs/baseline \
  --idm_vton_dir ./IDM-VTON \
  --mode paired \
  --steps 20 \
  --seed 42 \
  --limit 5
```
Use `--mode unpaired` (or `--mode both`) to run the 10-case unpaired swap check. Pass `--mock` only for CPU dry-run verification without GPU weights.

### 4. Launch Gradio Prototype
```bash
python app_gradio.py --idm_vton_dir ./IDM-VTON --share
```

### 5. Run Automated CPU Smoke Tests
```bash
python -m unittest discover -s tests -v
```

---

## Privacy & Checkpoint 1 Submission Notes
- **Privacy Guardrail**: No VITON-HD or personal user photos are stored in this repository (`.gitignore` excludes `data_prep/`, `outputs/`, and binary weights). The Gradio UI blocks both catalog uploads and try-on inference unless the consent checkbox is explicitly checked.
- **Blackboard Checkpoint 1 Rules**: Upload files **separately** (not as a ZIP): progress PDF (3–5 pages), working code (`wardrobe_twin_colab.ipynb` + scripts/README), and dataset access instructions/manifest.
