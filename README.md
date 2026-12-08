# Wardrobe Twin — Checkpoint 1 (Data Preparation, Raw-Crop Baseline & Prototype)

**Course:** DL01 Deep Learning and Generative AI — MSc Data Science (Track C)  
**Team:** Hridai Metla, Nivetha Nazar, Saliha Mehaboob  
**Try-On Backbone:** [`yisol/IDM-VTON`](https://github.com/yisol/IDM-VTON) | **Benchmark Dataset:** [`VITON-HD`](https://github.com/shadow2496/VITON-HD)

---

## Zero-Colab Quick Start (Works on Any CPU Laptop or Cloud VM)

No Google Colab, no Google Drive mounting, and no local CUDA GPU required to run data preparation, real `yisol/IDM-VTON` inference, and the interactive Gradio prototype!

### 1. Clone & Install Lightweight Dependencies
```bash
git clone https://github.com/Chimpfreak/wardrobe-twin.git
cd wardrobe-twin
python3 -m venv .venv && source .venv/bin/activate
pip install "numpy<2" pillow "gradio>=4.24.0,<5.0.0" "gradio_client>=0.16.0,<2.0.0" "huggingface_hub>=0.20.0,<0.26.0" "pydantic>=2.0.0,<2.10.0" "fastapi>=0.110.0,<0.113.0" "starlette>=0.36.0,<0.39.0"
```

### 2. Download 60 Real VITON-HD Test Cases (Direct from Hugging Face, ~20 sec)
```bash
python download_viton_subset.py --num_cases 60 --out_dir ./viton_hd_subset
```

### 3. Prepare Locked 60-Case Benchmark & Perturbed Raw Crops (`seed=42`)
```bash
python prepare_data.py \
  --viton_root ./viton_hd_subset \
  --out_dir ./data_prep \
  --num_cases 60 \
  --unpaired_cases 10 \
  --seed 42
```
Outputs `data_prep/locked_benchmark_60.json`, `data_prep/baseline_raw_crops/`, `data_prep/baseline_unpaired_raw_crops/`, `data_prep/data_prep_summary.json`, and `data_prep/preview_grid.png`.

### 4. Run Real `yisol/IDM-VTON` Raw-Crop Baseline (ZeroGPU A10G via HF Space)
```bash
# Optional: set HF_TOKEN for higher daily ZeroGPU quota (https://huggingface.co/settings/tokens)
# export HF_TOKEN=hf_...

python baseline_infer.py \
  --viton_root ./viton_hd_subset \
  --manifest ./data_prep/locked_benchmark_60.json \
  --out_dir ./outputs/baseline \
  --backend hf_space \
  --mode paired \
  --steps 20 \
  --seed 42 \
  --limit 5 \
  --resume
```
Results are saved incrementally after every case (`outputs/baseline/telemetry.json`, `telemetry_summary.json`, and `comparison_grid.png`). If free ZeroGPU quota pauses mid-run, re-run with `--resume` to pick up cleanly where you left off.

### 5. Launch Live Gradio Prototype
```bash
python app_gradio.py --backend hf_space --port 7860
# Add --share to generate a public gradio.live link for live presentations
```

---

## Repository Contents

| File | Purpose |
| --- | --- |
| `download_viton_subset.py` | Downloads a deterministic 60-case VITON-HD test subset directly from Hugging Face (`TryOnVirtual/VITON-HD-TEST`) — zero Google Drive setup. |
| `viton_utils.py` | Auto-detects VITON-HD directory layouts (local, nested Drive folders, or `.zip` archives) and parses `test_pairs.txt` & `vitonhd_test_tagged.json`. |
| `prepare_data.py` | Locks **60 fixed paired VITON-HD test cases + 10 unpaired swap check cases** (`seed=42`), generates deterministic perturbed raw garment crops, and exports `preview_grid.png`. |
| `idm_vton_runner.py` | Unified `yisol/IDM-VTON` engine supporting `--backend hf_space` (live ZeroGPU A10G API), `--backend local` (local/Kaggle/Colab CUDA GPU with auto low-VRAM mode), `--backend auto`, and `--backend mock`. |
| `baseline_infer.py` | Runs Setting 1 (**Raw Crop + `"upper body garment"`**) with incremental telemetry saving, `--resume` support, `telemetry.json`, `telemetry_summary.json`, and `comparison_grid.png`. |
| `app_gradio.py` | Interactive Gradio prototype with privacy/consent guardrail, in-memory session catalog, optional raw-crop simulator, auto-mask preview, and live latency/VRAM readout. |
| `wardrobe_twin_colab.ipynb` | Optional Google Colab GPU notebook for local CUDA VRAM benchmarking. |
| `tests/test_pipeline_smoke.py` | Automated CPU unit & smoke test suite (`python -m unittest discover -s tests -v`). |
| `CONTEXT.md` | Full project specification, ablation settings, metrics, and Checkpoint 1–5 roadmap. |

---

## Optional: Local / Kaggle / Colab GPU Mode (for Full 60-Case Runs & Local CUDA VRAM Telemetry)

When running all 60 cases + exact local `torch.cuda.max_memory_allocated()` telemetry on a CUDA GPU machine (e.g., Kaggle Notebooks, Lightning AI, RunPod, or Colab):
```bash
git clone --depth 1 https://github.com/yisol/IDM-VTON.git
pip install -r requirements.txt
python baseline_infer.py \
  --viton_root ./viton_hd_subset \
  --manifest ./data_prep/locked_benchmark_60.json \
  --out_dir ./outputs/baseline \
  --idm_vton_dir ./IDM-VTON \
  --backend local \
  --steps 20 \
  --seed 42
```

---

## Privacy & Checkpoint 1 Submission Notes
- **Privacy Guardrail**: No VITON-HD or personal user photos are stored in this repository (`.gitignore` excludes `viton_hd_subset/`, `data_prep/`, `outputs/`, and binary weights). The Gradio UI blocks both catalog uploads and try-on inference unless the consent checkbox is explicitly checked.
- **Blackboard Checkpoint 1 Rules**: Upload files **separately** (not as a ZIP): progress PDF (3–5 pages), working code, and dataset access instructions/manifest.
