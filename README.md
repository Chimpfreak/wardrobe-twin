# Wardrobe Twin — Automated Closet Digitization & Virtual Try-On

**Course:** DL01 Deep Learning and Generative AI — MSc Data Science (Track C)  
**Team:** Hridai Metla (`56009409`), Nivetha Nazar (`82601631`), Saliha Mehaboob (`99317240`)  
**Try-On Backbone:** [`yisol/IDM-VTON`](https://github.com/yisol/IDM-VTON) | **Benchmark Dataset:** [`VITON-HD`](https://github.com/shadow2496/VITON-HD) (CC BY-NC 4.0)

---

## Checkpoint Progress & Roadmap

| Checkpoint | Status | Milestones & Deliverables |
| --- | --- | --- |
| **Checkpoint 1** | **Completed (Ready for Demo)** | Confirmed VITON-HD access/terms; locked 60 paired + 10 unpaired test cases (`seed=42`); built deterministic raw-crop perturbation pipeline; wired real `yisol/IDM-VTON` inference (`--backend hf_space` & `--backend local`); verified real GPU baseline output & telemetry; launched consent-gated Gradio prototype; 6/6 unit/smoke tests passing. |
| **Checkpoint 2** | **Upcoming** | SCHP garment extraction & normalized cutouts on plain background (Setting 2); searchable local catalog; full 60-case raw-crop baseline runtime & exact local CUDA VRAM profiling. |
| **Checkpoint 3** | **Planned** | BLIP-2 attribute-specific garment captioning from visible cues (Setting 3); full upload-to-try-on prototype; controlled 60-case + 10-unpaired comparison across all 3 settings. |
| **Checkpoint 4** | **Planned** | Quantitative metrics (`SSIM`, `LPIPS` full + garment region, `CLIP-I`), 2-reviewer human evaluation (30 shuffled outputs from 10 cases, 1–5 scale), ≥3 failure analyses, charts, architecture diagram, and IEEE paper draft. |
| **Checkpoint 5** | **Planned** | Final 10–12 page IEEE paper, reproducible code package, live demo rehearsal, and backup recording. |

---

## Checkpoint 1 Updates (Completed)

### 1. Data Preparation & Locked Benchmark (`seed=42`)
- **Dataset Access**: Verified `VITON-HD` non-commercial research/educational terms (CC BY-NC 4.0) and added `download_viton_subset.py` to pull **60 real VITON-HD test cases** directly from Hugging Face (`TryOnVirtual/VITON-HD-TEST`, **300/300 files** across `image`, `cloth`, `image-densepose`, `agnostic-v3.2`, and `cloth-mask`) in ~23 seconds with zero Google Drive setup.
- **Locked Evaluation Split**: Generated `data_prep/locked_benchmark_60.json` locking **60 paired reconstruction cases** + **10 unpaired swap check cases** (`seed=42`) using deterministic per-case raw-crop perturbations (`±24 px` edge-padded framing shift + `alpha=0.25` Gaussian-blurred background clutter) and visual grid `data_prep/preview_grid.png`.

### 2. Real `yisol/IDM-VTON` Raw-Crop Baseline (Setting 1)
- **Controlled Settings**: Perturbed raw crop + generic caption (`"upper body garment"`), `steps=20`, `guidance_scale=2.0`, `seed=42`, resolution `768×1024`.
- **Verified Paired Reconstruction (n = 4, Cases `#000`–`#003`, A10G ZeroGPU `--backend hf_space`)**:
  - **Mean Latency**: `26.680 s` (`21.797 s`–`33.228 s`, including remote SCHP + OpenPose auto-masking, DensePose, and 20-step SDXL try-on).
  - **Initial Baseline Mean SSIM**: `0.8327` (`#000` navy Adidas tee `0.9045`, `#001` olive pleated vest `0.7923`, `#002` fine striped tee `0.7457`, `#003` black bow blouse `0.8884`) — confirming fine stripes & pleats degrade under raw-crop clutter and generic captions.
- **Verified Unpaired Swap Checks (n = 2, Cases `#000` & `#001`)**:
  - **Mean Latency**: `19.894 s` (`11.587 s` and `28.201 s`); both cases visually confirm authentic cross-garment synthesis with **zero target-top copying**.
- **Resilience**: Incremental per-case telemetry saving (`telemetry.json`, `telemetry_summary.json`, `comparison_grid.png`) and `--resume` support prevent lost work on quota pauses or disconnects.

### Checkpoint 1 Blackboard Submission Files (`checkpoint1_submission/`)
Upload these files **separately** to Blackboard (do **not** upload a ZIP):
- [`WardrobeTwin_Checkpoint1_progress.pdf`](checkpoint1_submission/WardrobeTwin_Checkpoint1_progress.pdf) — 4-page progress report (scope, architecture diagram, data prep, 4 paired + 2 unpaired baseline outputs & SSIM/latency tables, Gradio prototype screenshot, evaluation plan, findings/resolutions, Gantt chart, team contribution record).
- [`WardrobeTwin_Checkpoint1_workingCode.ipynb`](checkpoint1_submission/WardrobeTwin_Checkpoint1_workingCode.ipynb) — Self-contained runnable Checkpoint 1 notebook (plus all modular `.py` scripts & `README.md` in this repo).
- [`WardrobeTwin_Checkpoint1_dataset.pdf`](checkpoint1_submission/WardrobeTwin_Checkpoint1_dataset.pdf) & [`locked_benchmark_60.json`](checkpoint1_submission/locked_benchmark_60.json) — VITON-HD CC BY-NC 4.0 confirmation, one-command reproducible download instructions, and locked 60 paired + 10 unpaired split manifest.
- [`WardrobeTwin_Checkpoint1_presentation_guide.md`](checkpoint1_submission/WardrobeTwin_Checkpoint1_presentation_guide.md) — 7-minute presentation & live demo script divided evenly across all 3 team members.

### 3. Interactive Gradio Prototype & Privacy Guardrail
- Wired `app_gradio.py` directly to `yisol/IDM-VTON` (`--backend hf_space`, `local`, `auto`, or `mock`).
- Enforced an explicit **consent checkbox** (unchecked by default) that blocks both session-catalog uploads and try-on inference until confirmed, plus an in-memory session gallery, clear-session button, optional raw-crop simulator, auto-masked upper-body preview, and live latency/VRAM readout.
- Verified live startup (`HTTP 200 OK`) and **6/6 automated unit/smoke tests** passing (`tests/test_pipeline_smoke.py`).

### 4. Engineering Challenges Encountered & Resolved
- **Google Colab / Drive Friction**: Eliminated mandatory Colab & Drive mounting by adding direct 60-case Hugging Face VITON-HD subset downloading (`download_viton_subset.py`) and a ZeroGPU `gradio_client` backend (`HFSpaceIDMVTONRunner`) alongside local GPU mode (`IDMVTONRunner`).
- **Upstream `yisol/IDM-VTON` Metadata & Stub Checkpoints**: Fixed `vitonhd_test_tagged.json` parsing for the real `{"data": [...]}` dict schema (1,874 entries) and added size-based checkpoint validation (`ensure_aux_checkpoints`) to automatically replace the ~30-byte placeholder stubs shipped in `yisol/IDM-VTON/ckpt/`.
- **Dependency Compatibility**: Pinned `diffusers==0.25.0`, `transformers==4.36.2`, `huggingface_hub<0.26.0`, `pydantic<2.10.0`, `fastapi<0.113.0`, and `starlette<0.39.0` to resolve Gradio 4.x schema/template errors and `TryonPipeline` import mismatches.
- **Anonymous ZeroGPU Rate Limit**: Anonymous HF Space calls hit a brief quota pause after ~1–2 generations; mitigated via incremental `--resume`, optional `HF_TOKEN` support, and `--backend local` for full 60-case + local CUDA VRAM runs in Checkpoint 2.

---

## Team Responsibilities
- **Nivetha Nazar (`82601631`)**: Garment extraction (`SCHP`), searchable catalog, and upload interface.
- **Hridai Metla (`56009409`)**: Diffusion model integration (`yisol/IDM-VTON`) and three controlled comparison settings.
- **Saliha Mehaboob (`99317240`)**: Benchmark case preparation, evaluation metrics (`SSIM`, `LPIPS`, `CLIP-I`), and human evaluation.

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

### 5. Launch Live Prototype (Vercel Web App or Local Gradio)

**Option A — Deploy Live Demo on Vercel (Recommended for Classroom Presentation, 60 sec, Zero Local Setup):**
1. Go to [vercel.com/new](https://vercel.com/new) and import `Chimpfreak/wardrobe-twin` (root `vercel.json` is pre-configured to deploy `vercel_demo/` with zero build steps), **or** run locally via CLI:
   ```bash
   npx vercel --prod
   ```
2. Open your live `https://<project>.vercel.app` URL — it runs **WardrobeTwin Studio** directly in the browser using `@gradio/client` against `yisol/IDM-VTON` (A10G ZeroGPU), avoiding Vercel serverless timeouts and keeping uploaded photos strictly in browser memory.

**Option B — Local Gradio Prototype:**
```bash
python app_gradio.py --backend hf_space --port 7860
# Add --share to generate a public gradio.live link for live presentations
```

### 6. Run Automated Smoke Tests
```bash
python -m unittest discover -s tests -v
```

---

## Repository Contents

| File | Purpose |
| --- | --- |
| `vercel.json` & `vercel_demo/` | Zero-build Vercel web app (**WardrobeTwin Studio**) with consent guardrail, in-memory session catalog, client-side Canvas raw-crop simulator, and direct browser `@gradio/client` calls to `yisol/IDM-VTON`. |
| `download_viton_subset.py` | Downloads a deterministic 60-case VITON-HD test subset directly from Hugging Face (`TryOnVirtual/VITON-HD-TEST`) — zero Google Drive setup. |
| `viton_utils.py` | Auto-detects VITON-HD directory layouts (local, nested Drive folders, or `.zip` archives) and parses `test_pairs.txt` & `vitonhd_test_tagged.json`. |
| `prepare_data.py` | Locks **60 fixed paired VITON-HD test cases + 10 unpaired swap check cases** (`seed=42`), generates deterministic perturbed raw garment crops, and exports `preview_grid.png`. |
| `idm_vton_runner.py` | Unified `yisol/IDM-VTON` engine supporting `--backend hf_space` (live ZeroGPU A10G API), `--backend local` (local/Kaggle/Colab CUDA GPU with auto low-VRAM mode), `--backend auto`, and `--backend mock`. |
| `baseline_infer.py` | Runs Setting 1 (**Raw Crop + `"upper body garment"`**) with incremental telemetry saving, `--resume` support, `telemetry.json`, `telemetry_summary.json`, and `comparison_grid.png`. |
| `app_gradio.py` | Interactive Gradio prototype with privacy/consent guardrail, in-memory session catalog, optional raw-crop simulator, auto-mask preview, and live latency/VRAM readout. |
| `wardrobe_twin_colab.ipynb` | Optional Google Colab GPU notebook for local CUDA VRAM benchmarking. |
| `tests/test_pipeline_smoke.py` | Automated CPU unit & smoke test suite (6 tests covering layout detection, data prep reproducibility, telemetry, consent guardrail, and checkpoint validation). |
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

## Privacy & Blackboard Checkpoint 1 Submission Checklist
- **Privacy Guardrail**: No VITON-HD or personal user photos are stored in this repository (`.gitignore` excludes `viton_hd_subset/`, `data_prep/`, `outputs/`, and binary weights). The Gradio UI blocks both catalog uploads and try-on inference unless the consent checkbox is explicitly checked.
- **Blackboard Upload Rules (Upload Separately — Do NOT Submit a ZIP)**:
  1. `<GroupName>_Checkpoint1_progress.pdf` (3–5 pages: scope, data prep, baseline, prototype, evaluation plan, initial findings/problems, screenshots/outputs, Gantt chart, contribution record)
  2. `<GroupName>_Checkpoint1_workingCode` (scripts/notebook + `README.md` setup & run instructions)
  3. `<GroupName>_Checkpoint1_dataset` (dataset access instructions + `locked_benchmark_60.json` manifest)
  4. **Live Presentation**: 7-minute progress presentation + live prototype demo (all team members present).
