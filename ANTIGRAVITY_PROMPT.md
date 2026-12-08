# Antigravity Workspace Kickoff Prompt — Wardrobe Twin

Copy and paste the prompt below directly into Antigravity to continue building and running the project from this workspace:

---

You are helping build **Wardrobe Twin** (`DL01 Deep Learning and Generative AI - MSc Data Science`, Track C group project by **Hridai Metla**, **Nivetha Nazar**, and **Saliha Mehaboob**).

### 1. Project Context & Goal
- **Problem**: Automate closet digitization from casual outfit/mirror photos and run conditioned upper-body virtual try-on (`yisol/IDM-VTON` + `VITON-HD`).
- **Core Research Question**: Does normalizing garments from casual photos and adding garment attributes improve color, texture, and silhouette fidelity while preserving the target person's pose and identity?
- **Three Controlled Comparison Settings** (fixed generator weights, target photos, masks/pose inputs, resolution, inference steps, and seeds):
  1. **Baseline**: Raw rectangular crop from source photo + generic garment caption (`"upper body garment"`).
  2. **Intermediate Comparison**: Segmented and normalized garment cutout on a plain background (via `SCHP`) + same generic caption (`"upper body garment"`).
  3. **Proposed Improvement**: Same normalized cutout + attribute-specific garment caption from visible cues (via `BLIP-2`).
- **Benchmark & Evaluation**:
  - Lock **60 fixed VITON-HD test cases** for paired reconstruction (perturb source garment crops with framing shifts + background clutter while keeping original paired target as reference) + a **10-case unpaired swap check** to catch target-top copying.
  - Record **latency (sec)** and **peak GPU memory (MB)** per run.
  - Quantitative metrics: **SSIM**, **LPIPS** (including garment region), and **CLIP-I** against clean garment references.
  - Human evaluation: 2 reviewers score 30 shuffled outputs from 10 cases across the 3 settings (1–5 scale) + failure analysis (>=3 cases: loose/layered clothing, hand occlusion, detailed patterns).
  - Privacy guardrail: Reject demo uploads/runs where user consent is not confirmed; never store unconsented personal images in the repo.

### 2. Current Workspace Files
- `CONTEXT.md` — Full project specification, milestones (Checkpoints 1–5), team roles, and evaluation rules.
- `prepare_data.py` — Locks the 60 fixed VITON-HD test cases + 10 unpaired swap cases (`seed=42`) and generates perturbed raw crops in `data_prep/baseline_raw_crops/`.
- `baseline_infer.py` — Runs raw-crop baseline inference with latency and peak CUDA VRAM logging (`outputs/baseline/telemetry.json`).
- `app_gradio.py` — Initial Gradio prototype with session catalog caching and consent verification check.
- `wardrobe_twin_colab.ipynb` — Google Colab version of setup, data prep, baseline inference, and Gradio prototype.
- `requirements.txt` — Python dependencies.

### 3. Immediate Next Tasks in This Workspace
1. Clone `https://github.com/yisol/IDM-VTON.git` into this workspace (or point `IDM_VTON_DIR` to the local clone) and inspect `gradio_demo/app.py` / inference pipeline entry points.
2. Replace `placeholder_infer(...)` in `baseline_infer.py` and `generate_preview(...)` in `app_gradio.py` with the actual `IDM-VTON` inference pipeline call (loading person image, garment image, clothing-replacement mask, DensePose/OpenPose inputs, caption, fixed seed, and step count).
3. Run `prepare_data.py --viton_root <PATH_TO_VITON_HD_TEST>` and verify `baseline_infer.py --limit 5` on GPU, recording real latency and peak VRAM for **Checkpoint 1** (note: Blackboard Checkpoint 1 submission requires uploading files separately—not as a ZIP—along with a 3–5 page progress PDF and a 7-minute live demo).
