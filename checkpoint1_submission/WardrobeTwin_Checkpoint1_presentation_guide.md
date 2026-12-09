# Wardrobe Twin — 7-Minute Checkpoint 1 Presentation & Live Demo Script

**Total Duration:** 7 minutes (strictly paced so all 3 team members explain their contributions + live prototype walkthrough)

---

## Segment 1 — Problem, Dataset & Locked Benchmark (~2:15)
**Presenter:** **Saliha Mehaboob** (`99317240`) — *Benchmark Prep, Evaluation Metrics & Human Eval*

1. **Scope & Research Question (0:00–0:45)**:
   - Wardrobe Twin automates casual closet digitization and upper-body virtual try-on (`yisol/IDM-VTON`) for visual preview only (explicitly **not** sizing/physical fit prediction).
   - Research question: Does normalizing casual garment photos (`SCHP`, Setting 2) and conditioning on visible garment attributes (`BLIP-2`, Setting 3) improve color, texture, and silhouette fidelity over perturbed raw crops + generic captions (Setting 1) while preserving pose and identity?
2. **Dataset Confirmation & Locked Split (0:45–1:45)**:
   - Confirmed `VITON-HD` non-commercial research terms (**CC BY-NC 4.0**); zero dataset/personal photos stored in Git.
   - Built reproducible `download_viton_subset.py` (60 real VITON-HD test cases / 300 files in 23s) and `prepare_data.py` (`seed=42`) locking **60 paired reconstruction cases + 10 unpaired swap checks** in `locked_benchmark_60.json`.
   - Show **Figure 2 (`preview_grid.png`)**: Clean VITON-HD references vs. deterministic raw-crop perturbations (`±24 px` edge-padded shift + `alpha=0.25` blurred clutter).
3. **Evaluation Plan & Initial SSIM (1:45–2:15)**:
   - Planned protocol: `SSIM`, full + garment-region `LPIPS`, `CLIP-I`, 2-reviewer blind human eval (30 shuffled outputs from 10 cases, 1–5 scale), and ≥3 failure analyses.
   - Initial 4-case Setting 1 baseline `SSIM = 0.8327` — solid navy/black tops score high (`0.9045`, `0.8884`), while fine stripes (`0.7457`) and pleated texture (`0.7923`) drop noticeably, validating our ablation hypothesis.

---

## Segment 2 — IDM-VTON Integration, Baseline Outputs & Engineering Fixes (~2:30)
**Presenter:** **Hridai Metla** (`56009409`) — *Diffusion Integration & Controlled Ablations*

1. **Architecture & Controlled Settings (2:15–3:05)**:
   - Show **Figure 1 (Architecture Diagram)**: Fixed generator weights (`yisol/IDM-VTON`), target photo, masks/DensePose, `768×1024`, `20` steps, `guidance_scale=2.0`, `seed=42` across all three settings.
   - Unified `idm_vton_runner.py` supports both `--backend local` (local/Kaggle/Colab CUDA with automatic T4 low-VRAM mode) and `--backend hf_space` (live NVIDIA A10G ZeroGPU API for frictionless iteration).
2. **Real GPU Baseline Results (3:05–4:05)**:
   - Show **Figure 3 (4 Paired Cases)** & **Figure 4 (2 Unpaired Swap Checks)**:
     - Paired mean latency: **26.68 s** across `#000`–`#003` (`21.8s–33.2s`).
     - Unpaired swaps (`#000` navy Adidas tee → olive vest in `11.59 s`; `#001` olive vest → striped tee in `28.20 s`) prove authentic cross-garment synthesis with **zero target-top copying**.
3. **Challenges Resolved (4:05–4:45)**:
   - Fixed upstream `vitonhd_test_tagged.json` dict-schema bug (1,874 entries parsed), detected & auto-replaced ~30-byte stub checkpoints in `yisol/IDM-VTON/ckpt/`, pinned Gradio 4 / Pydantic / Starlette compatibility, and added incremental `--resume` telemetry saving.

---

## Segment 3 — Live Gradio Prototype Demo, Privacy Guardrail & Roadmap (~2:15)
**Presenter:** **Nivetha Nazar** (`82601631`) — *Garment Extraction, Catalog & Upload UI*

1. **Live Prototype Demonstration (4:45–6:15)**:
   - Open the running Gradio app (`python app_gradio.py --backend hf_space --share`).
   - **Step A (Privacy Guardrail)**: Leave the consent checkbox **unchecked**, upload a garment, click **Add to Catalog** → show the live rejection message (`"Rejected: Consent must be confirmed..."`).
   - **Step B (Consented Session Catalog)**: Check the consent box, tag the garment (optionally toggle *Simulate Baseline Raw-Crop Perturbation*), click **Add to Catalog** → show it appearing in the in-memory **Session Catalog** gallery.
   - **Step C (Live Try-On Preview)**: Upload a target person image, keep `"upper body garment"` / 20 steps / seed 42, click **Generate Try-On Preview** → highlight **Try-On Output Preview**, **Auto-Masked Input (SCHP + OpenPose)**, and **Run Telemetry** (plus click **Clear Session Catalog** to show zero disk retention).
   - *(Backup Plan: If remote ZeroGPU queue is busy during the 7-minute slot, show the pre-rendered Figure 3, Figure 4, and Figure 5 outputs directly from the PDF!)*
2. **Checkpoint 2 Next Steps & Gantt Wrap-Up (6:15–7:00)**:
   - Show **Figure 6 (Gantt Chart)**: Next up for Checkpoint 2 — integrate `SCHP` garment extraction (Setting 2 clean cutouts), searchable local catalog, full 60-case GPU baseline + exact local CUDA VRAM profiling, and `evaluate.py`.
