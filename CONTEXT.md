# Wardrobe Twin — Project Context & Technical Specification

## Team & Responsibilities
- **Course**: DL01 Deep Learning and Generative AI — MSc Data Science (Track C)
- **Team Members**:
  - **Nivetha Nazar** (82601631): Garment extraction (`SCHP`), searchable catalog, and upload interface.
  - **Hridai Metla** (56009409): Diffusion model integration (`yisol/IDM-VTON`) and three controlled comparison settings.
  - **Saliha Mehaboob** (99317240): Benchmark case preparation, evaluation metrics (`SSIM`, `LPIPS`, `CLIP-I`), and human evaluation.

## Repositories & Datasets
- **Base Try-On Model**: https://github.com/yisol/IDM-VTON
- **Benchmark Dataset**: https://github.com/shadow2496/VITON-HD (official splits; verify access and usage terms before distribution).

## Technical Pipeline
1. **Closet Digitization**:
   - Pretrained human parsing (`SCHP`) to isolate visible upper-body garments, clean masks, and place RGB cutouts on a plain background.
   - Flag heavily occluded garments for recapture or manual correction.
2. **Searchable Catalog**:
   - Vision-language tagging (`BLIP-2`) for visible color, pattern, category, and fit cues (uncertain attributes marked `unknown`; only visible supported attributes passed to generator).
   - Store editable tags + image embeddings in local cache.
3. **Virtual Try-On (`IDM-VTON`)**:
   - Single upper-body garment preview (no sizing or physical fit prediction).
   - Inputs: RGB person image, RGB garment image, garment caption, pose map, and clothing-replacement mask.
   - UI: Gradio prototype with explicit consent checkbox that blocks unconfirmed uploads/inference.

## Controlled Ablation Settings (Fixed Weights, Targets, Masks, Pose, Resolution, Steps, Seeds)
1. **Baseline**: Raw rectangular crop from source photo + generic caption (`"upper body garment"`).
2. **Intermediate Comparison**: Segmented & normalized garment cutout + generic caption (`"upper body garment"`).
3. **Proposed Improvement**: Normalized garment cutout + attribute-specific caption from visible cues.

## Benchmark & Evaluation Protocol
- **Dataset Split**: 60 fixed VITON-HD test cases (paired reconstruction with simulated framing shifts + background clutter) + 10-case unpaired swap check.
- **System Telemetry**: Latency per image (seconds) and peak GPU VRAM (MB).
- **Automatic Metrics**: `SSIM`, `LPIPS` (full + garment region), `CLIP-I` similarity against clean garment references.
- **Human Review**: 2 independent reviewers rate 30 shuffled outputs (10 cases x 3 settings) on a 1–5 scale across color fidelity, pattern fidelity, silhouette accuracy, body/pose preservation, boundary blending, identity consistency, and overall realism.
- **Failure Analysis**: At least 3 cases covering loose/layered clothing, hand occlusion, and detailed patterns.

## Checkpoints & Checkpoint 1 Submission Rules
- **Checkpoint 1**: Confirm dataset access/terms, lock 60 evaluation cases, verify model on GPU, show initial baseline & prototype progress.
  - **Blackboard Upload Rules**: Upload files **separately** (do **not** submit a ZIP folder to Blackboard):
    1. `<GroupName>_Checkpoint1_progress.pdf` (3–5 pages: scope, data prep, baseline, prototype, evaluation plan, initial findings/problems, screenshots/outputs, Gantt chart, contribution record)
    2. `<GroupName>_Checkpoint1_workingCode` (notebook/scripts + setup & run instructions)
    3. `<GroupName>_Checkpoint1_dataset` (dataset or clear access instructions)
  - **Presentation**: 7-minute progress presentation + live demonstration (all members present and explain their contribution).
- **Checkpoint 2**: Garment extraction, searchable catalog, verified raw-crop baseline runtime.
- **Checkpoint 3**: Normalized cutouts + attribute captions integrated, full upload-to-try-on prototype, fixed 60-case comparison run.
- **Checkpoint 4**: Human review, failure analysis, charts, architecture diagram, IEEE paper draft.
- **Checkpoint 5**: Final 10–12 page IEEE paper, reproducible package, live demo rehearsal, backup recording.
