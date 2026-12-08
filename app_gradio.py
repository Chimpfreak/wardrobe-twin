"""Wardrobe Twin — Gradio Prototype wired to real yisol/IDM-VTON.

Features:
- Privacy & consent guardrail: blocks both catalog uploads and virtual try-on
  inference unless explicit user consent is confirmed.
- In-memory session catalog (no unconsented images persisted to disk) with gallery
  preview, tag editing, and clear-session control.
- Real yisol/IDM-VTON inference with automatic SCHP Human Parsing + OpenPose
  upper-body masking and DensePose conditioning.
- Live latency (sec) and peak CUDA VRAM (MB) telemetry readout.
"""

from __future__ import annotations

import argparse
import random
from typing import Dict, List, Optional, Tuple

import gradio as gr
import numpy as np
from PIL import Image

from idm_vton_runner import create_runner
from prepare_data import make_perturbed_raw_crop

CATALOG: List[Dict[str, object]] = []
RUNNER: Optional[object] = None
RUNNER_CONFIG: Dict[str, object] = {
    "backend": "auto",
    "idm_vton_dir": None,
    "low_vram": None,
    "auto_download_ckpts": True,
    "mock": False,
}


def get_runner():
    """Lazy-load the configured IDM-VTON (local GPU, HF Space, or mock) runner once per session."""
    global RUNNER
    if RUNNER is not None:
        return RUNNER

    effective_backend = "mock" if RUNNER_CONFIG["mock"] else str(RUNNER_CONFIG.get("backend", "auto"))
    RUNNER, _ = create_runner(
        backend=effective_backend,
        idm_vton_dir=RUNNER_CONFIG["idm_vton_dir"],
        low_vram=RUNNER_CONFIG["low_vram"],
        auto_download_ckpts=bool(RUNNER_CONFIG["auto_download_ckpts"]),
    )
    if hasattr(RUNNER, "load_pipeline"):
        RUNNER.load_pipeline()
    return RUNNER


def _catalog_choices() -> List[str]:
    return [f"{i}: {entry['tag']}" for i, entry in enumerate(CATALOG)]


def _catalog_gallery() -> List[Tuple[Image.Image, str]]:
    return [(entry["image"], str(entry["tag"])) for entry in CATALOG]


def save_garment(img: Optional[Image.Image], tag: str, simulate_raw_crop: bool, consent: bool):
    if not consent:
        return (
            gr.update(),
            _catalog_gallery(),
            "Rejected: Consent must be confirmed before adding an image to the session catalog.",
        )
    if img is None:
        return gr.update(), _catalog_gallery(), "Please upload a garment or outfit crop image first."

    stored_img = img.convert("RGB")
    clean_tag = (tag or "").strip() or f"Item {len(CATALOG) + 1}"
    if simulate_raw_crop:
        idx = len(CATALOG)
        stored_img = make_perturbed_raw_crop(
            stored_img,
            rng=random.Random(42 * 10000 + idx),
            np_rng=np.random.default_rng(42 * 10000 + idx),
        )
        if "(raw crop)" not in clean_tag.lower():
            clean_tag = f"{clean_tag} (raw crop)"

    CATALOG.append({"tag": clean_tag, "image": stored_img})
    options = _catalog_choices()
    return (
        gr.update(choices=options, value=options[-1]),
        _catalog_gallery(),
        f"Saved '{clean_tag}' to in-memory session catalog ({len(CATALOG)} item(s)).",
    )


def clear_catalog():
    CATALOG.clear()
    return gr.update(choices=[], value=None), [], "Cleared session catalog from memory."


def generate_preview(
    person_img: Optional[Image.Image],
    selected_item: Optional[str],
    caption: str,
    consent: bool,
    steps: int,
    guidance_scale: float,
    seed: int,
    auto_crop: bool,
):
    if not consent:
        raise gr.Error("Consent not confirmed. Upload and try-on inference are blocked.")
    if person_img is None or not selected_item:
        raise gr.Error("Provide a full-body reference photo and select a garment from the catalog.")

    try:
        idx = int(str(selected_item).split(":")[0])
        entry = CATALOG[idx]
    except (ValueError, IndexError) as exc:
        raise gr.Error("Selected catalog item is invalid. Please re-select a garment.") from exc

    garment_img = entry["image"]
    effective_caption = (caption or "").strip() or "upper body garment"

    runner = get_runner()
    result = runner.infer(
        person_img=person_img,
        cloth_img=garment_img,
        caption=effective_caption,
        mask_img=None,
        pose_img=None,
        num_inference_steps=int(steps),
        guidance_scale=float(guidance_scale),
        seed=int(seed),
        auto_crop=bool(auto_crop),
    )

    telemetry_text = (
        f"Backend: {result.backend} | "
        f"Latency: {result.latency_sec:.2f}s | "
        f"Peak GPU VRAM: {result.peak_vram_mb:.1f} MB | "
        f"Mask: {result.mask_source} | Pose: {result.pose_source}"
    )
    status = (
        f"Generated preview for '{entry['tag']}' "
        f"(caption='{effective_caption}', steps={int(steps)}, seed={int(seed)})."
    )
    return result.output_image, result.mask_gray_image, status, telemetry_text


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Wardrobe Twin — Prototype") as app:
        gr.Markdown("## Wardrobe Twin — Baseline Virtual Try-On Prototype (IDM-VTON)")
        gr.Markdown(
            "Single upper-body visual preview only — **does not predict sizing or physical fit**. "
            "Images are kept in session memory only and cleared when you reset or close the session."
        )

        consent_chk = gr.Checkbox(
            label="I confirm consent for any uploaded images and agree not to retain identifiable photos without permission.",
            value=False,
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1. Closet Digitization (Session Catalog)")
                garment_upload = gr.Image(type="pil", label="Garment / Outfit Crop")
                garment_tag = gr.Textbox(
                    label="Garment Tag", placeholder="e.g., Navy casual shirt"
                )
                raw_crop_chk = gr.Checkbox(
                    label="Simulate Baseline Raw-Crop Perturbation (shift + clutter)",
                    value=False,
                )
                with gr.Row():
                    save_btn = gr.Button("Add to Catalog", variant="secondary")
                    clear_btn = gr.Button("Clear Session Catalog")

                catalog_gallery = gr.Gallery(
                    label="Session Catalog",
                    columns=3,
                    height=180,
                    object_fit="contain",
                )
                catalog_select = gr.Dropdown(label="Selected Catalog Garment", choices=[])

                gr.Markdown("### 2. Controlled Inference Settings")
                caption_box = gr.Textbox(
                    label="Garment Caption (Baseline = 'upper body garment')",
                    value="upper body garment",
                )
                with gr.Row():
                    steps_input = gr.Slider(10, 40, value=20, step=5, label="Inference Steps")
                    guidance_input = gr.Slider(1.0, 5.0, value=2.0, step=0.5, label="Guidance Scale")
                with gr.Row():
                    seed_input = gr.Number(value=42, precision=0, label="Fixed Seed")
                    auto_crop_chk = gr.Checkbox(label="Auto 3:4 Crop Person Photo", value=False)

                run_btn = gr.Button("Generate Try-On Preview", variant="primary")

            with gr.Column(scale=1):
                gr.Markdown("### 3. Reference Photo & Try-On Output")
                person_upload = gr.Image(type="pil", label="Full-Body Reference Photo")
                with gr.Row():
                    output_img = gr.Image(type="pil", label="Try-On Output Preview")
                    masked_img = gr.Image(type="pil", label="Auto-Masked Input (SCHP + OpenPose)")
                status_box = gr.Textbox(label="Status", interactive=False)
                telemetry_box = gr.Textbox(label="Run Telemetry (Latency & Peak VRAM)", interactive=False)

        save_btn.click(
            save_garment,
            [garment_upload, garment_tag, raw_crop_chk, consent_chk],
            [catalog_select, catalog_gallery, status_box],
        )
        clear_btn.click(
            clear_catalog,
            outputs=[catalog_select, catalog_gallery, status_box],
        )
        run_btn.click(
            generate_preview,
            [
                person_upload,
                catalog_select,
                caption_box,
                consent_chk,
                steps_input,
                guidance_input,
                seed_input,
                auto_crop_chk,
            ],
            [output_img, masked_img, status_box, telemetry_box],
        )

    return app


def main():
    parser = argparse.ArgumentParser(description="Launch Wardrobe Twin Gradio prototype.")
    parser.add_argument(
        "--backend",
        choices=["auto", "local", "hf_space", "mock"],
        default="auto",
        help="Inference backend: 'auto' (local GPU if available else live yisol/IDM-VTON HF Space), 'local', 'hf_space', or 'mock'.",
    )
    parser.add_argument("--idm_vton_dir", default=None, help="Path to cloned yisol/IDM-VTON repo.")
    parser.add_argument("--server_name", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a public gradio.live link for live demos.")
    parser.add_argument("--low_vram", action="store_true", help="Force low-VRAM mode (recommended for 15 GB T4).")
    parser.add_argument("--no_low_vram", action="store_true", help="Keep all modules on GPU.")
    parser.add_argument("--preload", action="store_true", help="Load/connect IDM-VTON backend before opening the UI.")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Shortcut for --backend mock (CPU dry-run UI smoke testing).",
    )
    args = parser.parse_args()

    RUNNER_CONFIG["backend"] = args.backend
    RUNNER_CONFIG["idm_vton_dir"] = args.idm_vton_dir
    RUNNER_CONFIG["mock"] = args.mock
    if args.low_vram:
        RUNNER_CONFIG["low_vram"] = True
    elif args.no_low_vram:
        RUNNER_CONFIG["low_vram"] = False

    if args.preload:
        get_runner()

    app = build_app()
    app.queue().launch(
        server_name=args.server_name,
        server_port=args.port,
        share=args.share,
        show_api=False,
    )


if __name__ == "__main__":
    main()
