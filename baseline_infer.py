"""Run Wardrobe Twin's raw-crop baseline inference with real yisol/IDM-VTON & telemetry.

Setting 1 (Baseline):
- Garment input: Perturbed raw rectangular crop (from `prepare_data.py`)
- Garment caption: Generic caption (`"upper body garment"`)
- Fixed generator weights (`yisol/IDM-VTON`), target photos, masks/pose inputs,
  resolution (768x1024), inference steps, guidance scale, and random seed.

Records per-image latency (sec) and peak CUDA VRAM (MB) in `telemetry.json` and
aggregated hardware/timing stats in `telemetry_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

from idm_vton_runner import create_runner
from viton_utils import resolve_viton_layout


def _gpu_metadata(backend_name: str = "idm_vton") -> Dict[str, object]:
    if backend_name == "hf_space":
        return {
            "device": "remote:huggingface-zero-a10g (yisol/IDM-VTON Space)",
            "total_vram_mb": None,
            "cuda_version": None,
            "vram_note": "Remote ZeroGPU A10G inference via gradio_client; local CUDA peak_vram_mb is N/A.",
        }
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "device": torch.cuda.get_device_name(0),
                "total_vram_mb": round(props.total_memory / (1024**2), 1),
                "cuda_version": torch.version.cuda,
            }
    except Exception:
        pass
    return {"device": "cpu", "total_vram_mb": 0.0, "cuda_version": None}


def save_comparison_grid(
    rows: List[Tuple[str, str, str, str]],
    out_path: str,
    max_rows: int = 5,
    thumb_size: Tuple[int, int] = (240, 320),
) -> Optional[str]:
    """Save a 3-column comparison grid: Target Person | Raw Crop | Baseline Output."""
    sample = rows[:max_rows]
    if not sample:
        return None

    tw, th = thumb_size
    pad = 12
    header_h = 34
    cols = 3
    grid_w = cols * tw + (cols + 1) * pad
    grid_h = header_h + len(sample) * (th + pad) + pad

    canvas = Image.new("RGB", (grid_w, grid_h), color=(248, 249, 250))
    draw = ImageDraw.Draw(canvas)
    headers = ["Target Person", "Baseline Raw Crop", "IDM-VTON Output"]
    for c_idx, title in enumerate(headers):
        draw.text((pad + c_idx * (tw + pad), 10), title, fill=(20, 20, 20))

    for r_idx, (label, person_p, cloth_p, out_p) in enumerate(sample):
        y = header_h + r_idx * (th + pad)
        for c_idx, img_path in enumerate((person_p, cloth_p, out_p)):
            with Image.open(img_path) as im:
                img = im.convert("RGB").resize(thumb_size, Image.BILINEAR)
            x = pad + c_idx * (tw + pad)
            canvas.paste(img, (x, y))
        draw.rectangle([pad, y, pad + 185, y + 20], fill=(0, 0, 0))
        draw.text((pad + 4, y + 4), label, fill=(255, 255, 255))

    canvas.save(out_path)
    return out_path


def run_baseline(
    viton_root: Optional[str],
    manifest_path: str = "./data_prep/locked_benchmark_60.json",
    out_dir: str = "./outputs/baseline",
    idm_vton_dir: Optional[str] = None,
    mode: str = "paired",
    steps: int = 20,
    guidance_scale: float = 2.0,
    seed: int = 42,
    width: int = 768,
    height: int = 1024,
    limit: Optional[int] = None,
    low_vram: Optional[bool] = None,
    auto_download_ckpts: bool = True,
    backend: str = "auto",
    resume: bool = False,
    mock: bool = False,
) -> Dict[str, object]:
    """Execute raw-crop baseline inference over the locked manifest and record telemetry."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)

    effective_viton_root = viton_root or manifest_data.get("viton_test_dir") or manifest_data.get("viton_root")
    if not effective_viton_root:
        raise ValueError("Provide --viton_root or ensure 'viton_test_dir' is stored in the manifest.")

    layout = resolve_viton_layout(effective_viton_root, idm_vton_dir=idm_vton_dir)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    log_path = out_path / "telemetry.json"
    summary_path = out_path / "telemetry_summary.json"

    effective_backend = "mock" if mock else backend
    runner, backend_name = create_runner(
        backend=effective_backend,
        idm_vton_dir=idm_vton_dir,
        low_vram=low_vram,
        auto_download_ckpts=auto_download_ckpts,
    )

    run_queue: List[Tuple[str, dict]] = []
    if mode in ("paired", "both"):
        paired_cases = manifest_data.get("paired_cases", [])
        if limit is not None:
            paired_cases = paired_cases[:limit]
        run_queue.extend(("paired", c) for c in paired_cases)
    if mode in ("unpaired", "both"):
        unpaired_cases = manifest_data.get("unpaired_check_cases", [])
        if limit is not None:
            unpaired_cases = unpaired_cases[:limit]
        run_queue.extend(("unpaired", c) for c in unpaired_cases)

    if not run_queue:
        raise RuntimeError(f"No benchmark cases found in {manifest_path} for mode='{mode}'.")

    existing_by_key: Dict[Tuple[str, int], dict] = {}
    if resume and log_path.is_file():
        for rec in json.loads(log_path.read_text(encoding="utf-8")):
            existing_by_key[(rec.get("mode", "paired"), int(rec["id"]))] = rec

    logs: List[dict] = []
    grid_rows: List[Tuple[str, str, str, str]] = []

    def _flush_outputs() -> Dict[str, object]:
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(logs, f, indent=2)
        latencies = [r["latency_sec"] for r in logs] if logs else [0.0]
        vrams = [r["peak_vram_mb"] for r in logs] if logs else [0.0]
        grid_p = save_comparison_grid(grid_rows, str(out_path / "comparison_grid.png"))
        summ = {
            "setting": "baseline_raw_crop",
            "backend": backend_name,
            "mode": mode,
            "num_cases": len(logs),
            "steps": steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "resolution": [width, height],
            "hardware": _gpu_metadata(backend_name),
            "mean_latency_sec": round(statistics.mean(latencies), 3),
            "median_latency_sec": round(statistics.median(latencies), 3),
            "max_peak_vram_mb": round(max(vrams), 1),
            "telemetry_path": str(log_path),
            "comparison_grid_path": grid_p,
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summ, f, indent=2)
        return summ

    stopped_early = None
    for run_mode, case in run_queue:
        case_id = int(case["id"])
        person_path = layout.image_dir / case["person"]
        if run_mode == "unpaired":
            cloth_path = Path(
                case.get("unpaired_raw_crop_path")
                or (layout.cloth_dir / case["unpaired_cloth"])
            )
            out_file = out_path / f"{case_id:03d}_baseline_unpaired.png"
        else:
            cloth_path = Path(case["raw_crop_path"])
            out_file = out_path / f"{case_id:03d}_baseline.png"

        if resume and out_file.is_file():
            prev = existing_by_key.get((run_mode, case_id))
            if prev is None:
                prev = {
                    "id": case_id,
                    "mode": run_mode,
                    "person": case["person"],
                    "cloth_input": str(cloth_path),
                    "caption": case.get("generic_caption", "upper body garment"),
                    "steps": steps,
                    "guidance_scale": guidance_scale,
                    "seed": seed,
                    "resolution": [width, height],
                    "backend": backend_name,
                    "mask_source": "resumed",
                    "pose_source": "resumed",
                    "latency_sec": 0.0,
                    "peak_vram_mb": 0.0,
                    "output_path": str(out_file),
                }
            logs.append(prev)
            grid_rows.append(
                (
                    f"#{case_id:03d} ({run_mode}) {prev['latency_sec']}s",
                    str(person_path),
                    str(cloth_path),
                    str(out_file),
                )
            )
            print(f"[{run_mode} #{case_id:03d}] Skipped (already exists at {out_file})")
            _flush_outputs()
            continue

        with Image.open(person_path) as im:
            person_img = im.convert("RGB")
        with Image.open(cloth_path) as im:
            cloth_img = im.convert("RGB")

        # Resolve precomputed VITON-HD mask & densepose if present
        mask_path = layout.resolve_mask_path(case["person"])
        pose_path = layout.resolve_densepose_path(case["person"])
        if mask_path is not None:
            with Image.open(mask_path) as im:
                mask_img = im.convert("L")
        else:
            mask_img = None
        if pose_path is not None:
            with Image.open(pose_path) as im:
                pose_img = im.convert("RGB")
        else:
            pose_img = None

        caption = case.get("generic_caption", "upper body garment")
        try:
            result = runner.infer(
                person_img=person_img,
                cloth_img=cloth_img,
                caption=caption,
                mask_img=mask_img,
                pose_img=pose_img,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                seed=seed,
                width=width,
                height=height,
            )
        except Exception as exc:
            if "zerogpu quota" in str(exc).lower() or "exceeded your" in str(exc).lower():
                stopped_early = str(exc)
                print(f"[WARN] Stopping early due to ZeroGPU quota limit: {exc}")
                print("[WARN] Completed cases have been saved; re-run with --resume after quota resets or set HF_TOKEN.")
                break
            raise

        result.output_image.save(out_file)

        record = {
            "id": case_id,
            "mode": run_mode,
            "person": case["person"],
            "cloth_input": str(cloth_path),
            "caption": caption,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "resolution": [width, height],
            "backend": result.backend,
            "mask_source": result.mask_source,
            "pose_source": result.pose_source,
            "latency_sec": round(result.latency_sec, 3),
            "peak_vram_mb": round(result.peak_vram_mb, 1),
            "output_path": str(out_file),
        }
        logs.append(record)
        grid_rows.append(
            (
                f"#{case_id:03d} ({run_mode}) {record['latency_sec']}s",
                str(person_path),
                str(cloth_path),
                str(out_file),
            )
        )
        print(
            f"[{run_mode} #{case_id:03d}] {result.backend} | "
            f"latency={record['latency_sec']}s | peak_vram={record['peak_vram_mb']} MB | "
            f"mask={result.mask_source} | pose={result.pose_source}"
        )
        _flush_outputs()

    summary = _flush_outputs()
    if stopped_early:
        summary["stopped_early_reason"] = stopped_early
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print(f"Wrote {len(logs)} telemetry records to {log_path}")
    print(f"Summary saved to {summary_path}: mean_latency={summary['mean_latency_sec']}s, max_vram={summary['max_peak_vram_mb']} MB")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run raw-crop baseline inference with real IDM-VTON telemetry.")
    parser.add_argument(
        "--viton_root",
        default=None,
        help="Path to VITON-HD root or test directory (defaults to viton_test_dir recorded in manifest).",
    )
    parser.add_argument("--manifest", default="./data_prep/locked_benchmark_60.json")
    parser.add_argument("--out_dir", default="./outputs/baseline")
    parser.add_argument(
        "--idm_vton_dir",
        default=None,
        help="Path to cloned yisol/IDM-VTON repo (auto-detects IDM_VTON_DIR / ./IDM-VTON / /content/IDM-VTON).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "local", "hf_space", "mock"],
        default="auto",
        help="Inference backend: 'auto' (local GPU if available else live yisol/IDM-VTON HF Space), 'local', 'hf_space', or 'mock'.",
    )
    parser.add_argument(
        "--mode",
        choices=["paired", "unpaired", "both"],
        default="paired",
        help="Run locked paired cases, 10-case unpaired swap check, or both.",
    )
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap for quick smoke tests (e.g. 5)")
    parser.add_argument("--low_vram", action="store_true", help="Force low-VRAM mode (offload text encoders to CPU).")
    parser.add_argument("--no_low_vram", action="store_true", help="Keep all modules on GPU (recommended for >=24 GB GPUs).")
    parser.add_argument(
        "--no_auto_download_ckpts",
        action="store_true",
        help="Disable automatic download of missing DensePose/OpenPose/SCHP auxiliary checkpoints.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip cases that already have saved outputs in --out_dir and append to existing telemetry.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Shortcut for --backend mock (CPU dry-run mode; clearly tagged backend='mock' in telemetry).",
    )
    args = parser.parse_args()

    low_vram: Optional[bool] = None
    if args.low_vram:
        low_vram = True
    elif args.no_low_vram:
        low_vram = False

    run_baseline(
        viton_root=args.viton_root,
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        idm_vton_dir=args.idm_vton_dir,
        mode=args.mode,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        width=args.width,
        height=args.height,
        limit=args.limit,
        low_vram=low_vram,
        auto_download_ckpts=not args.no_auto_download_ckpts,
        backend=args.backend,
        resume=args.resume,
        mock=args.mock,
    )


if __name__ == "__main__":
    main()
