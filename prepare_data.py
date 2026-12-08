"""Prepare Wardrobe Twin's locked VITON-HD benchmark split and perturbed raw crops.

Locks 60 fixed VITON-HD test cases (paired reconstruction with simulated framing
shifts + background clutter) plus a 10-case unpaired swap check (seed=42) to catch
target-top copying.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from viton_utils import (
    discover_viton_root,
    load_tagged_annotations,
    load_viton_pairs,
    resolve_viton_layout,
)


def make_perturbed_raw_crop(
    cloth_pil: Image.Image,
    shift_px: int = 24,
    clutter_alpha: float = 0.25,
    rng: Optional[random.Random] = None,
    np_rng: Optional[np.random.Generator] = None,
) -> Image.Image:
    """Simulate a casual un-normalized garment crop (framing shift + background clutter)."""
    rgb = cloth_pil.convert("RGB")
    w, h = rgb.size

    if rng is not None:
        dx = rng.randint(-shift_px, shift_px)
        dy = rng.randint(-shift_px, shift_px)
    else:
        dx = random.randint(-shift_px, shift_px)
        dy = random.randint(-shift_px, shift_px)

    # Edge-pad before cropping so framing shifts do not introduce harsh black bars
    pad = max(abs(dx), abs(dy), 1)
    arr = np.array(rgb)
    padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    x0 = pad - dx
    y0 = pad - dy
    shifted_arr = padded[y0 : y0 + h, x0 : x0 + w]
    shifted = Image.fromarray(shifted_arr, mode="RGB")

    if np_rng is not None:
        noise = np_rng.integers(40, 221, size=(h, w, 3), dtype=np.uint8)
    else:
        noise = np.random.randint(40, 221, size=(h, w, 3), dtype=np.uint8)
    clutter = Image.fromarray(noise, mode="RGB").filter(ImageFilter.GaussianBlur(radius=6))

    return Image.blend(shifted, clutter, alpha=clutter_alpha)


def save_preview_grid(
    pairs: List[Tuple[str, str, str]],
    out_path: str,
    max_rows: int = 6,
    thumb_size: Tuple[int, int] = (240, 320),
) -> Optional[str]:
    """Save a visual comparison grid (Clean VITON-HD Garment vs Perturbed Raw Crop)."""
    sample = pairs[:max_rows]
    if not sample:
        return None

    tw, th = thumb_size
    pad = 12
    header_h = 34
    cols = 2
    grid_w = cols * tw + (cols + 1) * pad
    grid_h = header_h + len(sample) * (th + pad) + pad

    canvas = Image.new("RGB", (grid_w, grid_h), color=(248, 249, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), "Clean Garment (Reference)", fill=(20, 20, 20))
    draw.text((2 * pad + tw, 10), "Perturbed Raw Crop (Baseline Input)", fill=(20, 20, 20))

    for row_idx, (label, clean_path, raw_path) in enumerate(sample):
        y = header_h + row_idx * (th + pad)
        clean_img = Image.open(clean_path).convert("RGB").resize(thumb_size, Image.BILINEAR)
        raw_img = Image.open(raw_path).convert("RGB").resize(thumb_size, Image.BILINEAR)
        canvas.paste(clean_img, (pad, y))
        canvas.paste(raw_img, (2 * pad + tw, y))
        draw.rectangle([pad, y, pad + 115, y + 20], fill=(0, 0, 0))
        draw.text((pad + 4, y + 4), label, fill=(255, 255, 255))

    canvas.save(out_path)
    return out_path


def prepare_benchmark(
    viton_root: Optional[str],
    out_dir: str = "./data_prep",
    num_cases: int = 60,
    unpaired_cases: int = 10,
    seed: int = 42,
    shift_px: int = 24,
    clutter_alpha: float = 0.25,
    shuffle: bool = False,
    require_precomputed: bool = False,
    idm_vton_dir: Optional[str] = None,
) -> dict:
    """Lock the VITON-HD benchmark split and materialize baseline perturbed raw crops."""
    resolved_root = str(discover_viton_root(viton_root))
    layout = resolve_viton_layout(resolved_root, idm_vton_dir=idm_vton_dir)
    all_pairs, pair_source = load_viton_pairs(layout)
    annotations = load_tagged_annotations(layout.tagged_json_path)

    if not all_pairs:
        raise RuntimeError(
            f"No valid (person, cloth) pairs found under {layout.test_dir}. "
            "Verify that 'image/' and 'cloth/' contain matching VITON-HD test files."
        )

    if require_precomputed:
        filtered = [
            entry
            for entry in all_pairs
            if layout.resolve_mask_path(entry[0]) is not None
            and layout.resolve_densepose_path(entry[0]) is not None
        ]
        if not filtered:
            raise RuntimeError(
                "--require_precomputed was set, but no cases had both agnostic-mask and image-densepose."
            )
        all_pairs = filtered

    rng_select = random.Random(seed)
    ordered_pairs = list(all_pairs)
    if shuffle:
        rng_select.shuffle(ordered_pairs)

    selected = ordered_pairs[:num_cases]
    if len(selected) < num_cases:
        print(
            f"[WARN] Requested {num_cases} cases, but only {len(selected)} valid pairs were found."
        )

    out_path = Path(out_dir)
    raw_crops_dir = out_path / "baseline_raw_crops"
    unpaired_crops_dir = out_path / "baseline_unpaired_raw_crops"
    norm_cutouts_dir = out_path / "normalized_cutouts"
    raw_crops_dir.mkdir(parents=True, exist_ok=True)
    unpaired_crops_dir.mkdir(parents=True, exist_ok=True)
    norm_cutouts_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    preview_samples: List[Tuple[str, str, str]] = []
    precomputed_masks = 0
    precomputed_densepose = 0

    for idx, (person_fn, paired_cloth_fn, explicit_unpaired_fn) in enumerate(selected):
        cloth_src = layout.cloth_dir / paired_cloth_fn
        person_src = layout.image_dir / person_fn
        if not cloth_src.is_file() or not person_src.is_file():
            continue

        case_rng = random.Random(seed * 10000 + idx)
        case_np_rng = np.random.default_rng(seed * 10000 + idx)

        cloth_img = Image.open(cloth_src).convert("RGB")
        raw_crop = make_perturbed_raw_crop(
            cloth_img,
            shift_px=shift_px,
            clutter_alpha=clutter_alpha,
            rng=case_rng,
            np_rng=case_np_rng,
        )
        raw_crop_path = raw_crops_dir / f"{idx:03d}_{paired_cloth_fn}"
        raw_crop.save(raw_crop_path)

        if len(preview_samples) < 6:
            preview_samples.append((f"Case {idx:03d}", str(cloth_src), str(raw_crop_path)))

        # Pick a genuinely different cloth for the unpaired swap check
        unpaired_fn = explicit_unpaired_fn
        if not unpaired_fn or unpaired_fn == paired_cloth_fn or not (layout.cloth_dir / unpaired_fn).is_file():
            fallback_idx = (idx + 1) % len(selected)
            unpaired_fn = selected[fallback_idx][1]

        mask_path = layout.resolve_mask_path(person_fn)
        densepose_path = layout.resolve_densepose_path(person_fn)
        if mask_path is not None:
            precomputed_masks += 1
        if densepose_path is not None:
            precomputed_densepose += 1

        entry = {
            "id": idx,
            "person": person_fn,
            "paired_cloth": paired_cloth_fn,
            "unpaired_cloth": unpaired_fn,
            "raw_crop_path": str(raw_crop_path),
            "mask_file": mask_path.name if mask_path is not None else None,
            "densepose_file": densepose_path.name if densepose_path is not None else None,
            "generic_caption": "upper body garment",
        }
        if paired_cloth_fn in annotations:
            entry["reference_tags"] = annotations[paired_cloth_fn].get("tags", {})

        manifest.append(entry)

    # Materialize perturbed raw crops for the 10-case unpaired swap check
    unpaired_manifest = []
    for case in manifest[:unpaired_cases]:
        idx = case["id"]
        u_cloth_fn = case["unpaired_cloth"]
        u_cloth_src = layout.cloth_dir / u_cloth_fn
        u_rng = random.Random(seed * 20000 + idx)
        u_np_rng = np.random.default_rng(seed * 20000 + idx)

        u_raw_crop = make_perturbed_raw_crop(
            Image.open(u_cloth_src).convert("RGB"),
            shift_px=shift_px,
            clutter_alpha=clutter_alpha,
            rng=u_rng,
            np_rng=u_np_rng,
        )
        u_raw_path = unpaired_crops_dir / f"{idx:03d}_unpaired_{u_cloth_fn}"
        u_raw_crop.save(u_raw_path)

        u_entry = dict(case)
        u_entry["unpaired_raw_crop_path"] = str(u_raw_path)
        unpaired_manifest.append(u_entry)

    locked = {
        "seed": seed,
        "viton_root": str(layout.root_dir),
        "viton_test_dir": str(layout.test_dir),
        "pair_source": pair_source,
        "perturbation": {"shift_px": shift_px, "clutter_alpha": clutter_alpha},
        "num_cases": len(manifest),
        "num_unpaired_cases": len(unpaired_manifest),
        "precomputed_masks_found": precomputed_masks,
        "precomputed_densepose_found": precomputed_densepose,
        "paired_cases": manifest,
        "unpaired_check_cases": unpaired_manifest,
    }

    manifest_file = out_path / "locked_benchmark_60.json"
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(locked, f, indent=2)

    preview_path = save_preview_grid(preview_samples, str(out_path / "preview_grid.png"))

    summary = {
        "manifest_file": str(manifest_file),
        "preview_grid": preview_path,
        "dataset_layout": layout.summary(),
        "pair_source": pair_source,
        "seed": seed,
        "paired_cases": len(manifest),
        "unpaired_check_cases": len(unpaired_manifest),
        "precomputed_masks_found": precomputed_masks,
        "precomputed_densepose_found": precomputed_densepose,
    }
    summary_file = out_path / "data_prep_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved {len(manifest)} paired cases + {len(unpaired_manifest)} unpaired check cases to {manifest_file}")
    print(f"Pair source: {pair_source}")
    print(f"Precomputed masks found: {precomputed_masks}/{len(manifest)} | DensePose found: {precomputed_densepose}/{len(manifest)}")
    if layout.notes:
        for note in layout.notes:
            print(f"[INFO] {note}")
    return locked


def main():
    parser = argparse.ArgumentParser(description="Prepare Wardrobe Twin VITON-HD baseline split.")
    parser.add_argument(
        "--viton_root",
        default=None,
        help="Path to VITON-HD root or test directory (auto-detects Google Drive defaults if omitted).",
    )
    parser.add_argument(
        "--idm_vton_dir",
        default=None,
        help="Optional path to cloned yisol/IDM-VTON repo (used to locate vitonhd_test_tagged.json).",
    )
    parser.add_argument("--out_dir", default="./data_prep", help="Output directory for locked split")
    parser.add_argument("--num_cases", type=int, default=60)
    parser.add_argument("--unpaired_cases", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shift_px", type=int, default=24)
    parser.add_argument("--clutter_alpha", type=float, default=0.25)
    parser.add_argument("--shuffle", action="store_true", help="Shuffle candidate pairs before selecting N cases.")
    parser.add_argument(
        "--require_precomputed",
        action="store_true",
        help="Only select cases with precomputed agnostic-mask and image-densepose files.",
    )
    args = parser.parse_args()

    prepare_benchmark(
        viton_root=args.viton_root,
        out_dir=args.out_dir,
        num_cases=args.num_cases,
        unpaired_cases=args.unpaired_cases,
        seed=args.seed,
        shift_px=args.shift_px,
        clutter_alpha=args.clutter_alpha,
        shuffle=args.shuffle,
        require_precomputed=args.require_precomputed,
        idm_vton_dir=args.idm_vton_dir,
    )


if __name__ == "__main__":
    main()
