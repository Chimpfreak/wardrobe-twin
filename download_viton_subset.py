"""Download a deterministic VITON-HD test subset directly from Hugging Face.

Avoids manual 5 GB Google Drive downloads and Colab Drive mounting by fetching
only the N required test cases (default: 60) from `TryOnVirtual/VITON-HD-TEST`
into a standard VITON-HD folder layout (`<out_dir>/test/image`, `cloth`,
`image-densepose`, `agnostic-v3.2`, `cloth-mask`) plus `test_pairs.txt`.

Dataset terms: VITON-HD is for non-commercial research/educational use only
(CC BY-NC 4.0). Do not commit downloaded images to Git.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

from huggingface_hub import HfApi, hf_hub_download

DEFAULT_HF_DATASET = "TryOnVirtual/VITON-HD-TEST"
SUBDIRS_REQUIRED = ("image", "cloth")
SUBDIRS_OPTIONAL = ("image-densepose", "agnostic-v3.2", "cloth-mask")


def list_available_test_filenames(repo_id: str = DEFAULT_HF_DATASET) -> List[str]:
    """List filenames present in both `image/` and `cloth/` of the HF dataset."""
    api = HfApi()
    image_entries = api.list_repo_tree(repo_id=repo_id, repo_type="dataset", path_in_repo="image")
    cloth_entries = api.list_repo_tree(repo_id=repo_id, repo_type="dataset", path_in_repo="cloth")

    image_files = {os.path.basename(e.path) for e in image_entries if getattr(e, "path", "").endswith((".jpg", ".png"))}
    cloth_files = {os.path.basename(e.path) for e in cloth_entries if getattr(e, "path", "").endswith((".jpg", ".png"))}
    return sorted(image_files & cloth_files)


def _download_one(repo_id: str, repo_path: str, dest_path: Path) -> Tuple[str, bool]:
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        return repo_path, True
    try:
        cached = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=repo_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached, dest_path)
        return repo_path, True
    except Exception:
        return repo_path, False


def download_viton_subset(
    out_dir: str = "./viton_hd_subset",
    num_cases: int = 60,
    repo_id: str = DEFAULT_HF_DATASET,
    include_optional: bool = True,
    max_workers: int = 8,
    tagged_json_path: Optional[str] = None,
) -> Path:
    """Download `num_cases` VITON-HD test cases into `<out_dir>/test/`."""
    out_root = Path(out_dir).expanduser().resolve()
    test_dir = out_root / "test"
    test_dir.mkdir(parents=True, exist_ok=True)

    print(f"[VITON-HD] Querying file list from Hugging Face dataset '{repo_id}' ...")
    available = list_available_test_filenames(repo_id)
    if not available:
        raise RuntimeError(f"No matching image/cloth pairs found in HF dataset '{repo_id}'.")

    # If vitonhd_test_tagged.json is available, prioritize tagged TOPS cases present in HF
    selected: List[str] = []
    if tagged_json_path and Path(tagged_json_path).is_file():
        with open(tagged_json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        avail_set = set(available)
        for item in raw.get("data", []):
            fn = os.path.basename(str(item.get("file_name", "")))
            if fn in avail_set and fn not in selected:
                selected.append(fn)
            if len(selected) >= num_cases:
                break
        shutil.copy2(tagged_json_path, test_dir / "vitonhd_test_tagged.json")

    if len(selected) < num_cases:
        for fn in available:
            if fn not in selected:
                selected.append(fn)
            if len(selected) >= num_cases:
                break

    subdirs = list(SUBDIRS_REQUIRED)
    if include_optional:
        subdirs.extend(SUBDIRS_OPTIONAL)

    tasks: List[Tuple[str, Path]] = []
    for fn in selected:
        for sub in subdirs:
            tasks.append((f"{sub}/{fn}", test_dir / sub / fn))

    print(
        f"[VITON-HD] Downloading {len(selected)} test cases across {subdirs} "
        f"({len(tasks)} files) to {test_dir} ..."
    )
    ok_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_download_one, repo_id, rp, dp) for rp, dp in tasks]
        for fut in concurrent.futures.as_completed(futures):
            _, ok = fut.result()
            if ok:
                ok_count += 1

    # Write deterministic test_pairs.txt (each line: `<person> <unpaired_cloth>`)
    pairs_lines = []
    for idx, fn in enumerate(selected):
        next_fn = selected[(idx + 1) % len(selected)]
        pairs_lines.append(f"{fn} {next_fn}\n")
    (out_root / "test_pairs.txt").write_text("".join(pairs_lines), encoding="utf-8")

    # Record provenance metadata
    meta = {
        "source_dataset": repo_id,
        "num_cases": len(selected),
        "subdirs": subdirs,
        "files_downloaded": ok_count,
        "test_dir": str(test_dir),
    }
    (out_root / "subset_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[VITON-HD] Ready: {len(selected)} cases ({ok_count}/{len(tasks)} files) in {out_root}")
    return out_root


def main():
    parser = argparse.ArgumentParser(description="Download a 60-case VITON-HD test subset from Hugging Face.")
    parser.add_argument("--out_dir", default="./viton_hd_subset", help="Destination root directory")
    parser.add_argument("--num_cases", type=int, default=60)
    parser.add_argument("--repo_id", default=DEFAULT_HF_DATASET)
    parser.add_argument("--minimal", action="store_true", help="Only download image/ and cloth/ (skip densepose/agnostic)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tagged_json", default=None, help="Optional path to vitonhd_test_tagged.json")
    args = parser.parse_args()

    download_viton_subset(
        out_dir=args.out_dir,
        num_cases=args.num_cases,
        repo_id=args.repo_id,
        include_optional=not args.minimal,
        max_workers=args.workers,
        tagged_json_path=args.tagged_json,
    )


if __name__ == "__main__":
    main()
