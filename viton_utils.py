"""Utilities for auto-detecting and reading standard VITON-HD dataset layouts.

Supports both:
- Parent dataset roots containing `test/` (and optionally `test_pairs.txt`)
- Direct `test/` directories containing `image/` and `cloth/`
- Pair/metadata files: `test_pairs.txt`, `vitonhd_test_tagged.json` (both the
  official IDM-VTON `{"data": [{"file_name": ...}]}` schema and list schemas),
  or automatic fallback to the intersection of `image/` and `cloth/`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

DEFAULT_DRIVE_CANDIDATES = (
    "/content/drive/MyDrive/datasets/VITON-HD/test",
    "/content/drive/MyDrive/datasets/VITON-HD",
    "/content/drive/MyDrive/VITON-HD/test",
    "/content/drive/MyDrive/VITON-HD",
    "/content/drive/MyDrive/viton-hd/test",
    "/content/drive/MyDrive/viton-hd",
    "/content/VITON-HD/test",
    "/content/VITON-HD",
    "./VITON-HD/test",
    "./VITON-HD",
)


@dataclass
class VitonHDLayout:
    """Resolved paths for a VITON-HD test split."""

    root_dir: Path
    test_dir: Path
    image_dir: Path
    cloth_dir: Path
    agnostic_mask_dir: Optional[Path] = None
    densepose_dir: Optional[Path] = None
    openpose_img_dir: Optional[Path] = None
    openpose_json_dir: Optional[Path] = None
    parse_dir: Optional[Path] = None
    pairs_txt_path: Optional[Path] = None
    tagged_json_path: Optional[Path] = None
    notes: List[str] = field(default_factory=list)

    def resolve_mask_path(self, person_filename: str) -> Optional[Path]:
        """Return path to precomputed agnostic mask for `person_filename`, if present."""
        if self.agnostic_mask_dir is None or not self.agnostic_mask_dir.is_dir():
            return None
        base = os.path.basename(person_filename)
        stem = Path(base).stem
        candidates = (
            self.agnostic_mask_dir / f"{stem}_mask.png",
            self.agnostic_mask_dir / f"{stem}_mask.jpg",
            self.agnostic_mask_dir / base,
            self.agnostic_mask_dir / f"{stem}.png",
        )
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    def resolve_densepose_path(self, person_filename: str) -> Optional[Path]:
        """Return path to precomputed DensePose map for `person_filename`, if present."""
        if self.densepose_dir is None or not self.densepose_dir.is_dir():
            return None
        base = os.path.basename(person_filename)
        stem = Path(base).stem
        candidates = (
            self.densepose_dir / base,
            self.densepose_dir / f"{stem}.jpg",
            self.densepose_dir / f"{stem}.png",
        )
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    def summary(self) -> Dict[str, object]:
        def _count(d: Optional[Path]) -> int:
            if d is None or not d.is_dir():
                return 0
            return sum(1 for p in d.iterdir() if p.is_file())

        return {
            "root_dir": str(self.root_dir),
            "test_dir": str(self.test_dir),
            "image_count": _count(self.image_dir),
            "cloth_count": _count(self.cloth_dir),
            "agnostic_mask_dir": str(self.agnostic_mask_dir) if self.agnostic_mask_dir else None,
            "agnostic_mask_count": _count(self.agnostic_mask_dir),
            "densepose_dir": str(self.densepose_dir) if self.densepose_dir else None,
            "densepose_count": _count(self.densepose_dir),
            "pairs_txt_path": str(self.pairs_txt_path) if self.pairs_txt_path else None,
            "tagged_json_path": str(self.tagged_json_path) if self.tagged_json_path else None,
            "notes": list(self.notes),
        }


def _first_existing_dir(parents: Sequence[Path], names: Sequence[str]) -> Optional[Path]:
    for parent in parents:
        for name in names:
            cand = parent / name
            if cand.is_dir():
                return cand
    return None


def _first_existing_file(candidates: Iterable[Path]) -> Optional[Path]:
    for cand in candidates:
        if cand is not None and cand.is_file():
            return cand
    return None


import zipfile


def _is_viton_split_dir(path: Path) -> bool:
    return (path / "image").is_dir() and (path / "cloth").is_dir()


def _score_viton_candidate(path: Path) -> Tuple[int, int, str]:
    """Higher score is better: strongly prefer `test` split over `train`."""
    parts = [p.lower() for p in path.parts]
    joined = "/".join(parts)
    score = 0
    if path.name.lower() == "test":
        score += 100
    elif "test" in parts:
        score += 60
    if path.name.lower() == "train" or "train" in parts:
        score -= 80
    if "viton" in joined or "zalando" in joined:
        score += 30
    if (path / "agnostic-mask").is_dir():
        score += 15
    if (path / "image-densepose").is_dir():
        score += 15
    return (score, -len(parts), joined)


def _scan_for_viton_dirs(root: Path, max_depth: int = 4) -> List[Path]:
    """Bounded BFS/walk under `root` for folders containing both `image/` and `cloth/`."""
    found: List[Path] = []
    if not root.is_dir():
        return found

    stack: List[Tuple[Path, int]] = [(root, 0)]
    visited = set()
    skip_names = {".git", ".ipynb_checkpoints", "__pycache__", ".venv", "venv", "node_modules"}

    while stack:
        current, depth = stack.pop()
        try:
            real_key = os.path.realpath(current)
        except OSError:
            continue
        if real_key in visited:
            continue
        visited.add(real_key)

        if _is_viton_split_dir(current):
            found.append(current)
            # Don't descend inside image/cloth split folders
            continue

        if depth >= max_depth:
            continue

        try:
            children = sorted(current.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue

        for child in children:
            if child.is_dir() and child.name not in skip_names and not child.name.startswith("."):
                stack.append((child, depth + 1))

    return found


def find_viton_archives(
    search_roots: Sequence[str],
    max_depth: int = 4,
) -> List[Path]:
    """Search given directories (up to `max_depth`) for VITON-HD / Zalando zip archives."""
    matches: List[Path] = []
    seen = set()
    keywords = ("viton", "zalando", "hd_resized", "hd-resized")
    skip_names = {".git", ".ipynb_checkpoints", "__pycache__", ".venv", "venv"}

    for raw in search_roots:
        root = Path(raw).expanduser()
        if not root.is_dir():
            continue
        stack: List[Tuple[Path, int]] = [(root, 0)]
        while stack:
            current, depth = stack.pop()
            try:
                entries = sorted(current.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                continue
            for entry in entries:
                if entry.is_file() and entry.suffix.lower() == ".zip":
                    lname = entry.name.lower()
                    if any(k in lname for k in keywords) or lname in ("test.zip", "datasets.zip"):
                        real = os.path.realpath(entry)
                        if real not in seen:
                            seen.add(real)
                            matches.append(entry)
                elif (
                    depth < max_depth
                    and entry.is_dir()
                    and entry.name not in skip_names
                    and not entry.name.startswith(".")
                ):
                    stack.append((entry, depth + 1))

    return matches


def extract_viton_test_from_zip(zip_path: str | Path, dest_dir: str | Path) -> Path:
    """Selectively extract the VITON-HD `test/` split and pair metadata from a zip archive."""
    zpath = Path(zip_path).expanduser().resolve()
    dest = Path(dest_dir).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zpath, "r") as zf:
        names = zf.namelist()
        # Extract only test/ contents + test_pairs.txt / tagged json if archive also has train/
        has_test_subdir = any("/test/" in f"/{n}" for n in names)
        selected = []
        for name in names:
            if name.endswith("/") or "__MACOSX" in name:
                continue
            norm = f"/{name.lstrip('./')}"
            lname = norm.lower()
            if has_test_subdir:
                if (
                    "/test/" in lname
                    or lname.endswith("/test_pairs.txt")
                    or lname.endswith("/vitonhd_test_tagged.json")
                ):
                    selected.append(name)
            else:
                selected.append(name)

        if not selected:
            raise RuntimeError(f"Zip archive '{zpath}' did not contain any extractable VITON-HD files.")

        for member in selected:
            zf.extract(member, dest)

    return discover_viton_root(str(dest))


def discover_viton_root(
    explicit_path: Optional[str] = None,
    extra_candidates: Sequence[str] = (),
    recursive_max_depth: int = 4,
) -> Path:
    """Find an existing VITON-HD root or test directory (including nested Drive folders)."""
    candidates: List[str] = []
    if explicit_path:
        candidates.append(explicit_path)
    env_path = os.environ.get("VITON_HD_ROOT")
    if env_path:
        candidates.append(env_path)
    candidates.extend(extra_candidates)
    candidates.extend(DEFAULT_DRIVE_CANDIDATES)

    # 1. Fast direct check on explicit path + standard locations
    for raw in candidates:
        p = Path(raw).expanduser()
        if p.is_dir():
            if _is_viton_split_dir(p):
                return p
            if _is_viton_split_dir(p / "test"):
                return p / "test"

    # 2. Bounded recursive scan of explicit path's nearest existing ancestor + Drive root
    scan_roots: List[Path] = []
    if explicit_path:
        p = Path(explicit_path).expanduser()
        if p.is_dir():
            scan_roots.append(p)
        elif p.parent.is_dir():
            scan_roots.append(p.parent)
    for fallback_scan in (Path("/content/drive/MyDrive/datasets"), Path("/content/drive/MyDrive"), Path("/content")):
        if fallback_scan.is_dir():
            scan_roots.append(fallback_scan)

    discovered: List[Path] = []
    seen_roots = set()
    for sroot in scan_roots:
        real = os.path.realpath(sroot)
        if real in seen_roots:
            continue
        seen_roots.add(real)
        discovered.extend(_scan_for_viton_dirs(sroot, max_depth=recursive_max_depth))

    if discovered:
        discovered.sort(key=_score_viton_candidate, reverse=True)
        return discovered[0]

    # 3. Check if zipped VITON-HD archives exist to give an actionable message
    archives = find_viton_archives([str(r) for r in scan_roots], max_depth=recursive_max_depth)
    archive_hint = ""
    if archives:
        archive_hint = " Found zip archive(s): " + ", ".join(str(a) for a in archives[:3]) + "."

    searched = ", ".join(candidates[:6])
    raise FileNotFoundError(
        f"Could not locate a valid VITON-HD directory containing 'image/' and 'cloth/'. "
        f"Searched: {searched} (and recursively under {[str(r) for r in scan_roots[:3]]})."
        f"{archive_hint} Pass --viton_root /path/to/VITON-HD (or VITON-HD/test)."
    )


def resolve_viton_layout(
    viton_root: str,
    idm_vton_dir: Optional[str] = None,
) -> VitonHDLayout:
    """Resolve a VITON-HD folder regardless of whether root or test/ was passed."""
    raw = Path(viton_root).expanduser().resolve()
    if not raw.exists():
        raise FileNotFoundError(f"VITON-HD path does not exist: {raw}")

    notes: List[str] = []
    if (raw / "image").is_dir() and (raw / "cloth").is_dir():
        test_dir = raw
        root_dir = raw.parent if raw.name.lower() == "test" else raw
    elif (raw / "test" / "image").is_dir() and (raw / "test" / "cloth").is_dir():
        root_dir = raw
        test_dir = raw / "test"
    else:
        # Check one level down for nested archives (e.g. zalando-hd-resized/)
        found_test = None
        for child in sorted(raw.iterdir()):
            if not child.is_dir():
                continue
            if (child / "image").is_dir() and (child / "cloth").is_dir():
                found_test = child
                root_dir = child.parent
                break
            if (child / "test" / "image").is_dir() and (child / "test" / "cloth").is_dir():
                found_test = child / "test"
                root_dir = child
                break
        if found_test is None:
            raise FileNotFoundError(
                f"Expected 'image/' and 'cloth/' inside '{raw}' or '{raw / 'test'}'."
            )
        test_dir = found_test
        notes.append(f"Auto-detected nested VITON-HD test directory at {test_dir}")

    image_dir = test_dir / "image"
    cloth_dir = test_dir / "cloth"
    agnostic_mask_dir = _first_existing_dir(
        [test_dir], ("agnostic-mask", "agnostic_mask", "image-mask")
    )
    densepose_dir = _first_existing_dir(
        [test_dir], ("image-densepose", "densepose", "image_densepose")
    )
    openpose_img_dir = _first_existing_dir([test_dir], ("openpose_img", "openpose-img"))
    openpose_json_dir = _first_existing_dir([test_dir], ("openpose_json", "openpose-json"))
    parse_dir = _first_existing_dir([test_dir], ("image-parse-v3", "image-parse-agnostic-v3.2"))

    pairs_txt_path = _first_existing_file(
        [
            test_dir / "test_pairs.txt",
            root_dir / "test_pairs.txt",
            test_dir.parent / "test_pairs.txt",
        ]
    )

    tagged_candidates = [
        test_dir / "vitonhd_test_tagged.json",
        root_dir / "vitonhd_test_tagged.json",
        test_dir.parent / "vitonhd_test_tagged.json",
    ]
    if idm_vton_dir:
        tagged_candidates.append(Path(idm_vton_dir).expanduser() / "vitonhd_test_tagged.json")
    for default_idm in (Path("./IDM-VTON"), Path("/content/IDM-VTON")):
        tagged_candidates.append(default_idm / "vitonhd_test_tagged.json")

    tagged_json_path = _first_existing_file(tagged_candidates)

    if agnostic_mask_dir is None:
        notes.append(
            "No precomputed 'agnostic-mask/' folder found; IDM-VTON auto-masking (SCHP + OpenPose) will be used."
        )
    if densepose_dir is None:
        notes.append(
            "No precomputed 'image-densepose/' folder found; IDM-VTON auto DensePose will be used."
        )

    return VitonHDLayout(
        root_dir=root_dir,
        test_dir=test_dir,
        image_dir=image_dir,
        cloth_dir=cloth_dir,
        agnostic_mask_dir=agnostic_mask_dir,
        densepose_dir=densepose_dir,
        openpose_img_dir=openpose_img_dir,
        openpose_json_dir=openpose_json_dir,
        parse_dir=parse_dir,
        pairs_txt_path=pairs_txt_path,
        tagged_json_path=tagged_json_path,
        notes=notes,
    )


def load_tagged_annotations(tagged_json_path: Optional[Path]) -> Dict[str, Dict[str, object]]:
    """Parse `vitonhd_test_tagged.json` into a lookup keyed by filename.

    Supports both the official IDM-VTON format `{"data": [{"file_name": ..., "tag_info": ...}]}`
    and flat list formats.
    """
    if tagged_json_path is None or not tagged_json_path.is_file():
        return {}

    with open(tagged_json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    records = []
    if isinstance(raw, dict):
        for val in raw.values():
            if isinstance(val, list):
                records.extend(val)
    elif isinstance(raw, list):
        records = raw

    annotations: Dict[str, Dict[str, object]] = {}
    for elem in records:
        if not isinstance(elem, dict):
            continue
        fname = elem.get("file_name") or elem.get("cloth") or elem.get("person")
        if not fname:
            continue
        fname = os.path.basename(str(fname))
        tag_map: Dict[str, str] = {}
        for tag in elem.get("tag_info", []) or []:
            if isinstance(tag, dict) and tag.get("tag_name") and tag.get("tag_category"):
                tag_map[str(tag["tag_name"])] = str(tag["tag_category"])
        annotations[fname] = {
            "category_name": elem.get("category_name"),
            "tags": tag_map,
        }
    return annotations


def load_viton_pairs(
    layout: VitonHDLayout,
) -> Tuple[List[Tuple[str, str, Optional[str]]], str]:
    """Load `(person_filename, paired_cloth_filename, unpaired_cloth_filename)` entries.

    Returns `(entries, source_description)` filtered to files that exist on disk.
    """
    entries: List[Tuple[str, str, Optional[str]]] = []
    source = ""

    # 1. Official VITON-HD `test_pairs.txt` (each line: `<person_img> <unpaired_cloth_img>`)
    if layout.pairs_txt_path is not None:
        source = f"test_pairs.txt ({layout.pairs_txt_path})"
        with open(layout.pairs_txt_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    person_fn = os.path.basename(parts[0])
                    unpaired_fn = os.path.basename(parts[1])
                    paired_fn = person_fn if (layout.cloth_dir / person_fn).is_file() else unpaired_fn
                    if (layout.image_dir / person_fn).is_file() and (layout.cloth_dir / paired_fn).is_file():
                        u_valid = unpaired_fn if (layout.cloth_dir / unpaired_fn).is_file() else None
                        entries.append((person_fn, paired_fn, u_valid))
        if entries:
            return entries, source

    # 2. `vitonhd_test_tagged.json` (IDM-VTON dict schema or list schema)
    if layout.tagged_json_path is not None:
        source = f"vitonhd_test_tagged.json ({layout.tagged_json_path})"
        with open(layout.tagged_json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        items = []
        if isinstance(raw, dict):
            for val in raw.values():
                if isinstance(val, list):
                    items.extend(val)
        elif isinstance(raw, list):
            items = raw

        for item in items:
            person_fn = None
            cloth_fn = None
            if isinstance(item, dict):
                if "file_name" in item:
                    person_fn = os.path.basename(str(item["file_name"]))
                    cloth_fn = person_fn
                elif "person" in item and "cloth" in item:
                    person_fn = os.path.basename(str(item["person"]))
                    cloth_fn = os.path.basename(str(item["cloth"]))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                person_fn = os.path.basename(str(item[0]))
                cloth_fn = os.path.basename(str(item[1]))

            if (
                person_fn
                and cloth_fn
                and (layout.image_dir / person_fn).is_file()
                and (layout.cloth_dir / cloth_fn).is_file()
            ):
                entries.append((person_fn, cloth_fn, None))

        if entries:
            return entries, source

    # 3. Fallback: direct intersection of `image/` and `cloth/`
    source = f"directory intersection ({layout.image_dir} & {layout.cloth_dir})"
    image_files = {
        p.name for p in layout.image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }
    cloth_files = {
        p.name for p in layout.cloth_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }
    common = sorted(image_files & cloth_files)
    for fn in common:
        entries.append((fn, fn, None))

    if not entries:
        # Pair sorted images and cloths positionally if filenames differ
        sorted_imgs = sorted(image_files)
        sorted_cloths = sorted(cloth_files)
        for im_fn, c_fn in zip(sorted_imgs, sorted_cloths):
            entries.append((im_fn, c_fn, None))

    return entries, source
