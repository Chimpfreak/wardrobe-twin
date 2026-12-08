"""CPU unit & smoke tests for Wardrobe Twin's Checkpoint 1 pipeline.

Verifies:
1. VITON-HD layout auto-detection across `test_pairs.txt`, IDM-VTON's real
   `{"data": [{"file_name": ...}]}` `vitonhd_test_tagged.json`, and folder fallback.
2. Deterministic `prepare_data.py` split locking (60 paired + 10 unpaired cases,
   reproducible perturbed raw crops, preview grid).
3. `baseline_infer.py` telemetry logging (`telemetry.json`, `telemetry_summary.json`,
   `comparison_grid.png`) in opt-in `--mock` mode for paired & unpaired runs.
4. `app_gradio.py` privacy/consent guardrail (rejects unconsented save & try-on,
   succeeds when consent is confirmed).
5. `idm_vton_runner.py` path resolution & checkpoint stub validation.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

import app_gradio
from baseline_infer import run_baseline
from idm_vton_runner import check_aux_checkpoints, make_mask_gray_preview, pil_to_binary_mask
from prepare_data import make_perturbed_raw_crop, prepare_benchmark
from viton_utils import load_tagged_annotations, load_viton_pairs, resolve_viton_layout


def _make_synthetic_viton(root: Path, n: int = 12, with_pairs_txt: bool = True, with_tagged_json: bool = True):
    test_dir = root / "test"
    for sub in ("image", "cloth", "agnostic-mask", "image-densepose"):
        (test_dir / sub).mkdir(parents=True, exist_ok=True)

    tagged_records = []
    pair_lines = []
    for i in range(n):
        fname = f"{i:05d}_00.jpg"
        stem = Path(fname).stem

        # Distinct colored synthetic person & cloth images
        person = Image.new("RGB", (192, 256), color=(180, (i * 20) % 255, 200))
        cloth = Image.new("RGB", (192, 256), color=((i * 35) % 255, 120, 90))
        mask = Image.new("L", (192, 256), color=0)
        mask_arr = np.zeros((256, 192), dtype=np.uint8)
        mask_arr[60:180, 40:150] = 255
        mask = Image.fromarray(mask_arr, mode="L")
        densepose = Image.new("RGB", (192, 256), color=(30, 80, (i * 15) % 255))

        person.save(test_dir / "image" / fname)
        cloth.save(test_dir / "cloth" / fname)
        mask.save(test_dir / "agnostic-mask" / f"{stem}_mask.png")
        densepose.save(test_dir / "image-densepose" / fname)

        next_fname = f"{(i + 1) % n:05d}_00.jpg"
        pair_lines.append(f"{fname} {next_fname}\n")
        tagged_records.append(
            {
                "file_name": fname,
                "category_name": "TOPS",
                "tag_info": [
                    {"tag_name": "item", "tag_category": "T-shirts"},
                    {"tag_name": "colors", "tag_category": "Navy"},
                ],
            }
        )

    if with_pairs_txt:
        (root / "test_pairs.txt").write_text("".join(pair_lines), encoding="utf-8")
    if with_tagged_json:
        (test_dir / "vitonhd_test_tagged.json").write_text(
            json.dumps({"data": tagged_records}), encoding="utf-8"
        )
    return root, test_dir


class TestWardrobeTwinCheckpoint1(unittest.TestCase):
    def test_viton_layout_autodetection_and_tagged_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, test_dir = _make_synthetic_viton(Path(tmp), n=8, with_pairs_txt=False, with_tagged_json=True)
            # Passing parent root should resolve test_dir automatically
            layout_from_root = resolve_viton_layout(str(root))
            layout_from_test = resolve_viton_layout(str(test_dir))
            self.assertEqual(layout_from_root.test_dir, layout_from_test.test_dir)

            pairs, source = load_viton_pairs(layout_from_root)
            self.assertIn("vitonhd_test_tagged.json", source)
            self.assertEqual(len(pairs), 8)

            tags = load_tagged_annotations(layout_from_root.tagged_json_path)
            self.assertEqual(tags["00000_00.jpg"]["tags"]["item"], "T-shirts")

    def test_prepare_data_reproducible_and_unpaired_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = _make_synthetic_viton(Path(tmp) / "viton", n=15)
            out1 = Path(tmp) / "prep1"
            out2 = Path(tmp) / "prep2"

            locked1 = prepare_benchmark(str(root), out_dir=str(out1), num_cases=12, unpaired_cases=5, seed=42)
            locked2 = prepare_benchmark(str(root), out_dir=str(out2), num_cases=12, unpaired_cases=5, seed=42)

            self.assertEqual(locked1["num_cases"], 12)
            self.assertEqual(locked1["num_unpaired_cases"], 5)
            self.assertEqual(locked1["precomputed_masks_found"], 12)
            self.assertEqual(locked1["precomputed_densepose_found"], 12)

            # Unpaired swap check must pair with a different garment
            for case in locked1["unpaired_check_cases"]:
                self.assertNotEqual(case["paired_cloth"], case["unpaired_cloth"])
                self.assertTrue(Path(case["unpaired_raw_crop_path"]).is_file())

            # Reproducibility check: byte-identical perturbed raw crops for same seed
            crop1 = np.array(Image.open(locked1["paired_cases"][0]["raw_crop_path"]))
            crop2 = np.array(Image.open(locked2["paired_cases"][0]["raw_crop_path"]))
            self.assertTrue(np.array_equal(crop1, crop2))
            self.assertTrue((out1 / "preview_grid.png").is_file())

    def test_baseline_infer_mock_both_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = _make_synthetic_viton(Path(tmp) / "viton", n=10)
            prep_dir = Path(tmp) / "prep"
            out_dir = Path(tmp) / "outputs"

            prepare_benchmark(str(root), out_dir=str(prep_dir), num_cases=6, unpaired_cases=3, seed=42)
            summary = run_baseline(
                viton_root=None,  # Verify manifest auto-resolves viton_test_dir
                manifest_path=str(prep_dir / "locked_benchmark_60.json"),
                out_dir=str(out_dir),
                mode="both",
                steps=10,
                seed=42,
                width=192,
                height=256,
                limit=2,
                mock=True,
            )

            self.assertEqual(summary["backend"], "mock")
            self.assertEqual(summary["num_cases"], 4)  # 2 paired + 2 unpaired
            self.assertTrue((out_dir / "telemetry.json").is_file())
            self.assertTrue((out_dir / "telemetry_summary.json").is_file())
            self.assertTrue((out_dir / "comparison_grid.png").is_file())

            records = json.loads((out_dir / "telemetry.json").read_text(encoding="utf-8"))
            self.assertEqual(len(records), 4)
            self.assertEqual(records[0]["mask_source"], "viton_hd")
            self.assertEqual(records[0]["pose_source"], "viton_hd")

    def test_gradio_consent_guardrail_and_mock_tryon(self):
        app_gradio.CATALOG.clear()
        app_gradio.RUNNER = None
        app_gradio.RUNNER_CONFIG["mock"] = True

        garment = Image.new("RGB", (192, 256), color=(40, 90, 160))
        person = Image.new("RGB", (192, 256), color=(210, 190, 175))

        # 1. Saving without consent must be rejected
        _, gallery, msg = app_gradio.save_garment(garment, "Navy Shirt", False, consent=False)
        self.assertIn("Rejected", msg)
        self.assertEqual(len(app_gradio.CATALOG), 0)
        self.assertEqual(len(gallery), 0)

        # 2. Saving with consent succeeds
        _, gallery, msg = app_gradio.save_garment(garment, "Navy Shirt", True, consent=True)
        self.assertIn("Saved", msg)
        self.assertEqual(len(app_gradio.CATALOG), 1)
        self.assertEqual(len(gallery), 1)

        # 3. Inference without consent raises gr.Error
        with self.assertRaises(gr.Error):
            app_gradio.generate_preview(person, "0: Navy Shirt (raw crop)", "upper body garment", False, 20, 2.0, 42, False)

        # 4. Inference with consent succeeds and returns output + masked preview + telemetry
        out_img, masked_img, status, telemetry = app_gradio.generate_preview(
            person, "0: Navy Shirt (raw crop)", "upper body garment", True, 20, 2.0, 42, False
        )
        self.assertIsInstance(out_img, Image.Image)
        self.assertIsInstance(masked_img, Image.Image)
        self.assertIn("Generated preview", status)
        self.assertIn("Backend: mock", telemetry)

        app_gradio.clear_catalog()
        self.assertEqual(len(app_gradio.CATALOG), 0)

    def test_checkpoint_stub_detection_and_mask_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp) / "IDM-VTON"
            # Create tiny ~30-byte stubs like the upstream git repo
            for rel in (
                "ckpt/densepose/model_final_162be9.pkl",
                "ckpt/humanparsing/parsing_atr.onnx",
                "ckpt/humanparsing/parsing_lip.onnx",
                "ckpt/openpose/ckpts/body_pose_model.pth",
            ):
                p = fake_repo / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("stub placeholder", encoding="utf-8")

            status = check_aux_checkpoints(fake_repo)
            self.assertTrue(all(not ok for ok in status.values()))

            # Mask helpers
            mask = pil_to_binary_mask(Image.new("RGB", (64, 64), color=(200, 200, 200)))
            self.assertEqual(mask.mode, "L")
            self.assertEqual(set(np.unique(np.array(mask))), {255})
            preview = make_mask_gray_preview(Image.new("RGB", (64, 64), color=(10, 20, 30)), mask)
            self.assertEqual(preview.size, (64, 64))

    def test_recursive_drive_discovery_and_zip_extraction(self):
        import zipfile
        from viton_utils import discover_viton_root, extract_viton_test_from_zip, find_viton_archives

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "datasets"
            nested_viton = base / "Aniket's drive" / "zalando-hd-resized"
            # Create BOTH train/ and test/ to ensure test/ is preferred over train/
            for split in ("train", "test"):
                for sub in ("image", "cloth"):
                    (nested_viton / split / sub).mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64)).save(nested_viton / "test" / "image" / "00001_00.jpg")
            Image.new("RGB", (64, 64)).save(nested_viton / "test" / "cloth" / "00001_00.jpg")

            # Passing non-existent sibling path base/VITON-HD should recursively find nested test/
            discovered = discover_viton_root(str(base / "VITON-HD"))
            self.assertEqual(discovered.resolve(), (nested_viton / "test").resolve())

            # Test zip archive discovery & selective test/ extraction (skipping train/)
            zip_dir = Path(tmp) / "zip_drive" / "Shared"
            zip_dir.mkdir(parents=True, exist_ok=True)
            zpath = zip_dir / "zalando-hd-resized.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("zalando-hd-resized/train/image/99999_00.jpg", b"traindata")
                zf.write(nested_viton / "test" / "image" / "00001_00.jpg", "zalando-hd-resized/test/image/00001_00.jpg")
                zf.write(nested_viton / "test" / "cloth" / "00001_00.jpg", "zalando-hd-resized/test/cloth/00001_00.jpg")
                zf.writestr("zalando-hd-resized/test_pairs.txt", "00001_00.jpg 00001_00.jpg\n")

            archives = find_viton_archives([str(Path(tmp) / "zip_drive")])
            self.assertEqual(len(archives), 1)

            extracted_root = extract_viton_test_from_zip(archives[0], Path(tmp) / "extracted")
            self.assertTrue((extracted_root / "image" / "00001_00.jpg").is_file())
            self.assertFalse((Path(tmp) / "extracted" / "zalando-hd-resized" / "train").exists())


if __name__ == "__main__":
    unittest.main()
