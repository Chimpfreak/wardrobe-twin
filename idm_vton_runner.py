"""Real yisol/IDM-VTON inference engine shared by baseline_infer.py and app_gradio.py.

Handles:
- Automatic resolution of the cloned `yisol/IDM-VTON` repository (`IDM_VTON_DIR`)
- Automatic verification & download of the 4 auxiliary preprocessing checkpoints
  from `https://huggingface.co/spaces/yisol/IDM-VTON` (replacing the ~30-byte stub
  files shipped in the git repo)
- Direct use of precomputed VITON-HD `agnostic-mask/` and `image-densepose/` inputs
  for controlled benchmark runs, with seamless fallback to automatic SCHP Human
  Parsing + OpenPose masking and cached DensePose inference for arbitrary uploads
- Low-VRAM support (VAE slicing + temporary CPU placement for CLIP text encoders
  and preprocessors) so SDXL IDM-VTON runs reliably on a 15 GB Colab T4 GPU
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

DEFAULT_NEGATIVE_PROMPT = "monochrome, lowres, bad anatomy, worst quality, low quality"
DEFAULT_MODEL_ID = "yisol/IDM-VTON"
MIN_VALID_CKPT_BYTES = 100_000  # Git repo ships ~25-31 byte stub files

AUX_CHECKPOINTS = (
    "ckpt/densepose/model_final_162be9.pkl",
    "ckpt/humanparsing/parsing_atr.onnx",
    "ckpt/humanparsing/parsing_lip.onnx",
    "ckpt/openpose/ckpts/body_pose_model.pth",
)


@dataclass
class TryOnResult:
    """Output bundle from a single virtual try-on inference call."""

    output_image: Image.Image
    mask_image: Image.Image
    mask_gray_image: Image.Image
    pose_image: Optional[Image.Image]
    mask_source: str
    pose_source: str
    latency_sec: float
    peak_vram_mb: float
    backend: str


def resolve_idm_vton_dir(explicit_dir: Optional[str] = None) -> Path:
    """Locate the cloned `yisol/IDM-VTON` repository."""
    candidates = []
    if explicit_dir:
        candidates.append(explicit_dir)
    if os.environ.get("IDM_VTON_DIR"):
        candidates.append(os.environ["IDM_VTON_DIR"])
    candidates.extend(
        [
            "./IDM-VTON",
            "../IDM-VTON",
            "/content/IDM-VTON",
            str(Path(__file__).resolve().parent / "IDM-VTON"),
        ]
    )

    for raw in candidates:
        p = Path(raw).expanduser().resolve()
        if (p / "src" / "tryon_pipeline.py").is_file():
            return p

    raise FileNotFoundError(
        "Could not locate cloned yisol/IDM-VTON repository (expected src/tryon_pipeline.py). "
        "Run `git clone https://github.com/yisol/IDM-VTON.git` and pass --idm_vton_dir or set IDM_VTON_DIR."
    )


def check_aux_checkpoints(idm_vton_dir: Path) -> Dict[str, bool]:
    """Return a dict mapping each auxiliary checkpoint relative path to whether it is valid."""
    status: Dict[str, bool] = {}
    for rel in AUX_CHECKPOINTS:
        full = idm_vton_dir / rel
        status[rel] = full.is_file() and full.stat().st_size > MIN_VALID_CKPT_BYTES
    return status


def ensure_aux_checkpoints(idm_vton_dir: Path, download: bool = True) -> Dict[str, Path]:
    """Ensure DensePose, SCHP human parsing, and OpenPose checkpoints exist and are non-stub."""
    status = check_aux_checkpoints(idm_vton_dir)
    resolved: Dict[str, Path] = {}

    missing = [rel for rel, ok in status.items() if not ok]
    if missing and not download:
        raise FileNotFoundError(
            "Missing or stub IDM-VTON auxiliary checkpoints: "
            + ", ".join(missing)
            + ". Download them from https://huggingface.co/spaces/yisol/IDM-VTON/tree/main/ckpt "
            "or pass auto_download_ckpts=True."
        )

    if missing:
        from huggingface_hub import hf_hub_download

        for rel in missing:
            target = idm_vton_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            print(f"[IDM-VTON] Downloading {rel} from Hugging Face Space yisol/IDM-VTON ...")
            downloaded = hf_hub_download(
                repo_id="yisol/IDM-VTON",
                repo_type="space",
                filename=rel,
            )
            shutil.copy2(downloaded, target)

    for rel in AUX_CHECKPOINTS:
        full = idm_vton_dir / rel
        if not full.is_file() or full.stat().st_size <= MIN_VALID_CKPT_BYTES:
            raise RuntimeError(f"Checkpoint failed size validation after download: {full}")
        resolved[rel] = full
    return resolved


def pil_to_binary_mask(pil_image: Image.Image, threshold: int = 127) -> Image.Image:
    """Convert a mask image to a crisp single-channel binary PIL image (0 or 255)."""
    gray = np.array(pil_image.convert("L"))
    binary = ((gray > threshold).astype(np.uint8)) * 255
    return Image.fromarray(binary, mode="L")


def make_mask_gray_preview(person_img: Image.Image, mask_img: Image.Image) -> Image.Image:
    """Visualize the masked upper-body region in gray (matches official IDM-VTON Gradio preview)."""
    person_rgb = np.array(person_img.convert("RGB"), dtype=np.float32) / 255.0
    mask_l = np.array(mask_img.convert("L").resize(person_img.size, Image.NEAREST), dtype=np.float32) / 255.0
    keep = (mask_l < 0.5)[..., None]
    gray = np.full_like(person_rgb, 0.5)
    blended = np.where(keep, person_rgb, gray)
    return Image.fromarray(np.clip(blended * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def center_crop_3x4(pil_img: Image.Image) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """Center-crop an image to a 3:4 aspect ratio (768x1024) and return `(cropped, box)`."""
    w, h = pil_img.size
    target_w = int(min(w, h * (3.0 / 4.0)))
    target_h = int(min(h, w * (4.0 / 3.0)))
    left = int((w - target_w) / 2)
    top = int((h - target_h) / 2)
    right = left + target_w
    bottom = top + target_h
    return pil_img.crop((left, top, right, bottom)), (left, top, right, bottom)


class IDMVTONRunner:
    """Production wrapper around `yisol/IDM-VTON` with lazy loading and low-VRAM support."""

    def __init__(
        self,
        idm_vton_dir: Optional[str] = None,
        model_id: str = DEFAULT_MODEL_ID,
        device: Optional[str] = None,
        low_vram: Optional[bool] = None,
        auto_download_ckpts: bool = True,
    ):
        import torch

        self.idm_vton_dir = resolve_idm_vton_dir(idm_vton_dir)
        self.model_id = model_id
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.is_cuda = self.device.startswith("cuda")
        self.dtype = torch.float16 if self.is_cuda else torch.float32
        self.auto_download_ckpts = auto_download_ckpts

        if low_vram is None:
            if self.is_cuda:
                total_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024**3)
                # Enable low_vram automatically on <=16.5 GB GPUs (e.g., Colab T4 15 GB)
                self.low_vram = total_gb <= 16.5
            else:
                self.low_vram = False
        else:
            self.low_vram = low_vram

        self.pipe = None
        self._parsing_model = None
        self._openpose_model = None
        self._get_mask_location = None
        self._densepose_bundle = None
        self._sys_paths_added = False

    def _add_repo_to_sys_path(self) -> None:
        if self._sys_paths_added:
            return
        repo_str = str(self.idm_vton_dir)
        gradio_str = str(self.idm_vton_dir / "gradio_demo")
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        # Append gradio_demo (after site-packages) so a Python-matched detectron2
        # install takes precedence over IDM-VTON's bundled cpython-39 detectron2.
        if gradio_str not in sys.path:
            sys.path.append(gradio_str)
        self._sys_paths_added = True

    def load_pipeline(self) -> None:
        """Load the SDXL IDM-VTON TryonPipeline weights from Hugging Face."""
        if self.pipe is not None:
            return

        import torch
        from diffusers import AutoencoderKL, DDPMScheduler
        from transformers import (
            AutoTokenizer,
            CLIPImageProcessor,
            CLIPTextModel,
            CLIPTextModelWithProjection,
            CLIPVisionModelWithProjection,
        )

        self._add_repo_to_sys_path()
        from src.tryon_pipeline import StableDiffusionXLInpaintPipeline as TryonPipeline
        from src.unet_hacked_garmnet import UNet2DConditionModel as UNet2DConditionModel_ref
        from src.unet_hacked_tryon import UNet2DConditionModel

        print(
            f"[IDM-VTON] Loading pipeline '{self.model_id}' on {self.device} "
            f"(dtype={self.dtype}, low_vram={self.low_vram}) ..."
        )

        unet = UNet2DConditionModel.from_pretrained(
            self.model_id, subfolder="unet", torch_dtype=self.dtype
        )
        unet_encoder = UNet2DConditionModel_ref.from_pretrained(
            self.model_id, subfolder="unet_encoder", torch_dtype=self.dtype
        )
        vae = AutoencoderKL.from_pretrained(
            self.model_id, subfolder="vae", torch_dtype=self.dtype
        )
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            self.model_id, subfolder="image_encoder", torch_dtype=self.dtype
        )
        text_encoder_one = CLIPTextModel.from_pretrained(
            self.model_id, subfolder="text_encoder", torch_dtype=self.dtype
        )
        text_encoder_two = CLIPTextModelWithProjection.from_pretrained(
            self.model_id, subfolder="text_encoder_2", torch_dtype=self.dtype
        )
        tokenizer_one = AutoTokenizer.from_pretrained(
            self.model_id, subfolder="tokenizer", revision=None, use_fast=False
        )
        tokenizer_two = AutoTokenizer.from_pretrained(
            self.model_id, subfolder="tokenizer_2", revision=None, use_fast=False
        )
        noise_scheduler = DDPMScheduler.from_pretrained(self.model_id, subfolder="scheduler")

        for mod in (unet, unet_encoder, vae, image_encoder, text_encoder_one, text_encoder_two):
            mod.requires_grad_(False)
            mod.eval()

        pipe = TryonPipeline.from_pretrained(
            self.model_id,
            unet=unet,
            vae=vae,
            feature_extractor=CLIPImageProcessor(),
            text_encoder=text_encoder_one,
            text_encoder_2=text_encoder_two,
            tokenizer=tokenizer_one,
            tokenizer_2=tokenizer_two,
            scheduler=noise_scheduler,
            image_encoder=image_encoder,
            unet_encoder=unet_encoder,
            torch_dtype=self.dtype,
        )
        pipe.unet_encoder = unet_encoder

        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()

        if self.is_cuda and self.low_vram:
            # Keep heavy diffusion submodules on GPU, offload text encoders until prompt encoding
            pipe.unet.to(self.device)
            pipe.unet_encoder.to(self.device)
            pipe.vae.to(self.device)
            pipe.image_encoder.to(self.device)
            pipe.text_encoder.to("cpu")
            pipe.text_encoder_2.to("cpu")
        else:
            pipe.to(self.device)
            pipe.unet_encoder.to(self.device)

        self.pipe = pipe
        print("[IDM-VTON] Pipeline ready.")

    def _ensure_mask_preprocessors(self) -> None:
        if self._parsing_model is not None and self._openpose_model is not None:
            return
        ensure_aux_checkpoints(self.idm_vton_dir, download=self.auto_download_ckpts)
        self._add_repo_to_sys_path()

        from preprocess.humanparsing.run_parsing import Parsing
        from preprocess.openpose.run_openpose import OpenPose
        from utils_mask import get_mask_location

        gpu_id = 0
        if self.is_cuda and ":" in self.device:
            gpu_id = int(self.device.split(":")[1])

        self._parsing_model = Parsing(gpu_id)
        self._openpose_model = OpenPose(gpu_id)
        self._get_mask_location = get_mask_location

    def _ensure_densepose_predictor(self) -> None:
        if self._densepose_bundle is not None:
            return
        ensure_aux_checkpoints(self.idm_vton_dir, download=self.auto_download_ckpts)
        self._add_repo_to_sys_path()

        import apply_net
        from detectron2.engine.defaults import DefaultPredictor

        cfg_path = str(self.idm_vton_dir / "configs" / "densepose_rcnn_R_50_FPN_s1x.yaml")
        model_path = str(self.idm_vton_dir / "ckpt" / "densepose" / "model_final_162be9.pkl")
        dp_device = "cuda" if (self.is_cuda and not self.low_vram) else "cpu"

        dp_args = apply_net.create_argument_parser().parse_args(
            ("show", cfg_path, model_path, "dp_segm", "-v", "--opts", "MODEL.DEVICE", dp_device)
        )
        cfg = apply_net.ShowAction.setup_config(dp_args.cfg, dp_args.model, dp_args, [])
        predictor = DefaultPredictor(cfg)
        context = apply_net.ShowAction.create_context(dp_args, cfg)
        self._densepose_bundle = (apply_net.ShowAction, predictor, context)

    def _generate_auto_mask(self, human_img: Image.Image, width: int, height: int) -> Image.Image:
        import torch

        self._ensure_mask_preprocessors()
        small = human_img.resize((384, 512), Image.BILINEAR)
        body_model = self._openpose_model.preprocessor.body_estimation.model

        if self.is_cuda:
            body_model.to(self.device)
        keypoints = self._openpose_model(small)
        if self.is_cuda and self.low_vram:
            body_model.to("cpu")
            torch.cuda.empty_cache()

        model_parse, _ = self._parsing_model(small)
        mask, _ = self._get_mask_location("hd", "upper_body", model_parse, keypoints)
        return pil_to_binary_mask(mask.resize((width, height), Image.NEAREST))

    def _generate_auto_densepose(self, human_img: Image.Image, width: int, height: int) -> Image.Image:
        import torch

        self._ensure_densepose_predictor()
        self._add_repo_to_sys_path()
        from detectron2.data.detection_utils import _apply_exif_orientation, convert_PIL_to_numpy

        show_action, predictor, context = self._densepose_bundle
        human_small = _apply_exif_orientation(human_img.resize((384, 512), Image.BILINEAR))
        human_bgr = convert_PIL_to_numpy(human_small, format="BGR")
        with torch.no_grad():
            outputs = predictor(human_bgr)["instances"]
            pose_bgr = show_action.execute_on_outputs(context, {"image": human_bgr}, outputs)
        pose_rgb = pose_bgr[:, :, ::-1]
        return Image.fromarray(pose_rgb, mode="RGB").resize((width, height), Image.BILINEAR)

    def _encode_prompts(
        self,
        garment_caption: str,
        negative_prompt: str,
    ):
        import torch

        pipe = self.pipe
        if self.is_cuda and self.low_vram:
            pipe.text_encoder.to(self.device)
            pipe.text_encoder_2.to(self.device)

        try:
            with torch.inference_mode():
                (
                    prompt_embeds,
                    negative_prompt_embeds,
                    pooled_prompt_embeds,
                    negative_pooled_prompt_embeds,
                ) = pipe.encode_prompt(
                    prompt=f"model is wearing {garment_caption}",
                    device=self.device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=True,
                    negative_prompt=negative_prompt,
                )
                (
                    prompt_embeds_c,
                    _,
                    _,
                    _,
                ) = pipe.encode_prompt(
                    prompt=[f"a photo of {garment_caption}"],
                    device=self.device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=False,
                    negative_prompt=[negative_prompt],
                )
        finally:
            if self.is_cuda and self.low_vram:
                pipe.text_encoder.to("cpu")
                pipe.text_encoder_2.to("cpu")
                torch.cuda.empty_cache()

        return (
            prompt_embeds.to(self.device, self.dtype),
            negative_prompt_embeds.to(self.device, self.dtype),
            pooled_prompt_embeds.to(self.device, self.dtype),
            negative_pooled_prompt_embeds.to(self.device, self.dtype),
            prompt_embeds_c.to(self.device, self.dtype),
        )

    def infer(
        self,
        person_img: Image.Image,
        cloth_img: Image.Image,
        caption: str = "upper body garment",
        mask_img: Optional[Image.Image] = None,
        pose_img: Optional[Image.Image] = None,
        num_inference_steps: int = 20,
        guidance_scale: float = 2.0,
        seed: int = 42,
        width: int = 768,
        height: int = 1024,
        auto_crop: bool = False,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    ) -> TryOnResult:
        """Run end-to-end IDM-VTON inference with latency and peak CUDA VRAM logging."""
        import torch
        from torchvision import transforms

        self.load_pipeline()

        if self.is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.manual_seed_all(seed)
        torch.manual_seed(seed)

        t0 = time.perf_counter()

        human_orig = person_img.convert("RGB")
        crop_box = None
        if auto_crop:
            cropped, crop_box = center_crop_3x4(human_orig)
            crop_size = cropped.size
            human_resized = cropped.resize((width, height), Image.BILINEAR)
        else:
            human_resized = human_orig.resize((width, height), Image.BILINEAR)

        garm_resized = cloth_img.convert("RGB").resize((width, height), Image.BILINEAR)

        if mask_img is not None:
            mask_pil = pil_to_binary_mask(mask_img.resize((width, height), Image.NEAREST))
            mask_source = "viton_hd"
        else:
            mask_pil = self._generate_auto_mask(human_resized, width=width, height=height)
            mask_source = "auto_schp_openpose"

        if pose_img is not None:
            pose_pil = pose_img.convert("RGB").resize((width, height), Image.BILINEAR)
            pose_source = "viton_hd"
        else:
            pose_pil = self._generate_auto_densepose(human_resized, width=width, height=height)
            pose_source = "auto_densepose"

        mask_gray_pil = make_mask_gray_preview(human_resized, mask_pil)

        tensor_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

        (
            prompt_embeds,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
            prompt_embeds_c,
        ) = self._encode_prompts(caption, negative_prompt)

        pose_tensor = tensor_transform(pose_pil).unsqueeze(0).to(self.device, self.dtype)
        garm_tensor = tensor_transform(garm_resized).unsqueeze(0).to(self.device, self.dtype)
        generator = torch.Generator(self.device).manual_seed(seed) if seed is not None else None

        autocast_ctx = (
            torch.amp.autocast("cuda", dtype=self.dtype)
            if self.is_cuda
            else _NullContext()
        )

        with torch.inference_mode(), autocast_ctx:
            images = self.pipe(
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                pooled_prompt_embeds=pooled_prompt_embeds,
                negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
                num_inference_steps=int(num_inference_steps),
                generator=generator,
                strength=1.0,
                pose_img=pose_tensor,
                text_embeds_cloth=prompt_embeds_c,
                cloth=garm_tensor,
                mask_image=mask_pil,
                image=human_resized,
                height=height,
                width=width,
                ip_adapter_image=garm_resized,
                guidance_scale=float(guidance_scale),
            )[0]

        out_img = images[0]
        if auto_crop and crop_box is not None:
            pasted = human_orig.copy()
            pasted.paste(out_img.resize(crop_size, Image.BILINEAR), (crop_box[0], crop_box[1]))
            out_img = pasted

        if self.is_cuda:
            torch.cuda.synchronize(self.device)
            peak_vram_mb = torch.cuda.max_memory_allocated(self.device) / (1024**2)
        else:
            peak_vram_mb = 0.0

        elapsed = time.perf_counter() - t0
        return TryOnResult(
            output_image=out_img,
            mask_image=mask_pil,
            mask_gray_image=mask_gray_pil,
            pose_image=pose_pil,
            mask_source=mask_source,
            pose_source=pose_source,
            latency_sec=elapsed,
            peak_vram_mb=peak_vram_mb,
            backend="idm_vton",
        )


class HFSpaceIDMVTONRunner:
    """Runs real `yisol/IDM-VTON` inference remotely on Hugging Face ZeroGPU (A10G).

    Requires zero local GPU, zero detectron2 compilation, and zero local model weights.
    Uses `gradio_client` against the official `yisol/IDM-VTON` Space (`/tryon` endpoint).
    """

    def __init__(
        self,
        space_id: str = DEFAULT_MODEL_ID,
        hf_token: Optional[str] = None,
    ):
        self.space_id = space_id
        self.hf_token = hf_token or os.environ.get("HF_TOKEN")
        self._client = None

    def load_pipeline(self) -> None:
        if self._client is not None:
            return
        from gradio_client import Client

        print(f"[IDM-VTON HF Space] Connecting to '{self.space_id}' (ZeroGPU A10G) ...")
        kwargs = {"httpx_kwargs": {"timeout": 120.0}}
        if self.hf_token:
            kwargs["hf_token"] = self.hf_token
        self._client = Client(self.space_id, **kwargs)
        print("[IDM-VTON HF Space] Connected.")

    def infer(
        self,
        person_img: Image.Image,
        cloth_img: Image.Image,
        caption: str = "upper body garment",
        mask_img: Optional[Image.Image] = None,
        pose_img: Optional[Image.Image] = None,
        num_inference_steps: int = 20,
        guidance_scale: float = 2.0,
        seed: int = 42,
        width: int = 768,
        height: int = 1024,
        auto_crop: bool = False,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    ) -> TryOnResult:
        import tempfile
        from gradio_client import handle_file

        self.load_pipeline()
        steps_clamped = max(20, min(40, int(num_inference_steps)))
        t0 = time.perf_counter()

        with tempfile.TemporaryDirectory() as tmpdir:
            person_path = os.path.join(tmpdir, "person.png")
            cloth_path = os.path.join(tmpdir, "cloth.png")
            person_img.convert("RGB").save(person_path)
            cloth_img.convert("RGB").save(cloth_path)

            layers = []
            use_auto_mask = mask_img is None
            if mask_img is not None:
                mask_path = os.path.join(tmpdir, "mask.png")
                pil_to_binary_mask(mask_img).convert("RGB").save(mask_path)
                layers = [handle_file(mask_path)]

            last_err = None
            for attempt in range(2):
                try:
                    out_path, masked_path = self._client.predict(
                        dict={
                            "background": handle_file(person_path),
                            "layers": layers,
                            "composite": None,
                        },
                        garm_img=handle_file(cloth_path),
                        garment_des=str(caption),
                        is_checked=use_auto_mask,
                        is_checked_crop=bool(auto_crop),
                        denoise_steps=steps_clamped,
                        seed=int(seed),
                        api_name="/tryon",
                    )
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    if attempt == 0 and "timeout" in str(exc).lower():
                        print(f"[IDM-VTON HF Space] Transient timeout ({exc}); retrying once ...")
                        time.sleep(2.0)
                        continue
                    raise
            if last_err is not None:
                raise last_err

            with Image.open(out_path) as im:
                output_pil = im.convert("RGB")
            with Image.open(masked_path) as im:
                mask_gray_pil = im.convert("RGB")

        elapsed = time.perf_counter() - t0
        mask_pil = (
            pil_to_binary_mask(mask_img.resize(output_pil.size, Image.NEAREST))
            if mask_img is not None
            else Image.new("L", output_pil.size, color=0)
        )
        return TryOnResult(
            output_image=output_pil,
            mask_image=mask_pil,
            mask_gray_image=mask_gray_pil,
            pose_image=pose_img,
            mask_source="viton_hd" if mask_img is not None else "hf_space_auto_schp_openpose",
            pose_source="hf_space_auto_densepose",
            latency_sec=elapsed,
            peak_vram_mb=0.0,
            backend="hf_space_yisol_idm_vton",
        )


def create_runner(
    backend: str = "auto",
    idm_vton_dir: Optional[str] = None,
    low_vram: Optional[bool] = None,
    auto_download_ckpts: bool = True,
    space_id: str = DEFAULT_MODEL_ID,
    hf_token: Optional[str] = None,
):
    """Instantiate the requested runner backend (`auto`, `local`, `hf_space`, or `mock`)."""
    if backend == "mock":
        return MockTryOnRunner(), "mock"

    if backend == "hf_space":
        return HFSpaceIDMVTONRunner(space_id=space_id, hf_token=hf_token), "hf_space"

    if backend == "local":
        return (
            IDMVTONRunner(
                idm_vton_dir=idm_vton_dir,
                low_vram=low_vram,
                auto_download_ckpts=auto_download_ckpts,
            ),
            "idm_vton",
        )

    if backend == "auto":
        has_cuda = False
        try:
            import torch

            has_cuda = torch.cuda.is_available()
        except Exception:
            has_cuda = False

        if has_cuda:
            try:
                resolve_idm_vton_dir(idm_vton_dir)
                return (
                    IDMVTONRunner(
                        idm_vton_dir=idm_vton_dir,
                        low_vram=low_vram,
                        auto_download_ckpts=auto_download_ckpts,
                    ),
                    "idm_vton",
                )
            except FileNotFoundError:
                pass
        return HFSpaceIDMVTONRunner(space_id=space_id, hf_token=hf_token), "hf_space"

    raise ValueError(f"Unsupported backend '{backend}'. Choose from: auto, local, hf_space, mock.")


class MockTryOnRunner:
    """Opt-in CPU dry-run backend for unit/smoke testing without GPU weights."""

    def infer(
        self,
        person_img: Image.Image,
        cloth_img: Image.Image,
        caption: str = "upper body garment",
        mask_img: Optional[Image.Image] = None,
        pose_img: Optional[Image.Image] = None,
        num_inference_steps: int = 20,
        guidance_scale: float = 2.0,
        seed: int = 42,
        width: int = 768,
        height: int = 1024,
        auto_crop: bool = False,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    ) -> TryOnResult:
        t0 = time.perf_counter()
        human = person_img.convert("RGB").resize((width, height), Image.BILINEAR)
        cloth = cloth_img.convert("RGB").resize((width, height), Image.BILINEAR)

        if mask_img is not None:
            mask_pil = pil_to_binary_mask(mask_img.resize((width, height), Image.NEAREST))
            mask_source = "viton_hd"
        else:
            mask_arr = np.zeros((height, width), dtype=np.uint8)
            mask_arr[int(height * 0.22) : int(height * 0.62), int(width * 0.22) : int(width * 0.78)] = 255
            mask_pil = Image.fromarray(mask_arr, mode="L")
            mask_source = "mock_upper_body"

        pose_source = "viton_hd" if pose_img is not None else "mock_pose"
        mask_gray = make_mask_gray_preview(human, mask_pil)

        # Blend garment into masked torso region purely as a visible dry-run check
        mask_f = (np.array(mask_pil, dtype=np.float32) / 255.0)[..., None]
        blended = (1.0 - 0.75 * mask_f) * np.array(human, dtype=np.float32) + (0.75 * mask_f) * np.array(
            cloth, dtype=np.float32
        )
        out_img = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(out_img)
        draw.rectangle([8, 8, 340, 34], fill=(20, 20, 20))
        draw.text((14, 14), f"MOCK DRY-RUN | steps={num_inference_steps} | seed={seed}", fill=(255, 220, 80))

        elapsed = time.perf_counter() - t0
        return TryOnResult(
            output_image=out_img,
            mask_image=mask_pil,
            mask_gray_image=mask_gray,
            pose_image=pose_img,
            mask_source=mask_source,
            pose_source=pose_source,
            latency_sec=elapsed,
            peak_vram_mb=0.0,
            backend="mock",
        )


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False
