"""MOSS-Image T2I backend (ideal for pure T2I scenes or new characters)."""
from __future__ import annotations

from pathlib import Path
import random
from typing import Any

from ..comfy_client import ComfyClient, ComfyClientError
from .base import ImageGenRequest


def build_moss_image_graph(
    *,
    prompt: str,
    negative_prompt: str = "worst quality, bad anatomy, watermark, jpeg artifact",
    width: int = 1024,
    height: int = 1024,
    seed: int | None = None,
    filename_prefix: str = "FS_moss",
    unet_name: str = "moss_image_sft_int8_convrot.safetensors",
    clip_name: str = "qwen3.5_9b_w4a8_gptq.safetensors",
    vae_name: str = "flux2-vae_small.safetensors",
    steps: int = 25,
    cfg: float = 3.0,
    sampler_name: str = "er_sde",
    scheduler: str = "simple",
) -> dict[str, Any]:
    """Construct a ComfyUI API graph matching the installed MOSS-Image T2I workflow."""
    if seed is None or seed < 0:
        seed = random.randint(1, 2**48 - 1)

    return {
        "10": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "11": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "moss_image", "device": "default"},
        },
        "12": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_name},
        },
        "20": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["11", 0], "text": prompt},
        },
        "21": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["11", 0], "text": negative_prompt},
        },
        "22": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": int(width), "height": int(height), "batch_size": 1},
        },
        "23": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["10", 0],
                "positive": ["20", 0],
                "negative": ["21", 0],
                "latent_image": ["22", 0],
                "seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": 1.0,
            },
        },
        "24": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["23", 0], "vae": ["12", 0]},
        },
        "28": {
            "class_type": "SaveImage",
            "inputs": {"images": ["24", 0], "filename_prefix": filename_prefix},
        },
    }


class MossImageBackend:
    """ImageBackend executing MOSS-Image T2I (does not support reference images)."""

    backend_type = "moss"
    supports_ref_images = False
    max_ref_images = 0
    supported_studio_tasks = ("t2i",)

    def __init__(self, name: str, comfy: ComfyClient, preset: dict[str, Any] | None = None) -> None:
        self.name = name
        self.comfy = comfy
        self.preset = dict(preset or {})

    def generate(self, req: ImageGenRequest) -> Path:
        graph = build_moss_image_graph(
            prompt=req.prompt,
            negative_prompt=req.negative_prompt or "worst quality, bad anatomy, watermark, jpeg artifact",
            width=req.width,
            height=req.height,
            seed=req.seed,
            filename_prefix=req.filename_prefix,
            unet_name=str(self.preset.get("unet_name", "moss_image_sft_int8_convrot.safetensors")),
            clip_name=str(self.preset.get("clip_name", "qwen3.5_9b_w4a8_gptq.safetensors")),
            vae_name=str(self.preset.get("vae_name", "flux2-vae_small.safetensors")),
            steps=int(self.preset.get("steps", 25)),
            cfg=float(self.preset.get("cfg", 3.0)),
            sampler_name=str(self.preset.get("sampler_name", "er_sde")),
            scheduler=str(self.preset.get("scheduler", "simple")),
        )
        prompt_id = self.comfy.submit_prompt(graph)
        outputs = self.comfy.wait_for_prompt(
            prompt_id,
            timeout_sec=float(self.preset.get("timeout_sec", 300.0)),
        )
        images = (outputs.get("28") or {}).get("images") or []
        if not images:
            raise ComfyClientError(f"MOSS SaveImage node 28 returned no images: {outputs}")
        return self.comfy.fetch_output_file(images[0], req.dest_path)
