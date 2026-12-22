"""Qwen2.1-Turbo (9-step) T2I and multi-reference image editing backend."""
from __future__ import annotations

from pathlib import Path
import random
from typing import Any

from ..comfy_client import ComfyClient, ComfyClientError
from .base import ImageGenRequest


def build_qwen21_image_graph(
    *,
    prompt: str,
    negative_prompt: str = "",
    uploaded_ref_names: list[str] | None = None,
    width: int = 1024,
    height: int = 1024,
    seed: int | None = None,
    filename_prefix: str = "FS_qwen21",
    resolution: int = 1024,
    unet_name: str = r"Qwen\qwen_image_2.1_turbo_int8_convrot.safetensors",
    clip_name: str = "qwen3vl_8b_int8_convrot.safetensors",
    vae_name: str = "qwen_image_2.1_vae_bf16.safetensors",
    manual_sigmas: str = "1.0, 0.978453, 0.954180, 0.926626, 0.895080, 0.845148, 0.704534, 0.414568, 0.150000, 0",
    use_consistency_lora: bool = False,
    consistency_lora_name: str = r"Qwen-功能2.1\Qwen2.1 一致性无偏移_GH_V1.0.safetensors",
    consistency_lora_strength: float = 0.45,
    use_ref_latent_size: bool | None = None,
) -> dict[str, Any]:
    """Construct a ComfyUI API graph for Qwen2.1-Turbo 9-step T2I or multi-ref editing."""
    if seed is None or seed < 0:
        seed = random.randint(1, 2**48 - 1)

    refs = [r for r in (uploaded_ref_names or []) if r][:4]
    if use_ref_latent_size is None:
        use_ref_latent_size = bool(refs)

    graph: dict[str, Any] = {
        "10": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "11": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "qwen_image", "device": "default"},
        },
        "12": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_name},
        },
        "13": {
            "class_type": "QwenImage21Cache",
            "inputs": {
                "model": ["14", 0] if use_consistency_lora else ["10", 0],
                "device": "auto",
                "dtype": "default",
            },
        },
        "20": {
            "class_type": "TextEncodeQwenImage21",
            "inputs": {
                "clip": ["11", 0],
                "vae": ["12", 0],
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "resolution": int(resolution),
            },
        },
        "21": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": int(width), "height": int(height), "batch_size": 1},
        },
        "22": {
            "class_type": "CFGGuider",
            "inputs": {
                "model": ["13", 0],
                "positive": ["20", 0],
                "negative": ["20", 1],
                "cfg": 1.0,
            },
        },
        "23": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "24": {"class_type": "ManualSigmas", "inputs": {"sigmas": manual_sigmas}},
        "25": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "26": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["25", 0],
                "guider": ["22", 0],
                "sampler": ["23", 0],
                "sigmas": ["24", 0],
                "latent_image": ["20", 2] if (use_ref_latent_size and refs) else ["21", 0],
            },
        },
        "27": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["26", 0], "vae": ["12", 0]},
        },
        "28": {
            "class_type": "SaveImage",
            "inputs": {"images": ["27", 0], "filename_prefix": filename_prefix},
        },
    }

    if use_consistency_lora:
        graph["14"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["10", 0],
                "lora_name": consistency_lora_name,
                "strength_model": float(consistency_lora_strength),
            },
        }

    for idx, ref_name in enumerate(refs, 1):
        lid = str(500 + idx)
        graph[lid] = {
            "class_type": "LoadImage",
            "inputs": {"image": ref_name, "upload": "image"},
        }
        graph["20"]["inputs"][f"images.image_{idx}"] = [lid, 0]

    return graph


class Qwen21ImageBackend:
    """ImageBackend executing Qwen2.1-Turbo 9-step T2I / multi-ref editing."""

    backend_type = "qwen21"
    supports_ref_images = True
    max_ref_images = 4
    supported_studio_tasks = ("t2i", "character_ref", "multi_fusion", "edit")

    def __init__(self, name: str, comfy: ComfyClient, preset: dict[str, Any] | None = None) -> None:
        self.name = name
        self.comfy = comfy
        self.preset = dict(preset or {})

    def generate(self, req: ImageGenRequest) -> Path:
        uploaded = [self.comfy.upload_image(Path(p)) for p in req.ref_image_paths[:4]]
        use_lora = bool(
            req.extra.get(
                "use_consistency_lora",
                self.preset.get("use_consistency_lora", False) if uploaded else False,
            )
        )
        graph = build_qwen21_image_graph(
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            uploaded_ref_names=uploaded,
            width=req.width,
            height=req.height,
            seed=req.seed,
            filename_prefix=req.filename_prefix,
            resolution=int(self.preset.get("resolution", 1024)),
            unet_name=str(
                self.preset.get("unet_name", r"Qwen\qwen_image_2.1_turbo_int8_convrot.safetensors")
            ),
            clip_name=str(self.preset.get("clip_name", "qwen3vl_8b_int8_convrot.safetensors")),
            vae_name=str(self.preset.get("vae_name", "qwen_image_2.1_vae_bf16.safetensors")),
            manual_sigmas=str(
                self.preset.get(
                    "manual_sigmas",
                    "1.0, 0.978453, 0.954180, 0.926626, 0.895080, 0.845148, 0.704534, 0.414568, 0.150000, 0",
                )
            ),
            use_consistency_lora=use_lora,
            consistency_lora_name=str(
                self.preset.get(
                    "consistency_lora_name",
                    r"Qwen-功能2.1\Qwen2.1 一致性无偏移_GH_V1.0.safetensors",
                )
            ),
            consistency_lora_strength=float(self.preset.get("consistency_lora_strength", 0.45)),
            use_ref_latent_size=req.use_ref_latent_size,
        )
        prompt_id = self.comfy.submit_prompt(graph)
        outputs = self.comfy.wait_for_prompt(
            prompt_id,
            timeout_sec=float(self.preset.get("timeout_sec", 300.0)),
        )
        images = (outputs.get("28") or {}).get("images") or []
        if not images:
            raise ComfyClientError(f"Qwen21 SaveImage node 28 returned no images: {outputs}")
        return self.comfy.fetch_output_file(images[0], req.dest_path)
