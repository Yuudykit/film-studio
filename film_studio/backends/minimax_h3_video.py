"""MiniMax H3 video backend supporting <Picture i>, <Audio j>, and MiniMaxH3AddGuide."""
from __future__ import annotations

from pathlib import Path
import random
from typing import Any

from ..comfy_client import ComfyClient, ComfyClientError
from .base import VideoGenRequest

ASPECT_MAP: dict[str, str] = {
    "16:9": "16:9 (Widescreen)",
    "9:16": "9:16 (Portrait Widescreen)",
    "1:1": "1:1 (Square)",
    "4:3": "4:3 (Standard)",
    "3:4": "3:4 (Portrait Standard)",
    "2:3": "2:3 (Portrait Photo)",
    "3:2": "3:2 (Photo)",
    "21:9": "21:9 (Ultrawide)",
}


def build_minimax_h3_graph(
    *,
    prompt_text: str,
    uploaded_image_names: list[str] | None = None,
    uploaded_audio_names: list[str] | None = None,
    guide_frame_name: str | None = None,
    guide_frame_idx: int = 0,
    aspect: str = "16:9",
    megapixels: float = 0.5,
    duration_sec: float = 5.0,
    steps: int = 12,
    seed: int | None = None,
    filename_prefix: str = "FS_h3",
    unet_name: str = "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors",
    clip_name: str = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    video_vae_name: str = "minimax_h3_video_vae_int8_convrot.safetensors",
    audio_vae_name: str = "minimax_h3_audio_vae_fp32.safetensors",
    dmad_lora_name: str = "minimax_h3_dmad_full_dareties_v4_step600_comfy_fro.safetensors",
    dmad_lora_strength: float = 0.8,
) -> dict[str, Any]:
    """Construct the RTX-5080 MiniMax H3 ComfyUI graph with optional AddGuide frame anchor."""
    if seed is None or seed < 0:
        seed = random.randint(1, 2**48 - 1)
    aspect_combo = ASPECT_MAP.get(aspect, aspect)

    graph: dict[str, Any] = {
        "192": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "38": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "minimax", "device": "default"},
        },
        "36": {"class_type": "VAELoader", "inputs": {"vae_name": video_vae_name}},
        "37": {"class_type": "VAELoader", "inputs": {"vae_name": audio_vae_name}},
        "53": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["192", 0],
                "lora_name": dmad_lora_name,
                "strength_model": float(dmad_lora_strength),
            },
        },
        "331": {
            "class_type": "ModelAttentionBackend",
            "inputs": {"model": ["53", 0], "attention": "comfy kitchen attention"},
        },
        "332": {
            "class_type": "BlockSparseAttention",
            "inputs": {
                "model": ["331", 0],
                "selection": "sol-attn",
                "selection.tau": 1.3,
                "start_percent": 0.2,
                "end_percent": 1.0,
                "dense_blocks": "",
                "min_tokens": 12288,
                "extra_tokens": 256,
                "sink_conditioning": "exact_kv_and_rows",
                "verbose": True,
            },
        },
        "333": {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {"model": ["332", 0], "shift_video": 12.0, "shift_audio": 3.0},
        },
        "401": {
            "class_type": "MiniMaxChunkFeedForward",
            "inputs": {"model": ["333", 0], "chunks": 2, "seq_threshold": 4096},
        },
        "403": {
            "class_type": "MiniMaxLowVRAMAttention",
            "inputs": {"model": ["401", 0], "head_chunks": 4},
        },
        "329": {
            "class_type": "ModelPreviewOverrideKJ",
            "inputs": {
                "model": ["403", 0],
                "vae": ["36", 0],
                "audio_vae": ["37", 0],
                "max_resolution": 1024,
                "jpeg_quality": 80,
                "suppress_default_preview": True,
                "preview_frames": 1024,
                "preview_fps": 24,
                "tiny_vae": "taeh3_full.safetensors",
            },
        },
        "263": {"class_type": "Text", "inputs": {"text": prompt_text}},
        "252": {
            "class_type": "ResolutionSelector",
            "inputs": {
                "aspect_ratio": aspect_combo,
                "megapixels": float(megapixels),
                "multiple": 32,
            },
        },
        "259": {"class_type": "PrimitiveFloat", "inputs": {"value": float(duration_sec)}},
        "250": {
            "class_type": "ComfyMathExpression",
            "inputs": {
                "expression": "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17",
                "values.a": ["259", 0],
            },
        },
        "265": {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": {
                "clip": ["38", 0],
                "vae": ["36", 0],
                "audio_vae": ["37", 0],
                "prompt": ["263", 0],
                "width": ["252", 0],
                "height": ["252", 1],
                "length": ["250", 1],
                "ref_image_size": "match",
            },
        },
        "328": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["265", 0]}},
        "255": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "261": {
            "class_type": "BasicScheduler",
            "inputs": {
                "model": ["329", 0],
                "scheduler": "simple",
                "steps": int(steps),
                "denoise": 1.0,
            },
        },
        "397": {
            "class_type": "SelfLiftH3Sampler",
            "inputs": {
                "model": ["329", 0],
                "positive": ["265", 0],
                "negative": ["328", 0],
                "vae": ["36", 0],
                "latent_image": ["265", 1],
                "sampler": ["255", 0],
                "sigmas": ["261", 0],
                "seed": int(seed),
                "cfg": 1.0,
                "transition_step": max(1, int(steps) // 2),
                "lowres_scale": 0.6,
                "rho": 0.0,
                "w_min": 0.5,
                "w_max": 1.0,
                "upscaler_model": "h3_upscaler_lms_v0.1.safetensors",
                "highres_tiling": False,
                "upscaler_unload": True,
            },
        },
        "253": {"class_type": "VAEDecode", "inputs": {"samples": ["397", 0], "vae": ["36", 0]}},
        "254": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["397", 0], "vae": ["37", 0]}},
        "364": {
            "class_type": "VHS_VideoCombine",
            "inputs": {
                "images": ["253", 0],
                "audio": ["254", 0],
                "frame_rate": 24.0,
                "loop_count": 0,
                "filename_prefix": filename_prefix,
                "format": "video/h264-mp4",
                "pix_fmt": "yuv420p",
                "crf": 19,
                "save_metadata": True,
                "trim_to_audio": False,
                "pingpong": False,
                "save_output": True,
            },
        },
    }

    for idx, img_name in enumerate((uploaded_image_names or [])[:9]):
        lid = str(500 + idx)
        graph[lid] = {"class_type": "LoadImage", "inputs": {"image": img_name, "upload": "image"}}
        graph["265"]["inputs"][f"ref_images.ref_image_{idx}"] = [lid, 0]

    for idx, aud_name in enumerate((uploaded_audio_names or [])[:3]):
        lid = str(550 + idx)
        graph[lid] = {"class_type": "LoadAudio", "inputs": {"audio": aud_name}}
        graph["265"]["inputs"][f"ref_audios.ref_audio_{idx}"] = [lid, 0]

    if guide_frame_name:
        graph["600"] = {
            "class_type": "LoadImage",
            "inputs": {"image": guide_frame_name, "upload": "image"},
        }
        graph["601"] = {
            "class_type": "MiniMaxH3AddGuide",
            "inputs": {
                "positive": ["265", 0],
                "vae": ["36", 0],
                "latent": ["265", 1],
                "image": ["600", 0],
                "frame_idx": int(guide_frame_idx),
            },
        }
        graph["328"]["inputs"]["conditioning"] = ["601", 0]
        graph["397"]["inputs"]["positive"] = ["601", 0]

    return graph


class MiniMaxH3VideoBackend:
    """VideoBackend rendering clips with MiniMax H3 (Ref2V + optional AddGuide)."""

    backend_type = "minimax_h3"

    def __init__(self, name: str, comfy: ComfyClient, preset: dict[str, Any] | None = None) -> None:
        self.name = name
        self.comfy = comfy
        self.preset = dict(preset or {})

    def generate(self, req: VideoGenRequest) -> Path:
        uploaded_images = [self.comfy.upload_image(Path(p)) for p in req.ref_image_paths[:9]]
        uploaded_audios = [self.comfy.upload_audio(Path(p)) for p in req.ref_audio_paths[:3]]
        guide_name = (
            self.comfy.upload_image(Path(req.guide_frame_path))
            if req.guide_frame_path and Path(req.guide_frame_path).is_file()
            else None
        )

        graph = build_minimax_h3_graph(
            prompt_text=req.prompt,
            uploaded_image_names=uploaded_images,
            uploaded_audio_names=uploaded_audios,
            guide_frame_name=guide_name,
            guide_frame_idx=req.guide_frame_idx,
            aspect=req.aspect_ratio,
            megapixels=float(req.megapixels or self.preset.get("megapixels", 0.5)),
            duration_sec=req.duration_sec,
            steps=int(req.steps or self.preset.get("steps", 12)),
            seed=req.seed,
            filename_prefix=req.filename_prefix,
            unet_name=str(
                self.preset.get("unet_name", "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors")
            ),
            clip_name=str(
                self.preset.get("clip_name", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
            ),
            video_vae_name=str(
                self.preset.get("video_vae_name", "minimax_h3_video_vae_int8_convrot.safetensors")
            ),
            audio_vae_name=str(
                self.preset.get("audio_vae_name", "minimax_h3_audio_vae_fp32.safetensors")
            ),
            dmad_lora_name=str(
                self.preset.get(
                    "dmad_lora_name",
                    "minimax_h3_dmad_full_dareties_v4_step600_comfy_fro.safetensors",
                )
            ),
            dmad_lora_strength=float(self.preset.get("dmad_lora_strength", 0.8)),
        )
        prompt_id = self.comfy.submit_prompt(graph)
        outputs = self.comfy.wait_for_prompt(
            prompt_id,
            poll_interval=2.5,
            timeout_sec=float(self.preset.get("timeout_sec", 900.0)),
        )
        gifs = (outputs.get("364") or {}).get("gifs") or []
        if not gifs:
            raise ComfyClientError(f"MiniMax H3 node 364 returned no video output: {outputs}")
        chosen = next((g for g in gifs if str(g.get("filename", "")).endswith("-audio.mp4")), gifs[-1])
        return self.comfy.fetch_output_file(chosen, req.dest_path)
