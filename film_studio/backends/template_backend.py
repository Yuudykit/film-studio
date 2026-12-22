"""Generic ComfyUI API workflow JSON template backend for custom user workflows."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random
from typing import Any

from ..comfy_client import ComfyClient, ComfyClientError, resolve_image_dimensions
from .base import BackendConfigError, ImageGenRequest, VideoGenRequest


def render_workflow_template(template: dict[str, Any], replacements: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy a ComfyUI API workflow JSON and substitute {{placeholder}} values."""

    def _walk(val: Any) -> Any:
        if isinstance(val, dict):
            return {k: _walk(v) for k, v in val.items()}
        if isinstance(val, list):
            return [_walk(v) for v in val]
        if isinstance(val, str):
            stripped = val.strip()
            if stripped.startswith("{{") and stripped.endswith("}}"):
                key = stripped[2:-2].strip()
                if key in replacements:
                    return replacements[key]
            out = val
            for key, rep in replacements.items():
                token = f"{{{{{key}}}}}"
                if token in out:
                    out = out.replace(token, str(rep))
            return out
        return val

    return _walk(copy.deepcopy(template))


def _load_template(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise BackendConfigError(f"ComfyUI workflow template not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise BackendConfigError(f"Workflow template must be a ComfyUI API prompt JSON object: {path}")
    return data


class ComfyTemplateImageBackend:
    """Executes an arbitrary ComfyUI API workflow JSON template for image generation."""

    backend_type = "template_image"

    def __init__(
        self,
        name: str,
        comfy: ComfyClient,
        preset: dict[str, Any],
        *,
        base_dir: Path | None = None,
    ) -> None:
        self.name = name
        self.comfy = comfy
        self.preset = dict(preset)
        raw_path = Path(str(self.preset.get("template_path") or ""))
        self.template_path = raw_path if raw_path.is_absolute() or base_dir is None else (base_dir / raw_path).resolve()
        self.output_node_id = str(self.preset.get("output_node_id") or "")

    def generate(self, req: ImageGenRequest) -> Path:
        template = _load_template(self.template_path)
        seed = req.seed if (req.seed is not None and req.seed >= 0) else random.randint(1, 2**48 - 1)
        replacements: dict[str, Any] = {
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "width": int(req.width),
            "height": int(req.height),
            "seed": int(seed),
            "filename_prefix": req.filename_prefix,
        }
        for idx, img_p in enumerate(req.ref_image_paths[:9], 1):
            replacements[f"ref_image_{idx}"] = self.comfy.upload_image(Path(img_p))

        graph = render_workflow_template(template, replacements)
        prompt_id = self.comfy.submit_prompt(graph)
        outputs = self.comfy.wait_for_prompt(
            prompt_id,
            timeout_sec=float(self.preset.get("timeout_sec", 300.0)),
        )
        item = _pick_first_output(outputs, self.output_node_id, ("images",))
        if item is None:
            raise ComfyClientError(f"Template '{self.name}' returned no image output: {outputs}")
        return self.comfy.fetch_output_file(item, req.dest_path)


class ComfyTemplateVideoBackend:
    """Executes an arbitrary ComfyUI API workflow JSON template for video generation."""

    backend_type = "template_video"

    def __init__(
        self,
        name: str,
        comfy: ComfyClient,
        preset: dict[str, Any],
        *,
        base_dir: Path | None = None,
    ) -> None:
        self.name = name
        self.comfy = comfy
        self.preset = dict(preset)
        raw_path = Path(str(self.preset.get("template_path") or ""))
        self.template_path = raw_path if raw_path.is_absolute() or base_dir is None else (base_dir / raw_path).resolve()
        self.output_node_id = str(self.preset.get("output_node_id") or "")

    def generate(self, req: VideoGenRequest) -> Path:
        template = _load_template(self.template_path)
        seed = req.seed if (req.seed is not None and req.seed >= 0) else random.randint(1, 2**48 - 1)
        w, h = resolve_image_dimensions(req.aspect_ratio, req.megapixels)
        replacements: dict[str, Any] = {
            "prompt": req.prompt,
            "aspect_ratio": req.aspect_ratio,
            "megapixels": float(req.megapixels),
            "width": w,
            "height": h,
            "duration_sec": float(req.duration_sec),
            "steps": int(req.steps or self.preset.get("steps", 12)),
            "seed": int(seed),
            "filename_prefix": req.filename_prefix,
        }
        for idx, img_p in enumerate(req.ref_image_paths[:9], 1):
            replacements[f"ref_image_{idx}"] = self.comfy.upload_image(Path(img_p))
        for idx, aud_p in enumerate(req.ref_audio_paths[:3], 1):
            replacements[f"ref_audio_{idx}"] = self.comfy.upload_audio(Path(aud_p))
        if req.guide_frame_path and Path(req.guide_frame_path).is_file():
            replacements["guide_frame"] = self.comfy.upload_image(Path(req.guide_frame_path))
            replacements["guide_frame_idx"] = int(req.guide_frame_idx)

        graph = render_workflow_template(template, replacements)
        prompt_id = self.comfy.submit_prompt(graph)
        outputs = self.comfy.wait_for_prompt(
            prompt_id,
            timeout_sec=float(self.preset.get("timeout_sec", 900.0)),
        )
        item = _pick_first_output(outputs, self.output_node_id, ("gifs", "videos"))
        if item is None:
            raise ComfyClientError(f"Template '{self.name}' returned no video output: {outputs}")
        return self.comfy.fetch_output_file(item, req.dest_path)


def _pick_first_output(
    outputs: dict[str, Any],
    preferred_node_id: str,
    keys: tuple[str, ...],
) -> dict[str, Any] | None:
    if preferred_node_id and preferred_node_id in outputs:
        node_out = outputs[preferred_node_id] or {}
        for k in keys:
            items = node_out.get(k) or []
            if items:
                return items[-1]
    for node_out in outputs.values():
        if not isinstance(node_out, dict):
            continue
        for k in keys:
            items = node_out.get(k) or []
            if items:
                return items[-1]
    return None
