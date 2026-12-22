"""Factory building pluggable ImageBackendRegistry and VideoBackendRegistry from StudioConfig."""
from __future__ import annotations

from ..comfy_client import ComfyClient
from ..config import StudioConfig
from .base import (
    BackendConfigError,
    ImageBackend,
    ImageBackendRegistry,
    ImageGenRequest,
    VideoBackend,
    VideoBackendRegistry,
    VideoGenRequest,
)
from .minimax_h3_video import MiniMaxH3VideoBackend
from .moss_image import MossImageBackend
from .qwen21_image import Qwen21ImageBackend
from .template_backend import ComfyTemplateImageBackend, ComfyTemplateVideoBackend


def build_backend_registries(
    config: StudioConfig,
    comfy: ComfyClient,
) -> tuple[ImageBackendRegistry, VideoBackendRegistry]:
    """Instantiate configured image & video presets and bind routing tables."""
    img_reg = ImageBackendRegistry()
    for name, preset in config.backends.image_presets.items():
        btype = str(preset.get("type", "")).strip().lower()
        if btype == "qwen21":
            img_reg.register(name, Qwen21ImageBackend(name, comfy, preset))
        elif btype == "moss":
            img_reg.register(name, MossImageBackend(name, comfy, preset))
        elif btype == "template_image":
            img_reg.register(
                name,
                ComfyTemplateImageBackend(name, comfy, preset, base_dir=config.root_dir),
            )
        else:
            raise BackendConfigError(f"Unknown image backend type '{btype}' for preset '{name}'.")

    img_reg.set_routing(config.backends.image_routing)

    vid_reg = VideoBackendRegistry()
    for name, preset in config.backends.video_presets.items():
        btype = str(preset.get("type", "")).strip().lower()
        if btype == "minimax_h3":
            vid_reg.register(name, MiniMaxH3VideoBackend(name, comfy, preset))
        elif btype == "template_video":
            vid_reg.register(
                name,
                ComfyTemplateVideoBackend(name, comfy, preset, base_dir=config.root_dir),
            )
        else:
            raise BackendConfigError(f"Unknown video backend type '{btype}' for preset '{name}'.")

    if config.backends.video_default:
        vid_reg.set_default(config.backends.video_default)

    return img_reg, vid_reg


__all__ = [
    "BackendConfigError",
    "ImageBackend",
    "ImageBackendRegistry",
    "ImageGenRequest",
    "VideoBackend",
    "VideoBackendRegistry",
    "VideoGenRequest",
    "build_backend_registries",
]
