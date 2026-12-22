"""Pluggable image and video backend abstractions and routing registries."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

ImageTaskType = Literal["character_t2i", "character_ref", "scene_t2i", "keyframe_compose"]


class BackendConfigError(ValueError):
    """Raised when a requested backend preset or route is missing or invalid."""


@dataclass
class ImageGenRequest:
    """Backend-agnostic image generation / editing request."""

    task_type: ImageTaskType
    prompt: str
    dest_path: Path
    negative_prompt: str = ""
    ref_image_paths: list[Path] = field(default_factory=list)
    width: int = 1024
    height: int = 1024
    seed: int | None = None
    filename_prefix: str = "FS_img"
    use_ref_latent_size: bool | None = None
    backend_override: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class VideoGenRequest:
    """Backend-agnostic video generation request."""

    prompt: str
    dest_path: Path
    aspect_ratio: str = "16:9"
    megapixels: float = 0.5
    duration_sec: float = 5.0
    ref_image_paths: list[Path] = field(default_factory=list)
    ref_audio_paths: list[Path] = field(default_factory=list)
    guide_frame_path: Path | None = None
    guide_frame_idx: int = 0
    steps: int | None = None
    seed: int | None = None
    filename_prefix: str = "FS_vid"
    backend_override: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class ImageBackend(Protocol):
    """Protocol implemented by every pluggable image generation backend."""

    name: str
    backend_type: str

    def generate(self, req: ImageGenRequest) -> Path:
        ...


class VideoBackend(Protocol):
    """Protocol implemented by every pluggable video generation backend."""

    name: str
    backend_type: str

    def generate(self, req: VideoGenRequest) -> Path:
        ...


class ImageBackendRegistry:
    """Routes image tasks (character_t2i, character_ref, scene_t2i, keyframe_compose) to backends."""

    def __init__(self) -> None:
        self._backends: dict[str, ImageBackend] = {}
        self._routing: dict[str, str] = {}

    def register(self, name: str, backend: ImageBackend) -> None:
        self._backends[name] = backend

    def set_routing(self, routing: dict[str, str]) -> None:
        self._routing = dict(routing)

    def resolve(self, task_type: str, override: str | None = None) -> ImageBackend:
        preset_name = override or self._routing.get(task_type)
        if not preset_name:
            if self._backends:
                preset_name = next(iter(self._backends))
            else:
                raise BackendConfigError(f"No image backend registered for task '{task_type}'.")
        backend = self._backends.get(preset_name)
        if backend is None:
            raise BackendConfigError(
                f"Image backend preset '{preset_name}' for task '{task_type}' is not registered."
            )
        return backend

    def generate(self, req: ImageGenRequest) -> Path:
        backend = self.resolve(req.task_type, override=req.backend_override)
        return backend.generate(req)

    def describe(self) -> dict[str, Any]:
        return {
            "routing": dict(self._routing),
            "presets": {
                name: getattr(b, "backend_type", type(b).__name__)
                for name, b in self._backends.items()
            },
            "capabilities": {
                name: {
                    "type": getattr(b, "backend_type", type(b).__name__),
                    "supports_ref_images": bool(getattr(b, "supports_ref_images", True)),
                    "max_ref_images": int(getattr(b, "max_ref_images", 4)),
                    "supported_tasks": list(
                        getattr(b, "supported_studio_tasks", ("t2i", "character_ref", "multi_fusion", "edit"))
                    ),
                }
                for name, b in self._backends.items()
            },
        }


class VideoBackendRegistry:
    """Routes video generation requests to a default or overridden video backend."""

    def __init__(self) -> None:
        self._backends: dict[str, VideoBackend] = {}
        self._default_name: str | None = None

    def register(self, name: str, backend: VideoBackend) -> None:
        self._backends[name] = backend
        if self._default_name is None:
            self._default_name = name

    def set_default(self, name: str) -> None:
        if name not in self._backends:
            raise BackendConfigError(f"Video backend preset '{name}' is not registered.")
        self._default_name = name

    def resolve(self, override: str | None = None) -> VideoBackend:
        preset_name = override or self._default_name
        if not preset_name or preset_name not in self._backends:
            raise BackendConfigError(f"Video backend preset '{preset_name}' is not registered.")
        return self._backends[preset_name]

    def generate(self, req: VideoGenRequest) -> Path:
        backend = self.resolve(override=req.backend_override)
        return backend.generate(req)

    def describe(self) -> dict[str, Any]:
        return {
            "default": self._default_name,
            "presets": {
                name: getattr(b, "backend_type", type(b).__name__)
                for name, b in self._backends.items()
            },
        }
