"""Configuration loader and path resolution for Film Studio."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Any, Literal

from pydantic import BaseModel, Field

FILM_STUDIO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = FILM_STUDIO_ROOT / "config.json"


def _default_binary(name: str, candidate: Path) -> Path:
    if candidate.is_file():
        return candidate
    found = shutil.which(name)
    return Path(found) if found else candidate


class ServerConfig(BaseModel):
    """HTTP server binding settings."""

    host: str = "127.0.0.1"
    port: int = 11438


class PathsConfig(BaseModel):
    """External tool and studio persistence paths."""

    local_vlm_dir: Path = Field(default_factory=lambda: FILM_STUDIO_ROOT.parent / "local-vlm")
    comfy_portable_root: Path = Field(
        default_factory=lambda: FILM_STUDIO_ROOT.parent / "runtime" / "ComfyUI_windows_portable"
    )
    ffmpeg_bin: Path = Field(
        default_factory=lambda: _default_binary(
            "ffmpeg", FILM_STUDIO_ROOT.parent / "runtime" / "ffmpeg" / "bin" / "ffmpeg.exe"
        )
    )
    ffprobe_bin: Path = Field(
        default_factory=lambda: _default_binary(
            "ffprobe", FILM_STUDIO_ROOT.parent / "runtime" / "ffmpeg" / "bin" / "ffprobe.exe"
        )
    )
    projects_dir: Path = Path("output/projects")
    logs_dir: Path = Path("logs")


class ResolvedVLM(BaseModel):
    """Effective VLM/LLM endpoint parameters after applying the active preset."""

    preset_name: str = ""
    mode: Literal["local", "remote"] = "local"
    base_url: str = "http://127.0.0.1:11435/v1"
    api_key: str = "local-vlm"
    model: str = "local-vlm"
    supports_vision: bool = True
    response_format_mode: Literal["json_schema", "json_object", "prompt"] = "json_schema"
    enable_thinking: bool = False
    reasoning_budget: int = 0
    temperature: float | None = None
    use_system_proxy: bool = False


class VLMConfig(BaseModel):
    """Pluggable local llama-server or external OpenAI-compatible VLM/LLM settings."""

    mode: Literal["local", "remote"] = "local"
    active_preset: str = ""
    base_url: str = "http://127.0.0.1:11435/v1"
    api_key: str = "local-vlm"
    model: str = "local-vlm"
    supports_vision: bool = True
    response_format_mode: Literal["json_schema", "json_object", "prompt"] = "json_schema"
    enable_thinking: bool = False
    temperature: float | None = None
    short_film_direct_plan: bool = True
    max_direct_clip_sec: float = 10.0
    enable_director_memory: bool = True
    enable_keyframe_qa: bool = True
    enable_tail_continuity: bool = True
    enable_clip_qa: bool = True
    max_clip_retries: int = 0
    enable_image_studio_qa: bool = True
    startup_timeout_sec: int = 90
    vision_ctx_size: int = 16384
    text_ctx_size: int = 8192
    default_reasoning_budget: int = 0
    presets: dict[str, dict[str, Any]] = Field(default_factory=dict)


class ComfyConfig(BaseModel):
    """ComfyUI HTTP endpoint and startup timeout."""

    base_url: str = "http://127.0.0.1:8188"
    startup_timeout_sec: int = 120


class ImageGenConfig(BaseModel):
    """Qwen2.1-Turbo image generation & VLM visual critic settings."""

    unet_name: str = r"Qwen\qwen_image_2.1_turbo_int8_convrot.safetensors"
    clip_name: str = "qwen3vl_8b_int8_convrot.safetensors"
    vae_name: str = "qwen_image_2.1_vae_bf16.safetensors"
    consistency_lora_name: str = r"Qwen-功能2.1\Qwen2.1 一致性无偏移_GH_V1.0.safetensors"
    use_consistency_lora: bool = False
    consistency_lora_strength: float = 0.45
    manual_sigmas: str = (
        "1.0, 0.978453, 0.954180, 0.926626, 0.895080, 0.845148, 0.704534, 0.414568, 0.150000, 0"
    )
    qa_pass_score: int = 7
    max_asset_retries: int = 2
    timeout_sec: float = 300.0


class BackendsConfig(BaseModel):
    """Pluggable image & video backend routing and presets."""

    image_routing: dict[str, str] = Field(
        default_factory=lambda: {
            "character_t2i": "qwen21",
            "character_ref": "qwen21",
            "scene_t2i": "qwen21",
            "keyframe_compose": "qwen21",
        }
    )
    video_default: str = "minimax_h3"
    image_presets: dict[str, dict[str, Any]] = Field(
        default_factory=lambda: {
            "qwen21": {
                "type": "qwen21",
                "unet_name": r"Qwen\qwen_image_2.1_turbo_int8_convrot.safetensors",
                "clip_name": "qwen3vl_8b_int8_convrot.safetensors",
                "vae_name": "qwen_image_2.1_vae_bf16.safetensors",
                "consistency_lora_name": r"Qwen-功能2.1\Qwen2.1 一致性无偏移_GH_V1.0.safetensors",
                "use_consistency_lora": False,
                "consistency_lora_strength": 0.45,
                "manual_sigmas": "1.0, 0.978453, 0.954180, 0.926626, 0.895080, 0.845148, 0.704534, 0.414568, 0.150000, 0",
                "timeout_sec": 300,
            },
            "moss": {
                "type": "moss",
                "unet_name": "moss_image_sft_int8_convrot.safetensors",
                "clip_name": "qwen3.5_9b_w4a8_gptq.safetensors",
                "vae_name": "flux2-vae_small.safetensors",
                "steps": 25,
                "cfg": 3.0,
                "sampler_name": "er_sde",
                "scheduler": "simple",
                "timeout_sec": 300,
            },
        }
    )
    video_presets: dict[str, dict[str, Any]] = Field(
        default_factory=lambda: {
            "minimax_h3": {
                "type": "minimax_h3",
                "unet_name": "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors",
                "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "video_vae_name": "minimax_h3_video_vae_int8_convrot.safetensors",
                "audio_vae_name": "minimax_h3_audio_vae_fp32.safetensors",
                "dmad_lora_name": "minimax_h3_dmad_full_dareties_v4_step600_comfy_fro.safetensors",
                "dmad_lora_strength": 0.8,
                "megapixels": 0.5,
                "steps": 12,
                "timeout_sec": 900,
            }
        }
    )


class ResourceThresholds(BaseModel):
    """RAM and VRAM guardrails for 16GB GPU + 32GB host PC."""

    min_ram_gib_comfy_image: float = 4.0
    min_ram_gib_comfy_video: float = 5.0
    min_ram_gib_shot_guard: float = 3.5
    min_vram_mib_vlm_vision: int = 10000
    min_vram_mib_vlm_text: int = 8000
    min_vram_mib_comfy: int = 11000
    allow_kill_external_vlm: bool = True
    allow_kill_external_comfy: bool = False


class StudioConfig(BaseModel):
    """Top-level configuration object with resolved paths."""

    root_dir: Path = Field(default=FILM_STUDIO_ROOT)
    server: ServerConfig = Field(default_factory=ServerConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    comfyui: ComfyConfig = Field(default_factory=ComfyConfig)
    image_gen: ImageGenConfig = Field(default_factory=ImageGenConfig)
    backends: BackendsConfig = Field(default_factory=BackendsConfig)
    resources: ResourceThresholds = Field(default_factory=ResourceThresholds)

    def resolve_studio_path(self, path: Path) -> Path:
        """Resolve a relative path against root_dir."""
        return path if path.is_absolute() else (self.root_dir / path).resolve()

    @property
    def projects_dir(self) -> Path:
        return self.resolve_studio_path(self.paths.projects_dir)

    @property
    def logs_dir(self) -> Path:
        return self.resolve_studio_path(self.paths.logs_dir)

    def resolved_vlm(self) -> ResolvedVLM:
        """Resolve effective VLM/LLM config by merging top-level defaults with active_preset."""
        preset_name = (self.vlm.active_preset or "").strip()
        preset = self.vlm.presets.get(preset_name, {}) if preset_name else {}
        raw_mode = str(preset.get("mode") or self.vlm.mode or "local").strip().lower()
        mode: Literal["local", "remote"] = "remote" if raw_mode == "remote" else "local"
        base_url = str(preset.get("base_url") or self.vlm.base_url).strip().rstrip("/")
        if base_url.lower().endswith("/chat/completions"):
            base_url = base_url[: -len("/chat/completions")].rstrip("/")

        raw_key = preset.get("api_key") if "api_key" in preset else self.vlm.api_key
        api_key = str(raw_key or "").strip()
        if not api_key and preset.get("api_key_env"):
            api_key = os.environ.get(str(preset["api_key_env"]).strip(), "").strip()

        model = str(preset.get("model") or self.vlm.model).strip()
        supports_vision = bool(preset.get("supports_vision", self.vlm.supports_vision))
        raw_rf = str(preset.get("response_format_mode") or self.vlm.response_format_mode or "json_schema").strip()
        rf_mode: Literal["json_schema", "json_object", "prompt"] = (
            raw_rf if raw_rf in ("json_schema", "json_object", "prompt") else "json_schema"  # type: ignore[assignment]
        )
        enable_thinking = bool(preset.get("enable_thinking", self.vlm.enable_thinking))
        reasoning_budget = int(preset.get("reasoning_budget", self.vlm.default_reasoning_budget))
        raw_temp = preset.get("temperature", self.vlm.temperature)
        temperature = float(raw_temp) if raw_temp is not None else None
        use_system_proxy = (
            bool(preset["use_system_proxy"])
            if "use_system_proxy" in preset
            else (mode == "remote")
        )
        return ResolvedVLM(
            preset_name=preset_name,
            mode=mode,
            base_url=base_url,
            api_key=api_key,
            model=model,
            supports_vision=supports_vision,
            response_format_mode=rf_mode,
            enable_thinking=enable_thinking,
            reasoning_budget=reasoning_budget,
            temperature=temperature,
            use_system_proxy=use_system_proxy,
        )

    @property
    def vlm_root_url(self) -> str:
        url = self.resolved_vlm().base_url.rstrip("/")
        return url[:-3] if url.endswith("/v1") else url

    @property
    def comfy_url(self) -> str:
        return self.comfyui.base_url.rstrip("/")

    @property
    def data_root_dir(self) -> Path:
        return self.projects_dir.parent

    @property
    def library_dir(self) -> Path:
        return self.data_root_dir / "library"

    @property
    def image_studio_dir(self) -> Path:
        return self.data_root_dir / "image_studio"

    @property
    def comfy_python(self) -> Path:
        return self.resolve_studio_path(self.paths.comfy_portable_root) / "python_embeded" / "python.exe"

    @property
    def comfy_main(self) -> Path:
        return self.resolve_studio_path(self.paths.comfy_portable_root) / "ComfyUI" / "main.py"

    @property
    def comfy_output_dir(self) -> Path:
        return self.resolve_studio_path(self.paths.comfy_portable_root) / "ComfyUI" / "output"

    @property
    def local_vlm_config_path(self) -> Path:
        return self.resolve_studio_path(self.paths.local_vlm_dir) / "config.json"

    @property
    def llama_server_bin(self) -> Path:
        return self.resolve_studio_path(self.paths.local_vlm_dir) / "bin" / "llama-server.exe"


def _normalize_tool_path(cfg: StudioConfig, path: Path, fallback_cmd: str | None = None) -> Path:
    if path.is_absolute():
        resolved = path
    elif len(path.parts) <= 1 and fallback_cmd and shutil.which(str(path)):
        resolved = Path(shutil.which(str(path)) or str(path))
    else:
        resolved = cfg.resolve_studio_path(path)
    if fallback_cmd and not resolved.is_file():
        found = shutil.which(fallback_cmd)
        if found:
            return Path(found)
    return resolved


def load_config(config_path: Path | None = None) -> StudioConfig:
    """Load config.json (or config.example.json fallback) and resolve studio paths."""
    if config_path is not None:
        target = Path(config_path).resolve()
    elif DEFAULT_CONFIG_PATH.is_file():
        target = DEFAULT_CONFIG_PATH
    else:
        example_path = FILM_STUDIO_ROOT / "config.example.json"
        target = example_path if example_path.is_file() else DEFAULT_CONFIG_PATH

    if target.is_file():
        raw = json.loads(target.read_text(encoding="utf-8"))
        cfg = StudioConfig.model_validate(raw)
        if config_path is not None:
            cfg.root_dir = target.parent
    else:
        cfg = StudioConfig()

    env_data_dir = os.environ.get("FILM_STUDIO_DATA_DIR", "").strip()
    if env_data_dir:
        data_root = Path(env_data_dir).expanduser().resolve()
        cfg.paths.projects_dir = data_root / "projects"
        cfg.paths.logs_dir = data_root / "logs"

    cfg.paths.local_vlm_dir = _normalize_tool_path(cfg, cfg.paths.local_vlm_dir)
    cfg.paths.comfy_portable_root = _normalize_tool_path(cfg, cfg.paths.comfy_portable_root)
    cfg.paths.ffmpeg_bin = _normalize_tool_path(cfg, cfg.paths.ffmpeg_bin, fallback_cmd="ffmpeg")
    cfg.paths.ffprobe_bin = _normalize_tool_path(cfg, cfg.paths.ffprobe_bin, fallback_cmd="ffprobe")
    return cfg


def save_vlm_config(config: StudioConfig, config_path: Path | None = None) -> Path:
    """Persist the updated vlm section to config.json atomically."""
    target = Path(config_path).resolve() if config_path else (config.root_dir / "config.json")
    raw: dict[str, Any] = {}
    if target.is_file():
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            raw = {}
    raw["vlm"] = config.vlm.model_dump()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return target
