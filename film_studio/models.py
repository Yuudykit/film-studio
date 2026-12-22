"""Domain models, enums, and state definitions for Film Studio."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def align_h3_frames(seconds: float) -> int:
    """Align requested duration in seconds (24fps) to MiniMax H3 17k+5 frame count."""
    n = max(5, round(seconds * 24))
    while n % 17 != 5:
        n += 1
    return n


class Phase(str, Enum):
    """High-level batch execution phases aligned with VRAM ownership."""

    PHASE_A = "PHASE_A"
    PHASE_B = "PHASE_B"
    PHASE_C = "PHASE_C"
    PHASE_D = "PHASE_D"
    PHASE_E = "PHASE_E"


class Stage(str, Enum):
    """Deterministic pipeline stages and interactive director checkpoints."""

    INIT = "INIT"
    PHASE_A_INTENT = "PHASE_A_INTENT"
    GATE_INTENT = "GATE_INTENT"
    PHASE_A_PLAN = "PHASE_A_PLAN"
    PHASE_B_ASSETS = "PHASE_B_ASSETS"
    PHASE_C_ASSET_QA = "PHASE_C_ASSET_QA"
    GATE_ASSETS = "GATE_ASSETS"
    PHASE_C_SCRIPT_SHOTS = "PHASE_C_SCRIPT_SHOTS"
    GATE_SHOTS = "GATE_SHOTS"
    PHASE_B_KEYFRAMES = "PHASE_B_KEYFRAMES"
    PHASE_D_RENDER = "PHASE_D_RENDER"
    PHASE_E_ASSEMBLE = "PHASE_E_ASSEMBLE"
    COMPLETED = "COMPLETED"


STAGE_ORDER: list[Stage] = [
    Stage.PHASE_A_INTENT,
    Stage.GATE_INTENT,
    Stage.PHASE_A_PLAN,
    Stage.PHASE_B_ASSETS,
    Stage.PHASE_C_ASSET_QA,
    Stage.GATE_ASSETS,
    Stage.PHASE_C_SCRIPT_SHOTS,
    Stage.GATE_SHOTS,
    Stage.PHASE_B_KEYFRAMES,
    Stage.PHASE_D_RENDER,
    Stage.PHASE_E_ASSEMBLE,
    Stage.COMPLETED,
]

STAGE_PHASE_MAP: dict[Stage, Phase | None] = {
    Stage.INIT: None,
    Stage.PHASE_A_INTENT: Phase.PHASE_A,
    Stage.GATE_INTENT: None,
    Stage.PHASE_A_PLAN: Phase.PHASE_A,
    Stage.PHASE_B_ASSETS: Phase.PHASE_B,
    Stage.PHASE_C_ASSET_QA: Phase.PHASE_C,
    Stage.GATE_ASSETS: None,
    Stage.PHASE_C_SCRIPT_SHOTS: Phase.PHASE_C,
    Stage.GATE_SHOTS: None,
    Stage.PHASE_B_KEYFRAMES: Phase.PHASE_B,
    Stage.PHASE_D_RENDER: Phase.PHASE_D,
    Stage.PHASE_E_ASSEMBLE: Phase.PHASE_E,
    Stage.COMPLETED: None,
}

GATE_STAGES: set[Stage] = {
    Stage.GATE_INTENT,
    Stage.GATE_ASSETS,
    Stage.GATE_SHOTS,
}


class RunMode(str, Enum):
    """Execution mode controlling checkpoint pauses."""

    INTERACTIVE = "interactive"
    AUTO = "auto"


class WorkflowMode(str, Enum):
    """Production pipeline workflow strategy."""

    STANDARD = "standard"
    REF_ONLY = "ref_only"
    H3_DIRECT = "h3_direct"


class DeliveryTarget(str, Enum):
    """Target artifact milestone where a film project completes."""

    VIDEO = "video"
    KEYFRAMES = "keyframes"
    PROMPTS = "prompts"
    ASSETS = "assets"


class ProjectStatus(str, Enum):
    """Overall lifecycle status of a film project."""

    CREATED = "created"
    RUNNING = "running"
    PAUSED_AT_GATE = "paused_at_gate"
    COMPLETED = "completed"
    FAILED = "failed"


class ResourcePhase(str, Enum):
    """Active GPU/RAM hardware allocation mode."""

    IDLE = "idle"
    VLM_VISION = "vlm_vision"
    VLM_TEXT = "vlm_text"
    COMFY_IMAGE = "comfy_image"
    COMFY_VIDEO = "comfy_video"
    CPU_ONLY = "cpu_only"


class AssetStatus(str, Enum):
    """Lifecycle status of generated visual/audio assets."""

    PENDING = "pending"
    GENERATED = "generated"
    QA_PASSED = "qa_passed"
    QA_FAILED = "qa_failed"
    LOCKED = "locked"


class AnchorMode(str, Enum):
    """Frame-anchoring strategy for MiniMax H3 video generation."""

    KEYFRAME = "keyframe"
    PREV_TAIL = "prev_tail"
    REF_ONLY = "ref_only"


class AudioMode(str, Enum):
    """Audio synthesis/binding mode per shot."""

    AMBIENT_ONLY = "ambient_only"
    H3_REF_AUDIO = "h3_ref_audio"
    TTS_GUIDE = "tts_guide"


class ShotStatus(str, Enum):
    """Execution status of an individual storyboard shot."""

    PENDING = "pending"
    KEYFRAME_READY = "keyframe_ready"
    RENDERED = "rendered"
    FAILED = "failed"


class StudioModel(BaseModel):
    """Base model configured for enum value serialization."""

    model_config = ConfigDict(use_enum_values=True)


class IntentSpec(StudioModel):
    """Clarified creative specifications derived from user input + uploaded refs."""

    title: str = ""
    genre: str = ""
    visual_style: str = ""
    aspect_ratio: str = "16:9"
    target_duration_sec: float = 30.0
    default_shot_sec: float = 5.0
    spoken_dialogue_needed: bool = False
    language: str = "en"
    summary: str = ""
    clarifying_questions: list[str] = Field(default_factory=list)
    uploaded_ref_paths: list[str] = Field(default_factory=list)
    constraints: dict[str, Any] = Field(default_factory=dict)


class TaskItem(StudioModel):
    """Single unit of planned work inside TaskDAG."""

    task_id: str
    kind: Literal["character", "scene", "prop", "audio", "script", "shot_group"]
    description: str
    dependencies: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskDAG(StudioModel):
    """Planned production task graph produced in Phase A."""

    story_outline: str = ""
    estimated_shots: int = 0
    tasks: list[TaskItem] = Field(default_factory=list)


class CharacterAsset(StudioModel):
    """Character visual specification and generated anchor image."""

    asset_id: str
    name: str
    description: str
    generation_prompt: str = ""
    source_ref_path: str | None = None
    image_path: str | None = None
    status: AssetStatus = AssetStatus.PENDING
    qa_score: int | None = None
    qa_notes: str = ""
    retries: int = 0


class SceneAsset(StudioModel):
    """Empty background scene anchor with locked layout and lighting."""

    asset_id: str
    name: str
    location_desc: str
    lighting_time: str = ""
    spatial_layout: str = ""
    fixed_props: list[str] = Field(default_factory=list)
    generation_prompt: str = ""
    source_ref_path: str | None = None
    image_path: str | None = None
    status: AssetStatus = AssetStatus.PENDING
    qa_score: int | None = None
    qa_notes: str = ""
    retries: int = 0


class PropAsset(StudioModel):
    """Plot-important recurring prop reference specification and isolated anchor image."""

    asset_id: str
    name: str
    description: str
    owner_or_scene: str = ""
    generation_prompt: str = ""
    source_ref_path: str | None = None
    image_path: str | None = None
    status: AssetStatus = AssetStatus.PENDING
    qa_score: int | None = None
    qa_notes: str = ""
    retries: int = 0


class AudioAsset(StudioModel):
    """Voice reference or audio asset specification."""

    asset_id: str
    name: str
    speaker: str = ""
    audio_path: str | None = None
    notes: str = ""
    status: AssetStatus = AssetStatus.PENDING


class AssetBible(StudioModel):
    """Canonical character, scene, prop, and audio registry keyed by semantic asset_id."""

    characters: list[CharacterAsset] = Field(default_factory=list)
    scenes: list[SceneAsset] = Field(default_factory=list)
    props: list[PropAsset] = Field(default_factory=list)
    audios: list[AudioAsset] = Field(default_factory=list)
    style_anchor: str = ""

    def get_asset(self, asset_id: str) -> CharacterAsset | SceneAsset | PropAsset | AudioAsset | None:
        """Look up any character, scene, prop, or audio asset by its semantic asset_id."""
        for item in (*self.characters, *self.scenes, *self.props, *self.audios):
            if item.asset_id == asset_id:
                return item
        return None


class PictureBinding(StudioModel):
    """Per-shot mapping from MiniMax H3 <Picture slot> (1..9) to semantic asset_id."""

    slot: int = Field(ge=1, le=9)
    asset_id: str
    role: Literal["character", "scene", "prop", "ref"]


class ShotSpec(StudioModel):
    """Executable storyboard shot with scene lock, bindings, and frame alignment."""

    shot_id: int = Field(ge=1)
    shot_title_zh: str = ""
    scene_id: str = ""
    duration_sec: float = Field(default=5.0, gt=0)
    aligned_frames: int = 0
    characters: list[str] = Field(default_factory=list)
    props: list[str] = Field(default_factory=list)
    picture_bindings: list[PictureBinding] = Field(default_factory=list)
    anchor_mode: AnchorMode = AnchorMode.REF_ONLY
    keyframe_prompt: str = ""
    keyframe_path: str | None = None
    start_state_zh: str = ""
    action_zh: str = ""
    end_state_zh: str = ""
    dialogue: str = ""
    speaker: str = ""
    audio_mode: AudioMode = AudioMode.AMBIENT_ONLY
    audio_asset_id: str | None = None
    camera_and_audio_zh: str = ""
    h3_prompt: str = ""
    clip_path: str | None = None
    last_frame_path: str | None = None
    seed: int | None = None
    status: ShotStatus = ShotStatus.PENDING
    qa_score: int | None = None
    qa_notes: str = ""

    @model_validator(mode="after")
    def _populate_aligned_frames(self) -> ShotSpec:
        if self.aligned_frames <= 0:
            self.aligned_frames = align_h3_frames(self.duration_sec)
        return self


class Storyboard(StudioModel):
    """Complete shot list and narrative metadata for a project."""

    aspect_ratio: str = "16:9"
    estimated_total_sec: float = 0.0
    shots: list[ShotSpec] = Field(default_factory=list)


class TraceEntry(StudioModel):
    """Structured ReAct / tool execution trace record."""

    step_id: int = Field(ge=1)
    timestamp: str = Field(default_factory=utc_now_iso)
    stage: Stage
    phase: Phase | None = None
    thought: str = ""
    action: str = ""
    tool_name: str = ""
    tool_args: dict[str, Any] = Field(default_factory=dict)
    observation: str = ""
    status: Literal["ok", "error"] = "ok"
    duration_ms: int = 0


class CheckpointRecord(StudioModel):
    """Decision record for a director gate checkpoint."""

    gate: Stage
    status: Literal["pending", "approved", "rejected"]
    message: str = ""
    feedback: str = ""
    updated_at: str = Field(default_factory=utc_now_iso)


class ProjectState(StudioModel):
    """Persistent state machine snapshot stored in project_state.json."""

    project_id: str
    title: str = ""
    user_prompt: str
    run_mode: RunMode = RunMode.INTERACTIVE
    workflow_mode: WorkflowMode = WorkflowMode.STANDARD
    delivery_target: DeliveryTarget = DeliveryTarget.VIDEO
    status: ProjectStatus = ProjectStatus.CREATED
    current_stage: Stage = Stage.INIT
    completed_stages: list[Stage] = Field(default_factory=list)
    active_gate: Stage | None = None
    checkpoints: list[CheckpointRecord] = Field(default_factory=list)
    stage_retries: dict[str, int] = Field(default_factory=dict)
    traces: list[TraceEntry] = Field(default_factory=list)
    error: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class StudioEvent(StudioModel):
    """Unified event envelope streamed over SSE and persisted to events.jsonl."""

    event_id: int
    timestamp: str = Field(default_factory=utc_now_iso)
    event_type: str
    project_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class ResourceSnapshot(StudioModel):
    """Live telemetry snapshot of host RAM, GPU VRAM, and service status."""

    active_phase: ResourcePhase = ResourcePhase.IDLE
    ram_available_gib: float = 0.0
    gpu_total_mib: int = -1
    gpu_free_mib: int = -1
    gpu_used_mib: int = -1
    vlm_online: bool = False
    vlm_profile: str | None = None
    comfy_online: bool = False
    comfy_managed: bool = False
    vlm_managed: bool = False
    timestamp: str = Field(default_factory=utc_now_iso)


class LibraryAsset(StudioModel):
    """Reusable visual reference stored in the cross-studio Shared Asset Library."""

    asset_id: str
    name: str
    category: Literal["character", "scene", "style", "prop", "other"] = "character"
    tags: list[str] = Field(default_factory=list)
    description: str = ""
    prompt: str = ""
    file_path: str
    filename: str
    source_kind: str = "upload"
    created_at: str = Field(default_factory=utc_now_iso)


class ImageStudioItem(StudioModel):
    """Single standalone generation or iterative edit output in Image Studio."""

    item_id: str
    user_idea: str = ""
    prompt: str
    negative_prompt: str = ""
    task_type: Literal["t2i", "character_ref", "multi_fusion", "edit"] = "t2i"
    backend: str = "qwen21"
    aspect_ratio: str = "3:4"
    width: int = 864
    height: int = 1152
    seed: int | None = None
    ref_asset_ids: list[str] = Field(default_factory=list)
    ref_filenames: list[str] = Field(default_factory=list)
    image_path: str
    filename: str
    parent_item_id: str | None = None
    revision_note: str = ""
    qa_score: int | None = None
    qa_passed: bool | None = None
    qa_notes: str = ""
    qa_fix_prompt: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class DirectorChatMessage(StudioModel):
    """Single user/assistant turn in the project-wide AI Director Copilot."""

    role: Literal["user", "assistant"]
    content: str
    actions_summary: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


class DirectorMemory(StudioModel):
    """Persistent full-pipeline director context (preferences, style rules, continuity, chat)."""

    style_rules: list[str] = Field(default_factory=list)
    user_preferences: list[str] = Field(default_factory=list)
    continuity_notes: dict[str, str] = Field(default_factory=dict)
    chat_history: list[DirectorChatMessage] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utc_now_iso)
