"""Phase-scoped ToolRegistry with structured trace logging."""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable

from .models import Phase, Stage, TraceEntry
from .store import ProjectStore


class ToolRegistryError(RuntimeError):
    """Base error raised for missing or disallowed tool invocations."""


class ToolNotFoundError(ToolRegistryError):
    """Raised when a requested tool name is not registered."""


class ToolPhaseViolationError(ToolRegistryError):
    """Raised when attempting to invoke a tool outside its allowed phase."""


@dataclass
class ToolSpec:
    """Registered tool definition exposed to bounded ReAct or deterministic stages."""

    name: str
    phase: Phase
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    handler: Callable[..., Any] | None = None


@dataclass
class ToolResult:
    """Result envelope returned by ToolRegistry.invoke."""

    ok: bool
    output: Any = None
    error: str | None = None
    duration_ms: int = 0


CANONICAL_TOOL_DEFINITIONS: list[tuple[str, Phase, str]] = [
    ("analyze_user_intent", Phase.PHASE_A, "Analyze user prompt and reference images into IntentSpec."),
    ("plan_production_tasks", Phase.PHASE_A, "Plan TaskDAG and character/scene breakdown from IntentSpec."),
    ("write_script_and_bibles", Phase.PHASE_A, "Produce CharacterBible, SceneBible, and story outline."),
    ("generate_character_assets", Phase.PHASE_B, "Generate normalized character anchor images via ComfyUI."),
    ("generate_scene_assets", Phase.PHASE_B, "Generate empty scene anchor images via ComfyUI."),
    ("compose_shot_keyframe", Phase.PHASE_B, "Compose character + scene keyframe image for cut shots."),
    ("inspect_visual_asset", Phase.PHASE_C, "Inspect generated images or video frames with VLM critic."),
    ("split_storyboard_shots", Phase.PHASE_C, "Write final script.md and shots.json bound to approved assets."),
    ("render_h3_shot", Phase.PHASE_D, "Render a single MiniMax H3 video clip and extract tail frame."),
    ("assemble_final_film", Phase.PHASE_E, "Assemble clips, normalize audio, burn/export subtitles via FFmpeg."),
]


class ToolRegistry:
    """Central registry enforcing per-phase tool whitelists and TraceEntry recording."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def tool(
        self,
        *,
        name: str,
        phase: Phase,
        description: str,
        input_schema: dict[str, Any] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator for registering a tool handler."""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.register(
                ToolSpec(
                    name=name,
                    phase=phase,
                    description=description,
                    input_schema=input_schema or {"type": "object", "properties": {}},
                    handler=fn,
                )
            )
            return fn

        return decorator

    def get(self, name: str) -> ToolSpec:
        spec = self._tools.get(name)
        if spec is None:
            raise ToolNotFoundError(f"Tool '{name}' is not registered.")
        return spec

    def has(self, name: str) -> bool:
        return name in self._tools

    def list_tools(self, phase: Phase | None = None) -> list[dict[str, Any]]:
        """Return OpenAI-compatible tool metadata filtered by optional Phase."""
        specs = [
            spec
            for spec in self._tools.values()
            if phase is None or spec.phase == phase
        ]
        return [
            {
                "type": "function",
                "phase": spec.phase.value,
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.input_schema,
                },
            }
            for spec in specs
        ]

    def invoke(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        *,
        allowed_phase: Phase | None = None,
        project_store: ProjectStore | None = None,
        project_id: str | None = None,
        stage: Stage | None = None,
        thought: str = "",
    ) -> ToolResult:
        """Invoke a tool with optional phase enforcement and automatic TraceEntry logging."""
        t0 = time.perf_counter()
        call_args = dict(args or {})

        spec = self._tools.get(name)
        if spec is None:
            err = f"Tool '{name}' is not registered."
            self._record_trace(
                project_store=project_store,
                project_id=project_id,
                stage=stage or Stage.INIT,
                phase=allowed_phase,
                thought=thought,
                tool_name=name,
                tool_args=call_args,
                observation=err,
                status="error",
                duration_ms=0,
            )
            return ToolResult(ok=False, error=err, duration_ms=0)

        if allowed_phase is not None and spec.phase != allowed_phase:
            err = (
                f"Phase violation: tool '{name}' belongs to {spec.phase.value}, "
                f"cannot be called during {allowed_phase.value}."
            )
            self._record_trace(
                project_store=project_store,
                project_id=project_id,
                stage=stage or Stage.INIT,
                phase=allowed_phase,
                thought=thought,
                tool_name=name,
                tool_args=call_args,
                observation=err,
                status="error",
                duration_ms=0,
            )
            return ToolResult(ok=False, error=err, duration_ms=0)

        if spec.handler is None:
            err = f"Tool '{name}' has no executable handler bound yet."
            self._record_trace(
                project_store=project_store,
                project_id=project_id,
                stage=stage or Stage.INIT,
                phase=spec.phase,
                thought=thought,
                tool_name=name,
                tool_args=call_args,
                observation=err,
                status="error",
                duration_ms=0,
            )
            return ToolResult(ok=False, error=err, duration_ms=0)

        try:
            output = spec.handler(**call_args)
            duration_ms = int((time.perf_counter() - t0) * 1000)
            obs_text = (
                output if isinstance(output, str) else repr(output)
            )[:500]
            self._record_trace(
                project_store=project_store,
                project_id=project_id,
                stage=stage or Stage.INIT,
                phase=spec.phase,
                thought=thought,
                tool_name=name,
                tool_args=call_args,
                observation=obs_text,
                status="ok",
                duration_ms=duration_ms,
            )
            return ToolResult(ok=True, output=output, duration_ms=duration_ms)
        except Exception as exc:
            duration_ms = int((time.perf_counter() - t0) * 1000)
            err = f"{type(exc).__name__}: {exc}"
            self._record_trace(
                project_store=project_store,
                project_id=project_id,
                stage=stage or Stage.INIT,
                phase=spec.phase,
                thought=thought,
                tool_name=name,
                tool_args=call_args,
                observation=err,
                status="error",
                duration_ms=duration_ms,
            )
            return ToolResult(ok=False, error=err, duration_ms=duration_ms)

    @staticmethod
    def _record_trace(
        *,
        project_store: ProjectStore | None,
        project_id: str | None,
        stage: Stage,
        phase: Phase | None,
        thought: str,
        tool_name: str,
        tool_args: dict[str, Any],
        observation: str,
        status: str,
        duration_ms: int,
    ) -> None:
        if project_store is None or not project_id:
            return
        entry = TraceEntry(
            step_id=1,  # overwritten sequentially by ProjectStore.append_trace
            stage=stage,
            phase=phase,
            thought=thought,
            action=f"call:{tool_name}",
            tool_name=tool_name,
            tool_args=tool_args,
            observation=observation,
            status="ok" if status == "ok" else "error",
            duration_ms=duration_ms,
        )
        project_store.append_trace(project_id, entry)
        project_store.record_event(
            project_id,
            "tool.invoked",
            {
                "tool_name": tool_name,
                "stage": stage.value,
                "status": status,
                "duration_ms": duration_ms,
            },
        )
