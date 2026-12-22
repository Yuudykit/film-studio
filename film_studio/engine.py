"""Deterministic macro state machine with checkpoint gates, resume, and rollback."""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
import threading
from typing import Any, Callable, Literal

from .events import EventBus
from .models import (
    AssetStatus,
    DeliveryTarget,
    GATE_STAGES,
    Phase,
    ProjectState,
    ProjectStatus,
    RunMode,
    STAGE_ORDER,
    STAGE_PHASE_MAP,
    Stage,
    WorkflowMode,
)
from .resources import ResourceExhaustedError, ResourceOrchestrator
from .store import ProjectStore, ProjectValidationError
from .tools import ToolRegistry, ToolResult

logger = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    """Base pipeline execution error."""


class StageNotImplementedError(PipelineError):
    """Raised when attempting to execute a stage with no registered handler."""


class ProjectAlreadyRunningError(PipelineError):
    """Raised when a project is already executing in another thread."""


@dataclass
class StageOutcome:
    """Outcome returned by a stage handler to steer the state machine."""

    status: Literal["completed", "jump"] = "completed"
    next_stage: Stage | None = None
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class StageContext:
    """Execution context passed to every stage handler."""

    project_id: str
    stage: Stage
    phase: Phase | None
    store: ProjectStore
    resources: ResourceOrchestrator
    tools: ToolRegistry
    event_bus: EventBus
    state: ProjectState

    def invoke_tool(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        thought: str = "",
    ) -> ToolResult:
        """Invoke a tool within the stage's allowed Phase."""
        return self.tools.invoke(
            tool_name,
            args,
            allowed_phase=self.phase,
            project_store=self.store,
            project_id=self.project_id,
            stage=self.stage,
            thought=thought,
        )


StageHandler = Callable[[StageContext], StageOutcome | None]


class PipelineEngine:
    """Orchestrates stage progression, checkpoint gates, QA bounce-backs, and resumes."""

    def __init__(
        self,
        store: ProjectStore,
        resources: ResourceOrchestrator,
        tools: ToolRegistry,
        event_bus: EventBus,
        *,
        max_stage_retries: int = 2,
    ) -> None:
        self.store = store
        self.resources = resources
        self.tools = tools
        self.event_bus = event_bus
        self.max_stage_retries = max_stage_retries
        self._handlers: dict[Stage, StageHandler] = {}
        self._run_lock = threading.Lock()
        self._running_projects: set[str] = set()

    def register_stage(self, stage: Stage, handler: StageHandler) -> None:
        """Bind an executable handler to a pipeline Stage."""
        self._handlers[stage] = handler

    def has_stage(self, stage: Stage) -> bool:
        return stage in self._handlers

    def is_running(self, project_id: str) -> bool:
        with self._run_lock:
            return project_id in self._running_projects

    def _acquire_run(self, project_id: str) -> None:
        with self._run_lock:
            if project_id in self._running_projects:
                raise ProjectAlreadyRunningError(
                    f"Project '{project_id}' is already running."
                )
            self._running_projects.add(project_id)

    def _release_run(self, project_id: str) -> None:
        with self._run_lock:
            self._running_projects.discard(project_id)

    def start_project_async(
        self,
        project_id: str,
        *,
        stop_after_stage: Stage | None = None,
    ) -> bool:
        """Launch run_project in a background daemon thread; returns False if already running."""
        self.store.load_state(project_id)  # validate existence synchronously
        with self._run_lock:
            if project_id in self._running_projects:
                return False
            self._running_projects.add(project_id)

        def _worker() -> None:
            try:
                self._run_project_locked(project_id, stop_after_stage=stop_after_stage)
            except Exception:
                logger.exception("Background pipeline run failed for project %s", project_id)
            finally:
                self._release_run(project_id)

        threading.Thread(
            target=_worker,
            name=f"pipeline-{project_id}",
            daemon=True,
        ).start()
        return True

    def run_project(
        self,
        project_id: str,
        *,
        stop_after_stage: Stage | None = None,
    ) -> ProjectState:
        """Execute or resume a project synchronously until completion, gate pause, or failure."""
        self._acquire_run(project_id)
        try:
            return self._run_project_locked(project_id, stop_after_stage=stop_after_stage)
        finally:
            self._release_run(project_id)

    def _run_project_locked(
        self,
        project_id: str,
        *,
        stop_after_stage: Stage | None = None,
    ) -> ProjectState:
        state = self.store.load_state(project_id)
        if state.status == ProjectStatus.PAUSED_AT_GATE and state.active_gate is not None:
            return state

        if state.status == ProjectStatus.FAILED:
            state.error = None
            state.stage_retries.pop(Stage(state.current_stage).value, None)
            state = self.store.save_state(state)

        if state.current_stage == Stage.INIT:
            state.current_stage = STAGE_ORDER[0]
            state = self.store.save_state(state)

        while True:
            state = self.store.load_state(project_id)
            cur = Stage(state.current_stage)

            if cur == Stage.COMPLETED:
                state = self.store.mark_stage_completed(project_id, Stage.COMPLETED)
                self.store.record_event(project_id, "project.completed", {})
                return state

            target = DeliveryTarget(state.delivery_target)
            if target == DeliveryTarget.PROMPTS:
                if cur in (Stage.PHASE_B_ASSETS, Stage.PHASE_C_ASSET_QA, Stage.GATE_ASSETS):
                    state.current_stage = Stage.PHASE_C_SCRIPT_SHOTS
                    self.store.save_state(state)
                    continue
                if cur in (Stage.PHASE_B_KEYFRAMES, Stage.PHASE_D_RENDER, Stage.PHASE_E_ASSEMBLE):
                    state = self.store.mark_stage_completed(project_id, Stage.COMPLETED)
                    self.store.record_event(
                        project_id, "project.completed", {"delivery_target": target.value}
                    )
                    return state
            elif target == DeliveryTarget.ASSETS:
                if cur in (
                    Stage.PHASE_C_SCRIPT_SHOTS,
                    Stage.GATE_SHOTS,
                    Stage.PHASE_B_KEYFRAMES,
                    Stage.PHASE_D_RENDER,
                    Stage.PHASE_E_ASSEMBLE,
                ):
                    state = self.store.mark_stage_completed(project_id, Stage.COMPLETED)
                    self.store.record_event(
                        project_id, "project.completed", {"delivery_target": target.value}
                    )
                    return state
            elif target == DeliveryTarget.KEYFRAMES:
                if cur in (Stage.PHASE_D_RENDER, Stage.PHASE_E_ASSEMBLE):
                    state = self.store.mark_stage_completed(project_id, Stage.COMPLETED)
                    self.store.record_event(
                        project_id, "project.completed", {"delivery_target": target.value}
                    )
                    return state

            if (
                stop_after_stage is not None
                and cur in STAGE_ORDER
                and stop_after_stage in STAGE_ORDER
                and STAGE_ORDER.index(cur) > STAGE_ORDER.index(stop_after_stage)
            ):
                return state

            completed_set = {Stage(s) for s in state.completed_stages}
            if cur in completed_set:
                next_stage = self._next_stage_after(cur)
                state.current_stage = next_stage
                self.store.save_state(state)
                if stop_after_stage == cur:
                    return state
                continue

            if cur in GATE_STAGES:
                if (
                    cur == Stage.GATE_ASSETS
                    and WorkflowMode(state.workflow_mode) == WorkflowMode.H3_DIRECT
                ):
                    bible = self.store.load_asset_bible(project_id)
                    all_items = (
                        *(bible.characters if bible else ()),
                        *(bible.scenes if bible else ()),
                        *(bible.props if bible else ()),
                    )
                    if (
                        bible is not None
                        and len(all_items) > 0
                        and all(
                            AssetStatus(item.status) == AssetStatus.LOCKED
                            and bool(item.source_ref_path and item.image_path)
                            and Path(item.image_path).resolve() == Path(item.source_ref_path).resolve()
                            and Path(item.image_path).is_file()
                            for item in all_items
                        )
                    ):
                        state = self.store.resolve_gate(
                            project_id,
                            cur,
                            approved=True,
                            feedback="H3 极速直出模式：已复用上传参考图，自动跳过资产定妆闸门。",
                        )
                        self.store.record_event(
                            project_id,
                            "gate.auto_approved",
                            {"gate": cur.value, "reason": "h3_direct_reused"},
                        )
                        if stop_after_stage == cur:
                            return state
                        continue

                if RunMode(state.run_mode) == RunMode.AUTO:
                    state = self.store.resolve_gate(
                        project_id,
                        cur,
                        approved=True,
                        feedback="Auto-approved in full-auto mode.",
                    )
                    self.store.record_event(
                        project_id,
                        "gate.auto_approved",
                        {"gate": cur.value},
                    )
                    if stop_after_stage == cur:
                        return state
                    continue

                state = self.store.pause_at_gate(
                    project_id,
                    cur,
                    message=f"Waiting for director approval at {cur.value}.",
                )
                self.store.record_event(
                    project_id,
                    "gate.paused",
                    {"gate": cur.value},
                )
                return state

            handler = self._handlers.get(cur)
            if handler is None:
                err_msg = (
                    f"Stage '{cur.value}' has no registered handler yet "
                    "(awaiting Milestone 2-4 implementation)."
                )
                self._mark_failed(project_id, cur, err_msg)
                raise StageNotImplementedError(err_msg)

            state = self.store.mark_stage_started(project_id, cur)
            phase = STAGE_PHASE_MAP.get(cur)
            self.store.record_event(
                project_id,
                "stage.started",
                {"stage": cur.value, "phase": phase.value if phase else None},
            )

            ctx = StageContext(
                project_id=project_id,
                stage=cur,
                phase=phase,
                store=self.store,
                resources=self.resources,
                tools=self.tools,
                event_bus=self.event_bus,
                state=state,
            )

            try:
                outcome = handler(ctx) or StageOutcome(status="completed")
            except (ResourceExhaustedError, StageNotImplementedError) as exc:
                self._mark_failed(project_id, cur, str(exc))
                raise
            except Exception as exc:
                msg_lower = str(exc).lower()
                is_validation_400 = (
                    "failed (400)" in msg_lower
                    or "prompt_outputs_failed_validation" in msg_lower
                )
                retries_used = state.stage_retries.get(cur.value, 0) + 1
                state = self.store.load_state(project_id)
                state.stage_retries[cur.value] = retries_used
                self.store.save_state(state)

                if not is_validation_400 and retries_used <= self.max_stage_retries:
                    self.store.record_event(
                        project_id,
                        "stage.retrying",
                        {
                            "stage": cur.value,
                            "attempt": retries_used,
                            "max_retries": self.max_stage_retries,
                            "error": str(exc),
                        },
                    )
                    continue

                err_msg = (
                    f"Stage '{cur.value}' validation error: {exc}"
                    if is_validation_400
                    else f"Stage '{cur.value}' failed after {retries_used} attempts: {exc}"
                )
                self._mark_failed(project_id, cur, err_msg)
                raise PipelineError(err_msg) from exc

            if outcome.status == "jump":
                if outcome.next_stage is None:
                    raise PipelineError(f"Stage '{cur.value}' returned jump without next_stage.")
                retries_used = state.stage_retries.get(cur.value, 0) + 1
                if retries_used > self.max_stage_retries:
                    err_msg = (
                        f"Stage '{cur.value}' exceeded max QA/jump retries ({self.max_stage_retries})."
                    )
                    self._mark_failed(project_id, cur, err_msg)
                    raise PipelineError(err_msg)

                state = self.store.load_state(project_id)
                state.stage_retries[cur.value] = retries_used
                self.store.save_state(state)
                self.store.rollback_to_stage(
                    project_id,
                    outcome.next_stage,
                    reason=outcome.message or f"Jump from {cur.value}",
                    clear_retries=False,
                    end_stage=cur,
                )
                self.store.record_event(
                    project_id,
                    "stage.jumped",
                    {
                        "from_stage": cur.value,
                        "to_stage": outcome.next_stage.value,
                        "attempt": retries_used,
                        "message": outcome.message,
                    },
                )
                if stop_after_stage == cur:
                    return self.store.load_state(project_id)
                continue

            # Normal stage completion
            state = self.store.mark_stage_completed(project_id, cur)
            next_stage = self._next_stage_after(cur)
            state.current_stage = next_stage
            state = self.store.save_state(state)
            self.store.record_event(
                project_id,
                "stage.completed",
                {
                    "stage": cur.value,
                    "next_stage": next_stage.value,
                    "message": outcome.message,
                    "data": outcome.data,
                },
            )
            if stop_after_stage == cur:
                return state

    def approve_gate(
        self,
        project_id: str,
        *,
        feedback: str = "",
        auto_resume: bool = False,
    ) -> ProjectState:
        """Approve the currently active gate checkpoint and optionally resume pipeline."""
        state = self.store.load_state(project_id)
        if state.status != ProjectStatus.PAUSED_AT_GATE or state.active_gate is None:
            raise ProjectValidationError(
                f"Project '{project_id}' is not paused at a gate (status={state.status})."
            )
        gate = Stage(state.active_gate)
        updated = self.store.resolve_gate(
            project_id,
            gate,
            approved=True,
            feedback=feedback,
        )
        self.store.record_event(
            project_id,
            "gate.approved",
            {"gate": gate.value, "feedback": feedback},
        )
        if auto_resume:
            return self.run_project(project_id)
        return updated

    def reject_gate(
        self,
        project_id: str,
        *,
        rollback_to: Stage,
        feedback: str = "",
    ) -> ProjectState:
        """Reject the current gate checkpoint and roll back to an earlier stage."""
        state = self.store.load_state(project_id)
        if state.status != ProjectStatus.PAUSED_AT_GATE or state.active_gate is None:
            raise ProjectValidationError(
                f"Project '{project_id}' is not paused at a gate (status={state.status})."
            )
        gate = Stage(state.active_gate)
        self.store.resolve_gate(
            project_id,
            gate,
            approved=False,
            feedback=feedback,
        )
        rolled = self.store.rollback_to_stage(
            project_id,
            rollback_to,
            reason=feedback or f"Rejected at {gate.value}",
        )
        self.store.record_event(
            project_id,
            "gate.rejected",
            {
                "gate": gate.value,
                "rollback_to": rollback_to.value,
                "feedback": feedback,
            },
        )
        return rolled

    def _mark_failed(self, project_id: str, stage: Stage, error_msg: str) -> None:
        state = self.store.load_state(project_id)
        state.status = ProjectStatus.FAILED
        state.current_stage = stage
        state.error = error_msg
        self.store.save_state(state)
        self.store.record_event(
            project_id,
            "project.failed",
            {"stage": stage.value, "error": error_msg},
        )

    @staticmethod
    def _next_stage_after(stage: Stage) -> Stage:
        idx = STAGE_ORDER.index(stage)
        if idx + 1 >= len(STAGE_ORDER):
            return Stage.COMPLETED
        return STAGE_ORDER[idx + 1]
