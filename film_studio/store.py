"""Persistent project storage, artifact I/O, trace logs, and rollback helpers."""
from __future__ import annotations

from datetime import datetime
import json
import logging
import os
from pathlib import Path
import re
import shutil
import threading
from typing import Any, TypeVar
import uuid

from pydantic import BaseModel

from .events import EventBus
from .models import (
    AssetBible,
    AssetStatus,
    CheckpointRecord,
    DeliveryTarget,
    DirectorMemory,
    GATE_STAGES,
    IntentSpec,
    ProjectState,
    ProjectStatus,
    RunMode,
    ShotStatus,
    STAGE_ORDER,
    Stage,
    Storyboard,
    StudioEvent,
    TaskDAG,
    TraceEntry,
    WorkflowMode,
    utc_now_iso,
)

logger = logging.getLogger(__name__)
_PROJECT_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_T = TypeVar("_T", bound=BaseModel)


class ProjectNotFoundError(FileNotFoundError):
    """Raised when a requested project_id does not exist on disk."""


class ProjectValidationError(ValueError):
    """Raised when a project_id or state transition is invalid."""


class ProjectStore:
    """File-backed store for Film Studio projects under output/projects/<project_id>/."""

    SUBDIRS = (
        "assets/characters",
        "assets/scenes",
        "assets/props",
        "assets/uploads",
        "keyframes",
        "clips",
        "final",
    )

    def __init__(self, projects_dir: Path, event_bus: EventBus | None = None) -> None:
        self.projects_dir = Path(projects_dir).resolve()
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.event_bus = event_bus or EventBus()
        self._locks_guard = threading.Lock()
        self._project_locks: dict[str, threading.RLock] = {}
        self._sync_event_bus_counter()

    def _sync_event_bus_counter(self) -> None:
        """Ensure EventBus IDs start strictly above any persisted project event IDs."""
        max_id = 0
        for child in self.projects_dir.iterdir():
            if not child.is_dir():
                continue
            ev_file = child / "events.jsonl"
            if not ev_file.is_file():
                continue
            try:
                with ev_file.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        eid = int(obj.get("event_id", 0))
                        if eid > max_id:
                            max_id = eid
            except Exception:
                logger.warning("Failed scanning events.jsonl in %s", child, exc_info=True)
        if max_id > 0:
            self.event_bus.ensure_next_id_at_least(max_id + 1)

    def _lock_for(self, project_id: str) -> threading.RLock:
        with self._locks_guard:
            lock = self._project_locks.get(project_id)
            if lock is None:
                lock = threading.RLock()
                self._project_locks[project_id] = lock
            return lock

    @staticmethod
    def validate_project_id(project_id: str) -> str:
        if not _PROJECT_ID_RE.match(project_id):
            raise ProjectValidationError(
                f"Invalid project_id '{project_id}': only [a-zA-Z0-9_-] (1..64 chars) allowed."
            )
        return project_id

    def project_dir(self, project_id: str) -> Path:
        pid = self.validate_project_id(project_id)
        target = (self.projects_dir / pid).resolve()
        if target.parent != self.projects_dir:
            raise ProjectValidationError(f"Unsafe project_id path: {project_id}")
        return target

    def exists(self, project_id: str) -> bool:
        try:
            pdir = self.project_dir(project_id)
        except ProjectValidationError:
            return False
        return (pdir / "project_state.json").is_file()

    @staticmethod
    def _atomic_write_text(path: Path, text: str) -> None:
        import time

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 4:
                    tmp.unlink(missing_ok=True)
                    raise
                time.sleep(0.02)

    def _save_model(self, path: Path, model: BaseModel) -> None:
        self._atomic_write_text(path, model.model_dump_json(indent=2))

    def _load_model(self, path: Path, model_cls: type[_T]) -> _T | None:
        if not path.is_file():
            return None
        return model_cls.model_validate_json(path.read_text(encoding="utf-8"))

    def create_project(
        self,
        *,
        user_prompt: str,
        title: str = "",
        run_mode: RunMode = RunMode.INTERACTIVE,
        workflow_mode: WorkflowMode = WorkflowMode.STANDARD,
        delivery_target: DeliveryTarget = DeliveryTarget.VIDEO,
        project_id: str | None = None,
    ) -> ProjectState:
        """Create a new project directory tree and persist initial ProjectState."""
        prompt_clean = user_prompt.strip()
        if not prompt_clean:
            raise ProjectValidationError("user_prompt cannot be empty.")

        pid = (
            project_id
            if project_id is not None
            else (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6])
        )
        pdir = self.project_dir(pid)

        with self._lock_for(pid):
            if (pdir / "project_state.json").exists():
                raise ProjectValidationError(f"Project '{pid}' already exists.")
            pdir.mkdir(parents=True, exist_ok=True)
            for rel in self.SUBDIRS:
                (pdir / rel).mkdir(parents=True, exist_ok=True)
            (pdir / "events.jsonl").touch(exist_ok=True)

            state = ProjectState(
                project_id=pid,
                title=title.strip() or prompt_clean[:40],
                user_prompt=prompt_clean,
                run_mode=run_mode,
                workflow_mode=workflow_mode,
                delivery_target=delivery_target,
                status=ProjectStatus.CREATED,
                current_stage=Stage.INIT,
            )
            self._save_model(pdir / "project_state.json", state)

        self.record_event(
            pid,
            "project.created",
            {
                "title": state.title,
                "run_mode": state.run_mode,
                "workflow_mode": state.workflow_mode,
                "delivery_target": state.delivery_target,
            },
        )
        return state

    def list_projects(self) -> list[ProjectState]:
        """List all valid persisted projects ordered by updated_at descending."""
        states: list[ProjectState] = []
        for child in self.projects_dir.iterdir():
            if not child.is_dir():
                continue
            state_path = child / "project_state.json"
            if not state_path.is_file():
                continue
            try:
                states.append(ProjectState.model_validate_json(state_path.read_text(encoding="utf-8")))
            except Exception:
                logger.warning("Skipping corrupt project_state.json in %s", child, exc_info=True)
        states.sort(key=lambda s: s.updated_at, reverse=True)
        return states

    def load_state(self, project_id: str) -> ProjectState:
        pdir = self.project_dir(project_id)
        state_path = pdir / "project_state.json"
        if not state_path.is_file():
            raise ProjectNotFoundError(f"Project '{project_id}' not found.")
        with self._lock_for(project_id):
            return ProjectState.model_validate_json(state_path.read_text(encoding="utf-8"))

    def save_state(self, state: ProjectState) -> ProjectState:
        pdir = self.project_dir(state.project_id)
        with self._lock_for(state.project_id):
            state.updated_at = utc_now_iso()
            self._save_model(pdir / "project_state.json", state)
            return state

    def delete_project(self, project_id: str) -> None:
        """Permanently delete a project directory from disk."""
        pdir = self.project_dir(project_id)
        with self._lock_for(project_id):
            if not (pdir / "project_state.json").is_file():
                raise ProjectNotFoundError(f"Project '{project_id}' not found.")
            shutil.rmtree(pdir)

    # --- Artifact read/write helpers ---

    def save_intent(self, project_id: str, intent: IntentSpec) -> Path:
        p = self.project_dir(project_id) / "intent_spec.json"
        with self._lock_for(project_id):
            self._save_model(p, intent)
        return p

    def load_intent(self, project_id: str) -> IntentSpec | None:
        return self._load_model(self.project_dir(project_id) / "intent_spec.json", IntentSpec)

    def save_task_dag(self, project_id: str, dag: TaskDAG) -> Path:
        p = self.project_dir(project_id) / "task_dag.json"
        with self._lock_for(project_id):
            self._save_model(p, dag)
        return p

    def load_task_dag(self, project_id: str) -> TaskDAG | None:
        return self._load_model(self.project_dir(project_id) / "task_dag.json", TaskDAG)

    def save_asset_bible(self, project_id: str, bible: AssetBible) -> Path:
        p = self.project_dir(project_id) / "asset_bible.json"
        with self._lock_for(project_id):
            self._save_model(p, bible)
        return p

    def load_asset_bible(self, project_id: str) -> AssetBible | None:
        return self._load_model(self.project_dir(project_id) / "asset_bible.json", AssetBible)

    def save_script(self, project_id: str, script_md: str) -> Path:
        p = self.project_dir(project_id) / "script.md"
        with self._lock_for(project_id):
            self._atomic_write_text(p, script_md)
        return p

    def load_script(self, project_id: str) -> str | None:
        p = self.project_dir(project_id) / "script.md"
        if not p.is_file():
            return None
        return p.read_text(encoding="utf-8")

    def save_storyboard(self, project_id: str, storyboard: Storyboard) -> Path:
        p = self.project_dir(project_id) / "shots.json"
        with self._lock_for(project_id):
            self._save_model(p, storyboard)
        return p

    def load_storyboard(self, project_id: str) -> Storyboard | None:
        return self._load_model(self.project_dir(project_id) / "shots.json", Storyboard)

    def save_storyboard_markdown(self, project_id: str, md_text: str) -> Path:
        p = self.project_dir(project_id) / "storyboard.md"
        with self._lock_for(project_id):
            self._atomic_write_text(p, md_text)
        return p

    def load_storyboard_markdown(self, project_id: str) -> str | None:
        p = self.project_dir(project_id) / "storyboard.md"
        if not p.is_file():
            return None
        return p.read_text(encoding="utf-8")

    def load_director_memory(self, project_id: str) -> DirectorMemory:
        mem = self._load_model(
            self.project_dir(project_id) / "director_memory.json",
            DirectorMemory,
        )
        return mem if mem is not None else DirectorMemory()

    def save_director_memory(self, project_id: str, memory: DirectorMemory) -> Path:
        p = self.project_dir(project_id) / "director_memory.json"
        with self._lock_for(project_id):
            memory.updated_at = utc_now_iso()
            self._save_model(p, memory)
        return p

    def record_director_note(
        self,
        project_id: str,
        note: str,
        *,
        category: str = "preference",
    ) -> DirectorMemory:
        clean = re.sub(r"\s+", " ", (note or "").strip())
        with self._lock_for(project_id):
            mem = self.load_director_memory(project_id)
            if not clean:
                return mem
            clean = clean[:240]
            target_list = mem.style_rules if category == "style" else mem.user_preferences
            deduped = [x for x in target_list if x != clean]
            deduped.append(clean)
            if category == "style":
                mem.style_rules = deduped[-20:]
            else:
                mem.user_preferences = deduped[-20:]
            self.save_director_memory(project_id, mem)
            return mem

    def record_continuity_note(
        self,
        project_id: str,
        key: str,
        note: str,
    ) -> DirectorMemory:
        clean_key = (key or "").strip()
        clean_note = re.sub(r"\s+", " ", (note or "").strip())[:280]
        with self._lock_for(project_id):
            mem = self.load_director_memory(project_id)
            if not clean_key or not clean_note:
                return mem
            mem.continuity_notes[clean_key] = clean_note
            if len(mem.continuity_notes) > 24:
                keys = list(mem.continuity_notes.keys())[-24:]
                mem.continuity_notes = {k: mem.continuity_notes[k] for k in keys}
            self.save_director_memory(project_id, mem)
            return mem

    # --- Uploaded reference image helpers ---

    def _safe_upload_target(self, uploads_dir: Path, filename: str) -> Path:
        raw_name = Path(filename).name or "ref.png"
        stem = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(raw_name).stem).strip("._") or "ref"
        suffix = Path(raw_name).suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
            suffix = ".png"
        candidate = uploads_dir / f"{stem}{suffix}"
        idx = 1
        while candidate.exists():
            candidate = uploads_dir / f"{stem}_{idx:02d}{suffix}"
            idx += 1
        return candidate

    def add_uploaded_ref(
        self,
        project_id: str,
        src_path: Path,
        filename: str | None = None,
    ) -> Path:
        src = Path(src_path).resolve()
        if not src.is_file():
            raise ProjectValidationError(f"Uploaded reference file not found: {src}")
        uploads_dir = self.project_dir(project_id) / "assets" / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        with self._lock_for(project_id):
            dest = self._safe_upload_target(uploads_dir, filename or src.name)
            shutil.copy2(src, dest)
            return dest

    def save_uploaded_ref_bytes(
        self,
        project_id: str,
        filename: str,
        data: bytes,
    ) -> Path:
        uploads_dir = self.project_dir(project_id) / "assets" / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        with self._lock_for(project_id):
            dest = self._safe_upload_target(uploads_dir, filename)
            dest.write_bytes(data)
            return dest

    def list_uploaded_refs(self, project_id: str) -> list[Path]:
        uploads_dir = self.project_dir(project_id) / "assets" / "uploads"
        if not uploads_dir.is_dir():
            return []
        exts = {".png", ".jpg", ".jpeg", ".webp"}
        files = [
            p for p in uploads_dir.iterdir() if p.is_file() and p.suffix.lower() in exts
        ]
        return sorted(files, key=lambda p: p.name.lower())

    def artifact_summary(self, project_id: str) -> dict[str, Any]:
        pdir = self.project_dir(project_id)
        return {
            "intent_spec": (pdir / "intent_spec.json").is_file(),
            "task_dag": (pdir / "task_dag.json").is_file(),
            "asset_bible": (pdir / "asset_bible.json").is_file(),
            "script_md": (pdir / "script.md").is_file(),
            "shots_json": (pdir / "shots.json").is_file(),
            "storyboard_md": (pdir / "storyboard.md").is_file(),
            "uploaded_refs": len(self.list_uploaded_refs(project_id)),
            "final_video": (pdir / "final" / "final_merged.mp4").is_file(),
            "subtitles_srt": (pdir / "final" / "subtitles.srt").is_file(),
        }

    # --- Traces & events ---

    def append_trace(self, project_id: str, entry: TraceEntry) -> ProjectState:
        with self._lock_for(project_id):
            state = self.load_state(project_id)
            next_step = (state.traces[-1].step_id + 1) if state.traces else 1
            entry.step_id = next_step
            state.traces.append(entry)
            return self.save_state(state)

    def record_event(
        self,
        project_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> StudioEvent:
        """Publish to EventBus and append the exact StudioEvent JSON line to events.jsonl."""
        pdir = self.project_dir(project_id)
        ev = self.event_bus.publish(event_type, payload, project_id=project_id)
        ev_file = pdir / "events.jsonl"
        with self._lock_for(project_id):
            with ev_file.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(ev.model_dump_json() + "\n")
                fh.flush()
        return ev

    def read_events(self, project_id: str, after_id: int = 0) -> list[StudioEvent]:
        ev_file = self.project_dir(project_id) / "events.jsonl"
        if not ev_file.is_file():
            return []
        events: list[StudioEvent] = []
        with self._lock_for(project_id):
            with ev_file.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    ev = StudioEvent.model_validate_json(line)
                    if ev.event_id > after_id:
                        events.append(ev)
        return events

    # --- State transitions & rollback ---

    def mark_stage_started(self, project_id: str, stage: Stage) -> ProjectState:
        with self._lock_for(project_id):
            state = self.load_state(project_id)
            state.status = ProjectStatus.RUNNING
            state.current_stage = stage
            state.active_gate = None
            state.error = None
            return self.save_state(state)

    def mark_stage_completed(self, project_id: str, stage: Stage) -> ProjectState:
        with self._lock_for(project_id):
            state = self.load_state(project_id)
            if stage not in state.completed_stages:
                state.completed_stages.append(stage)
            if stage == Stage.COMPLETED:
                state.status = ProjectStatus.COMPLETED
                state.current_stage = Stage.COMPLETED
            return self.save_state(state)

    def pause_at_gate(self, project_id: str, gate: Stage, message: str = "") -> ProjectState:
        if gate not in GATE_STAGES:
            raise ProjectValidationError(f"Stage '{gate}' is not a checkpoint gate.")
        with self._lock_for(project_id):
            state = self.load_state(project_id)
            state.status = ProjectStatus.PAUSED_AT_GATE
            state.current_stage = gate
            state.active_gate = gate
            state.checkpoints.append(
                CheckpointRecord(gate=gate, status="pending", message=message)
            )
            return self.save_state(state)

    def resolve_gate(
        self,
        project_id: str,
        gate: Stage,
        *,
        approved: bool,
        feedback: str = "",
    ) -> ProjectState:
        if gate not in GATE_STAGES:
            raise ProjectValidationError(f"Stage '{gate}' is not a checkpoint gate.")
        with self._lock_for(project_id):
            state = self.load_state(project_id)
            decision = "approved" if approved else "rejected"
            updated = False
            for cp in reversed(state.checkpoints):
                if cp.gate == gate and cp.status == "pending":
                    cp.status = decision
                    cp.feedback = feedback
                    cp.updated_at = utc_now_iso()
                    updated = True
                    break
            if not updated:
                state.checkpoints.append(
                    CheckpointRecord(gate=gate, status=decision, feedback=feedback)
                )
            state.active_gate = None
            if approved:
                if gate not in state.completed_stages:
                    state.completed_stages.append(gate)
                idx = STAGE_ORDER.index(gate)
                state.current_stage = STAGE_ORDER[idx + 1]
                state.status = ProjectStatus.CREATED
            return self.save_state(state)

    def reset_artifacts_from_stage(self, project_id: str, target_stage: Stage) -> None:
        """Reset downstream asset/storyboard outputs so rolling back cleanly regenerates them."""
        if target_stage not in STAGE_ORDER:
            return
        target_idx = STAGE_ORDER.index(target_stage)
        if target_idx <= STAGE_ORDER.index(Stage.PHASE_B_ASSETS):
            bible = self.load_asset_bible(project_id)
            if bible is not None:
                for ch in bible.characters:
                    ch.status = AssetStatus.PENDING
                    ch.image_path = None
                    ch.qa_score = None
                    ch.qa_notes = ""
                for sc in bible.scenes:
                    sc.status = AssetStatus.PENDING
                    sc.image_path = None
                    sc.qa_score = None
                    sc.qa_notes = ""
                for pr in bible.props:
                    pr.status = AssetStatus.PENDING
                    pr.image_path = None
                    pr.qa_score = None
                    pr.qa_notes = ""
                self.save_asset_bible(project_id, bible)

        sb = self.load_storyboard(project_id)
        if sb is None:
            return
        if target_idx <= STAGE_ORDER.index(Stage.PHASE_B_KEYFRAMES):
            for sh in sb.shots:
                sh.keyframe_path = None
                sh.clip_path = None
                sh.last_frame_path = None
                sh.qa_score = None
                sh.status = ShotStatus.PENDING
            self.save_storyboard(project_id, sb)
        elif target_idx <= STAGE_ORDER.index(Stage.PHASE_D_RENDER):
            for sh in sb.shots:
                sh.clip_path = None
                sh.last_frame_path = None
                sh.qa_score = None
                sh.status = ShotStatus.KEYFRAME_READY if sh.keyframe_path else ShotStatus.PENDING
            self.save_storyboard(project_id, sb)

    def rollback_to_stage(
        self,
        project_id: str,
        target_stage: Stage,
        reason: str = "",
        *,
        clear_retries: bool = True,
        end_stage: Stage | None = None,
        reset_artifacts: bool = False,
    ) -> ProjectState:
        """Reset completed_stages from target_stage through end_stage (or end of pipeline)."""
        if target_stage not in STAGE_ORDER or target_stage == Stage.COMPLETED:
            raise ProjectValidationError(f"Cannot rollback to stage '{target_stage}'.")
        target_idx = STAGE_ORDER.index(target_stage)
        if end_stage is not None and end_stage in STAGE_ORDER:
            end_idx = max(target_idx, STAGE_ORDER.index(end_stage))
            stages_to_clear = set(STAGE_ORDER[target_idx : end_idx + 1])
        else:
            stages_to_clear = set(STAGE_ORDER[target_idx:])
        with self._lock_for(project_id):
            state = self.load_state(project_id)
            state.completed_stages = [
                s for s in state.completed_stages if Stage(s) not in stages_to_clear
            ]
            if clear_retries:
                for st in stages_to_clear:
                    state.stage_retries.pop(st.value, None)
            state.current_stage = target_stage
            state.active_gate = None
            state.error = None
            state.status = ProjectStatus.CREATED
            if reset_artifacts:
                self.reset_artifacts_from_stage(project_id, target_stage)
            saved = self.save_state(state)

        self.record_event(
            project_id,
            "project.rolled_back",
            {"target_stage": target_stage.value, "reason": reason, "reset_artifacts": reset_artifacts},
        )
        return saved

    def invalidate_shot(
        self,
        project_id: str,
        shot_id: int,
        reason: str = "",
    ) -> Storyboard | None:
        """Mark a single shot pending and invalidate downstream render/assemble stages."""
        with self._lock_for(project_id):
            sb = self.load_storyboard(project_id)
            if sb is None:
                return None
            found = False
            for shot in sb.shots:
                if shot.shot_id == shot_id:
                    shot.status = ShotStatus.PENDING
                    shot.qa_notes = reason
                    found = True
                    break
            if not found:
                raise ProjectValidationError(f"Shot #{shot_id} not found in storyboard.")
            self.save_storyboard(project_id, sb)

            state = self.load_state(project_id)
            invalid_stages = {Stage.PHASE_D_RENDER, Stage.PHASE_E_ASSEMBLE, Stage.COMPLETED}
            state.completed_stages = [
                s for s in state.completed_stages if Stage(s) not in invalid_stages
            ]
            if Stage(state.current_stage) in invalid_stages:
                state.current_stage = Stage.PHASE_D_RENDER
                state.status = ProjectStatus.CREATED
            self.save_state(state)

        self.record_event(
            project_id,
            "shot.invalidated",
            {"shot_id": shot_id, "reason": reason},
        )
        return sb
